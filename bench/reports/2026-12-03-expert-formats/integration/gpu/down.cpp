#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml.h"
#include "gguf.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

constexpr int ne = 288, hidden = 4096, local = 1024, routes = 64;
void require(bool ok, const std::string &message) {
  if (!ok)
    throw std::runtime_error(message);
}
template <typename T>
std::vector<T> load(const std::string &path, size_t count) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  require(in && in.tellg() == std::streamoff(count * sizeof(T)),
          "invalid size " + path);
  std::vector<T> v(count);
  in.seekg(0);
  require(bool(in.read(reinterpret_cast<char *>(v.data()), count * sizeof(T))),
          path);
  return v;
}

int main(int argc, char **argv) try {
  require(argc == 7, "down rank layer shard routes inputstem outputstem");
  int rank = std::stoi(argv[1]), layer = std::stoi(argv[2]);
  require(rank == 0 || rank == 1, "invalid rank");
  auto ids = load<int>(argv[4], routes);
  std::set<int> selected(ids.begin(), ids.end());
  require(*selected.begin() >= 0 && *selected.rbegin() < ne, "invalid route");
  auto name = "blk." + std::to_string(layer) + ".ffn_down_exps.weight";
  ggml_context *headers = nullptr;
  auto header = gguf_init_from_file(argv[3], {true, &headers});
  require(header && headers, "cannot parse GGUF");
  auto serial = gguf_find_tensor(header, name.c_str());
  auto meta = ggml_get_tensor(headers, name.c_str());
  require(serial >= 0 && meta && meta->ne[0] == local * 2 &&
              meta->ne[1] == hidden && meta->ne[2] == ne &&
              meta->type == GGML_TYPE_Q4_K,
          "missing or unexpected down tensor " + name);
  auto off =
      gguf_get_data_offset(header) + gguf_get_tensor_offset(header, serial);
  size_t row = ggml_row_size(GGML_TYPE_Q4_K, local),
         full_bytes = row * 2 * hidden;
  require(gguf_get_tensor_size(header, serial) == ne * full_bytes && row == 576,
          "bad down extent");
  printf("tensor,%s,%llu,%zu,%zu\n", name.c_str(), (unsigned long long)off,
         full_bytes * ne, selected.size());
  ggml_free(headers);
  gguf_free(header);

  auto backend = ggml_backend_cuda_init(0);
  require(backend != nullptr, "CUDA backend unavailable");
  auto ctx = ggml_init({2 * 1024 * 1024, nullptr, true});
  auto weights = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_K, local, hidden, ne);
  auto x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, local, 8, 8);
  auto id = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 8, 8);
  auto out = ggml_mul_mat_id(ctx, weights, x, id);
  auto graph = ggml_new_graph_custom(ctx, 64, false);
  ggml_build_forward_expand(graph, out);
  require(ggml_backend_supports_op(backend, out),
          "unsupported CUDA indexed multiply");
  auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
  require(buf && out->ne[0] == hidden && out->ne[1] == 8 && out->ne[2] == 8,
          "graph allocation/shape");
  printf("operator,%s,%s,%zu\n", ggml_backend_name(backend),
         ggml_op_name(out->op), ggml_backend_buffer_get_size(buf));

  int fd = open(argv[3], O_RDONLY);
  require(fd >= 0, "open GGUF");
  std::vector<char> full(full_bytes), slice(full_bytes / 2);
  for (int e : selected) {
    size_t start = off + e * full_bytes;
    require(pread(fd, full.data(), full.size(), start) == ssize_t(full.size()),
            "short read");
    for (int i = 0; i < hidden; ++i)
      memcpy(slice.data() + i * row, full.data() + (2 * i + rank) * row, row);
    ggml_backend_tensor_set(weights, slice.data(), e * slice.size(),
                            slice.size());
    posix_fadvise(fd, start, full_bytes, POSIX_FADV_DONTNEED);
  }
  close(fd);
  ggml_backend_tensor_set(id, ids.data(), 0, ids.size() * sizeof(int));
  std::vector<float> output(routes * hidden), comparison;
  for (const std::string arm : {"native", "reordered", "wrong"}) {
    auto input = load<float>(std::string(argv[5]) + "." + arm, routes * local);
    ggml_backend_tensor_set(x, input.data(), 0, input.size() * sizeof(float));
    require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS,
            "CUDA graph failure");
    ggml_backend_synchronize(backend);
    ggml_backend_tensor_get(out, output.data(), 0,
                            output.size() * sizeof(float));
    require(std::all_of(output.begin(), output.end(),
                        [](float v) { return std::isfinite(v); }) &&
                std::any_of(output.begin(), output.end(),
                            [](float v) { return v != 0.f; }),
            "nonfinite or zero result");
    if (arm == "native")
      comparison = output;
    size_t changed = 0;
    for (size_t i = 0; i < output.size(); i++)
      changed += memcmp(&output[i], &comparison[i], sizeof(float)) != 0;
    printf("output,%s,%zu,%zu\n", arm.c_str(), output.size(), changed);
    require(arm == "wrong" ? changed > 0 : changed == 0,
            "unexpected output comparison");
    std::ofstream dump(std::string(argv[6]) + "." + arm, std::ios::binary);
    require(bool(dump.write(reinterpret_cast<const char *>(output.data()),
                            output.size() * sizeof(float))),
            "dump failed");
  }
  ggml_backend_buffer_free(buf);
  ggml_free(ctx);
  ggml_backend_free(backend);
  return 0;
} catch (const std::exception &e) {
  fprintf(stderr, "error: %s\n", e.what());
  return 2;
}
