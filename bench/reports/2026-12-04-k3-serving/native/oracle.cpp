#include "erllama_k3.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cuda_runtime_api.h>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

constexpr int hidden = 4096, picks = 8, lanes = 1024, max_rows = 19;
constexpr int xs = hidden + 4, is = picks + 3, ps = lanes + 3,
              os = ps * picks + 5;
void expect(bool v, const std::string &what) {
  if (!v)
    throw std::runtime_error(what);
}
void cuda_check(cudaError_t s) {
  expect(s == cudaSuccess, cudaGetErrorString(s));
}
template <class T> T *device(size_t n) {
  void *v;
  cuda_check(cudaMalloc(&v, n * sizeof(T)));
  return (T *)v;
}
template <class T> std::vector<T> load(const std::string &path, size_t count) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  expect(f && f.tellg() == std::streamoff(count * sizeof(T)), path);
  f.seekg(0);
  std::vector<T> data(count);
  expect(bool(f.read((char *)data.data(), count * sizeof(T))), path);
  return data;
}

int main(int argc, char **argv) try {
  expect(argc == 6 || (argc == 7 && std::string(argv[6]) == "4"),
         "k3_oracle rank layer pack-prefix input-prefix reference.f32le [4]");
  int rank = std::stoi(argv[1]), layer = std::stoi(argv[2]);
  std::string source(argv[4]);
  char detail[512] = {};
  void *s = nullptr;
  int rc = erllama_k3_create_v1(0, rank, &s, detail, sizeof(detail));
  expect(rc == 0, detail);
  const auto load_pack = argc == 7 ? erllama_k4_load_v1 : erllama_k3_load_v1;
  rc = load_pack(s, layer, argv[3], detail, sizeof(detail));
  expect(rc == 0, detail);
  auto x = load<float>(source + ".f32le", 8 * hidden);
  auto id = load<int>(source + ".routes.i32le", 8 * picks);
  auto base = load<float>(argv[5], 8 * picks * lanes);
  cudaStream_t stream;
  cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  auto dx = device<float>(max_rows * xs);
  auto di = device<int>(max_rows * is);
  auto out = device<float>(max_rows * os);
  uint64_t count = 0, rows = 0;
  for (int n : {1, 3, 7, 8, 9, 16, 19}) {
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    cuda_check(
        cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    rc = erllama_k3_run_v1(s, layer, n, dx, xs * 4, di, is * 4, out, ps * 4,
                           os * 4, stream);
    expect(rc == 0, "capture enqueue");
    cuda_check(cudaStreamEndCapture(stream, &graph));
    cuda_check(cudaGraphInstantiate(&exec, graph, 0));
    for (int variant : {0, 1}) {
      std::vector<float> hx(n * xs, 0), expected(n * os, -7654.f),
          actual(n * os);
      std::vector<int> hi(n * is, -2);
      for (int t = 0; t < n; t++) {
        int m = (3 * t + variant) % 8;
        std::copy_n(x.data() + m * hidden, hidden, hx.data() + t * xs);
        for (int p = 0; p < 8; p++) {
          int pick = (p + variant + t) % 8;
          if (variant && p == 4)
            pick = (3 + variant + t) % 8; // repeated expert in same token
          bool skip = variant && p == 5;
          hi[t * is + p] = skip ? -1 : id[m * 8 + pick];
          float *dst = expected.data() + t * os + p * ps;
          if (skip)
            std::fill_n(dst, lanes, 0.f);
          else
            std::copy_n(base.data() + (m * 8 + pick) * lanes, lanes, dst);
        }
      }
      std::vector<float> sentinel(n * os, -7654.f);
      cuda_check(cudaMemcpyAsync(dx, hx.data(), hx.size() * 4,
                                 cudaMemcpyHostToDevice, stream));
      cuda_check(cudaMemcpyAsync(di, hi.data(), hi.size() * 4,
                                 cudaMemcpyHostToDevice, stream));
      cuda_check(cudaMemcpyAsync(out, sentinel.data(), sentinel.size() * 4,
                                 cudaMemcpyHostToDevice, stream));
      cuda_check(cudaGraphLaunch(exec, stream));
      cuda_check(cudaMemcpyAsync(actual.data(), out, actual.size() * 4,
                                 cudaMemcpyDeviceToHost, stream));
      cuda_check(cudaStreamSynchronize(stream));
      size_t changed = 0;
      for (size_t i = 0; i < actual.size(); i++)
        changed += memcmp(&actual[i], &expected[i], 4) != 0;
      printf("replay,%d,%d,%d,%d,%d,%zu\n", rank, layer, n, variant,
             n * picks * lanes, changed);
      expect(!changed, "device output or guard padding differs");
      count++;
      rows += n;
    }
    cuda_check(cudaGraphExecDestroy(exec));
    cuda_check(cudaGraphDestroy(graph));
  }
  uint64_t seen = 0, total = 0;
  expect(erllama_k3_count_v1(s, layer, &seen, &total) == 0 && seen == count &&
             total == rows,
         "wrong replay counters");
  printf("count,%d,%d,%llu,%llu\n", rank, layer, (unsigned long long)seen,
         (unsigned long long)total);

  int bad = 288;
  cuda_check(cudaMemcpyAsync(di, &bad, 4, cudaMemcpyHostToDevice, stream));
  expect(erllama_k3_run_v1(s, layer, 1, dx, xs * 4, di, is * 4, out, ps * 4,
                           os * 4, stream) == 0,
         "invalid-route probe enqueue");
  float invalid;
  cuda_check(cudaMemcpyAsync(&invalid, out, 4, cudaMemcpyDeviceToHost, stream));
  cuda_check(cudaStreamSynchronize(stream));
  expect(std::isnan(invalid) &&
             erllama_k3_count_v1(s, layer, &seen, &total) == ERLLAMA_K3_INVALID,
         "invalid ID silently accepted");
  cuda_check(cudaStreamDestroy(stream));
  cuda_check(cudaFree(dx));
  cuda_check(cudaFree(di));
  cuda_check(cudaFree(out));
  erllama_k3_destroy_v1(s);
  return 0;
} catch (const std::exception &e) {
  fprintf(stderr, "error: %s\n", e.what());
  return 2;
}
