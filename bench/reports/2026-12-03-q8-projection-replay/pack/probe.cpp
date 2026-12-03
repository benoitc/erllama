#include "ggml-backend.h"
#include "ggml.h"
#include <cuda_runtime_api.h>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <set>
#include <string>
#include <vector>

struct ggml_backend_cuda_context;
struct ggml_cuda_mm_fusion_args_host;
extern "C" cudaStream_t measured_stream(ggml_backend_cuda_context *);
using Few = void (*)(ggml_backend_cuda_context &, const ggml_tensor *,
                     const ggml_tensor *, const ggml_tensor *, ggml_tensor *,
                     const ggml_cuda_mm_fusion_args_host *);
static void *sym(const char *s) {
  static void *h = dlopen(getenv("PACK_NIF"), RTLD_NOW | RTLD_NOLOAD);
  void *p = h ? dlsym(h, s) : nullptr;
  if (!p) {
    fprintf(stderr, "unavailable: %s\n", s);
    abort();
  }
  return p;
}
static Few few() {
  static auto fn = (Few)sym(
      "_Z23ggml_cuda_mul_mat_q_fewR25ggml_backend_cuda_contextPK11ggml_"
      "tensorS3_S3_PS1_PK29ggml_cuda_mm_fusion_args_host");
  return fn;
}
static void check(cudaError_t v) {
  if (v != cudaSuccess) {
    fprintf(stderr, "q8 replay: %s\n", cudaGetErrorString(v));
    abort();
  }
}
static bool diagnostic() {
  static bool d = strcmp(getenv("PACK_MODE"), "map") == 0;
  return d;
}
static int width() {
  static int w = atoi(getenv("PACK_WIDTH"));
  return w;
}
static FILE *report() {
  static FILE *f = fopen(getenv("PACK_LOG"), "w");
  if (!f)
    abort();
  return f;
}
static std::mutex guard;
static constexpr int Parts = 3, Layers = 45;
struct Group {
  std::array<ggml_tensor, Parts> weights{};
  unsigned seen = 0, mask = 0;
  int sample = 0;
  const ggml_tensor *source = nullptr;
  void *source_data = nullptr;
  cudaStream_t stream = nullptr;
  char *packed = nullptr;
  float *result = nullptr;
  std::vector<char> input;
  std::array<std::vector<char>, 3> outputs;
  void *ctx = nullptr;
  bool reported = false;
};
static Group groups[Layers];
static std::set<std::string> mapped;
static std::string digest(const std::vector<char> &data) {
  using Hash =
      unsigned char *(*)(const unsigned char *, size_t, unsigned char *);
  static auto sha =
      (Hash)dlsym(dlopen("libcrypto.so.3", RTLD_NOW | RTLD_LOCAL), "SHA256");
  if (!sha)
    abort();
  unsigned char hash[32];
  sha((const unsigned char *)data.data(), data.size(), hash);
  char out[65];
  for (int i = 0; i < 32; i++)
    snprintf(out + 2 * i, 3, "%02x", hash[i]);
  return out;
}
static void snapshot(std::vector<char> &data, const void *src, size_t bytes,
                     cudaStream_t stream) {
  data.resize(bytes);
  check(
      cudaMemcpyAsync(data.data(), src, bytes, cudaMemcpyDeviceToHost, stream));
  check(cudaStreamSynchronize(stream));
}
static int projection(const char *name, int &layer) {
  char part = 0;
  int end = 0;
  if (sscanf(name, "blk.%d.attn_%c.weight%n", &layer, &part, &end) != 2 ||
      !end || name[end] || layer < 0 || layer >= Layers)
    return -1;
  return part == 'q' ? 0 : part == 'k' ? 1 : part == 'v' ? 2 : -1;
}
static void allocate(Group &g, cudaStream_t stream) {
  const size_t n = g.weights[0].nb[2];
  check(cudaMalloc((void **)&g.packed, 3 * n));
  check(cudaMalloc((void **)&g.result, 3 * 4096 * 8 * sizeof(float)));
  for (int i = 0; i < 3; i++)
    check(cudaMemcpyAsync(g.packed + i * n, g.weights[i].data, n,
                          cudaMemcpyDeviceToDevice, stream));
  check(cudaStreamSynchronize(stream));
}
static void project(Group &g, int n, ggml_backend_cuda_context &ctx,
                    const ggml_tensor *act, const ggml_tensor *dst) {
  ggml_tensor w = g.weights[0], out = *dst;
  w.data = g.packed;
  w.ne[1] *= n;
  w.nb[2] *= n;
  w.nb[3] *= n;
  out.data = g.result;
  out.ne[0] *= n;
  for (int i = 1; i < 4; i++)
    out.nb[i] *= n;
  few()(ctx, &w, act, nullptr, &out, nullptr);
}
static void extract(Group &g, int n, int part, void *dst, cudaStream_t stream) {
  size_t row = 4096 * sizeof(float);
  check(cudaMemcpy2DAsync(dst, row, g.result + part * 4096, n * row, row, 8,
                          cudaMemcpyDeviceToDevice, stream));
}
static void replay(Group &g, int layer, ggml_backend_cuda_context &ctx,
                   const ggml_tensor *original, ggml_tensor *out,
                   cudaStream_t s) {
  allocate(g, s);
  ggml_tensor a = *original;
  check(cudaMalloc(&a.data, g.input.size()));
  check(cudaMemcpyAsync(a.data, g.input.data(), g.input.size(),
                        cudaMemcpyHostToDevice, s));
  const size_t bytes = out->nb[2];
  std::array<ggml_tensor, 3> dest{*out, *out, *out};
  for (auto &d : dest)
    check(cudaMalloc(&d.data, bytes));
  auto launch = [&](int arm) {
    if (!arm) {
      for (int i = 0; i < 3; i++)
        few()(ctx, &g.weights[i], &a, nullptr, &dest[i], nullptr);
      return;
    }
    int n = (arm == 1 || arm == 3) ? 2 : 3;
    project(g, n, ctx, &a, out);
    if (arm <= 2)
      for (int i = 0; i < n; i++)
        extract(g, n, i, dest[i].data, s);
    if (n == 2)
      few()(ctx, &g.weights[2], &a, nullptr, &dest[2], nullptr);
  };
  bool pass[5] = {};
  for (int arm = 0; arm < 5; arm++) {
    for (auto &d : dest)
      check(cudaMemsetAsync(d.data, 0xa5, bytes, s));
    launch(arm);
    if (arm >= 3) {
      int n = arm == 3 ? 2 : 3;
      for (int i = 0; i < n; i++)
        extract(g, n, i, dest[i].data, s);
    }
    pass[arm] = true;
    for (int i = 0; i < 3; i++) {
      std::vector<char> actual;
      snapshot(actual, dest[i].data, bytes, s);
      pass[arm] &= actual == g.outputs[i];
    }
    fprintf(report(), "check,%d,%d,%d,%d\n", layer, g.sample, arm, pass[arm]);
  }
  fprintf(report(), "hash,%d,%d,%s,%s,%s,%s\n", layer, g.sample,
          digest(g.input).c_str(), digest(g.outputs[0]).c_str(),
          digest(g.outputs[1]).c_str(), digest(g.outputs[2]).c_str());
  cudaEvent_t b, e;
  check(cudaEventCreate(&b));
  check(cudaEventCreate(&e));
  for (int pair = 0; pair < 10; pair++)
    for (int j = 0; j < 5; j++) {
      int arm = (layer + pair + (pair % 2 ? 4 - j : j)) % 5;
      if (!pass[arm] || !pass[0])
        continue;
      check(cudaEventRecord(b, s));
      launch(arm);
      check(cudaEventRecord(e, s));
      check(cudaEventSynchronize(e));
      float ms;
      check(cudaEventElapsedTime(&ms, b, e));
      fprintf(report(), "time,%d,%d,%d,%d,%.7f\n", layer, g.sample, pair, arm,
              ms);
    }
  check(cudaEventDestroy(b));
  check(cudaEventDestroy(e));
  for (auto &d : dest)
    check(cudaFree(d.data));
  check(cudaFree(a.data));
  check(cudaFree(g.result));
  check(cudaFree(g.packed));
  g.result = nullptr;
  g.packed = nullptr;
  fflush(report());
}
static bool contiguous8(const ggml_tensor *t, int elem) {
  return t->ne[0] == 4096 && t->ne[1] == 8 && t->ne[2] == 1 && t->ne[3] == 1 &&
         t->nb[0] == size_t(elem) && t->nb[1] == 4096u * elem &&
         t->nb[2] == 8u * t->nb[1] && t->nb[3] == t->nb[2];
}
void ggml_cuda_mul_mat_q_few(ggml_backend_cuda_context &ctx,
                             const ggml_tensor *w, const ggml_tensor *a,
                             const ggml_tensor *ids, ggml_tensor *d,
                             const ggml_cuda_mm_fusion_args_host *f) {
  auto original = [&]() { few()(ctx, w, a, ids, d, f); };
  if (ids || f || w->type != GGML_TYPE_Q8_0 || a->ne[1] != 8 || a->ne[2] != 1 ||
      a->ne[3] != 1) {
    original();
    return;
  }
  std::lock_guard<std::mutex> hold(guard);
  if (diagnostic() && mapped.insert(w->name).second) {
    fprintf(report(), "map,%s,%lld,%lld,%s,%p,%p,%s\n", w->name,
            (long long)w->ne[0], (long long)w->ne[1], a->name, (void *)a,
            a->data, d->name);
    fflush(report());
  }
  int layer = -1;
  int part = projection(w->name, layer);
  if (part < 0 || w->ne[0] != 4096 || w->ne[1] != 4096 || w->ne[2] != 1 ||
      w->ne[3] != 1 || w->nb[1] != 4352 || w->nb[2] != 4096 * w->nb[1] ||
      w->nb[3] != w->nb[2] ||
      (a->type != GGML_TYPE_F32 && a->type != GGML_TYPE_BF16) ||
      !contiguous8(a, a->type == GGML_TYPE_F32 ? 4 : 2) ||
      d->type != GGML_TYPE_F32 || !contiguous8(d, 4)) {
    original();
    return;
  }
  auto &g = groups[layer];
  if (g.ctx && g.ctx != &ctx) {
    original();
    return;
  }
  g.ctx = &ctx;
  if ((g.seen & (1u << part)) && g.weights[part].data != w->data) {
    original();
    return;
  }
  g.weights[part] = *w;
  g.seen |= (1u << part);
  cudaStream_t s = measured_stream(&ctx);
  if (!s) {
    original();
    return;
  }
  if (diagnostic()) {
    original();
    if (g.sample >= 2)
      return;
    if (!g.mask || (g.mask & (1u << part)) || g.source != a ||
        g.source_data != a->data || g.stream != s) {
      g.mask = 0;
      g.source = a;
      g.source_data = a->data;
      g.stream = s;
      snapshot(g.input, a->data, a->nb[2], s);
    }
    // Check for activation-buffer reuse across siblings even when their
    // addresses match.
    std::vector<char> input;
    snapshot(input, a->data, a->nb[2], s);
    if (input != g.input) {
      g.mask = 0;
      return;
    }
    snapshot(g.outputs[part], d->data, d->nb[2], s);
    g.mask |= 1u << part;
    if (g.mask == 7) {
      replay(g, layer, ctx, a, d, s);
      g.mask = 0;
      g.sample++;
    }
    return;
  }
  int n = width();
  if (!g.packed || part >= n) {
    original();
    return;
  }
  if (!g.mask || g.source != a || g.stream != s || g.source_data != a->data ||
      (g.mask & (1u << part))) {
    g.mask = 0;
    g.source = a;
    g.source_data = a->data;
    g.stream = s;
    project(g, n, ctx, a, d);
  }
  extract(g, n, part, d->data, s);
  g.mask |= 1u << part;
  if (g.mask == (1u << n) - 1) {
    g.mask = 0;
    if (!g.reported) {
      fprintf(report(), "used,%d,%d\n", layer, n);
      fflush(report());
      g.reported = true;
    }
  }
}
extern "C" enum ggml_status
ggml_backend_graph_compute_async(ggml_backend_t backend, ggml_cgraph *graph) {
  using Compute = decltype(&ggml_backend_graph_compute_async);
  static auto real = (Compute)sym("ggml_backend_graph_compute_async");
  if (!diagnostic()) {
    std::lock_guard<std::mutex> hold(guard);
    for (auto &g : groups) {
      if (g.seen != 7 || g.packed)
        continue;
      cudaStream_t s;
      check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
      allocate(g, s);
      check(cudaStreamDestroy(s));
    }
  }
  return real(backend, graph);
}
