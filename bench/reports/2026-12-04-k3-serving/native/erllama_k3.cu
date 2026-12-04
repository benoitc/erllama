#include "erllama_k3.h"
#include "kernels/k1.cuh"
#include "loader/devimage.h"
#include <algorithm>
#include <array>
#include <cstdio>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int experts = 288, picks = 8, lanes = 1024, tile_rows = 8,
              slots = picks * tile_rows;
static_assert(geom::HID == 4096 && geom::NEXP == experts &&
              geom::SWIGLU_LIMIT == 10 && g6nr::EB == 8);
struct Plan {
  int used, expert[slots], mask[slots], slot[slots], ctl[3];
};

struct Weights {
  g6::Pack pack;
  g6::DevImage image;
  K1Args args{};
  int format, bits;
};

struct Scratch {
  int device, rank;
  float *partials = nullptr;
  __half *input = nullptr;
  Plan *plan = nullptr;
  unsigned long long *counts = nullptr;
  std::array<std::unique_ptr<Weights>, 45> layers;
  ~Scratch() {
    for (auto &layer : layers)
      layer.reset();
    if (plan)
      cudaFree(plan);
    if (counts)
      cudaFree(counts);
    if (input)
      cudaFree(input);
    if (partials)
      cudaFree(partials);
  }
};

void check(bool value, const std::string &message) {
  if (!value)
    throw std::runtime_error(message);
}
void cuda_check(cudaError_t status) {
  check(status == cudaSuccess, cudaGetErrorString(status));
}
int fail(char *err, size_t size, const char *detail) {
  if (err && size)
    std::snprintf(err, size, "%s", detail);
  return ERLLAMA_K3_FAILED;
}

class DeviceScope {
  int previous;

public:
  explicit DeviceScope(int device) {
    cuda_check(cudaGetDevice(&previous));
    cuda_check(cudaSetDevice(device));
  }
  ~DeviceScope() { cudaSetDevice(previous); }
};

__global__ void make_plan(const int32_t *ids, size_t id_stride, int rows,
                          const long long *table, Plan *p,
                          unsigned long long *counts, bool first) {
  // At most 64 picks. Prefix-popcount makes dense slots in stable ascending
  // expert order.
  __shared__ int masks[experts], slot_for[experts], warps[9];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  masks[tid] = 0;
  if (tid == 0) {
    if (first)
      atomicAdd(counts, 1ull);
    atomicAdd(counts + 1, (unsigned long long)rows);
  }
  __syncthreads();
  int id = -1;
  if (tid < rows * picks) {
    id = ids[(tid / picks) * id_stride + (tid % picks)];
    if (id >= 0 && id < experts && table[id * 6 + 3] == 8)
      atomicOr(masks + id, 1 << (tid / picks));
    else if (id != -1) {
      id = -2;
      atomicAdd(counts + 2, 1ull);
    }
  }
  __syncthreads();
  int mask = masks[tid];
  const unsigned vote = __ballot_sync(0xffffffff, mask != 0);
  if (lane == 0)
    warps[warp] = __popc(vote);
  __syncthreads();
  int off = __popc(vote & ((1u << lane) - 1));
  for (int w = 0; w < warp; w++)
    off += warps[w];
  if (mask) {
    slot_for[tid] = off;
    p->expert[off] = tid;
    p->mask[off] = mask;
  }
  if (tid == experts - 1) {
    p->used = off + (mask != 0);
    p->ctl[0] = 0;
  }
  __syncthreads();
  if (tid < slots)
    p->slot[tid] = id >= 0 ? slot_for[id] : id;
}

__global__ void cast_rows(const float *x, size_t stride, __half *y) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  y[blockIdx.y * HID + k] = __float2half_rn(x[blockIdx.y * stride + k]);
}

__global__ void finish(K1Args a, float *out, size_t pick_stride,
                       size_t row_stride) {
  const int route = blockIdx.x / a.B, b = blockIdx.x % a.B, m = route / picks,
            lane = threadIdx.x;
  const int slot = a.tok_slot[route];
  float *dest =
      out + m * row_stride + (route % picks) * pick_stride + b * 128 + lane * 4;
  if (slot < 0) {
    float value = slot == -1 ? 0.f : __int_as_float(0x7fc00000);
    for (int i = 0; i < 4; i++)
      dest[i] = value;
    return;
  }
  const size_t row = a.t_tab[6 * a.slot_expert[slot] + 2] + b;
  float gu[2][4];
  for (int mat = 0; mat < 2; mat++) {
    float v[4] = {};
    size_t base =
        (((size_t(slot) * a.B + b) * 2 + mat) * GPMAX * 8 + m) * 128 + 4 * lane;
    for (int p = 0; p < a.KS1 * a.WG; p++) {
      auto w = *reinterpret_cast<const float4 *>(a.gpart + base +
                                                 (size_t)p * 8 * 128);
      v[0] += w.x;
      v[1] += w.y;
      v[2] += w.z;
      v[3] += w.w;
    }
    for (float &f : v)
      f = rnd_h(f);
    had128(v, lane);
    for (int i = 0; i < 4; i++)
      gu[mat][i] = rnd_h(
          v[i] * __half2float(a.t_v2[(row * 3 + mat) * 128 + 4 * lane + i]));
  }
  for (int i = 0; i < 4; i++)
    dest[i] = rnd_h(swiglu_f(gu[0][i], gu[1][i]));
}

template <int CB, bool K2> void multiply(K1Args a, int rows, cudaStream_t stream) {
  // The verified eight-row path uses eight FP32 partials for every output
  // channel.
  constexpr int ks = 4, wg = 2;
  k1_tr3_fc1_ovl<true, K2, 2, CB>
      <<<rows * picks * a.B * 2 * ks, 256 * wg, (KSH / ks) * 256, stream>>>(a);
}

int load_layer(Scratch &s, int l, int bits, const char *prefix, char *err,
               size_t errsize) try {
  if (l < 3 || l >= int(s.layers.size()) || s.layers[l] || !prefix || !*prefix)
    return ERLLAMA_K3_INVALID;
  DeviceScope device(s.device);
  auto w = std::make_unique<Weights>();
  std::string why, name(prefix);
  check(w->pack.open_manifest(name + ".manifest.json", why), why);
  check(w->pack.rank() == s.rank, "rank mismatch");
  char key[40];
  std::snprintf(key, sizeof(key), "L%03d.tr3.", l);
  using D = g6::DType;
  auto entry = [&](const char *id, D type) {
    auto e = w->pack.find(std::string(key) + id);
    check(e && e->dtype == type, "wrong pack tensor " + std::string(id));
    return e;
  };
  auto tab = entry("table", D::I64), fc = entry("fc1", D::U8),
       sg = entry("sg", D::F16), v1 = entry("v1b", D::F16),
       v2 = entry("v2", D::F16);
  w->format = tab->expert_format;
  w->bits = bits;
  check(w->format == 1 || w->format == 3, "unsupported codebook");
  for (auto e : {fc, sg, v1, v2})
    check(e->expert_format == w->format, "inconsistent codebook");
  check(tab->shape == std::vector<int64_t>({289, 6}) &&
            sg->shape == std::vector<int64_t>({2, HID}),
        "bad geometry");
  check(v1->shape.size() == 3 && v1->shape[1] == 2 && v1->shape[2] == 32,
        "bad input scale shape");
  const auto blocks = v1->shape[0];
  check(blocks >= 8 && blocks <= 8 * experts && blocks % 8 == 0,
        "bad expert count");
  check(v2->shape == std::vector<int64_t>({blocks, 3, 128}) &&
            fc->shape == std::vector<int64_t>({blocks * 2 * 65536 * bits}),
        "bad FC1 extent");
  check(w->pack.entries().size() == 5, "unexpected pack tensors");
  check(blocks == 8 * experts, "every routed expert is required");
  g6::LoadOpts options;
  options.hash_threads = 1;
  options.chunk = 8ull << 20;
  g6::LoadStats stats;
  check(w->image.load(w->pack, name + ".pack", options, stats, why), why);
  std::vector<long long> table(289 * 6);
  cuda_check(cudaMemcpy(table.data(), w->image.ptr(*tab),
                        table.size() * sizeof(long long),
                        cudaMemcpyDeviceToHost));
  int present = 0;
  for (int e = 0; e <= experts; e++) {
    auto tr = &table[6 * e];
    if (tr[3] == 0) {
      check(std::all_of(tr, tr + 6, [](long long k) { return k == 0; }),
            "missing row contains offsets");
      continue;
    }
    check(e < experts && tr[3] == 8 && tr[4] == bits && tr[5] == s.rank * 8,
          "wrong width or rank ownership");
    check(tr[2] == 8 * present && tr[0] == tr[2] * 2 * 65536 * bits && tr[1] == 0,
          "FC1 table offsets differ from contiguous pack");
    present++;
  }
  check(8 * present == blocks && table[6 * experts + 3] == 0,
        "inconsistent table");
  auto &a = w->args;
  a.n_slots = slots;
  a.smax = slots;
  a.sh_e = experts;
  a.B = 8;
  a.M = 8;
  a.n_plans = 1;
  a.KS1 = 4;
  a.WG = 2;
  a.t_tab = (const long long *)w->image.ptr(*tab);
  a.t_fc1 = (const uint8_t *)w->image.ptr(*fc);
  a.t_sg = (const __half *)w->image.ptr(*sg);
  a.t_v1b = (const __half *)w->image.ptr(*v1);
  a.t_v2 = (const __half *)w->image.ptr(*v2);
  a.slot_expert = s.plan->expert;
  a.slot_mask = s.plan->mask;
  a.tok_slot = s.plan->slot;
  a.n_slots_dev = &s.plan->used;
  a.ctl = s.plan->ctl;
  a.x = s.input;
  a.gpart = s.partials;
  s.layers[l] = std::move(w);
  return ERLLAMA_K3_OK;
} catch (const std::exception &e) {
  return fail(err, errsize, e.what());
}
} // namespace

extern "C" int erllama_k3_create_v1(int device, int rank, void **result,
                                    char *err, size_t size) try {
  if (!result)
    return ERLLAMA_K3_INVALID;
  *result = nullptr;
  if (device < 0 || (rank != 0 && rank != 1))
    return ERLLAMA_K3_INVALID;
  DeviceScope select(device);
  cudaDeviceProp prop{};
  cuda_check(cudaGetDeviceProperties(&prop, device));
  if (prop.major != 12 || prop.minor != 1)
    return ERLLAMA_K3_UNSUPPORTED;
  auto s = std::make_unique<Scratch>();
  s->device = device;
  s->rank = rank;
  cuda_check(cudaMalloc(&s->plan, sizeof(Plan)));
  cuda_check(cudaMalloc(&s->counts, 45 * 3 * sizeof(unsigned long long)));
  cuda_check(cudaMemset(s->counts, 0, 45 * 3 * sizeof(unsigned long long)));
  cuda_check(cudaMalloc(&s->input, size_t(tile_rows) * HID * sizeof(__half)));
  cuda_check(cudaMalloc(&s->partials, size_t(slots) * 8 * 2 * GPMAX * 8 * 128 *
                                          sizeof(float)));
  *result = s.release();
  return ERLLAMA_K3_OK;
} catch (const std::exception &e) {
  return fail(err, size, e.what());
}

extern "C" int erllama_k3_load_v1(void *ctx, int layer, const char *prefix,
                                  char *err, size_t size) {
  if (!ctx)
    return ERLLAMA_K3_INVALID;
  return load_layer(*static_cast<Scratch *>(ctx), layer, 3, prefix, err, size);
}

extern "C" int erllama_k4_load_v1(void *ctx, int layer, const char *prefix,
                                  char *err, size_t size) {
  if (!ctx)
    return ERLLAMA_K3_INVALID;
  return load_layer(*static_cast<Scratch *>(ctx), layer, 4, prefix, err, size);
}

extern "C" int erllama_k3_run_v1(void *ctx, int layer, int rows, const float *x,
                                 size_t xs, const int32_t *ids, size_t is,
                                 float *out, size_t ps, size_t os, void *st) {
  auto s = static_cast<Scratch *>(ctx);
  if (!s || !x || !ids || !out || rows <= 0)
    return ERLLAMA_K3_INVALID;
  if (layer < 3 || layer >= int(s->layers.size()) || !s->layers[layer])
    return ERLLAMA_K3_UNSUPPORTED;
  if ((xs | is | ps | os) % 4 || xs < sizeof(float) * HID ||
      is < sizeof(int32_t) * picks || ps < sizeof(float) * lanes ||
      ps > SIZE_MAX / picks || os < (picks - 1) * ps + sizeof(float) * lanes)
    return ERLLAMA_K3_INVALID;
  size_t max_stride = std::max({xs, is, os});
  if (size_t(rows) > SIZE_MAX / max_stride)
    return ERLLAMA_K3_INVALID;
  const auto &w = *s->layers[layer];
  auto stream = static_cast<cudaStream_t>(st);
  xs /= 4;
  is /= 4;
  ps /= 4;
  os /= 4;
  for (size_t t = 0; t < size_t(rows); t += tile_rows) {
    int n = int(std::min<size_t>(tile_rows, size_t(rows) - t));
    auto a = w.args;
    make_plan<<<1, experts, 0, stream>>>(ids + t * is, is, n, a.t_tab, s->plan,
                                         s->counts + layer * 3, t == 0);
    cast_rows<<<dim3(HID / 256, n), 256, 0, stream>>>(x + t * xs, xs, s->input);
    if (w.bits == 4) {
      if (w.format == 1)
        multiply<TR3_MCG, false>(a, n, stream);
      else
        multiply<TR3_PMCGX, false>(a, n, stream);
    } else if (w.format == 1) {
      multiply<TR3_MCG, true>(a, n, stream);
    } else {
      multiply<TR3_PMCGX, true>(a, n, stream);
    }
    finish<<<n * picks * a.B, 32, 0, stream>>>(a, out + t * os, ps, os);
  }
  return cudaGetLastError() == cudaSuccess ? ERLLAMA_K3_OK : ERLLAMA_K3_FAILED;
}
extern "C" int erllama_k3_count_v1(void *ctx, int layer, uint64_t *calls,
                                   uint64_t *rows) try {
  auto s = static_cast<Scratch *>(ctx);
  if (!s || !calls || !rows)
    return ERLLAMA_K3_INVALID;
  if (layer < 3 || layer >= int(s->layers.size()) || !s->layers[layer])
    return ERLLAMA_K3_UNSUPPORTED;
  DeviceScope select(s->device);
  unsigned long long c[3];
  cuda_check(
      cudaMemcpy(c, s->counts + 3 * layer, sizeof(c), cudaMemcpyDeviceToHost));
  *calls = c[0];
  *rows = c[1];
  return c[2] ? ERLLAMA_K3_INVALID : ERLLAMA_K3_OK;
} catch (...) {
  return ERLLAMA_K3_FAILED;
}
extern "C" void erllama_k3_destroy_v1(void *ctx) {
  auto s = static_cast<Scratch *>(ctx);
  if (!s)
    return;
  try {
    DeviceScope select(s->device);
    delete s;
  } catch (...) {
  }
}
