// gr8 kernel and pack interfaces are used under MIT. See the accompanying
// NOTICE.
#include "kernels/k1.cuh"
#include "loader/devimage.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

static_assert(geom::HID == 4096 && geom::NEXP == 288 && g6nr::EB == 8 &&
              geom::SWIGLU_LIMIT == 10.0f);
constexpr int rows = 8, slots = 64, elems = slots * 1024;
void check(bool v, const std::string &why) {
  if (!v)
    throw std::runtime_error(why);
}
void cuda_check(cudaError_t v) {
  check(v == cudaSuccess, cudaGetErrorString(v));
}

template <class T> T *device(size_t count) {
  T *p;
  cuda_check(cudaMalloc(&p, count * sizeof(T)));
  return p;
}
template <class T> T *upload(const std::vector<T> &src) {
  T *p = device<T>(src.size());
  cuda_check(cudaMemcpy(p, src.data(), src.size() * sizeof(T),
                        cudaMemcpyHostToDevice));
  return p;
}
template <class T> std::vector<T> load(const std::string &path, size_t count) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  check(f && f.tellg() == std::streamoff(count * sizeof(T)),
        "invalid size: " + path);
  f.seekg(0);
  std::vector<T> out(count);
  check(bool(f.read(reinterpret_cast<char *>(out.data()), count * sizeof(T))),
        path);
  return out;
}

__global__ void cast_rows(const float *x, __half *to) {
  int i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i < rows * HID)
    to[i] = __float2half_rn(x[i]);
}

// One warp per real token × pick × local half. Recreate gr8's native FC2 entry
// up to the routed SwiGLU. The down projection and router weights enter later.
__global__ void finish_candidate(K1Args A, float *out) {
  int route = blockIdx.x / A.B, b = blockIdx.x % A.B, m = route / 8,
      lane = threadIdx.x;
  int slot = A.tok_slot[route], expert = A.slot_expert[slot];
  size_t row = A.t_tab[6 * expert + 2] + b;
  float gu[2][4];
  for (int mat = 0; mat < 2; ++mat) {
    float v[4] = {};
    size_t base =
        (((size_t(slot) * A.B + b) * 2 + mat) * GPMAX * 8 + m) * 128 + 4 * lane;
    for (int p = 0; p < A.KS1 * A.WG; ++p) {
      float4 w = *reinterpret_cast<const float4 *>(A.gpart + base +
                                                   (size_t)p * 8 * 128);
      v[0] += w.x;
      v[1] += w.y;
      v[2] += w.z;
      v[3] += w.w;
    }
    for (float &a : v)
      a = rnd_h(a);
    had128(v, lane);
    for (int i = 0; i < 4; i++)
      gu[mat][i] = rnd_h(
          v[i] * __half2float(A.t_v2[(row * 3 + mat) * 128 + 4 * lane + i]));
  }
  for (int i = 0; i < 4; i++)
    out[(route * A.B + b) * 128 + 4 * lane + i] =
        rnd_h(swiglu_f(gu[0][i], gu[1][i]));
}

// Verbatim gr8 FC2 prologue through the gate/up reduction and output Hadamard.
// Only the destination of the rounded SwiGLU result differs from the native
// path.
__global__ void finish_reference(K1Args A, const int *picks, float *out) {
  __shared__ u32 smem[512 + 1024];
  int slot = blockIdx.x / A.B, b = blockIdx.x % A.B;
  if (slot >= *A.n_slots_dev)
    return;
  int e = A.slot_expert[slot], lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  int mask = A.slot_mask[slot], GP = A.KS1 * A.WG;
  size_t row = A.t_tab[e * 6 + 2] + b;
#include "reference.inc"
}

template <int CB, bool K2>
void issue(bool reference, K1Args a, cudaStream_t stream) {
  // M=8 separate FC1, canonical row-major checkpoint layout, all widths
  // enabled.
  constexpr bool E4 = true;
  int grid = slots * a.B * 2 * a.KS1, threads = 256 * a.WG,
      shared = (KSH / a.KS1) * 256;
  if (reference)
    k1_tr3_fc1<E4, K2, true, CB>
        <<<grid + a.B * 2 * a.KS1, threads, shared, stream>>>(a);
  else
    k1_tr3_fc1_ovl<E4, K2, 2, CB><<<grid, threads, shared, stream>>>(a);
}

int main(int argc, char **argv) try {
  std::string pack, input, dump, expect;
  int layer = -1, reps = 0;
  bool reference = false;
  for (int i = 1; i < argc; i++) {
    std::string opt(argv[i]);
    if (opt == "--reference") {
      reference = true;
      continue;
    }
    check(i + 1 < argc, "missing value " + opt);
    std::string v(argv[++i]);
    if (opt == "--pack")
      pack = v;
    else if (opt == "--layer")
      layer = std::stoi(v);
    else if (opt == "--archive-input")
      input = v;
    else if (opt == "--dump")
      dump = v;
    else if (opt == "--expect")
      expect = v;
    else if (opt == "--bench")
      reps = std::stoi(v);
    else
      throw std::runtime_error("unknown option " + opt);
  }
  check(!pack.empty() && !input.empty() && layer >= 3 && layer <= 44 &&
            reps >= 0,
        "missing inputs");
  check((!reference || (!dump.empty() && expect.empty() && !reps)) &&
            (!reps || !expect.empty()),
        "timing requires independent --expect");
  auto x = load<float>(input + ".f32le", rows * HID);
  for (float v : x)
    check(std::isfinite(v), "nonfinite input");
  auto routes = load<int>(input + ".routes.i32le", slots);
  std::vector<int> experts = routes;
  std::sort(experts.begin(), experts.end());
  experts.erase(std::unique(experts.begin(), experts.end()), experts.end());
  int n = experts.size();
  check(experts.front() >= 0 && experts.back() < geom::NEXP, "illegal expert");
  std::vector<int> masks(n, 0), mapping(slots), picks(n * 8, -1);
  for (int j = 0; j < slots; j++) {
    int slot = std::lower_bound(experts.begin(), experts.end(), routes[j]) -
               experts.begin(),
        m = j / 8;
    check(!(masks[slot] & (1 << m)), "duplicate top-k expert");
    masks[slot] |= 1 << m;
    mapping[j] = slot;
    picks[slot * 8 + m] = j % 8;
  }

  g6::Pack p;
  g6::DevImage img;
  std::string error;
  g6::LoadOpts options;
  options.hash_threads = 1;
  g6::LoadStats stats;
  check(p.open_manifest(pack + ".manifest.json", error), error);
  check(img.load(p, pack + ".pack", options, stats, error), error);
  char prefix[32];
  snprintf(prefix, sizeof(prefix), "L%03d.tr3.", layer);
  auto entry = [&](const char *name, g6::DType dt) {
    auto e = p.find(std::string(prefix) + name);
    check(e && e->dtype == dt,
          "missing/wrong pack tensor " + std::string(name));
    return e;
  };
  using D = g6::DType;
  auto tab = entry("table", D::I64), fc = entry("fc1", D::U8),
       sg = entry("sg", D::F16), v1 = entry("v1b", D::F16),
       v2 = entry("v2", D::F16);
  check(tab->shape == std::vector<int64_t>({289, 6}) &&
            sg->shape == std::vector<int64_t>({2, HID}),
        "Flash geometry");
  check(v1->shape.size() == 3 && v1->shape[1] == 2 && v1->shape[2] == 32,
        "bad v1b");
  check(v2->shape == std::vector<int64_t>({v1->shape[0], 3, 128}), "bad v2");
  int fmt = tab->expert_format;
  check((fmt == 1 || fmt == 3) && fc->expert_format == fmt,
        "unsupported codebook");
  std::vector<long long> table(289 * 6);
  cuda_check(cudaMemcpy(table.data(), img.ptr(*tab), table.size() * 8,
                        cudaMemcpyDeviceToHost));
  check(table[288 * 6 + 3] == 0, "pack should omit shared expert");
  int bits = table[experts[0] * 6 + 4];
  check(bits >= 2 && bits <= 4, "bad uniform width");
  for (int e : experts) {
    auto tr = &table[e * 6];
    check(tr[3] == 8 && tr[4] == bits && tr[0] >= 0 && tr[2] >= 0,
          "missing routed expert or unequal width");
    check(tr[2] <= v1->shape[0] - 8 && uint64_t(tr[0]) <= fc->nbytes &&
              16ull * 65536 * bits <= fc->nbytes - uint64_t(tr[0]),
          "tensor offsets exceed checkpoint");
  }
  K1Args a{};
  a.n_slots = slots;
  a.smax = slots + 1;
  a.sh_e = geom::NEXP;
  a.M = 8;
  a.B = 8;
  a.n_plans = 1;
  a.KS1 = bits == 2 ? 8 : 4;
  a.WG = bits == 2 ? 1 : 2;
  a.slot_expert = upload(experts);
  a.slot_mask = upload(masks);
  a.tok_slot = upload(mapping);
  a.n_slots_dev = upload(std::vector<int>{n});
  a.ctl = upload(std::vector<int>(3));
  a.t_fc1 = (const uint8_t *)img.ptr(*fc);
  a.t_tab = (const long long *)img.ptr(*tab);
  a.t_sg = (const __half *)img.ptr(*sg);
  a.t_v1b = (const __half *)img.ptr(*v1);
  a.t_v2 = (const __half *)img.ptr(*v2);
  a.gpart = device<float>(size_t(a.smax) * 8 * 2 * GPMAX * 8 * 128);
  auto device_picks = upload(picks);
  auto input_f = upload(x);
  auto input_h = device<__half>(x.size());
  a.x = input_h;
  auto output = device<float>(elems);
  cudaStream_t st;
  cuda_check(cudaStreamCreate(&st));
  cuda_check(cudaMemsetAsync(output, 0xff, elems * sizeof(float), st));
  auto step = [&]() {
    cast_rows<<<128, 256, 0, st>>>(input_f, input_h);
    if (fmt == 1) {
      if (bits < 4)
        issue<TR3_MCG, true>(reference, a, st);
      else
        issue<TR3_MCG, false>(reference, a, st);
    } else {
      if (bits < 4)
        issue<TR3_PMCGX, true>(reference, a, st);
      else
        issue<TR3_PMCGX, false>(reference, a, st);
    }
    if (reference)
      finish_reference<<<n * 8, 512, 0, st>>>(a, device_picks, output);
    else
      finish_candidate<<<slots * 8, 32, 0, st>>>(a, output);
  };
  step();
  cuda_check(cudaGetLastError());
  cuda_check(cudaStreamSynchronize(st));
  std::vector<float> result(elems);
  cuda_check(cudaMemcpy(result.data(), output, elems * sizeof(float),
                        cudaMemcpyDeviceToHost));
  for (float v : result)
    check(std::isfinite(v), "nonfinite or unwritten output");
  std::vector<float> oracle;
  if (!expect.empty()) {
    oracle = load<float>(expect, elems);
    check(!memcmp(oracle.data(), result.data(), elems * sizeof(float)),
          "same-format fingerprint mismatch");
  }

  if (reps) {
    cudaEvent_t beg, end;
    cuda_check(cudaEventCreate(&beg));
    cuda_check(cudaEventCreate(&end));
    for (int i = 0; i < reps; i++) {
      cuda_check(cudaEventRecord(beg, st));
      step();
      cuda_check(cudaEventRecord(end, st));
      cuda_check(cudaEventSynchronize(end));
      float ms;
      cuda_check(cudaEventElapsedTime(&ms, beg, end));
      printf("timing_us,%d,%.6f\n", i + 1, 1000 * ms);
    }
    cuda_check(cudaEventDestroy(beg));
    cuda_check(cudaEventDestroy(end));
    cuda_check(cudaMemcpy(result.data(), output, elems * sizeof(float),
                          cudaMemcpyDeviceToHost));
    check(!memcmp(oracle.data(), result.data(), elems * sizeof(float)),
          "post-timing fingerprint mismatch");
  }
  if (!dump.empty()) {
    std::ofstream f(dump, std::ios::binary);
    check(bool(f.write((const char *)result.data(), elems * sizeof(float))),
          "dump failed");
  }
  return 0;
} catch (const std::exception &e) {
  fprintf(stderr, "error: %s\n", e.what());
  return 2;
}
