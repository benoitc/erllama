#include "ggml.h"
#include <cuda_runtime_api.h>
#include <cstdlib>
#include <cstdio>
#include <dlfcn.h>
#include <mutex>
#include <set>
#include <string>

struct ggml_backend_cuda_context;
struct ggml_cuda_mm_fusion_args_host;
// This prefix matches the measured llama.cpp pin's common.cuh.
struct FusionPrefix { const ggml_tensor *bias, *gate; };
void ggml_cuda_mul_mat_q(ggml_backend_cuda_context& ctx, const ggml_tensor* up,
        const ggml_tensor* act, const ggml_tensor* ids, ggml_tensor* out,
        const ggml_cuda_mm_fusion_args_host* fusion) {
    static void *handle = dlopen(getenv("PLACEMENT_NIF"), RTLD_NOLOAD|RTLD_NOW);
    static auto real = reinterpret_cast<decltype(&ggml_cuda_mul_mat_q)>(handle ? dlsym(handle,
        "_Z19ggml_cuda_mul_mat_qR25ggml_backend_cuda_contextPK11ggml_tensorS3_S3_PS1_PK29ggml_cuda_mm_fusion_args_host") : nullptr);
    static auto buffer_name = reinterpret_cast<const char* (*)(ggml_backend_buffer*)>(handle ? dlsym(handle,"ggml_backend_buffer_name") : nullptr);
    if (!real || real == &ggml_cuda_mul_mat_q || !buffer_name) std::abort();
    if (ids && ids->ne[1] == 8 && fusion && up->type == GGML_TYPE_Q4_K) {
        FusionPrefix f;
        __builtin_memcpy(&f,fusion,sizeof(f));
        if (f.gate) {
            static std::mutex lock;
            static std::set<std::string> seen;
            std::lock_guard<std::mutex> guard(lock);
            if (seen.insert(up->name).second) {
                FILE *log = fopen(getenv("PLACEMENT_OUT"),"a");
                if (!log) std::abort();
                for (auto *w : {up, f.gate}) {
                    cudaPointerAttributes a{};
                    auto err=cudaPointerGetAttributes(&a,w->data);
                    fprintf(log,"%s,%s,%d,%d,%d,%lld,%lld,%lld\n",w->name,buffer_name(w->buffer),
                        int(err),int(a.type),a.device,(long long)w->ne[0],(long long)w->ne[1],(long long)w->ne[2]);
                }
                fclose(log);
            }
        }
    }
    real(ctx,up,act,ids,out,fusion);
}
