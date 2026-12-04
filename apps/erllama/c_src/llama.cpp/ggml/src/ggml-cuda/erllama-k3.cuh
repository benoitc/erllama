#pragma once
#include "ggml-erllama-k3.h"

#if defined(__linux__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <memory>
#include <string>

struct erllama_k3_backend {
    void * library = nullptr;
    void * context = nullptr;
    int rank = -1;
    int width = 0;
    std::string root;
    std::array<bool,45> loaded{};
    int (*create)(int,int,void **,char *,size_t) = nullptr;
    int (*load)(void *,int,const char *,char *,size_t) = nullptr;
    int (*run)(void *,int,int,const float *,size_t,const int32_t *,size_t,float *,size_t,size_t,void *) = nullptr;
    int (*count)(void *,int,uint64_t *,uint64_t *) = nullptr;
    void (*destroy)(void *) = nullptr;

    ~erllama_k3_backend() {
        if (context) destroy(context);
        if (library) dlclose(library);
    }
};

static bool erllama_k3_supported(const ggml_tensor * t) {
    const auto * a = t->src[0], * x = t->src[1], * ids = t->src[2];
    const int il = ggml_erllama_k3_layer(t);
    return il >= 3 && il < 45 && a && x && ids && a->type == GGML_TYPE_Q4_K &&
        a->ne[0] == t->ne[0] && (a->ne[0] == 2048 || a->ne[0] == 1024) && a->ne[1] == 4096 && a->ne[2] == 288 &&
        x->type == GGML_TYPE_F32 && x->nb[0] == 4 && x->ne[0] == 4096 && x->ne[1] == 1 && x->ne[2] == t->ne[2] &&
        ids->type == GGML_TYPE_I32 && ids->nb[0] == 4 && ids->ne[0] == 8 && ids->ne[1] == t->ne[2] &&
        t->type == GGML_TYPE_F32 && t->nb[0] == 4 && t->ne[1] == 8 && t->ne[2] > 0 && t->ne[2] <= std::numeric_limits<int>::max() && t->ne[3] == 1 && x->nb[2] >= 4096 * sizeof(float) &&
        ids->nb[1] >= 8 * sizeof(int32_t) && t->nb[1] >= size_t(t->ne[0]) * sizeof(float) &&
        t->nb[2] >= 7 * t->nb[1] + size_t(t->ne[0]) * sizeof(float);
}

static bool erllama_k3_open(ggml_backend_cuda_context & ctx) {
    auto s = std::make_unique<erllama_k3_backend>();
    const char * plugin = std::getenv("ERLLAMA_K3_PLUGIN"), * root = std::getenv("ERLLAMA_K3_ROOT"), * rank = std::getenv("ERLLAMA_K3_RANK");
    if (!plugin || !root || !rank || (std::strcmp(rank,"0") && std::strcmp(rank,"1"))) return false;
    s->width = ggml_erllama_exlr8_width();
    if (!s->width) return false;
    s->library = dlopen(plugin, RTLD_NOW | RTLD_LOCAL);
    if (!s->library) { GGML_LOG_ERROR("K3 dlopen: %s\n", dlerror()); return false; }
#define K3_BIND(member) s->member = reinterpret_cast<decltype(s->member)>(dlsym(s->library, "erllama_k3_" #member "_v1")); if (!s->member) return false
    K3_BIND(create); K3_BIND(run); K3_BIND(count); K3_BIND(destroy);
#undef K3_BIND
    const char * loader = s->width == 4 ? "erllama_k4_load_v1" : "erllama_k3_load_v1";
    s->load = reinterpret_cast<decltype(s->load)>(dlsym(s->library, loader));
    if (!s->load) { GGML_LOG_ERROR("EXLR8 missing plugin symbol %s\n", loader); return false; }
    s->rank = rank[0] - '0';
    s->root = root;
    char error[512]{};
    if (s->create(ctx.device, s->rank, &s->context, error, sizeof(error)) != 0) {
        GGML_LOG_ERROR("K3 open device %d rank %d: %s\n", ctx.device, s->rank, error);
        return false;
    }
    ctx.concurrent_stream_context->erllama_k3 = s.release();
    return true;
}

static bool erllama_k3_prepare(ggml_backend_cuda_context & ctx, ggml_cgraph * g) {
    // Pack loading performs allocations and copies. It must precede graph capture.
    if (!std::getenv("ERLLAMA_K3_LAYERS")) return true;
    for (int i = 0; i < ggml_graph_n_nodes(g); ++i) {
        const ggml_tensor * t = ggml_graph_node(g,i);
        const int il = ggml_erllama_k3_layer(t);
        if (il < 0) continue;
        if (!erllama_k3_supported(t) || t->ne[0] != 1024) {
            GGML_LOG_ERROR("K3 invalid local shape at layer %d\n", il);
            return false;
        }
        if (!ctx.concurrent_stream_context->erllama_k3 && !erllama_k3_open(ctx)) return false;
        auto & s = *ctx.concurrent_stream_context->erllama_k3;
        if (s.loaded[il]) continue;
        char suffix[64], error[512]{};
        std::snprintf(suffix,sizeof(suffix),"/l%03d/k%d/rank%d",il,s.width,s.rank);
        if (s.load(s.context, il, (s.root + suffix).c_str(), error, sizeof(error)) != 0) {
            GGML_LOG_ERROR("K3 load layer %d rank %d: %s\n", il, s.rank, error);
            return false;
        }
        s.loaded[il] = true;
    }
    return true;
}

static bool erllama_k3_dispatch(ggml_backend_cuda_context & ctx, ggml_tensor * t) {
    const int il = ggml_erllama_k3_layer(t);
    if (ctx.curr_stream_no != 0 || !ctx.concurrent_stream_context->erllama_k3 || !ctx.concurrent_stream_context->erllama_k3->loaded[il]) return false;
    auto & s = *ctx.concurrent_stream_context->erllama_k3;
    const auto * x = t->src[1], * ids = t->src[2];
    return s.run(s.context, il, (int)t->ne[2], (const float *)x->data, x->nb[2], (const int32_t *)ids->data,
                 ids->nb[1], (float *)t->data, t->nb[1], t->nb[2], ctx.stream()) == 0;
}

static void erllama_k3_free(erllama_k3_backend * raw) {
    std::unique_ptr<erllama_k3_backend> s(raw);
    const char * path = std::getenv("ERLLAMA_K3_STATS");
    FILE * stats = path ? std::fopen(path, "a") : nullptr;
    if (path && !stats) GGML_LOG_ERROR("K3 could not write probe %s\n", path);
    if (stats) std::fprintf(stats,"layer,calls,rows,invalid\n");
    for (int i = 3; i < 45; ++i) if (s->loaded[i]) {
        uint64_t calls = 0, rows = 0;
        int invalid = s->count(s->context, i, &calls, &rows);
        if (invalid) GGML_LOG_ERROR("K3 invalid expert dispatch on rank %d layer %d (%d)\n", s->rank, i, invalid);
        if (stats) std::fprintf(stats,"%d,%llu,%llu,%d\n", i, (unsigned long long)calls, (unsigned long long)rows, invalid);
    }
    if (stats) std::fclose(stats);
}
#else
struct erllama_k3_backend {};
static bool erllama_k3_supported(const ggml_tensor *) { return false; }
static bool erllama_k3_prepare(ggml_backend_cuda_context &, ggml_cgraph *) { return true; }
static bool erllama_k3_dispatch(ggml_backend_cuda_context &, ggml_tensor *) { return false; }
static void erllama_k3_free(erllama_k3_backend *) {}
#endif
