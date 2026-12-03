#include "common.cuh"
extern "C" cudaStream_t measured_stream(ggml_backend_cuda_context *ctx) {
  return ctx->streams[ctx->device][ctx->curr_stream_no];
}
