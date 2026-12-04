#ifndef ERLLAMA_K3_H
#define ERLLAMA_K3_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

enum {
  ERLLAMA_K3_OK = 0,
  ERLLAMA_K3_UNSUPPORTED = 1,
  ERLLAMA_K3_INVALID = 2,
  ERLLAMA_K3_FAILED = 3
};

/* One owner per serialized graph execution stream. Create/load/destroy outside
 * capture. All launches must finish and all referring graphs be released before
 * destroy. */
int erllama_k3_create_v1(int device, int rank, void **context, char *error,
                         size_t error_size);
int erllama_k3_load_v1(void *context, int layer, const char *pack_prefix,
                       char *error, size_t error_size);
int erllama_k4_load_v1(void *context, int layer, const char *pack_prefix,
                       char *error, size_t error_size);
/* Device tensors with unit innermost stride. Other strides are bytes.
 * x[rows,4096], ids[rows,8], out[rows,8,1024]; -1 routes produce zero.
 * The current CUDA device must match context's device. */
int erllama_k3_run_v1(void *context, int layer, int rows, const float *x,
                      size_t x_row_bytes, const int32_t *ids,
                      size_t ids_row_bytes, float *out, size_t out_pick_bytes,
                      size_t out_row_bytes, void *cuda_stream);
/* Query after synchronizing the execution stream, outside capture. An invalid
 * on-device expert ID poisons that output with NaN and latches INVALID here. */
int erllama_k3_count_v1(void *context, int layer, uint64_t *forward_calls,
                        uint64_t *token_rows);
void erllama_k3_destroy_v1(void *context);
#ifdef __cplusplus
}
#endif
#endif
