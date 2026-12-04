#pragma once
#include "ggml.h"
#include <stdlib.h>
#include <string.h>

static inline int ggml_erllama_exlr8_width(void) {
    const char * width = getenv("ERLLAMA_EXLR8_WIDTH");
    if (!width || strcmp(width, "3") == 0) return 3;
    return strcmp(width, "4") == 0 ? 4 : 0;
}

// The custom CPU callback occupies the start of op_params. The last two
// words survive scheduler copies and distinguish this op from ordinary callbacks.
#define ERLLAMA_K3_OP_TAG 0x4b335631
static inline int ggml_erllama_k3_layer(const struct ggml_tensor * t) {
    return t->op == GGML_OP_CUSTOM && t->op_params[GGML_MAX_OP_PARAMS/4 - 2] == ERLLAMA_K3_OP_TAG
        ? t->op_params[GGML_MAX_OP_PARAMS/4 - 1] : -1;
}
