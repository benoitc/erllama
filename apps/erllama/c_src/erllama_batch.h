/* Copyright (c) 2026 Benoit Chesneau. Licensed under the MIT License.
 * See the LICENSE file at the project root. */
#ifndef ERLLAMA_BATCH_H
#define ERLLAMA_BATCH_H

#include "llama.h"
#include <stdbool.h>
#include <stdlib.h>

/* Keep the exact target rows for the rank protocol and MTP catch-up. */
struct erllama_batch_row {
    llama_token token;
    llama_pos pos;
    llama_seq_id seq;
    bool output;
};

struct erllama_batch {
    int32_t n_tokens;
    struct erllama_batch_row *rows;
};

static inline struct erllama_batch erllama_batch_init(int32_t n) {
    struct erllama_batch b = {0, NULL};
    if (n > 0) {
        b.rows = (struct erllama_batch_row *) calloc((size_t) n, sizeof(*b.rows));
    }
    return b;
}

static inline void erllama_batch_free(struct erllama_batch b) {
    free(b.rows);
}
#endif
