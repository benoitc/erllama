/* Copyright (c) 2026 Benoit Chesneau. Licensed under the MIT License.
 * See the LICENSE file at the project root.
 *
 * bf16_to_q4k IN OUT N_PER_ROW: quantize a raw BF16 matrix (rows of
 * N_PER_ROW values) to raw Q4_K blocks with ggml's own quantizer, no
 * importance matrix, a few rows at a time. */
#include <stdio.h>
#include <stdlib.h>

#include "ggml.h"

int main(int argc, char **argv) {
    if (argc != 4) {
        (void) fprintf(stderr, "usage: bf16_to_q4k IN OUT N_PER_ROW\n");
        return 2;
    }
    const long n = strtol(argv[3], NULL, 10);
    if (n <= 0 || n % 256 != 0) {
        (void) fprintf(stderr, "N_PER_ROW must be a multiple of 256\n");
        return 2;
    }
    FILE *in = fopen(argv[1], "rb");
    FILE *out = fopen(argv[2], "wb");
    if (!in || !out) {
        perror("open");
        return 1;
    }
    const long rows = 256;
    ggml_bf16_t *b = malloc(sizeof(ggml_bf16_t) * (size_t) (n * rows));
    float *f = malloc(sizeof(float) * (size_t) (n * rows));
    void *q = malloc(ggml_row_size(GGML_TYPE_Q4_K, n) * (size_t) rows);
    if (!b || !f || !q) {
        return 1;
    }
    size_t got;
    long total = 0;
    while ((got = fread(b, sizeof(ggml_bf16_t) * (size_t) n, (size_t) rows, in)) > 0) {
        ggml_bf16_to_fp32_row(b, f, (int64_t) got * n);
        size_t sz = ggml_quantize_chunk(GGML_TYPE_Q4_K, f, q, 0, (int64_t) got, n, NULL);
        if (fwrite(q, 1, sz, out) != sz) {
            perror("write");
            return 1;
        }
        total += (long) got;
    }
    if (fclose(out) != 0) {
        perror("close");
        return 1;
    }
    (void) fclose(in);
    (void) printf("%ld rows\n", total);
    return 0;
}
