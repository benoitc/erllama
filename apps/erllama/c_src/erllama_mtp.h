/* Copyright (c) 2026 Benoit Chesneau. Licensed under the MIT License.
 * See the LICENSE file at the project root. */

/* The caller serialises MTP and DSpark operations under the target
 * context's lock. The drafter lives on the serving rank. */
#ifndef ERLLAMA_MTP_H
#define ERLLAMA_MTP_H

#include <stdint.h>

#include "llama.h"
#include "erllama_batch.h"

#ifdef __cplusplus
extern "C" {
#endif

struct erllama_mtp;

enum erllama_draft_variant { ERLLAMA_DRAFT_NONE, ERLLAMA_DRAFT_MTP, ERLLAMA_DRAFT_DSPARK };
enum erllama_draft_variant erllama_mtp_model_variant(const struct llama_model *model);
int erllama_mtp_is_dspark(const struct erllama_mtp *m);
const int32_t *erllama_mtp_target_layers(const struct erllama_mtp *m, uint32_t *count);
int erllama_mtp_target_layer(struct llama_context *tgt, int32_t layer, int on);
void erllama_mtp_disable_target(const struct erllama_mtp *m);

typedef struct {
    uint64_t process_calls;
    uint64_t process_failures;
    uint64_t process_us;
    uint64_t drafts;
    uint64_t draft_us;
} erllama_mtp_counters_t;

/* Enables the target outputs required by the loaded head. Returns NULL
 * with a reason on failure. Split DSpark heads own their embeddings and output. */
struct erllama_mtp *erllama_mtp_new(struct llama_model *draft, struct llama_context *tgt,
                                    int32_t n_max, int split, const char **why);

/* Disable target outputs before freeing the drafter while its target is live. */
void erllama_mtp_free(struct erllama_mtp *m);

/* Turn the target's unmasked nextn embeddings on or off (the other
 * ranks of a split target follow the serving rank's). */
void erllama_mtp_target_nextn(struct llama_context *tgt, int on);

/* After the target decoded `b': feed the drafter, first dropping what
 * its own context holds at or after each sequence's first position in
 * `b' (its draft steps, or a target that went back). A DSpark sequence
 * with a gap resumes ordinary decode until its features are restored. */
void erllama_mtp_process(struct erllama_mtp *m, const struct erllama_batch *b);

/* Up to `n_max' tokens after `id_last' at position `pos0' of `seq'
 * (not yet decoded by the target) into `out'; how many. */
int32_t erllama_mtp_draft(struct erllama_mtp *m, int32_t seq, llama_token id_last, int32_t pos0,
                          int32_t n_max, llama_token *out);

/* Draft for `n' sequences at once (one drafter batch a step): up to
 * `n_max' tokens after `id_last[i]' at `pos0[i]' of `seqs[i]' into
 * `out[i * n_max ...]', how many into `n_out[i]'. */
void erllama_mtp_draft_many(struct erllama_mtp *m, int32_t n, const int32_t *seqs, const llama_token *id_last,
                            const int32_t *pos0, int32_t n_max, llama_token *out, int32_t *n_out);

/* The target accepted `n_acc' drafted tokens of the last verified
 * batch of `seq'. */
void erllama_mtp_accept(struct erllama_mtp *m, int32_t seq, int32_t n_acc);

/* Remove positions [p0, p1) of `seq' from the drafter's context. */
void erllama_mtp_seq_rm(struct erllama_mtp *m, int32_t seq, int32_t p0, int32_t p1);

/* The highest position the drafter's context holds for `seq', -1
 * when empty. */
int32_t erllama_mtp_seq_pos_max(struct erllama_mtp *m, int32_t seq);

void erllama_mtp_counters(const struct erllama_mtp *m, erllama_mtp_counters_t *out);

/* 1 when `chain' always picks the most likely token (a greedy chain,
 * optionally after filters that keep it), so a draft can be verified
 * by argmax. */
int erllama_mtp_chain_is_greedy(struct llama_sampler *chain);

/* Draft KV + per-sequence Markov features on the serving rank. The caller
 * holds the target context lock and supplies its committed end position. */
int erllama_dspark_state_sizes(struct erllama_mtp *m, int seq, int end, size_t *kv, size_t *aux);
int erllama_dspark_state_write(struct erllama_mtp *m, int seq, int end, uint8_t *kv, size_t nkv,
                              uint8_t *aux, size_t naux);
int erllama_dspark_state_read(struct erllama_mtp *m, int seq, int end, const uint8_t *kv, size_t nkv,
                             const uint8_t *aux, size_t naux);
int erllama_dspark_seq_copy(struct erllama_mtp *m, int src, int dst, int end);

#ifdef __cplusplus
}
#endif

#endif
