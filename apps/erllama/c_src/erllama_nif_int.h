/* Copyright (c) 2026 Benoit Chesneau. Licensed under the MIT License.
 * See the LICENSE file at the project root. */

/* Internal cross-file surface of the erllama NIF, shared by the
 * per-concern C files (erllama_nif_*.c). The resource structs, the
 * atom table (defined and initialised in erllama_nif.c's load
 * callback), the shared helpers, and every NIF entry point wired
 * into nif_funcs[]. Not for use outside c_src. */
#ifndef ERLLAMA_NIF_INT_H
#define ERLLAMA_NIF_INT_H

#include <erl_nif.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>

#include "llama.h"
#include "erllama_batch.h"

#include "erllama_nif_util.h"

/* Hard upper bound on `n_seq_max`. Caps the per-context `per_seq[]`
 * array on `erllama_context_t`. Sized well above realistic loads
 * (typical multi-tenant inference servers run 1-32 concurrent
 * sequences per context); nif_new_context rejects with `badarg`
 * if a caller asks for more. Lift here, no other code change, if
 * the cap becomes binding. */
#define ERLLAMA_N_SEQ_MAX_CAP 256

#ifndef ERLLAMA_MAX_TOKENS
/* Cap on tokenize output, on the retry-needed-size returned from
 * `llama_tokenize`, and on caller-supplied token-list inputs handed
 * to prefill/decode NIFs. Sized to cover the worst-case rendered
 * chat-template body the downstream HTTP server accepts (64 MiB at
 * roughly 4 bytes/token) with comfortable headroom. Override at
 * build time via -DERLLAMA_MAX_TOKENS=N. */
#define ERLLAMA_MAX_TOKENS (16 * 1024 * 1024)
#endif

#ifndef ERLLAMA_MAX_TOKEN_TEXT
/* Cap on text bytes accepted by tokenize/3 and on the rendered
 * chat-template buffer in apply_chat_template/2. 64 MiB matches the
 * downstream erllama_server's max_request_body_bytes so any input
 * the server passes through is bounded by this cap. Override at
 * build time via -DERLLAMA_MAX_TOKEN_TEXT=N for batch workflows. */
#define ERLLAMA_MAX_TOKEN_TEXT (64 * 1024 * 1024)
#endif


/* =========================================================================
 * Resource types
 * ========================================================================= */

/* Per-resource mutex makes use-after-free between concurrent dirty
 * NIFs and an explicit free call impossible: every NIF entry that
 * dereferences a resource locks it, observes the pointer, and runs
 * llama under that lock; explicit frees take the same lock, so they
 * cannot interleave with a live llama call. The lock is held for the
 * duration of a llama op, but ops on different resources stay
 * independent. */
/* The erllama_model_t layout + the resource type pointers
 * (MODEL_RT etc.) live in erllama_resources.h so C++ TUs
 * (e.g. erllama_chat_nif.cpp) can `enif_get_resource' the
 * model and reach `m->model'. The header declares; this file defines
 * the resource pointers further down. */
#include "erllama_resources.h" /* erllama_model_t + resource type externs */

/* Per-seq state tracked across nif_step ticks so the next tick
 * knows where each seq's logits live (for sampling) and where its
 * next token's position is (for batch construction).
 *
 *   last_logits_idx: row index into the previous llama_process batch
 *                    at which this seq's logits were emitted, or -1
 *                    if no logits are live for this seq (fresh
 *                    seq_id, post kv_seq_rm, or post kv_unpack —
 *                    the unpacked state has KV but no live logits).
 *
 *   next_pos:        position to assign to the next token decoded
 *                    for this seq. Bumped by the slice length per
 *                    tick. Initialised to 0 for a fresh seq_id and
 *                    to `llama_memory_seq_pos_max(ctx, seq_id) + 1`
 *                    after a kv_unpack. */
typedef struct {
    int32_t last_logits_idx;
    int32_t next_pos;
} erllama_per_seq_t;

/* per_seq.last_logits_idx sentinel meaning "sample at llama logits
 * index -1" (the last row of the previous decode). Set by
 * nif_media_prefill: the mtmd chunk eval leaves logits on the final
 * prompt position but does not expose which row of its last internal
 * batch that is. nif_step's decode pre-sample maps this to -1. */
#define ERLLAMA_LOGITS_LAST (-2)

/* per_seq.last_logits_idx when a decode that did not hold the seq has
 * replaced the logits buffer since its row was written: sampling it
 * would read another seq's row (or none). The sampling NIFs answer
 * {error, stale_logits}. */
#define ERLLAMA_LOGITS_STALE (-3)

/* A sequence id the context holds. llama.cpp asserts on an id at or
 * above its n_seq_max (KV cache, media helpers), which aborts the VM,
 * so every NIF taking a sequence id checks it with this first. */
#define erllama_seq_ok(c, seq) ((seq) >= 0 && (seq) < (c)->n_seq_max)

#define ERLLAMA_GRAMMAR_CACHE_N 4

/* One cached compiled grammar. `bytes` is an owned copy of the GBNF used
 * to verify identity (a hash alone is not identity); `tmpl` is the parsed
 * grammar sampler, cloned per request and never used for decode directly. */
typedef struct {
    unsigned char *bytes;
    size_t len;
    uint64_t hash;
    struct llama_sampler *tmpl;
    uint64_t lru;
} erllama_grammar_cache_entry_t;

typedef struct erllama_context_s {
    pthread_mutex_t mu;
    int mu_inited;
    struct llama_context *ctx;     /* NULL after successful release */
    /* llama_n_seq_max of `ctx', kept past its release: the bound of
     * every sequence id a NIF accepts (erllama_seq_ok). */
    int32_t n_seq_max;
    /* The `embeddings' context option: what an embed call restores. */
    int embeddings;
    erllama_model_t *model_res;    /* keep_resource'd by new_context */
    /* Tensor parallelism, on the rank that serves (`tp_sink' option):
     * every decode batch and KV change is first sent to this process
     * as `{erllama_tp, Seq, Cmd}' (Seq from 1, in order) for the other
     * ranks to apply. Unset on the other ranks. */
    int tp_sink_set;
    ErlNifPid tp_sink;
    uint64_t tp_seq;
    /* On the other ranks: when the command being applied reached
     * nif_tp_follow (erllama_tp_now_ns), for the forward's stage times. */
    int64_t tp_follow_ns;
    /* `diag_inputs' option: the graph's input tensors seen during an
     * armed decode (erllama_nif_context.c). NULL when off. */
    struct erllama_diag_s *diag;
    /* The MTP drafter fed after every decode (erllama_nif_mtp.c), or
     * NULL. Set and cleared under `mu'. */
    struct erllama_mtp_res *mtp;
    int decode_ready;              /* set after llama_process; cleared after kv ops */
    /* Decode interrupt/budget. The abort callback (installed on the
     * llama_context at new_context time) reads these from ggml worker
     * threads; the NIF decode thread arms them before each
     * llama_process. request_abort sets abort_flag WITHOUT taking mu
     * (a wedged decode holds mu), so these must be atomic. */
    uint64_t decode_budget_ns;          /* per-step budget; 0 = disabled */
    _Atomic uint_least64_t decode_deadline_ns; /* 0 = no live deadline */
    _Atomic int abort_flag;             /* 1 = abort the in-flight decode */
    /* Sampler chain cached on the first nif_decode_one call. The
     * chain is greedy-only and lives for the resource's lifetime;
     * a future sampler-config NIF would free + rebuild this under
     * the resource lock. */
    struct llama_sampler *smpl;
    /* Per-seq state. Only used by nif_step / kv_pack / kv_unpack
     * / kv_seq_rm; the single-seq fast paths (decode_one, prefill)
     * leave this untouched and continue using seq_id=0 semantics
     * implicit in their callers. */
    erllama_per_seq_t per_seq[ERLLAMA_N_SEQ_MAX_CAP];
    /* Compiled-grammar cache. Claude Code (and agentic clients) send the
     * same GBNF every turn; re-parsing it per request dominates infer
     * admission for large tool grammars. Cache the parsed template keyed
     * by the GBNF bytes and clone per request. All access is under c->mu
     * (the sampler builder runs with the lock held), so no extra locking. */
    erllama_grammar_cache_entry_t gcache[ERLLAMA_GRAMMAR_CACHE_N];
    uint64_t gcache_tick;
    uint64_t gcache_hits;
    uint64_t gcache_misses;
} erllama_context_t;

/* LoRA adapter resource. The adapter is bound to a model and stays
 * valid until the model is freed or adapter_lora_free is called
 * explicitly. The wrapping resource holds a keep-reference on its
 * model_res so the underlying llama_model* outlives the adapter even
 * if the user free_model's it. */
typedef struct {
    pthread_mutex_t mu;
    int mu_inited;
    struct llama_adapter_lora *adapter; /* NULL after explicit free */
    erllama_model_t *model_res;         /* keep_resource'd at init */
} erllama_adapter_t;

/* Sampler chain resource. Owned independently from the context so
 * multi-seq batching (v0.2+) can hold one chain per in-flight
 * request without contending on the context's cached `c->smpl`.
 * The chain is built from the same config map configure_sampler/2
 * consumes; freed explicitly via sampler_free/1 or implicitly by
 * the dtor. */
typedef struct {
    pthread_mutex_t mu;
    int mu_inited;
    struct llama_sampler *chain;   /* NULL after explicit free */
    erllama_context_t *ctx_res;    /* keep_resource'd at init */
    /* Per-request logprobs: number of top-token logprobs to report
     * with every sampled token (cfg key `logprobs`, 0 = off). Read
     * by nif_step's pre-sample loop under `mu`. */
    int n_probs;
} erllama_sampler_t;

/* =========================================================================
 * Lock + liveness guards
 *
 * Each predicate takes the resource mutex and checks that the
 * underlying llama pointer is still live. On success it returns 1
 * WITH THE LOCK HELD; on a released resource it unlocks and returns
 * 0, and the call site writes its own explicit return (usually
 * `return erllama_error(env, atom_released);`, plus any cleanup).
 * ========================================================================= */

static inline int erllama_lock_ctx(erllama_context_t *c) {
    pthread_mutex_lock(&c->mu);
    if (!c->ctx) {
        pthread_mutex_unlock(&c->mu);
        return 0;
    }
    return 1;
}

static inline int erllama_lock_model(erllama_model_t *m) {
    pthread_mutex_lock(&m->mu);
    if (!m->model) {
        pthread_mutex_unlock(&m->mu);
        return 0;
    }
    return 1;
}

/* Like erllama_lock_model but also refuses a model flagged for
 * deferred release: once free_model/1 returned {ok, deferred} no new
 * work may attach to (or run against) the outgoing model. */
static inline int erllama_lock_model_live(erllama_model_t *m) {
    pthread_mutex_lock(&m->mu);
    if (!m->model || m->release_pending) {
        pthread_mutex_unlock(&m->mu);
        return 0;
    }
    return 1;
}

/* Declared in erllama_resources.h so the C++ chat NIF TU can
 * reference them through extern visibility. */

/* Atoms: defined and initialised once in erllama_nif.c (load). */
extern ERL_NIF_TERM atom_ok;
extern ERL_NIF_TERM atom_error;
extern ERL_NIF_TERM atom_load_failed;
extern ERL_NIF_TERM atom_malformed_gguf;
extern ERL_NIF_TERM atom_context_failed;
extern ERL_NIF_TERM atom_tokenize_failed;
extern ERL_NIF_TERM atom_pack_failed;
extern ERL_NIF_TERM atom_unpack_failed;
extern ERL_NIF_TERM atom_true;
extern ERL_NIF_TERM atom_false;
extern ERL_NIF_TERM atom_released;
extern ERL_NIF_TERM atom_too_large;
extern ERL_NIF_TERM atom_invalid_token;
extern ERL_NIF_TERM atom_context_overflow;
extern ERL_NIF_TERM atom_batch_overflow;
extern ERL_NIF_TERM atom_oom;
extern ERL_NIF_TERM atom_deferred;
extern ERL_NIF_TERM atom_exception;
extern ERL_NIF_TERM atom_no_logits;
extern ERL_NIF_TERM atom_stale_logits;
extern ERL_NIF_TERM atom_busy;
extern ERL_NIF_TERM atom_no_template;
extern ERL_NIF_TERM atom_template_failed;
extern ERL_NIF_TERM atom_grammar_failed;
extern ERL_NIF_TERM atom_embed_failed;
extern ERL_NIF_TERM atom_not_supported;
extern ERL_NIF_TERM atom_invalid_content;
extern ERL_NIF_TERM atom_no_gpu;
extern ERL_NIF_TERM atom_total_b;
extern ERL_NIF_TERM atom_free_b;
extern ERL_NIF_TERM atom_used_b;
extern ERL_NIF_TERM atom_eos;
extern ERL_NIF_TERM atom_decode_failed;
extern ERL_NIF_TERM atom_decode_timeout;
extern ERL_NIF_TERM atom_decode_aborted;

/* Context-params parsing shared by nif_new_context and the fit
 * pre-pass in nif_load_model (definition in erllama_nif_util.c).
 * Returns 1 on success, 0 on a bad value (caller raises badarg). */
int erllama_parse_cparams(ErlNifEnv *env, ERL_NIF_TERM map,
                          struct llama_context_params *params);

/* Signed variant of get_map_int31 (definition in
 * erllama_nif_util.c). */
int get_map_int32(ErlNifEnv *env, ERL_NIF_TERM map, const char *key,
                  int32_t *out);

/* Deferred-free protocol (definition in erllama_nif.c). */
void model_release_tp(erllama_model_t *m);
/* Decode on a context, through its tensor-parallel group when its model
 * is split (see erllama_nif_decode.c); erllama_safe_decode's results,
 * or ERLLAMA_TP_REDUCE_FAILED. */
#define ERLLAMA_TP_REDUCE_FAILED (-1000)
int erllama_ctx_decode(ErlNifEnv *env, erllama_context_t *c, struct erllama_batch batch);
/* After a decode of `batch': mark the logits row of every seq the batch
 * did not hold as stale (ERLLAMA_LOGITS_STALE). erllama_ctx_decode does
 * it; a decode that does not go through it must too. */
void erllama_ctx_stale_other_rows(erllama_context_t *c, const struct erllama_batch *batch);
/* After a decode that replaced every logits row outside a tracked batch
 * (embedding and forward-only decodes, or a decode that failed after
 * llama.cpp reset its outputs): `seq' samples from the last row, every
 * other seq is stale; `seq' < 0 leaves none sampleable. */
void erllama_ctx_rows_replaced(erllama_context_t *c, int seq);
/* Send a command (built in `menv', which is freed) to the context's
 * tensor-parallel sink with the next sequence number. */
void erllama_tp_send(ErlNifEnv *env, erllama_context_t *c, ErlNifEnv *menv, ERL_NIF_TERM cmd);
/* A split model is served only through the decode paths that keep the
 * ranks in step. */
#define ERLLAMA_IS_TP(c) ((c)->model_res && (c)->model_res->tp_rank)
ERL_NIF_TERM nif_tp_follow(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]);
ERL_NIF_TERM nif_tp_send(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]);
ERL_NIF_TERM nif_tp_kv_pack(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]);
ERL_NIF_TERM nif_tp_kv_unpack(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]);
ERL_NIF_TERM nif_tp_decode(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]);
ERL_NIF_TERM nif_tp_decode_seq(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]);
ERL_NIF_TERM nif_tp_nll(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]);
ERL_NIF_TERM nif_kv_seq_pos_max(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]);
ERL_NIF_TERM nif_ctx_diag(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]);
void erllama_diag_free(struct erllama_diag_s *d);
void context_drops_model(erllama_model_t *m);

/* Remove positions [p0, p1) of `seq', on every rank of a split model;
 * erllama_safe_memory_seq_rm's result. Caller holds c->mu. */
int erllama_ctx_seq_rm(ErlNifEnv *env, erllama_context_t *c, int seq, int p0, int p1);

/* MTP drafting (erllama_nif_mtp.c). The hooks take c->mu held. */
int erllama_mtp_nif_load(ErlNifEnv *env);
void erllama_ctx_mtp_after_decode(erllama_context_t *c, const struct erllama_batch *b);
/* NULL for ordinary/MTP contexts. Identity may be NULL for an anonymous
 * low-level DSpark handle, which cannot consume or publish a checkpoint. */
struct erllama_mtp *erllama_ctx_dspark(erllama_context_t *c, const uint8_t **identity);
/* Mirror a target removal of [p0, p1) of `seq' in the attached drafter. */
void erllama_ctx_mtp_seq_rm(erllama_context_t *c, int seq, int p0, int p1);
void erllama_ctx_mtp_seq_reset(erllama_context_t *c, int seq);
void erllama_ctx_mtp_release(ErlNifEnv *env, erllama_context_t *c);
ERL_NIF_TERM nif_draft_variant(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]);
ERL_NIF_TERM nif_mtp_new(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]);
ERL_NIF_TERM nif_mtp_step(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]);
ERL_NIF_TERM nif_mtp_stats(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]);
ERL_NIF_TERM nif_mtp_free(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]);
ERL_NIF_TERM nif_mtp_trace(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]);
ERL_NIF_TERM nif_mtp_step_batch(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]);

/* Decode guards (definitions in erllama_nif_context.c). */
void arm_decode(erllama_context_t *c);

ERL_NIF_TERM classify_decode_error(ErlNifEnv *env, erllama_context_t *c,
                                          int rc);

/* Token-list parsing (definitions in erllama_nif_util.c). */
int read_token_list(ErlNifEnv *env, ERL_NIF_TERM list,
                    llama_token **out, int32_t *out_len);

ERL_NIF_TERM token_list_error(ErlNifEnv *env, int rc);

/* Vocab access + token validation (definitions in
 * erllama_nif_util.c). Both vocab getters must be called with the
 * resource lock held and the underlying pointer live. They return
 * the vocab, or NULL when the lookup threw; a non-NULL `n_vocab`
 * receives the vocab token count (0 when unavailable) so each call
 * site keeps its own failure policy and error atom. */
const struct llama_vocab *erllama_model_vocab(erllama_model_t *m,
                                              int32_t *n_vocab);

const struct llama_vocab *erllama_ctx_vocab(erllama_context_t *c,
                                            int32_t *n_vocab);

/* First index in `toks` holding an id >= n_vocab, or -1 when all are
 * in range. Out-of-range ids must never reach llama_process /
 * token_to_piece: they hit `id_to_token.at(id)` deep inside llama and
 * throw across the C ABI. */
int32_t erllama_first_oob_token(const llama_token *toks, int32_t n,
                                int32_t n_vocab);

/* Tokenize with the shared grow-on-retry protocol (nif_tokenize and
 * nif_apply_chat_template). Runs under the caller's model lock. On
 * ERLLAMA_TOK_OK, *out is an enif_alloc'd array of *out_n tokens the
 * caller frees; every other status returns with no allocation live. */
typedef enum {
    ERLLAMA_TOK_OK,
    ERLLAMA_TOK_OOM,
    ERLLAMA_TOK_EXCEPTION,
    ERLLAMA_TOK_TOO_LARGE,
    ERLLAMA_TOK_FAILED
} erllama_tok_status_t;

erllama_tok_status_t erllama_tokenize_grow(
    const struct llama_vocab *vocab, const char *text, int32_t len,
    bool add_special, bool parse_special,
    llama_token **out, int32_t *out_n
);

/* Sampler construction + grammar cache (erllama_nif_sampler.c). */
struct llama_sampler *build_default_greedy_chain(void);

struct llama_sampler *
build_sampler_chain_from_map(ErlNifEnv *env, ERL_NIF_TERM cfg,
                             erllama_context_t *c,
                             ERL_NIF_TERM *out_err_atom);

void grammar_cache_clear(erllama_context_t *c);

/* NIF entry points, by file. */
/* erllama_nif_model.c */
ERL_NIF_TERM nif_model_size(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]);
ERL_NIF_TERM nif_model_n_layer(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]);
ERL_NIF_TERM nif_model_family(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]);
ERL_NIF_TERM nif_vocab_info(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]);
ERL_NIF_TERM nif_vram_info(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]);
ERL_NIF_TERM nif_list_devices(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]);
ERL_NIF_TERM nif_load_model(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]);
ERL_NIF_TERM nif_free_model(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]);

/* erllama_nif_context.c */
ERL_NIF_TERM nif_request_abort(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]);
ERL_NIF_TERM nif_new_context(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]);
ERL_NIF_TERM nif_free_context(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]);

/* erllama_nif_kv.c */
ERL_NIF_TERM nif_kv_format(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]);
ERL_NIF_TERM nif_kv_pack(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]);
ERL_NIF_TERM nif_kv_unpack(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]);
ERL_NIF_TERM nif_kv_seq_rm(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]);
ERL_NIF_TERM nif_kv_seq_cp(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]);

/* erllama_nif_tokens.c */
ERL_NIF_TERM nif_tokenize(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]);
ERL_NIF_TERM nif_detokenize(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]);
ERL_NIF_TERM nif_detokenize_opts(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]);

/* erllama_nif_decode.c */
ERL_NIF_TERM nif_step(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]);
ERL_NIF_TERM nif_prefill(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]);
ERL_NIF_TERM nif_decode_one(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]);
ERL_NIF_TERM nif_embed(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]);
ERL_NIF_TERM nif_forward_with_argmax(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]);
ERL_NIF_TERM nif_spec_step(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]);
ERL_NIF_TERM nif_media_prefill(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]);

/* erllama_nif_sampler.c */
ERL_NIF_TERM nif_configure_sampler(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]);
ERL_NIF_TERM nif_set_grammar(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]);
ERL_NIF_TERM nif_clear_sampler(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]);
ERL_NIF_TERM nif_sampler_new(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]);
ERL_NIF_TERM nif_sampler_free(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]);
ERL_NIF_TERM nif_grammar_cache_stats(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]);

/* erllama_nif_chat_template.c */
ERL_NIF_TERM nif_apply_chat_template(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]);

/* erllama_nif_adapter.c */
ERL_NIF_TERM nif_adapter_load(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]);
ERL_NIF_TERM nif_adapter_free(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]);
ERL_NIF_TERM nif_set_adapters(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]);

#endif /* ERLLAMA_NIF_INT_H */
