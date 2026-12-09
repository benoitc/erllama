/* Copyright (c) 2026 Benoit Chesneau. Licensed under the MIT License.
 * See the LICENSE file at the project root. */
/* Decode paths: the multi-sequence step tick, single-seq
 * prefill/decode_one, embeddings, and the speculative-decoding
 * forward pass. All share decode_ready / per_seq bookkeeping. */

#include "erllama_nif_int.h"
#include "erllama_safe.h"
#include "erllama_tp_nif.h"
#include "erllama_mtp.h"

#include <math.h>
#include <string.h>

/* =========================================================================
 * nif_step: multi-sequence batched decode
 *
 *   nif_step(CtxRef, [{SeqId, {prefill, Tokens} | {prefill, Tokens, SamplerRef} | {decode, SamplerRef}}])
 *     -> {ok, [{SeqId, prefilled | {token, Token, Eog :: 0 | 1}}]}
 *      | {error, atom()}
 *
 * Each tick is exactly one llama_process call that mixes prefill and
 * decode rows freely (SARATHI-style co-batching). Sample-then-decode
 * order matches nif_decode_one: each decode row samples from the
 * PRIOR tick's logits at `per_seq[seq_id].last_logits_idx` BEFORE
 * the new batch is built, so the token Erlang receives is the same
 * token that lands in KV by the time the call returns. That
 * preserves the cache invariant (every committed token is in KV).
 *
 * A final prefill carrying a sampler also samples its new logits row.
 * Only the prompt is in KV. The scheduler later ingests the sampled
 * token as a one-token prefill without advancing the sampler again.
 * ========================================================================= */

typedef struct {
    int seq_id;
    int is_prefill;                /* 1 prefill, 0 decode */
    llama_token *prefill_tokens;   /* prefill only; enif_alloc'd */
    int32_t prefill_n;             /* prefill only */
    erllama_sampler_t *sampler;    /* decode or final prefill */
    llama_token sampled;
    int eog;
    /* Optional per-token logprobs (sampler->n_probs > 0): the
     * sampled token's logprob plus the top-lp_count ids/logprobs,
     * both enif_alloc'd during pre-sample. lp_count 0 = none. */
    int32_t lp_count;
    float sampled_lp;
    llama_token *lp_ids;
    float *lp_vals;
} erllama_step_op_t;

static void free_step_ops(erllama_step_op_t *ops, unsigned int n) {
    if (!ops) return;
    for (unsigned int i = 0; i < n; i++) {
        if (ops[i].prefill_tokens) enif_free(ops[i].prefill_tokens);
        if (ops[i].lp_ids) enif_free(ops[i].lp_ids);
        if (ops[i].lp_vals) enif_free(ops[i].lp_vals);
    }
    enif_free(ops);
}

/* =========================================================================
 * Decoding a context of a tensor-parallel model
 *
 * A model split over a tensor-parallel rank (`tp_rank' load option)
 * runs on every rank of its group, and each llama_process reaches the
 * same collectives on every rank. The serving rank's context has a sink
 * (`tp_sink'): every batch it decodes, and every KV change, is first
 * sent there as `{erllama_tp, Seq, Cmd}', and the other ranks apply the
 * commands in order (nif_tp_follow). After the decode, the output
 * logits (each rank holds its slice of the vocabulary) are summed over
 * the ranks, so the serving rank samples from the full logits.
 * ========================================================================= */

/* A batch as `{decode, Bin}': n, then token, pos, seq_id, logits per
 * row, all native int32. */
static ERL_NIF_TERM tp_batch_cmd(ErlNifEnv *menv, struct erllama_batch *b) {
    ERL_NIF_TERM bin;
    int32_t *p = (int32_t *) enif_make_new_binary(
        menv, sizeof(int32_t) * (1 + 4 * (size_t) b->n_tokens), &bin);
    p[0] = b->n_tokens;
    for (int32_t i = 0; i < b->n_tokens; i++) {
        int32_t *row = p + 1 + 4 * (size_t) i;
        row[0] = b->rows[i].token;
        row[1] = b->rows[i].pos;
        row[2] = b->rows[i].seq;
        row[3] = b->rows[i].output ? 1 : 0;
    }
    return enif_make_tuple2(menv, enif_make_atom(menv, "decode"), bin);
}

/* Send `cmd' (built in `menv') to the context's sink with the next
 * sequence number; frees `menv'. */
void erllama_tp_send(ErlNifEnv *env, erllama_context_t *c, ErlNifEnv *menv, ERL_NIF_TERM cmd) {
    c->tp_seq++;
    ERL_NIF_TERM msg = enif_make_tuple3(menv, enif_make_atom(menv, "erllama_tp"),
                                        enif_make_uint64(menv, c->tp_seq), cmd);
    (void) enif_send(env, &c->tp_sink, menv, msg);
    enif_free_env(menv);
}

/* A decode replaces every logits row: a seq it does not hold keeps an
 * index into rows that are gone. */
void erllama_ctx_stale_other_rows(erllama_context_t *c, const struct erllama_batch *batch) {
    unsigned char held[ERLLAMA_N_SEQ_MAX_CAP] = {0};
    for (int32_t i = 0; i < batch->n_tokens; ++i) {
        llama_seq_id seq = batch->rows[i].seq;
        if (seq >= 0 && seq < ERLLAMA_N_SEQ_MAX_CAP) {
            held[seq] = 1;
        }
    }
    for (int s = 0; s < ERLLAMA_N_SEQ_MAX_CAP; s++) {
        if (!held[s] && c->per_seq[s].last_logits_idx != -1) {
            c->per_seq[s].last_logits_idx = ERLLAMA_LOGITS_STALE;
        }
    }
}

void erllama_ctx_rows_replaced(erllama_context_t *c, int seq) {
    for (int s = 0; s < ERLLAMA_N_SEQ_MAX_CAP; s++) {
        if (s == seq) {
            c->per_seq[s].last_logits_idx = ERLLAMA_LOGITS_LAST;
        } else if (c->per_seq[s].last_logits_idx != -1) {
            c->per_seq[s].last_logits_idx = ERLLAMA_LOGITS_STALE;
        }
    }
}

static int ctx_decode(ErlNifEnv *env, erllama_context_t *c, struct erllama_batch batch, void *tp);

int erllama_ctx_decode(ErlNifEnv *env, erllama_context_t *c, struct erllama_batch batch) {
    void *tp = c->model_res ? c->model_res->tp_rank : NULL;
    if (!tp) {
        return ctx_decode(env, c, batch, NULL);
    }
    erllama_tp_timing_begin(tp, c->tp_sink_set ? erllama_tp_now_ns() : c->tp_follow_ns, batch.n_tokens);
    c->tp_follow_ns = 0;
    int rc = ctx_decode(env, c, batch, tp);
    erllama_tp_timing_end(tp);
    return rc;
}

static int ctx_decode(ErlNifEnv *env, erllama_context_t *c, struct erllama_batch batch, void *tp) {
    if (tp && c->tp_sink_set) {
        ErlNifEnv *menv = enif_alloc_env();
        erllama_tp_send(env, c, menv, tp_batch_cmd(menv, &batch));
    }
    if (tp) {
        erllama_tp_timing_mark(tp, ERLLAMA_TP_STAGE_DECODE);
    }
    int dr = erllama_safe_decode(c->ctx, batch);
    if (tp) {
        erllama_tp_timing_mark(tp, ERLLAMA_TP_STAGE_DECODED);
    }
    if (dr != 0) {
        if (dr == 1 && c->tp_sink_set) {
            ErlNifEnv *menv = enif_alloc_env();
            erllama_tp_send(env, c, menv, enif_make_atom(menv, "decode_no_slot"));
        }
        /* No free KV slot is refused before llama.cpp touches its
         * outputs; any other failure may have reset them. */
        if (dr != 1) {
            erllama_ctx_rows_replaced(c, -1);
        }
        return dr;
    }
    erllama_ctx_stale_other_rows(c, &batch);
    if (!tp) {
        erllama_ctx_mtp_after_decode(c, &batch);
        return 0;
    }
    int32_t n_vocab = 0;
    (void) erllama_ctx_vocab(c, &n_vocab);
    size_t n_out = 0;
    for (int32_t i = 0; i < batch.n_tokens; i++) {
        n_out += batch.rows[i].output ? 1 : 0;
    }
    float *logits = erllama_safe_get_logits(c->ctx);
    if (n_out == 0) {
        erllama_ctx_mtp_after_decode(c, &batch);
        return 0;
    }
    if (!logits || n_vocab <= 0 ||
        erllama_tp_reduce_logits(tp, logits, n_out * (size_t) n_vocab) != 0) {
        erllama_ctx_rows_replaced(c, -1);
        return ERLLAMA_TP_REDUCE_FAILED;
    }
    erllama_ctx_mtp_after_decode(c, &batch);
    return 0;
}

static ERL_NIF_TERM sample_step_row(erllama_context_t *c, erllama_step_op_t *op,
                                    int32_t li, const struct llama_vocab *vocab) {
    pthread_mutex_lock(&op->sampler->mu);
    if (!op->sampler->chain) {
        pthread_mutex_unlock(&op->sampler->mu);
        return atom_released;
    }
    int n_probs = op->sampler->n_probs;
    llama_token tok = erllama_safe_sampler_sample(
        op->sampler->chain, c->ctx, li
    );
    pthread_mutex_unlock(&op->sampler->mu);
    if (tok < 0) {
        return atom_exception;
    }
    op->sampled = tok;
    op->eog = vocab ? erllama_safe_vocab_is_eog(vocab, tok) : 0;
    /* Optional logprobs: the raw logits row `li` is untouched by
     * sampling (the chain works on a candidates copy), so the
     * full-vocab log-softmax here reports the model's own
     * distribution, OpenAI-style. Failure downgrades to "no
     * logprobs for this token" rather than failing the tick. */
    if (n_probs > 0 && vocab) {
        int32_t nv = erllama_safe_vocab_n_tokens(vocab);
        llama_token *ids = enif_alloc(sizeof(llama_token) * (size_t) n_probs);
        float *vals = enif_alloc(sizeof(float) * (size_t) n_probs);
        if (ids && vals) {
            int32_t got = erllama_safe_top_logprobs(
                c->ctx, li, nv, n_probs, tok,
                ids, vals, &op->sampled_lp);
            if (got > 0) {
                op->lp_count = got;
                op->lp_ids = ids;
                op->lp_vals = vals;
                ids = NULL;
                vals = NULL;
            }
        }
        if (ids) enif_free(ids);
        if (vals) enif_free(vals);
    }
    return 0;
}

ERL_NIF_TERM nif_step(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    (void) argc;
    erllama_context_t *c;
    if (!enif_get_resource(env, argv[0], CTX_RT, (void **) &c)) {
        return enif_make_badarg(env);
    }
    unsigned int n_ops;
    if (!enif_get_list_length(env, argv[1], &n_ops)) {
        return enif_make_badarg(env);
    }
    if (n_ops == 0) {
        return enif_make_tuple2(env, atom_ok, enif_make_list(env, 0));
    }

    erllama_step_op_t *ops = enif_alloc(sizeof(erllama_step_op_t) * n_ops);
    if (!ops) {
        return erllama_error(env, atom_oom);
    }
    memset(ops, 0, sizeof(erllama_step_op_t) * n_ops);

    /* Parse the sequence operations into the working array. Any
     * malformed entry rejects the whole call with badarg. */
    ERL_NIF_TERM head;
    ERL_NIF_TERM tail = argv[1];
    unsigned int parsed = 0;
    while (enif_get_list_cell(env, tail, &head, &tail)) {
        const ERL_NIF_TERM *outer;
        int outer_arity;
        if (!enif_get_tuple(env, head, &outer_arity, &outer) || outer_arity != 2) {
            free_step_ops(ops, parsed);
            return enif_make_badarg(env);
        }
        int seq_id;
        if (!enif_get_int(env, outer[0], &seq_id) || !erllama_seq_ok(c, seq_id)) {
            free_step_ops(ops, parsed);
            return enif_make_badarg(env);
        }
        ops[parsed].seq_id = seq_id;

        const ERL_NIF_TERM *inner;
        int inner_arity;
        if (!enif_get_tuple(env, outer[1], &inner_arity, &inner) || (inner_arity != 2 && inner_arity != 3)) {
            free_step_ops(ops, parsed);
            return enif_make_badarg(env);
        }
        char tag[16];
        if (!enif_get_atom(env, inner[0], tag, sizeof(tag), ERL_NIF_LATIN1)) {
            free_step_ops(ops, parsed);
            return enif_make_badarg(env);
        }
        if (strcmp(tag, "prefill") == 0) {
            ops[parsed].is_prefill = 1;
            int rc = read_token_list(
                env, inner[1], &ops[parsed].prefill_tokens, &ops[parsed].prefill_n
            );
            if (rc != 1 || ops[parsed].prefill_n <= 0) {
                free_step_ops(ops, parsed + 1);
                return enif_make_badarg(env);
            }
        } else if (strcmp(tag, "decode") != 0 || inner_arity != 2) {
            free_step_ops(ops, parsed);
            return enif_make_badarg(env);
        }
        if (!ops[parsed].is_prefill || inner_arity == 3) {
            erllama_sampler_t *samp;
            if (!enif_get_resource(env, inner[inner_arity - 1], SAMPLER_RT, (void **) &samp) ||
                samp->ctx_res != c) {
                free_step_ops(ops, parsed + 1);
                return enif_make_badarg(env);
            }
            ops[parsed].sampler = samp;
        }
        parsed++;
    }

    if (!erllama_lock_ctx(c)) {
        free_step_ops(ops, n_ops);
        return erllama_error(env, atom_released);
    }

    const struct llama_model *model = erllama_safe_get_model(c->ctx);
    const struct llama_vocab *vocab = model ? erllama_safe_model_get_vocab(model) : NULL;

    /* Pre-sample: read each decode row's next token from the PRIOR
     * tick's logits (still in ctx because we haven't called
     * llama_process yet in this tick). */
    for (unsigned int i = 0; i < n_ops; i++) {
        if (ops[i].is_prefill) continue;
        int seq_id = ops[i].seq_id;
        int32_t li = c->per_seq[seq_id].last_logits_idx;
        if (li == ERLLAMA_LOGITS_LAST) {
            /* Media prefill left logits on the final prompt
             * position; llama addresses it as index -1. */
            li = -1;
        } else if (li < 0) {
            pthread_mutex_unlock(&c->mu);
            free_step_ops(ops, n_ops);
            return erllama_error(env, li == ERLLAMA_LOGITS_STALE ? atom_stale_logits : atom_no_logits);
        }
        ERL_NIF_TERM err = sample_step_row(c, &ops[i], li, vocab);
        if (err) {
            pthread_mutex_unlock(&c->mu);
            free_step_ops(ops, n_ops);
            return erllama_error(env, err);
        }
    }

    /* Compute the total batch token count: each decode row contributes
     * 1, each prefill row contributes its slice length. */
    int64_t total64 = 0;
    for (unsigned int i = 0; i < n_ops; i++) {
        total64 += ops[i].is_prefill ? (int64_t) ops[i].prefill_n : 1;
    }
    if (total64 <= 0 || total64 > INT32_MAX) {
        pthread_mutex_unlock(&c->mu);
        free_step_ops(ops, n_ops);
        return erllama_error(env, atom_batch_overflow);
    }
    /* Also bound by the live ctx's n_batch — overflowing this is what
     * causes the safe_decode error in production today; surface a
     * clean error tuple so callers (a budget-aware scheduler) can
     * shrink and retry. */
    uint32_t n_batch_cap = erllama_safe_n_batch(c->ctx);
    if ((uint32_t) total64 > n_batch_cap) {
        pthread_mutex_unlock(&c->mu);
        free_step_ops(ops, n_ops);
        return erllama_error(env, atom_batch_overflow);
    }
    int32_t total = (int32_t) total64;

    struct erllama_batch batch = erllama_batch_init(total);
    if (!batch.rows) {
        pthread_mutex_unlock(&c->mu);
        free_step_ops(ops, n_ops);
        return erllama_error(env, atom_oom);
    }
    int32_t *last_logits_idx_new = enif_alloc(sizeof(int32_t) * n_ops);
    if (!last_logits_idx_new) {
        erllama_batch_free(batch);
        pthread_mutex_unlock(&c->mu);
        free_step_ops(ops, n_ops);
        return erllama_error(env, atom_oom);
    }

    for (unsigned int i = 0; i < n_ops; i++) {
        int seq_id = ops[i].seq_id;
        int32_t start_pos = c->per_seq[seq_id].next_pos;
        int slice_n = ops[i].is_prefill ? ops[i].prefill_n : 1;
        for (int j = 0; j < slice_n; j++) {
            int32_t row = batch.n_tokens;
            llama_token tok =
                ops[i].is_prefill ? ops[i].prefill_tokens[j] : ops[i].sampled;
            batch.rows[row] = (struct erllama_batch_row) {
                tok,
                start_pos + (llama_pos) j, (llama_seq_id) seq_id, j == slice_n - 1
            };
            if (j == slice_n - 1) {
                last_logits_idx_new[i] = row;
            }
            batch.n_tokens++;
        }
    }

    arm_decode(c);
    int dr = erllama_ctx_decode(env, c, batch);
    if (dr != 0) {
        erllama_batch_free(batch);
        enif_free(last_logits_idx_new);
        c->decode_ready = 0;
        ERL_NIF_TERM why =
            (dr == ERLLAMA_DECODE_EXC_SENTINEL)
                ? atom_exception
                : classify_decode_error(env, c, dr);
        pthread_mutex_unlock(&c->mu);
        free_step_ops(ops, n_ops);
        return erllama_error(env, why);
    }

    /* All rows are in KV even if sampling one of the new rows fails. */
    ERL_NIF_TERM sample_error = 0;
    for (unsigned int i = 0; i < n_ops; i++) {
        int seq_id = ops[i].seq_id;
        int slice_n = ops[i].is_prefill ? ops[i].prefill_n : 1;
        c->per_seq[seq_id].next_pos += slice_n;
        c->per_seq[seq_id].last_logits_idx = last_logits_idx_new[i];
        if (!sample_error && ops[i].is_prefill && ops[i].sampler) {
            sample_error = sample_step_row(c, &ops[i], last_logits_idx_new[i], vocab);
        }
    }
    c->decode_ready = 1;

    erllama_batch_free(batch);
    enif_free(last_logits_idx_new);
    pthread_mutex_unlock(&c->mu);

    if (sample_error) {
        free_step_ops(ops, n_ops);
        return erllama_error(env, sample_error);
    }

    /* Build result list. Plain prefill rows -> `{seq_id, prefilled}`;
     * sampled rows -> `{seq_id, {token, Token, EogFlag}}`, or with
     * logprobs requested `{seq_id, {token, Token, EogFlag,
     * {SampledLp, [{Id, Lp}, ...]}}}`. */
    ERL_NIF_TERM atom_prefilled = enif_make_atom(env, "prefilled");
    ERL_NIF_TERM atom_token     = enif_make_atom(env, "token");
    ERL_NIF_TERM *results = enif_alloc(sizeof(ERL_NIF_TERM) * n_ops);
    if (!results) {
        free_step_ops(ops, n_ops);
        return erllama_error(env, atom_oom);
    }
    for (unsigned int i = 0; i < n_ops; i++) {
        ERL_NIF_TERM payload;
        if (!ops[i].sampler) {
            payload = atom_prefilled;
        } else if (ops[i].lp_count > 0) {
            ERL_NIF_TERM top = enif_make_list(env, 0);
            for (int32_t j = ops[i].lp_count - 1; j >= 0; j--) {
                ERL_NIF_TERM pair = enif_make_tuple2(env,
                    enif_make_int(env, ops[i].lp_ids[j]),
                    enif_make_double(env, (double) ops[i].lp_vals[j]));
                top = enif_make_list_cell(env, pair, top);
            }
            ERL_NIF_TERM lp = enif_make_tuple2(env,
                enif_make_double(env, (double) ops[i].sampled_lp),
                top);
            payload = enif_make_tuple4(env,
                atom_token,
                enif_make_int(env, ops[i].sampled),
                enif_make_int(env, ops[i].eog ? 1 : 0),
                lp);
        } else {
            payload = enif_make_tuple3(env,
                atom_token,
                enif_make_int(env, ops[i].sampled),
                enif_make_int(env, ops[i].eog ? 1 : 0));
        }
        results[i] = enif_make_tuple2(env,
            enif_make_int(env, ops[i].seq_id),
            payload);
    }
    ERL_NIF_TERM result_list = enif_make_list_from_array(env, results, n_ops);
    enif_free(results);
    free_step_ops(ops, n_ops);
    return enif_make_tuple2(env, atom_ok, result_list);
}

ERL_NIF_TERM nif_prefill(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    (void) argc;
    erllama_context_t *c;
    if (!enif_get_resource(env, argv[0], CTX_RT, (void **) &c)) {
        return enif_make_badarg(env);
    }
    llama_token *tokens = NULL;
    int32_t n = 0;
    int rc = read_token_list(env, argv[1], &tokens, &n);
    if (rc != 1) return token_list_error(env, rc);
    if (n == 0) {
        if (tokens) enif_free(tokens);
        return atom_ok;
    }
    if (!erllama_lock_ctx(c)) {
        enif_free(tokens);
        return erllama_error(env, atom_released);
    }
    /* Validate token IDs against the model vocab before handing them
     * to llama_process; fail closed when the vocab lookup gave no
     * usable size (see erllama_first_oob_token). */
    int32_t n_vocab = 0;
    erllama_ctx_vocab(c, &n_vocab);
    if (n_vocab <= 0) {
        pthread_mutex_unlock(&c->mu);
        enif_free(tokens);
        return erllama_error(env, atom_exception);
    }
    if (erllama_first_oob_token(tokens, n, n_vocab) >= 0) {
        pthread_mutex_unlock(&c->mu);
        enif_free(tokens);
        return erllama_error(env, atom_invalid_token);
    }
    /* Bounds-check against the live context. llama_process dereferences
     * past the KV slab when n_tokens >= n_ctx, and is undefined when
     * n_tokens > n_batch -- both produce SIGSEGV under real load. */
    uint32_t n_ctx = erllama_safe_n_ctx(c->ctx);
    uint32_t n_batch = erllama_safe_n_batch(c->ctx);
    if (n_ctx == 0 || n_batch == 0) {
        pthread_mutex_unlock(&c->mu);
        enif_free(tokens);
        return erllama_error(env, atom_exception);
    }
    if ((uint32_t) n >= n_ctx) {
        pthread_mutex_unlock(&c->mu);
        enif_free(tokens);
        return erllama_error(env, atom_context_overflow);
    }
    if ((uint32_t) n > n_batch) {
        pthread_mutex_unlock(&c->mu);
        enif_free(tokens);
        return erllama_error(env, atom_batch_overflow);
    }
    struct erllama_batch batch = erllama_safe_batch_seq0(c->ctx, tokens, n, false);
    if (!batch.rows) {
        pthread_mutex_unlock(&c->mu);
        enif_free(tokens);
        return erllama_error(env, atom_oom);
    }
    arm_decode(c);
    int32_t end = batch.rows[n - 1].pos + 1;
    int dr = erllama_ctx_decode(env, c, batch);
    erllama_batch_free(batch);
    if (dr == 0) {
        /* Sequence 0 as step/2 sees it: its next position and its row. */
        c->decode_ready = 1;
        c->per_seq[0].next_pos = end;
        c->per_seq[0].last_logits_idx = ERLLAMA_LOGITS_LAST;
    } else {
        if (dr != 1) {
            c->decode_ready = 0;
        }
        c->per_seq[0].last_logits_idx = -1;
    }
    pthread_mutex_unlock(&c->mu);
    enif_free(tokens);
    if (dr == ERLLAMA_DECODE_EXC_SENTINEL) {
        return erllama_error(env, atom_exception);
    }
    if (dr != 0) {
        return erllama_error(env, enif_make_int(env, dr));
    }
    return atom_ok;
}

ERL_NIF_TERM nif_decode_one(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    (void) argc;
    erllama_context_t *c;
    if (!enif_get_resource(env, argv[0], CTX_RT, (void **) &c)) {
        return enif_make_badarg(env);
    }
    if (!erllama_lock_ctx(c)) {
        return erllama_error(env, atom_released);
    }
    /* `llama_sampler_sample` -> `llama_get_logits_ith` aborts via
     * GGML_ASSERT(logits != nullptr) when no decode has produced
     * sample-able logits yet. We can't catch that abort, so we refuse
     * to call sampler_sample unless the last successful op was a
     * decode (set by nif_prefill / by ourselves below). kv_unpack and
     * kv_seq_rm clear the flag; the model layer must re-prefill the
     * last token before sampling. */
    /* Sequence 0's own row: another sequence's decode, or an embedding,
     * replaced it (stale_logits). */
    int32_t li = c->per_seq[0].last_logits_idx;
    if (!c->decode_ready || li == -1 || li == ERLLAMA_LOGITS_STALE) {
        pthread_mutex_unlock(&c->mu);
        return erllama_error(env, li == ERLLAMA_LOGITS_STALE ? atom_stale_logits : atom_no_logits);
    }

    /* Lazy-init the sampler chain on first use as a greedy fallback,
     * matching the behaviour callers got before configure_sampler/2
     * existed. The model layer should normally call configure_sampler
     * once per request before the first decode; this fallback keeps
     * the cache-only and stub-backed call sites working without
     * touching them. */
    if (!c->smpl) {
        struct llama_sampler *fallback = build_default_greedy_chain();
        if (!fallback) {
            pthread_mutex_unlock(&c->mu);
            return erllama_error(env, atom_oom);
        }
        c->smpl = fallback;
    }

    /* llama_sampler_sample calls llama_sampler_accept on the chain
     * internally; the chain stays cached, so accept lands on the
     * cached object. */
    llama_token tok = erllama_safe_sampler_sample(c->smpl, c->ctx, li == ERLLAMA_LOGITS_LAST ? -1 : li);
    if (tok < 0) {
        pthread_mutex_unlock(&c->mu);
        return erllama_error(env, atom_exception);
    }

    const struct llama_model *model = erllama_safe_get_model(c->ctx);
    const struct llama_vocab *vocab =
        model ? erllama_safe_model_get_vocab(model) : NULL;
    int eog = vocab ? erllama_safe_vocab_is_eog(vocab, tok) : 0;

    llama_token tok_buf = tok;
    struct erllama_batch batch = erllama_safe_batch_seq0(c->ctx, &tok_buf, 1, false);
    if (!batch.rows) {
        pthread_mutex_unlock(&c->mu);
        return erllama_error(env, atom_oom);
    }
    arm_decode(c);
    int32_t end = batch.rows[0].pos + 1;
    int rc = erllama_ctx_decode(env, c, batch);
    erllama_batch_free(batch);
    c->decode_ready = rc == 0;
    c->per_seq[0].last_logits_idx = rc == 0 ? ERLLAMA_LOGITS_LAST : -1;
    if (rc == 0) {
        c->per_seq[0].next_pos = end;
    }
    ERL_NIF_TERM why = atom_ok;
    if (rc != 0) {
        why = (rc == ERLLAMA_DECODE_EXC_SENTINEL) ? atom_exception
                                                  : classify_decode_error(env, c, rc);
    }
    pthread_mutex_unlock(&c->mu);
    if (rc != 0) {
        return erllama_error(env, why);
    }
    ERL_NIF_TERM tag = eog ? enif_make_atom(env, "eog") : atom_ok;
    return enif_make_tuple2(env, tag, enif_make_int(env, tok));
}

/* =========================================================================
 * Embeddings
 * =========================================================================
 *
 * Decodes a token list with the embeddings flag flipped on, then
 * reads the per-sequence pooled vector via llama_get_embeddings_seq.
 * Falls back to llama_get_embeddings (last-token) for models whose
 * pooling_type is NONE. Any context can embed: the flag is turned on
 * for the call and embed_done restores the context's own setting.
 * Sequence 0 must be empty (no generation, no pinned session), or the
 * call returns busy.
 */
/* After an embedding decode: its cells leave sequence 0, the context's
 * own embeddings setting comes back, and no sequence can sample until
 * it decodes again (the embedding decode replaced every row). */
static void embed_done(erllama_context_t *c) {
    (void) erllama_safe_memory_seq_rm(c->ctx, 0, 0, -1);
    (void) erllama_safe_set_embeddings(c->ctx, c->embeddings != 0);
    c->per_seq[0].next_pos = 0;
    erllama_ctx_rows_replaced(c, -1);
    c->per_seq[0].last_logits_idx = -1;
    c->decode_ready = 0;
}

ERL_NIF_TERM nif_embed(ErlNifEnv *env, int argc,
                              const ERL_NIF_TERM argv[]) {
    (void) argc;
    erllama_context_t *c;
    if (!enif_get_resource(env, argv[0], CTX_RT, (void **) &c)) {
        return enif_make_badarg(env);
    }
    /* A split model's KV, embeddings and speculative or media decodes
     * are not kept in step across its ranks yet. */
    if (ERLLAMA_IS_TP(c)) {
        return erllama_error(env, atom_not_supported);
    }
    llama_token *tokens = NULL;
    int32_t n = 0;
    int rc = read_token_list(env, argv[1], &tokens, &n);
    if (rc != 1) return token_list_error(env, rc);
    if (n == 0) {
        if (tokens) enif_free(tokens);
        return erllama_error(env, atom_invalid_token);
    }

    if (!erllama_lock_ctx(c)) {
        enif_free(tokens);
        return erllama_error(env, atom_released);
    }
    int32_t n_vocab = 0;
    erllama_ctx_vocab(c, &n_vocab);
    if (n_vocab <= 0) {
        pthread_mutex_unlock(&c->mu);
        enif_free(tokens);
        return erllama_error(env, atom_exception);
    }
    if (erllama_first_oob_token(tokens, n, n_vocab) >= 0) {
        pthread_mutex_unlock(&c->mu);
        enif_free(tokens);
        return erllama_error(env, atom_invalid_token);
    }
    int32_t n_embd = erllama_safe_n_embd(erllama_safe_get_model(c->ctx));
    if (n_embd <= 0) {
        pthread_mutex_unlock(&c->mu);
        enif_free(tokens);
        return erllama_error(env, atom_embed_failed);
    }
    /* Bounds-check before touching context state. Same SIGSEGV path
     * as nif_prefill: llama_process walks past the KV slab when
     * n_tokens >= n_ctx, undefined when n_tokens > n_batch. */
    uint32_t n_ctx = erllama_safe_n_ctx(c->ctx);
    uint32_t n_batch = erllama_safe_n_batch(c->ctx);
    if (n_ctx == 0 || n_batch == 0) {
        pthread_mutex_unlock(&c->mu);
        enif_free(tokens);
        return erllama_error(env, atom_exception);
    }
    if ((uint32_t) n >= n_ctx) {
        pthread_mutex_unlock(&c->mu);
        enif_free(tokens);
        return erllama_error(env, atom_context_overflow);
    }
    if ((uint32_t) n > n_batch) {
        pthread_mutex_unlock(&c->mu);
        enif_free(tokens);
        return erllama_error(env, atom_batch_overflow);
    }

    /* The prompt is embedded on sequence 0 from position 0, alone: cells
     * already there (a generation, a pinned session) would be part of
     * it, and it would overwrite them. */
    long held = erllama_safe_memory_seq_pos_max(c->ctx, 0);
    if (held != -1) {
        pthread_mutex_unlock(&c->mu);
        enif_free(tokens);
        return erllama_error(env, held == -2 ? atom_exception : atom_busy);
    }
    if (erllama_safe_set_embeddings(c->ctx, true) != 0) {
        pthread_mutex_unlock(&c->mu);
        enif_free(tokens);
        return erllama_error(env, atom_exception);
    }

    struct erllama_batch batch = erllama_safe_batch_seq0(c->ctx, tokens, n, true);
    if (!batch.rows) {
        embed_done(c);
        pthread_mutex_unlock(&c->mu);
        enif_free(tokens);
        return erllama_error(env, atom_oom);
    }
    arm_decode(c);
    int dr = erllama_safe_decode(c->ctx, batch);
    erllama_batch_free(batch);
    if (dr != 0) {
        ERL_NIF_TERM why = dr == ERLLAMA_DECODE_EXC_SENTINEL ? atom_exception : classify_decode_error(env, c, dr);
        embed_done(c);
        pthread_mutex_unlock(&c->mu);
        enif_free(tokens);
        return erllama_error(env, why);
    }

    /* Try the pooled vector first; fall back to last-token. Copy the
     * floats out of the context-owned buffer before embed_done. */
    float *embd = erllama_safe_get_embeddings_seq(c->ctx, 0);
    if (!embd) {
        embd = erllama_safe_get_embeddings(c->ctx);
    }
    double *vec = embd ? enif_alloc(sizeof(double) * (size_t) n_embd) : NULL;
    if (vec) {
        for (int32_t i = 0; i < n_embd; i++) vec[i] = (double) embd[i];
    }
    embed_done(c);
    pthread_mutex_unlock(&c->mu);
    enif_free(tokens);
    if (!embd) {
        return erllama_error(env, atom_embed_failed);
    }
    if (!vec) {
        return erllama_error(env, atom_oom);
    }

    ERL_NIF_TERM list = enif_make_list(env, 0);
    for (int32_t i = n_embd - 1; i >= 0; i--) {
        list = enif_make_list_cell(env, enif_make_double(env, vec[i]), list);
    }
    enif_free(vec);
    return enif_make_tuple2(env, atom_ok, list);
}

/* =========================================================================
 * Speculative-decoding forward + per-position argmax
 *
 * nif_forward_with_argmax is the per-position argmax primitive used
 * by erllama:verify/4. Builds a custom batch with logits[i]=1 on
 * every position so llama_get_logits_ith(c, i) is valid for every
 * i, decodes, and returns the argmax token at each position.
 *
 * Sampler state is intentionally bypassed: we go straight through
 * llama_get_logits_ith and a manual argmax loop, so the cached
 * c->smpl chain (and any seeded RNG state on it) is untouched.
 *
 * The caller (the model gen_statem's verify handler) is responsible
 * for snapshot+restore around this call: the KV cache is mutated
 * with the new tokens at positions [start_pos, start_pos+n) on
 * seq_id=0, and the per-context logits buffer reflects the end of
 * the supplied batch on return. Pre-call snapshot of (KvLen,
 * decode_ready, last token) and post-call kv_seq_rm + re-prefill
 * brings the context back to its pre-call observable state.
 * ========================================================================= */
ERL_NIF_TERM nif_forward_with_argmax(ErlNifEnv *env, int argc,
                                            const ERL_NIF_TERM argv[]) {
    (void) argc;
    erllama_context_t *c;
    if (!enif_get_resource(env, argv[0], CTX_RT, (void **) &c)) {
        return enif_make_badarg(env);
    }
    /* A split model's KV, embeddings and speculative or media decodes
     * are not kept in step across its ranks yet. */
    if (ERLLAMA_IS_TP(c)) {
        return erllama_error(env, atom_not_supported);
    }
    llama_token *tokens = NULL;
    int32_t n = 0;
    int rc = read_token_list(env, argv[1], &tokens, &n);
    if (rc != 1) return token_list_error(env, rc);
    if (n == 0) {
        if (tokens) enif_free(tokens);
        return enif_make_tuple2(env, atom_ok, enif_make_list(env, 0));
    }

    if (!erllama_lock_ctx(c)) {
        enif_free(tokens);
        return erllama_error(env, atom_released);
    }
    int32_t n_vocab = 0;
    const struct llama_vocab *vocab = erllama_ctx_vocab(c, &n_vocab);
    if (n_vocab <= 0) {
        pthread_mutex_unlock(&c->mu);
        enif_free(tokens);
        return erllama_error(env, atom_exception);
    }
    if (erllama_first_oob_token(tokens, n, n_vocab) >= 0) {
        pthread_mutex_unlock(&c->mu);
        enif_free(tokens);
        return erllama_error(env, atom_invalid_token);
    }
    uint32_t n_ctx = erllama_safe_n_ctx(c->ctx);
    uint32_t n_batch = erllama_safe_n_batch(c->ctx);
    if (n_ctx == 0 || n_batch == 0) {
        pthread_mutex_unlock(&c->mu);
        enif_free(tokens);
        return erllama_error(env, atom_exception);
    }
    if ((uint32_t) n >= n_ctx) {
        pthread_mutex_unlock(&c->mu);
        enif_free(tokens);
        return erllama_error(env, atom_context_overflow);
    }
    if ((uint32_t) n > n_batch) {
        pthread_mutex_unlock(&c->mu);
        enif_free(tokens);
        return erllama_error(env, atom_batch_overflow);
    }
    long pos_max = erllama_safe_memory_seq_pos_max(c->ctx, 0);
    if (pos_max == -2) {
        pthread_mutex_unlock(&c->mu);
        enif_free(tokens);
        return erllama_error(env, atom_exception);
    }
    long start_pos = (pos_max < 0) ? 0 : (pos_max + 1);

    int32_t *out = enif_alloc(sizeof(int32_t) * (size_t) n);
    if (!out) {
        pthread_mutex_unlock(&c->mu);
        enif_free(tokens);
        return erllama_error(env, atom_oom);
    }
    int frc = erllama_safe_forward_with_argmax(
        c->ctx, tokens, n, n_vocab, start_pos, out
    );
    erllama_ctx_rows_replaced(c, frc == 0 ? 0 : -1);
    if (frc == 0) {
        c->decode_ready = 1;
        c->per_seq[0].next_pos = (int32_t) (start_pos + n);
    } else {
        c->decode_ready = 0;
        c->per_seq[0].last_logits_idx = -1;
    }
    pthread_mutex_unlock(&c->mu);
    enif_free(tokens);
    if (frc != 0) {
        enif_free(out);
        ERL_NIF_TERM why = (frc == -2) ? atom_oom :
                           (frc == -3) ? atom_exception :
                           atom_decode_failed;
        return erllama_error(env, why);
    }

    /* EOG mapping happens here so the Erlang side gets a uniform
     * `[non_neg_integer() | eos]` shape, no extra NIF round-trips
     * for vocab_is_eog. */
    ERL_NIF_TERM list = enif_make_list(env, 0);
    for (int32_t i = n - 1; i >= 0; i--) {
        ERL_NIF_TERM tok_term;
        if (erllama_safe_vocab_is_eog(vocab, out[i])) {
            tok_term = atom_eos;
        } else {
            tok_term = enif_make_int(env, out[i]);
        }
        list = enif_make_list_cell(env, tok_term, list);
    }
    enif_free(out);
    return enif_make_tuple2(env, atom_ok, list);
}

/* =========================================================================
 * nif_spec_step: speculative verify tick (ngram drafts)
 *
 *   nif_spec_step(CtxRef, SamplerRef, SeqId, [DraftTok])
 *     -> {ok, {spec, [CommittedTok], Eog :: 0 | 1, NAcc}}
 *      | {error, atom()}
 *
 * One speculative tick for a single sequence: sample the next token
 * from the prior tick's logits; when it matches the first drafted
 * token, decode the whole draft in one batch with logits on every
 * row, verify each subsequent draft token by sampling at the
 * previous row, roll rejected cells back, and decode the correction
 * (or bonus) token so the returned tokens are all committed to KV.
 *
 * Chain-state exactness: every llama_sampler_sample call's token is
 * committed and every committed token comes from exactly one sample
 * call, in commit order - so grammar, penalties, DRY, and seeded RNG
 * state end identical to sequential decoding, for temperature 0 and
 * for temperature > 0 with a seed.
 *
 * NAcc counts the matched DRAFT tokens (the correction/bonus token
 * is excluded); the Erlang side feeds it back to spec_accept.
 *
 * The caller must be the sole active request on the context: the
 * per-op decodes invalidate every other sequence's last_logits_idx
 * implicitly (the logits buffer belongs to the last llama_process).
 * The scheduler only issues spec ticks when exactly one request is
 * active.
 * ========================================================================= */

/* Decode a single token at `pos` on `seq_id` with logits enabled.
 * Returns 0, or the raw decode rc / ERLLAMA_DECODE_EXC_SENTINEL.
 * Caller holds c->mu. */
static int spec_decode_single(erllama_context_t *c, llama_token tok,
                              int32_t pos, int seq_id) {
    struct erllama_batch_row row = {tok, pos, (llama_seq_id) seq_id, true};
    struct erllama_batch b = {1, &row};
    arm_decode(c);
    int rc = erllama_safe_decode(c->ctx, b);
    if (rc == 0) {
        erllama_ctx_stale_other_rows(c, &b);
    }
    return rc;
}

/* Fail the op after KV/logits state may already be torn: force a
 * clean re-prefill before any further sampling on this context. */
static ERL_NIF_TERM spec_fail(ErlNifEnv *env, erllama_context_t *c,
                              int seq_id, ERL_NIF_TERM why) {
    c->decode_ready = 0;
    erllama_ctx_rows_replaced(c, -1);
    c->per_seq[seq_id].last_logits_idx = -1;
    pthread_mutex_unlock(&c->mu);
    return erllama_error(env, why);
}

ERL_NIF_TERM nif_spec_step(ErlNifEnv *env, int argc,
                           const ERL_NIF_TERM argv[]) {
    (void) argc;
    erllama_context_t *c;
    if (!enif_get_resource(env, argv[0], CTX_RT, (void **) &c)) {
        return enif_make_badarg(env);
    }
    /* A split model's KV, embeddings and speculative or media decodes
     * are not kept in step across its ranks yet. */
    if (ERLLAMA_IS_TP(c)) {
        return erllama_error(env, atom_not_supported);
    }
    erllama_sampler_t *s;
    if (!enif_get_resource(env, argv[1], SAMPLER_RT, (void **) &s)) {
        return enif_make_badarg(env);
    }
    int seq_id;
    if (!enif_get_int(env, argv[2], &seq_id) || !erllama_seq_ok(c, seq_id)) {
        return enif_make_badarg(env);
    }
    llama_token *draft = NULL;
    int32_t m = 0;
    int rc = read_token_list(env, argv[3], &draft, &m);
    if (rc != 1) return token_list_error(env, rc);
    if (m < 1) {
        if (draft) enif_free(draft);
        return enif_make_badarg(env);
    }

    if (!erllama_lock_ctx(c)) {
        enif_free(draft);
        return erllama_error(env, atom_released);
    }
    int32_t li = c->per_seq[seq_id].last_logits_idx;
    /* The seq's own row, as nif_step checks: another request finishing
     * (its seq removed) clears the context's decode_ready but leaves
     * this row in place. */
    if (li < 0) {
        pthread_mutex_unlock(&c->mu);
        enif_free(draft);
        return erllama_error(env, li == ERLLAMA_LOGITS_STALE ? atom_stale_logits : atom_no_logits);
    }
    int32_t n_vocab = 0;
    const struct llama_vocab *vocab = erllama_ctx_vocab(c, &n_vocab);
    if (!vocab || n_vocab <= 0) {
        pthread_mutex_unlock(&c->mu);
        enif_free(draft);
        return erllama_error(env, atom_exception);
    }
    if (erllama_first_oob_token(draft, m, n_vocab) >= 0) {
        pthread_mutex_unlock(&c->mu);
        enif_free(draft);
        return erllama_error(env, atom_invalid_token);
    }
    uint32_t n_batch_cap = erllama_safe_n_batch(c->ctx);
    if (n_batch_cap == 0 || (uint32_t) m > n_batch_cap) {
        pthread_mutex_unlock(&c->mu);
        enif_free(draft);
        return erllama_error(env, atom_batch_overflow);
    }

    pthread_mutex_lock(&s->mu);
    if (!s->chain) {
        pthread_mutex_unlock(&s->mu);
        pthread_mutex_unlock(&c->mu);
        enif_free(draft);
        return erllama_error(env, atom_released);
    }
    if (s->ctx_res != c || s->n_probs > 0) {
        pthread_mutex_unlock(&s->mu);
        pthread_mutex_unlock(&c->mu);
        enif_free(draft);
        return enif_make_badarg(env);
    }

    int32_t next_pos = c->per_seq[seq_id].next_pos;

    /* Sample the next token from the prior tick's logits (this is
     * the same sample a plain decode op would take). */
    llama_token s0 = erllama_safe_sampler_sample(s->chain, c->ctx, li);
    if (s0 < 0) {
        pthread_mutex_unlock(&s->mu);
        enif_free(draft);
        return spec_fail(env, c, seq_id, atom_exception);
    }
    int eog0 = erllama_safe_vocab_is_eog(vocab, s0);

    /* committed[] holds every token this op returns; all of them are
     * in KV by the time we return. */
    llama_token *committed =
        enif_alloc(sizeof(llama_token) * ((size_t) m + 1));
    if (!committed) {
        pthread_mutex_unlock(&s->mu);
        pthread_mutex_unlock(&c->mu);
        enif_free(draft);
        return erllama_error(env, atom_oom);
    }
    int32_t n_committed = 0;
    int32_t n_acc = 0;
    int eog_flag = 0;

    if (s0 != draft[0] || eog0) {
        /* Draft miss (or immediate EOG): behave exactly like a plain
         * decode op - commit s0 alone. A matching EOG still counts
         * as an accepted draft token for the stats. */
        int dr = spec_decode_single(c, s0, next_pos, seq_id);
        pthread_mutex_unlock(&s->mu);
        if (dr != 0) {
            ERL_NIF_TERM why = (dr == ERLLAMA_DECODE_EXC_SENTINEL)
                                   ? atom_exception
                                   : classify_decode_error(env, c, dr);
            enif_free(draft);
            enif_free(committed);
            return spec_fail(env, c, seq_id, why);
        }
        committed[0] = s0;
        n_committed = 1;
        n_acc = (s0 == draft[0]) ? 1 : 0;
        eog_flag = eog0;
        c->per_seq[seq_id].next_pos = next_pos + 1;
        c->per_seq[seq_id].last_logits_idx = 0;
        c->decode_ready = 1;
    } else {
        /* Draft hit: decode all m draft rows in one batch, logits on
         * every row so each position can be verified by sampling. */
        struct erllama_batch batch = erllama_batch_init(m);
        if (!batch.rows) {
            pthread_mutex_unlock(&s->mu);
            pthread_mutex_unlock(&c->mu);
            enif_free(draft);
            enif_free(committed);
            return erllama_error(env, atom_oom);
        }
        for (int32_t j = 0; j < m; j++) {
            batch.rows[j] = (struct erllama_batch_row) {draft[j], next_pos + j, (llama_seq_id) seq_id, true};
        }
        batch.n_tokens = m;
        arm_decode(c);
        int dr = erllama_safe_decode(c->ctx, batch);
        if (dr == 0) {
            erllama_ctx_stale_other_rows(c, &batch);
        }
        erllama_batch_free(batch);
        if (dr != 0) {
            ERL_NIF_TERM why = (dr == ERLLAMA_DECODE_EXC_SENTINEL)
                                   ? atom_exception
                                   : classify_decode_error(env, c, dr);
            pthread_mutex_unlock(&s->mu);
            enif_free(draft);
            enif_free(committed);
            return spec_fail(env, c, seq_id, why);
        }

        /* Verify rows 1..m-1. All sampling happens before any
         * seq_rm; the sampled tokens ARE the committed sequence, so
         * the chain state stays exact. */
        committed[0] = draft[0];
        n_committed = 1;
        n_acc = 1;
        llama_token correction = -1;
        int correction_eog = 0;
        int32_t mismatch_at = -1;
        int32_t eog_at = -1;
        for (int32_t i = 1; i < m; i++) {
            llama_token si =
                erllama_safe_sampler_sample(s->chain, c->ctx, i - 1);
            if (si < 0) {
                pthread_mutex_unlock(&s->mu);
                enif_free(draft);
                enif_free(committed);
                return spec_fail(env, c, seq_id, atom_exception);
            }
            if (si != draft[i]) {
                mismatch_at = i;
                correction = si;
                correction_eog = erllama_safe_vocab_is_eog(vocab, si);
                break;
            }
            committed[n_committed++] = draft[i];
            n_acc++;
            if (erllama_safe_vocab_is_eog(vocab, draft[i])) {
                eog_at = i;
                break;
            }
        }

        if (eog_at >= 0) {
            /* Accepted EOG mid-draft: it is already in KV; drop the
             * rows past it, no correction decode. The logits of the
             * big decode stay valid (they belong to the decode, not
             * the KV), and the request is finishing anyway. */
            if (eog_at + 1 < m) {
                int rrc = erllama_safe_memory_seq_rm(
                    c->ctx, seq_id, next_pos + eog_at + 1, -1);
                if (rrc != 0) {
                    pthread_mutex_unlock(&s->mu);
                    enif_free(draft);
                    enif_free(committed);
                    return spec_fail(env, c, seq_id, atom_decode_failed);
                }
            }
            eog_flag = 1;
            c->per_seq[seq_id].next_pos = next_pos + eog_at + 1;
            c->per_seq[seq_id].last_logits_idx = eog_at;
            c->decode_ready = 1;
        } else {
            /* Mismatch: the sampled token at the first divergent
             * position is the correct next token. All matched: the
             * sample at the last row is the bonus token. Either way
             * it is not yet in KV - roll back rejects, then decode
             * it so the invariant (returned => committed) holds. */
            llama_token tail_tok;
            int32_t tail_pos;
            if (mismatch_at >= 0) {
                int rrc = erllama_safe_memory_seq_rm(
                    c->ctx, seq_id, next_pos + mismatch_at, -1);
                if (rrc != 0) {
                    pthread_mutex_unlock(&s->mu);
                    enif_free(draft);
                    enif_free(committed);
                    return spec_fail(env, c, seq_id, atom_decode_failed);
                }
                tail_tok = correction;
                tail_pos = next_pos + mismatch_at;
                eog_flag = correction_eog;
            } else {
                llama_token bonus =
                    erllama_safe_sampler_sample(s->chain, c->ctx, m - 1);
                if (bonus < 0) {
                    pthread_mutex_unlock(&s->mu);
                    enif_free(draft);
                    enif_free(committed);
                    return spec_fail(env, c, seq_id, atom_exception);
                }
                tail_tok = bonus;
                tail_pos = next_pos + m;
                eog_flag = erllama_safe_vocab_is_eog(vocab, bonus);
            }
            int dr2 = spec_decode_single(c, tail_tok, tail_pos, seq_id);
            if (dr2 != 0) {
                ERL_NIF_TERM why = (dr2 == ERLLAMA_DECODE_EXC_SENTINEL)
                                       ? atom_exception
                                       : classify_decode_error(env, c, dr2);
                pthread_mutex_unlock(&s->mu);
                enif_free(draft);
                enif_free(committed);
                return spec_fail(env, c, seq_id, why);
            }
            committed[n_committed++] = tail_tok;
            c->per_seq[seq_id].next_pos = tail_pos + 1;
            c->per_seq[seq_id].last_logits_idx = 0;
            c->decode_ready = 1;
        }
        pthread_mutex_unlock(&s->mu);
    }
    pthread_mutex_unlock(&c->mu);
    enif_free(draft);

    ERL_NIF_TERM list = enif_make_list(env, 0);
    for (int32_t i = n_committed - 1; i >= 0; i--) {
        list = enif_make_list_cell(env, enif_make_int(env, committed[i]),
                                   list);
    }
    enif_free(committed);
    ERL_NIF_TERM payload = enif_make_tuple4(
        env, enif_make_atom(env, "spec"), list,
        enif_make_int(env, eog_flag), enif_make_int(env, n_acc));
    return enif_make_tuple2(env, atom_ok, payload);
}

/* =========================================================================
 * nif_media_prefill: whole-prompt multimodal prefill (libmtmd)
 *
 *   nif_media_prefill(CtxRef, MtmdRef, PromptBin,
 *                     [{image | audio, Bytes}], SeqId, AddSpecial)
 *     -> {ok, NTokens, NPos} | {error, atom()}
 *
 * Evaluates the whole rendered prompt (text plus one <__media__>
 * marker per media item) into the sequence in one call: libmtmd
 * decodes the media, tokenizes into chunks, and runs a llama_process
 * per chunk with logits on the final position. NPos is the number
 * of KV positions consumed (on M-RoPE models this differs from
 * NTokens). On success the seq is decode-ready and the next
 * nif_step decode samples from the final prompt position (the
 * ERLLAMA_LOGITS_LAST sentinel).
 *
 * The per-step decode deadline is disabled for the duration (the
 * eval spans several internal decodes); explicit request_abort
 * still interrupts every one of them through the abort callback.
 * mtmd evaluation is not thread-safe; both the context lock and the
 * projector lock are held (ctx first, then projector).
 * ========================================================================= */
#include "erllama_mtmd_nif.h"

ERL_NIF_TERM nif_media_prefill(ErlNifEnv *env, int argc,
                               const ERL_NIF_TERM argv[]) {
    (void) argc;
    erllama_context_t *c;
    if (!enif_get_resource(env, argv[0], CTX_RT, (void **) &c)) {
        return enif_make_badarg(env);
    }
    /* A split model's KV, embeddings and speculative or media decodes
     * are not kept in step across its ranks yet. */
    if (ERLLAMA_IS_TP(c)) {
        return erllama_error(env, atom_not_supported);
    }
    void *mres;
    if (!enif_get_resource(env, argv[1], ERLLAMA_MTMD_RT, &mres)) {
        return enif_make_badarg(env);
    }
    ErlNifBinary prompt;
    if (!enif_inspect_iolist_as_binary(env, argv[2], &prompt)) {
        return enif_make_badarg(env);
    }
    /* NOLINTNEXTLINE(bugprone-implicit-widening-of-multiplication-result) */
    if (prompt.size > (size_t) ERLLAMA_MAX_TOKEN_TEXT) {
        return erllama_error(env, atom_too_large);
    }
    unsigned int n_items;
    if (!enif_get_list_length(env, argv[3], &n_items) || n_items > 64) {
        return enif_make_badarg(env);
    }
    erllama_media_item_t items[64];
    {
        ERL_NIF_TERM head;
        ERL_NIF_TERM tail = argv[3];
        unsigned int i = 0;
        while (enif_get_list_cell(env, tail, &head, &tail)) {
            const ERL_NIF_TERM *pair;
            int arity;
            ErlNifBinary bytes;
            if (!enif_get_tuple(env, head, &arity, &pair) || arity != 2 ||
                !enif_inspect_binary(env, pair[1], &bytes) ||
                bytes.size == 0) {
                return enif_make_badarg(env);
            }
            if (enif_compare(pair[0], enif_make_atom(env, "audio")) == 0) {
                items[i].is_audio = 1;
            } else if (enif_compare(pair[0],
                                    enif_make_atom(env, "image")) == 0) {
                items[i].is_audio = 0;
            } else {
                return enif_make_badarg(env);
            }
            items[i].data = bytes.data;
            items[i].len = bytes.size;
            i++;
        }
    }
    int seq_id;
    if (!enif_get_int(env, argv[4], &seq_id) || !erllama_seq_ok(c, seq_id)) {
        return enif_make_badarg(env);
    }
    int add_special = 1;
    {
        int b;
        if (get_map_bool(env, argv[5], "add_special", &b)) add_special = b;
    }

    if (!erllama_lock_ctx(c)) {
        return erllama_error(env, atom_released);
    }
    if (!erllama_mtmd_lock_live(mres)) {
        pthread_mutex_unlock(&c->mu);
        return erllama_error(env, atom_released);
    }
    uint32_t n_batch = erllama_safe_n_batch(c->ctx);
    if (n_batch == 0) {
        erllama_mtmd_unlock(mres);
        pthread_mutex_unlock(&c->mu);
        return erllama_error(env, atom_exception);
    }
    int32_t n_past = c->per_seq[seq_id].next_pos;

    /* Multi-decode call: clear any stale abort and DISABLE the
     * per-step deadline (a single budget cannot bound the whole
     * eval); request_abort remains the interrupt path. */
    atomic_store_explicit(&c->abort_flag, 0, memory_order_relaxed);
    atomic_store_explicit(&c->decode_deadline_ns, 0, memory_order_relaxed);

    int32_t n_tokens = 0;
    int32_t new_n_past = n_past;
    int rc = erllama_mtmd_prefill_run(
        mres, c->ctx, (const char *) prompt.data, prompt.size, items,
        n_items, add_special, seq_id, (int32_t) n_batch, n_past,
        &n_tokens, &new_n_past);
    erllama_mtmd_unlock(mres);

    if (rc != 0) {
        int aborted =
            atomic_load_explicit(&c->abort_flag, memory_order_relaxed);
        c->decode_ready = 0;
        /* Earlier chunks may already have replaced every row. */
        erllama_ctx_rows_replaced(c, -1);
        c->per_seq[seq_id].last_logits_idx = -1;
        pthread_mutex_unlock(&c->mu);
        ERL_NIF_TERM why;
        switch (rc) {
            case -1: why = enif_make_atom(env, "media_decode_failed"); break;
            case -2: why = enif_make_atom(env, "marker_mismatch"); break;
            case -3:
                why = enif_make_atom(env, "media_preprocess_failed");
                break;
            case -4:
                why = aborted ? atom_decode_aborted : atom_decode_failed;
                break;
            case -6: why = atom_context_overflow; break;
            case -7: why = enif_make_atom(env, "prompt_ends_with_media"); break;
            default: why = atom_exception; break;
        }
        return erllama_error(env, why);
    }

    c->per_seq[seq_id].next_pos = new_n_past;
    /* The media eval's decodes replaced every logits row. */
    erllama_ctx_rows_replaced(c, seq_id);
    c->decode_ready = 1;
    pthread_mutex_unlock(&c->mu);
    return enif_make_tuple3(env, atom_ok, enif_make_int(env, n_tokens),
                            enif_make_int(env, new_n_past - n_past));
}

/* =========================================================================
 * nif_tp_decode(Ctx, Tokens) -> {ok, LogitsF32Bin} | {error, Reason}
 *
 * Experimental, for tensor-parallel models: decodes `Tokens' on seq 0
 * after what the context already holds and returns the last token's
 * logits. For a model split over a tensor-parallel rank (`tp_rank'
 * load option) each rank computes only its slice of the vocabulary,
 * so the logits are summed over the group, exactly; every rank of the
 * group must make the same call. For any other model it is a plain
 * decode, the single-device reference.
 * ========================================================================= */
ERL_NIF_TERM nif_tp_decode(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    (void) argc;
    erllama_context_t *c;
    if (!enif_get_resource(env, argv[0], CTX_RT, (void **) &c)) {
        return enif_make_badarg(env);
    }
    llama_token *tokens = NULL;
    int32_t n = 0;
    int rc = read_token_list(env, argv[1], &tokens, &n);
    if (rc != 1) return token_list_error(env, rc);
    if (n == 0) {
        if (tokens) enif_free(tokens);
        return enif_make_badarg(env);
    }
    if (!erllama_lock_ctx(c)) {
        enif_free(tokens);
        return erllama_error(env, atom_released);
    }
    int32_t n_vocab = 0;
    (void) erllama_ctx_vocab(c, &n_vocab);
    long pos_max = erllama_safe_memory_seq_pos_max(c->ctx, 0);
    if (n_vocab <= 0 || pos_max == -2) {
        pthread_mutex_unlock(&c->mu);
        enif_free(tokens);
        return erllama_error(env, atom_exception);
    }
    if (erllama_first_oob_token(tokens, n, n_vocab) >= 0) {
        pthread_mutex_unlock(&c->mu);
        enif_free(tokens);
        return erllama_error(env, atom_invalid_token);
    }
    ERL_NIF_TERM bin;
    float *out = (float *) enif_make_new_binary(env, sizeof(float) * (size_t) n_vocab, &bin);
    int frc = erllama_safe_forward_last_logits(c->ctx, tokens, n, n_vocab,
                                               pos_max < 0 ? 0 : pos_max + 1, out);
    enif_free(tokens);
    erllama_ctx_rows_replaced(c, frc == 0 ? 0 : -1);
    if (frc == 0) {
        c->decode_ready = 1;
        void *tp = c->model_res ? c->model_res->tp_rank : NULL;
        if (tp && erllama_tp_reduce_host(tp, out, (size_t) n_vocab) != 0) {
            frc = -4;
        }
    }
    pthread_mutex_unlock(&c->mu);
    if (frc != 0) {
        ERL_NIF_TERM why = frc == -2   ? atom_oom
                           : frc == -3 ? atom_exception
                           : frc == -4 ? enif_make_atom(env, "reduce_failed")
                                       : atom_decode_failed;
        return erllama_error(env, why);
    }
    return enif_make_tuple2(env, atom_ok, bin);
}

/* =========================================================================
 * nif_tp_follow(Ctx, Cmd) -> ok | {error, Reason}
 *
 * On a rank that does not serve: apply one command the serving rank's
 * sink received, in order: `{decode, Bin}' (the same batch, then the
 * same logits reduction), `{seq_rm, Seq, P0, P1, RankZeroResult}', `{seq_cp, Src, Dst}',
 * `{nextn, On}' (the serving rank's drafter reads the nextn embeddings,
 * which change the graph).
 * ========================================================================= */
ERL_NIF_TERM nif_tp_follow(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    (void) argc;
    const int64_t reached_ns = erllama_tp_now_ns();
    erllama_context_t *c;
    int arity;
    const ERL_NIF_TERM *cmd;
    if (!enif_get_resource(env, argv[0], CTX_RT, (void **) &c) ||
        !enif_get_tuple(env, argv[1], &arity, &cmd) || arity < 2) {
        return enif_make_badarg(env);
    }
    char op[16];
    if (!enif_get_atom(env, cmd[0], op, sizeof(op), ERL_NIF_LATIN1)) {
        return enif_make_badarg(env);
    }
    if (!c->model_res || !c->model_res->tp_rank || c->tp_sink_set) {
        return erllama_error(env, atom_not_supported);
    }
    if (!erllama_lock_ctx(c)) {
        return erllama_error(env, atom_released);
    }
    int rc = 0;
    if (strcmp(op, "decode") == 0 && arity == 2) {
        ErlNifBinary bin;
        if (!enif_inspect_binary(env, cmd[1], &bin) || bin.size < sizeof(int32_t)) {
            pthread_mutex_unlock(&c->mu);
            return enif_make_badarg(env);
        }
        const int32_t *p = (const int32_t *) bin.data;
        int32_t n = p[0];
        if (n <= 0 || bin.size != sizeof(int32_t) * (1 + 4 * (size_t) n)) {
            pthread_mutex_unlock(&c->mu);
            return enif_make_badarg(env);
        }
        struct erllama_batch batch = erllama_batch_init(n);
        if (!batch.rows) {
            pthread_mutex_unlock(&c->mu);
            return erllama_error(env, atom_oom);
        }
        for (int32_t i = 0; i < n; i++) {
            const int32_t *row = p + 1 + 4 * (size_t) i;
            if (!erllama_seq_ok(c, row[2])) {
                erllama_batch_free(batch);
                pthread_mutex_unlock(&c->mu);
                return enif_make_badarg(env);
            }
            batch.rows[i] = (struct erllama_batch_row) {row[0], row[1], row[2], row[3] != 0};
        }
        batch.n_tokens = n;
        c->tp_follow_ns = reached_ns;
        rc = erllama_ctx_decode(env, c, batch);
        erllama_batch_free(batch);
        if (rc == 1) {
            pthread_mutex_unlock(&c->mu);
            return erllama_error(env, enif_make_atom(env, "no_kv_slot"));
        }
    } else if (strcmp(op, "seq_rm") == 0 && arity == 5) {
        int seq, p0, p1, expected;
        if (!enif_get_int(env, cmd[1], &seq) || !erllama_seq_ok(c, seq) || !enif_get_int(env, cmd[2], &p0) ||
            !enif_get_int(env, cmd[3], &p1) || !enif_get_int(env, cmd[4], &expected)) {
            pthread_mutex_unlock(&c->mu);
            return enif_make_badarg(env);
        }
        int local = erllama_safe_memory_seq_rm(c->ctx, seq, p0, p1);
        rc = (local != expected || (local != 0 && local != -1));
    } else if (strcmp(op, "draft_layer") == 0 && arity == 3) {
        int layer, on;
        if (!enif_get_int(env, cmd[1], &layer) || !enif_get_int(env, cmd[2], &on) || (on != 0 && on != 1)) {
            pthread_mutex_unlock(&c->mu);
            return enif_make_badarg(env);
        }
        rc = erllama_mtp_target_layer(c->ctx, layer, on);
    } else if (strcmp(op, "nextn") == 0 && arity == 2) {
        int on;
        if (!enif_get_int(env, cmd[1], &on)) {
            pthread_mutex_unlock(&c->mu);
            return enif_make_badarg(env);
        }
        erllama_mtp_target_nextn(c->ctx, on);
    } else if (strcmp(op, "seq_cp") == 0 && arity == 3) {
        int src, dst;
        if (!enif_get_int(env, cmd[1], &src) || !enif_get_int(env, cmd[2], &dst) || !erllama_seq_ok(c, src) ||
            !erllama_seq_ok(c, dst)) {
            pthread_mutex_unlock(&c->mu);
            return enif_make_badarg(env);
        }
        rc = erllama_safe_memory_seq_cp(c->ctx, src, dst);
    } else {
        pthread_mutex_unlock(&c->mu);
        return enif_make_badarg(env);
    }
    pthread_mutex_unlock(&c->mu);
    return rc == 0 ? atom_ok : erllama_error(env, atom_decode_failed);
}

/* =========================================================================
 * nif_tp_nll(Ctx, SeqId, Tokens, Targets) -> {ok, NllBin, HitBin} | {error, _}
 *
 * Quality measurement: decode `Tokens' after what `SeqId' holds with
 * every row out (logits summed over a split model's group, every rank
 * making the same call), and score row i against `Targets'[i] (the
 * token that follows it; -1 skips the row). NllBin holds each row's
 * negative log-likelihood (natural log, native doubles, 0.0 when
 * skipped); HitBin one byte a row: 1 when the target is the row's
 * argmax, 0 when not, 255 when skipped. The logits stay native.
 * ========================================================================= */
ERL_NIF_TERM nif_tp_nll(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    (void) argc;
    erllama_context_t *c;
    int seq;
    if (!enif_get_resource(env, argv[0], CTX_RT, (void **) &c) || !enif_get_int(env, argv[1], &seq) ||
        !erllama_seq_ok(c, seq)) {
        return enif_make_badarg(env);
    }
    llama_token *tokens = NULL;
    int32_t n = 0;
    int rc = read_token_list(env, argv[2], &tokens, &n);
    if (rc != 1) return token_list_error(env, rc);
    unsigned int nt = 0;
    if (n < 1 || !enif_get_list_length(env, argv[3], &nt) || (int32_t) nt != n) {
        if (tokens) enif_free(tokens);
        return enif_make_badarg(env);
    }
    int32_t *targets = enif_alloc(sizeof(int32_t) * (size_t) n);
    if (!targets) {
        enif_free(tokens);
        return erllama_error(env, atom_oom);
    }
    {
        ERL_NIF_TERM head, tail = argv[3];
        for (int32_t i = 0; enif_get_list_cell(env, tail, &head, &tail); i++) {
            int v;
            if (!enif_get_int(env, head, &v) || v < -1) {
                enif_free(targets);
                enif_free(tokens);
                return enif_make_badarg(env);
            }
            targets[i] = v;
        }
    }
    if (!erllama_lock_ctx(c)) {
        enif_free(targets);
        enif_free(tokens);
        return erllama_error(env, atom_released);
    }
    int32_t n_vocab = 0;
    (void) erllama_ctx_vocab(c, &n_vocab);
    long pos_max = erllama_safe_memory_seq_pos_max(c->ctx, seq);
    int bad_target = 0;
    for (int32_t i = 0; i < n; i++) {
        bad_target |= targets[i] >= n_vocab;
    }
    if (n_vocab <= 0 || pos_max == -2 || bad_target || erllama_first_oob_token(tokens, n, n_vocab) >= 0) {
        pthread_mutex_unlock(&c->mu);
        enif_free(targets);
        enif_free(tokens);
        return erllama_error(env, n_vocab <= 0 || pos_max == -2 ? atom_exception : atom_invalid_token);
    }
    float *out = enif_alloc(sizeof(float) * (size_t) n * (size_t) n_vocab);
    if (!out) {
        pthread_mutex_unlock(&c->mu);
        enif_free(targets);
        enif_free(tokens);
        return erllama_error(env, atom_oom);
    }
    int frc = erllama_safe_forward_rows(c->ctx, seq, tokens, n, n_vocab, pos_max < 0 ? 0 : pos_max + 1, 1, out);
    erllama_ctx_rows_replaced(c, frc == 0 ? seq : -1);
    if (frc == 0) {
        c->decode_ready = 1;
        void *tp = c->model_res ? c->model_res->tp_rank : NULL;
        if (tp && erllama_tp_reduce_host(tp, out, (size_t) n * (size_t) n_vocab) != 0) {
            frc = -4;
        }
    }
    pthread_mutex_unlock(&c->mu);
    enif_free(tokens);
    if (frc != 0) {
        enif_free(out);
        enif_free(targets);
        ERL_NIF_TERM why = frc == -2   ? atom_oom
                           : frc == -3 ? atom_exception
                           : frc == -4 ? enif_make_atom(env, "reduce_failed")
                                       : atom_decode_failed;
        return erllama_error(env, why);
    }
    ERL_NIF_TERM nll_bin, hit_bin;
    double *nll = (double *) enif_make_new_binary(env, sizeof(double) * (size_t) n, &nll_bin);
    unsigned char *hit = enif_make_new_binary(env, (size_t) n, &hit_bin);
    for (int32_t i = 0; i < n; i++) {
        nll[i] = 0.0;
        hit[i] = 255;
        if (targets[i] < 0) {
            continue;
        }
        const float *row = out + (size_t) i * (size_t) n_vocab;
        int32_t best = 0;
        for (int32_t v = 1; v < n_vocab; v++) {
            if (row[v] > row[best]) {
                best = v;
            }
        }
        double sum = 0.0;
        for (int32_t v = 0; v < n_vocab; v++) {
            sum += exp((double) row[v] - (double) row[best]);
        }
        nll[i] = (double) row[best] + log(sum) - (double) row[targets[i]];
        hit[i] = best == targets[i] ? 1 : 0;
    }
    enif_free(out);
    enif_free(targets);
    return enif_make_tuple3(env, atom_ok, nll_bin, hit_bin);
}

/* =========================================================================
 * nif_tp_decode_seq(Ctx, SeqId, Tokens, AllRows) ->
 *     {ok, LogitsF32Bin, DecodeUs, ReduceUs} | {error, Reason}
 *
 * Experimental, for tensor-parallel models: nif_tp_decode on any
 * sequence, returning the logits of every row of the batch (AllRows)
 * or of the last one, summed over the group (every rank makes the same
 * call). Positions continue the sequence. Used to verify a draft on a
 * spare sequence. DecodeUs: llama_process until this rank holds the
 * logits (its share of the compute and the collectives inside the
 * graph); ReduceUs: summing the logits over the group through host
 * buffers.
 * ========================================================================= */
ERL_NIF_TERM nif_tp_decode_seq(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    (void) argc;
    erllama_context_t *c;
    int seq;
    if (!enif_get_resource(env, argv[0], CTX_RT, (void **) &c) || !enif_get_int(env, argv[1], &seq) ||
        !erllama_seq_ok(c, seq)) {
        return enif_make_badarg(env);
    }
    int all = enif_is_identical(argv[3], enif_make_atom(env, "true"));
    llama_token *tokens = NULL;
    int32_t n = 0;
    int rc = read_token_list(env, argv[2], &tokens, &n);
    if (rc != 1) return token_list_error(env, rc);
    if (n == 0) {
        if (tokens) enif_free(tokens);
        return enif_make_badarg(env);
    }
    if (!erllama_lock_ctx(c)) {
        enif_free(tokens);
        return erllama_error(env, atom_released);
    }
    int32_t n_vocab = 0;
    (void) erllama_ctx_vocab(c, &n_vocab);
    long pos_max = erllama_safe_memory_seq_pos_max(c->ctx, seq);
    if (n_vocab <= 0 || pos_max == -2 || erllama_first_oob_token(tokens, n, n_vocab) >= 0) {
        pthread_mutex_unlock(&c->mu);
        enif_free(tokens);
        return erllama_error(env, n_vocab <= 0 || pos_max == -2 ? atom_exception : atom_invalid_token);
    }
    const size_t rows = all ? (size_t) n : 1;
    ERL_NIF_TERM bin;
    float *out = (float *) enif_make_new_binary(env, sizeof(float) * rows * (size_t) n_vocab, &bin);
    ErlNifTime t0 = enif_monotonic_time(ERL_NIF_USEC);
    int frc = erllama_safe_forward_rows(c->ctx, seq, tokens, n, n_vocab, pos_max < 0 ? 0 : pos_max + 1,
                                        all, out);
    ErlNifTime t1 = enif_monotonic_time(ERL_NIF_USEC);
    enif_free(tokens);
    erllama_ctx_rows_replaced(c, frc == 0 ? seq : -1);
    if (frc == 0) {
        c->decode_ready = 1;
        void *tp = c->model_res ? c->model_res->tp_rank : NULL;
        if (tp && erllama_tp_reduce_host(tp, out, rows * (size_t) n_vocab) != 0) {
            frc = -4;
        }
    }
    ErlNifTime t2 = enif_monotonic_time(ERL_NIF_USEC);
    pthread_mutex_unlock(&c->mu);
    if (frc != 0) {
        ERL_NIF_TERM why = frc == -2   ? atom_oom
                           : frc == -3 ? atom_exception
                           : frc == -4 ? enif_make_atom(env, "reduce_failed")
                                       : atom_decode_failed;
        return erllama_error(env, why);
    }
    return enif_make_tuple4(env, atom_ok, bin, enif_make_int64(env, (int64_t) (t1 - t0)),
                            enif_make_int64(env, (int64_t) (t2 - t1)));
}
