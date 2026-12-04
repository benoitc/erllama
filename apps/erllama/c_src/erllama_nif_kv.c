/* Copyright (c) 2026 Benoit Chesneau. Licensed under the MIT License.
 * See the LICENSE file at the project root. */
/* KV persistence and per-sequence memory ops: pack/unpack for the
 * tiered cache, seq_rm trims, seq_cp session forks. */

#include "erllama_nif_int.h"
#include "erllama_mtp.h"
#include "erllama_safe.h"
#include "ggml-erllama-k3.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef ERLLAMA_LLAMA_TAG
#error "ERLLAMA_LLAMA_TAG must be set from c_src/llama.cpp/.version"
#endif

/* Identifies the byte layout kv_pack produces: the vendored llama.cpp
 * tag plus its state-seq format version. The cache folds it into
 * ctx_params_hash so rows saved by another llama.cpp never reach
 * kv_unpack; the tag is included because upstream does not always
 * bump LLAMA_STATE_SEQ_VERSION when the layout changes. */
ERL_NIF_TERM nif_kv_format(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    (void) argc;
    (void) argv;
    char buf[192];
    const char *layers = getenv("ERLLAMA_K3_LAYERS");
    const char *id = getenv("ERLLAMA_K3_ID");
    const int width = ggml_erllama_exlr8_width();
    if (layers && (!width || !id || strlen(id) != 64 || strspn(id, "0123456789abcdef") != 64 ||
                   (strcmp(layers, "all") && strcmp(layers, "18,43")))) return enif_make_badarg(env);
    const char *variant = !layers ? "" : width == 4 ? "/erllama-k4-v1=" : "/erllama-k3-v1=";
    int n = snprintf(buf, sizeof(buf), "llama.cpp/%s/seq-v%d%s%s%s%s",
                     ERLLAMA_LLAMA_TAG, (int) LLAMA_STATE_SEQ_VERSION, variant,
                     layers ? id : "", layers ? "/layers=" : "", layers ? layers : "");
    if (n < 0 || (size_t) n >= sizeof(buf)) {
        return enif_make_badarg(env);
    }
    ERL_NIF_TERM bin;
    unsigned char *p = enif_make_new_binary(env, (size_t) n, &bin);
    memcpy(p, buf, (size_t) n);
    return bin;
}

/* =========================================================================
 * KV pack / unpack
 *
 * The 3-arg signatures preserve the v0.1 stub API. The Tokens and
 * NTokens / SeqId positional args are interpreted as documented in
 * include/llama.h: NTokens is unused (the in-memory API saves the
 * full state for the configured seq_id, defaulting to 0); SeqId is
 * the destination sequence id for unpack.
 * ========================================================================= */

/* DSpark rank 0/single-host checkpoint. Each follower keeps the original
 * target-only format. Lengths use big endian and cover the entire payload. */
static const uint8_t dspark_magic[8] = {'E', 'D', 'S', 'K', 1, 0, 0, 0};
enum { DSPARK_HEADER = 8 + 32 + 3 * 8 };

static void put_size(uint8_t *p, size_t size) {
    uint64_t n = size;
    for (int i = 7; i >= 0; --i) {
        p[i] = (uint8_t)n;
        n >>= 8;
    }
}

static int dspark_sizes(const ErlNifBinary *in, const uint8_t *identity, size_t sizes[3]) {
    if (!identity || in->size < DSPARK_HEADER || memcmp(in->data, dspark_magic, 8) != 0 ||
        memcmp(in->data + 8, identity, 32) != 0) {
        return 0;
    }
    const uint8_t *p = in->data + 40;
    size_t left = in->size - DSPARK_HEADER;
    for (int i = 0; i < 3; ++i) {
        uint64_t n = 0;
        for (int byte = 0; byte < 8; ++byte) {
            n = (n << 8) | *p++;
        }
        if (!n || n > left) {
            return 0;
        }
        sizes[i] = (size_t)n;
        left -= sizes[i];
    }
    return left == 0;
}

static ERL_NIF_TERM pack_dspark(ErlNifEnv *env, erllama_context_t *c, struct erllama_mtp *m,
                                const uint8_t *id, int seq, size_t target) {
    size_t draft = 0, features = 0;
    long end = erllama_safe_memory_seq_pos_max(c->ctx, seq);
    if (!id || !target || end < 0 || !erllama_dspark_state_sizes(m, seq, (int)end, &draft, &features)) {
        return erllama_error(env, atom_pack_failed);
    }
    if (target > SIZE_MAX - DSPARK_HEADER || draft > SIZE_MAX - DSPARK_HEADER - target ||
        features > SIZE_MAX - DSPARK_HEADER - target - draft) {
        return erllama_error(env, atom_oom);
    }
    ErlNifBinary out;
    if (!enif_alloc_binary(DSPARK_HEADER + target + draft + features, &out)) {
        return erllama_error(env, atom_oom);
    }
    memcpy(out.data, dspark_magic, 8);
    memcpy(out.data + 8, id, 32);
    put_size(out.data + 40, target);
    put_size(out.data + 48, draft);
    put_size(out.data + 56, features);
    uint8_t *p = out.data + DSPARK_HEADER;
    if (erllama_safe_state_seq_get_data(c->ctx, p, target, seq) != target ||
        !erllama_dspark_state_write(m, seq, (int)end, p + target, draft, p + target + draft, features)) {
        enif_release_binary(&out);
        return erllama_error(env, atom_pack_failed);
    }
    return enif_make_binary(env, &out);
}

/* Pack `seq_id''s KV state of `c' (the caller checked the context's
 * kind). */
static ERL_NIF_TERM kv_pack_seq(ErlNifEnv *env, erllama_context_t *c, llama_seq_id seq_id) {
    if (!erllama_lock_ctx(c)) {
        return erllama_error(env, atom_released);
    }
    size_t need = erllama_safe_state_seq_get_size(c->ctx, seq_id);
    if (need == SIZE_MAX) {
        pthread_mutex_unlock(&c->mu);
        return erllama_error(env, atom_exception);
    }
    const uint8_t *id = NULL;
    struct erllama_mtp *m = erllama_ctx_dspark(c, &id);
    if (m) {
        ERL_NIF_TERM result = pack_dspark(env, c, m, id, seq_id, need);
        pthread_mutex_unlock(&c->mu);
        return result;
    }
    if (need == 0) {
        pthread_mutex_unlock(&c->mu);
        ERL_NIF_TERM empty;
        if (!erllama_empty_bin(env, &empty)) {
            return erllama_error(env, atom_oom);
        }
        return empty;
    }
    ErlNifBinary out;
    if (!enif_alloc_binary(need, &out)) {
        pthread_mutex_unlock(&c->mu);
        return erllama_error(env, atom_oom);
    }
    size_t written = erllama_safe_state_seq_get_data(
        c->ctx, out.data, out.size, seq_id);
    pthread_mutex_unlock(&c->mu);
    if (written == SIZE_MAX) {
        enif_release_binary(&out);
        return erllama_error(env, atom_exception);
    }
    if (written == 0 || written > need) {
        enif_release_binary(&out);
        return erllama_error(env, atom_pack_failed);
    }
    if (written < need) {
        if (!enif_realloc_binary(&out, written)) {
            enif_release_binary(&out);
            return erllama_error(env, atom_oom);
        }
    }
    return enif_make_binary(env, &out);
}

/* Restore `in' into `seq_id' of `c' (the caller checked the context's
 * kind). */
static ERL_NIF_TERM kv_unpack_seq(ErlNifEnv *env, erllama_context_t *c, const ErlNifBinary *in,
                                  int seq_id) {
    if (!erllama_lock_ctx(c)) {
        return erllama_error(env, atom_released);
    }
    const uint8_t *id = NULL;
    struct erllama_mtp *m = erllama_ctx_dspark(c, &id);
    const uint8_t *target = in->data;
    size_t sizes[3] = {in->size, 0, 0};
    if (m) {
        if (!dspark_sizes(in, id, sizes)) {
            pthread_mutex_unlock(&c->mu);
            return erllama_error(env, atom_unpack_failed);
        }
        target += DSPARK_HEADER;
    } else if (in->size >= 4 && !memcmp(in->data, dspark_magic, 4)) {
        pthread_mutex_unlock(&c->mu);
        return erllama_error(env, atom_unpack_failed);
    }

    erllama_ctx_mtp_seq_reset(c, seq_id);
    size_t consumed = erllama_safe_state_seq_set_data(c->ctx, target, sizes[0], seq_id);
    int ok = consumed > 0 && consumed == sizes[0];
    if (m && ok) {
        const uint8_t *draft = target + sizes[0];
        long end = erllama_safe_memory_seq_pos_max(c->ctx, seq_id);
        ok = erllama_dspark_state_read(m, seq_id, (int)end, draft, sizes[1], draft + sizes[1], sizes[2]);
    }
    if (m && !ok) {
        (void)erllama_safe_memory_seq_rm(c->ctx, seq_id, 0, -1);
        erllama_ctx_mtp_seq_reset(c, seq_id);
    }
    /* kv_unpack only restores KV cells, not the per-context logits
     * buffer; the model layer must drop the last cell and re-prefill
     * it before the next sample. Mark the context as not ready until
     * that primer runs. */
    c->decode_ready = 0;
    /* Refresh per-seq tracking from the just-restored KV: next_pos is
     * the position immediately past the highest cell now in `seq_id`.
     * last_logits_idx stays at -1 because state_seq_set_data does not
     * carry logits with it. nif_step refuses to sample a seq with
     * last_logits_idx == -1 — the model layer's primer-prefill flow
     * is the only legal next operation for this seq. */
    if (seq_id < ERLLAMA_N_SEQ_MAX_CAP) {
        long pos_max = erllama_safe_memory_seq_pos_max(c->ctx, seq_id);
        c->per_seq[seq_id].next_pos =
            pos_max < 0 ? 0 : (int32_t) (pos_max + 1);
        c->per_seq[seq_id].last_logits_idx = -1;
    }
    pthread_mutex_unlock(&c->mu);
    if (!ok) {
        return erllama_error(env, atom_unpack_failed);
    }
    return atom_ok;
}

ERL_NIF_TERM nif_kv_pack(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    erllama_context_t *c;
    if (!enif_get_resource(env, argv[0], CTX_RT, (void **) &c)) {
        return enif_make_badarg(env);
    }
    /* A split model's KV is packed on every rank at once, through its
     * serving rank (nif_tp_kv_pack). */
    if (ERLLAMA_IS_TP(c)) {
        return erllama_error(env, atom_not_supported);
    }
    /* Tokens (argv[1]) is informational; NTokens (argv[2]) ignored.
     * The model layer must have prefilled exactly the desired prefix
     * before calling kv_pack. argv[3], when present (arity 4),
     * specifies which sequence to extract from. Default 0 keeps
     * existing 3-arity callers working. */
    llama_seq_id seq_id = 0;
    if (argc == 4) {
        int sid;
        if (!enif_get_int(env, argv[3], &sid) || sid < 0) {
            return enif_make_badarg(env);
        }
        seq_id = (llama_seq_id) sid;
    }

    return kv_pack_seq(env, c, seq_id);
}

ERL_NIF_TERM nif_kv_unpack(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    (void) argc;
    erllama_context_t *c;
    if (!enif_get_resource(env, argv[0], CTX_RT, (void **) &c)) {
        return enif_make_badarg(env);
    }
    /* A split model's KV is restored on every rank at once
     * (nif_tp_kv_unpack). */
    if (ERLLAMA_IS_TP(c)) {
        return erllama_error(env, atom_not_supported);
    }
    ErlNifBinary in;
    if (!enif_inspect_binary(env, argv[1], &in)) {
        return enif_make_badarg(env);
    }
    int seq_id;
    if (!enif_get_int(env, argv[2], &seq_id) || seq_id < 0) {
        return enif_make_badarg(env);
    }
    return kv_unpack_seq(env, c, &in, seq_id);
}

/* Remove the cells in [p0, p1) from the given sequence. p0 < 0 means
 * 0; p1 < 0 means infinity. Returns ok or {error, partial}. The save
 * format only stores KV cells; the per-context logits buffer is not
 * restored. So after kv_unpack the model layer drops the last cell of
 * the saved sequence and re-prefills the corresponding token to
 * regenerate logits for the next sample. */
int erllama_ctx_seq_rm(ErlNifEnv *env, erllama_context_t *c, int seq, int p0, int p1) {
    int rc = erllama_safe_memory_seq_rm(c->ctx, seq, p0, p1);
    if (c->tp_sink_set) {
        ErlNifEnv *menv = enif_alloc_env();
        erllama_tp_send(env, c, menv,
                        enif_make_tuple5(menv, enif_make_atom(menv, "seq_rm"), enif_make_int(menv, seq),
                                         enif_make_int(menv, p0), enif_make_int(menv, p1),
                                         enif_make_int(menv, rc)));
    }
    return rc;
}

ERL_NIF_TERM nif_kv_seq_rm(ErlNifEnv *env, int argc,
                                  const ERL_NIF_TERM argv[]) {
    (void) argc;
    erllama_context_t *c;
    if (!enif_get_resource(env, argv[0], CTX_RT, (void **) &c)) {
        return enif_make_badarg(env);
    }
    int seq_id, p0, p1;
    if (!enif_get_int(env, argv[1], &seq_id) || seq_id < 0 ||
        !enif_get_int(env, argv[2], &p0) ||
        !enif_get_int(env, argv[3], &p1)) {
        return enif_make_badarg(env);
    }
    if (!erllama_lock_ctx(c)) {
        return erllama_error(env, atom_released);
    }
    int rc = erllama_ctx_seq_rm(env, c, seq_id, p0, p1);
    const uint8_t *id = NULL;
    struct erllama_mtp *m = erllama_ctx_dspark(c, &id);
    if (rc == 0 && m) {
        erllama_mtp_seq_rm(m, seq_id, p0, p1);
    }
    /* Removing cells invalidates last-decode logits; force a fresh
     * prefill before the next sample. */
    c->decode_ready = 0;
    /* Refresh per-seq tracking: query the remaining max position
     * for this seq and recompute next_pos. last_logits_idx is
     * cleared because the prior batch's logits no longer correspond
     * to the seq's tail. Refresh on FAILURE too: recurrent / hybrid
     * memories refuse partial removals (unless RS rollback covers
     * them) while keeping all their cells, and Erlang must see the
     * real next_pos to fall back correctly instead of re-prefilling
     * a token at a position the memory still holds. */
    if (seq_id < ERLLAMA_N_SEQ_MAX_CAP) {
        long pos_max = erllama_safe_memory_seq_pos_max(c->ctx, seq_id);
        c->per_seq[seq_id].next_pos =
            pos_max < 0 ? 0 : (int32_t) (pos_max + 1);
        c->per_seq[seq_id].last_logits_idx = -1;
    }
    pthread_mutex_unlock(&c->mu);
    if (rc != 0) {
        return erllama_error(env, atom_unpack_failed);
    }
    return atom_ok;
}

/* Full-sequence KV copy (session fork):
 *   nif_kv_seq_cp(CtxRef, SrcSeq, DstSeq) -> ok | {error, atom()}
 * llama_memory_seq_cp is void with several silent no-op paths, so
 * success is verified via pos_max(dst) == pos_max(src); on mismatch
 * the destination is wiped and {error, seq_cp_failed} returned. The
 * copy carries no logits: the destination behaves exactly like a
 * freshly kv_unpack'ed seq (a suffix prefill must run before it can
 * sample). */
ERL_NIF_TERM nif_kv_seq_cp(ErlNifEnv *env, int argc,
                                  const ERL_NIF_TERM argv[]) {
    (void) argc;
    erllama_context_t *c;
    if (!enif_get_resource(env, argv[0], CTX_RT, (void **) &c)) {
        return enif_make_badarg(env);
    }
    int src, dst;
    if (!enif_get_int(env, argv[1], &src) || src < 0 ||
        src >= ERLLAMA_N_SEQ_MAX_CAP ||
        !enif_get_int(env, argv[2], &dst) || dst < 0 ||
        dst >= ERLLAMA_N_SEQ_MAX_CAP || src == dst) {
        return enif_make_badarg(env);
    }
    if (!erllama_lock_ctx(c)) {
        return erllama_error(env, atom_released);
    }
    long src_max = erllama_safe_memory_seq_pos_max(c->ctx, src);
    if (src_max < 0) {
        /* Empty (or unreadable) source: nothing to fork. */
        pthread_mutex_unlock(&c->mu);
        return erllama_error(env, enif_make_atom(env, "seq_cp_failed"));
    }
    if (c->tp_sink_set) {
        ErlNifEnv *menv = enif_alloc_env();
        erllama_tp_send(env, c, menv,
                        enif_make_tuple3(menv, enif_make_atom(menv, "seq_cp"), enif_make_int(menv, src),
                                         enif_make_int(menv, dst)));
    }
    int rc = erllama_safe_memory_seq_cp(c->ctx, src, dst);
    long dst_max =
        rc == 0 ? erllama_safe_memory_seq_pos_max(c->ctx, dst) : -2;
    const uint8_t *id = NULL;
    struct erllama_mtp *m = erllama_ctx_dspark(c, &id);
    if (rc == 0 && m && !erllama_dspark_seq_copy(m, src, dst, (int)src_max)) {
        rc = -1;
    }
    if (rc != 0 || dst_max != src_max) {
        (void) erllama_ctx_seq_rm(env, c, dst, 0, -1);
        erllama_ctx_mtp_seq_reset(c, dst);
        c->per_seq[dst].next_pos = 0;
        c->per_seq[dst].last_logits_idx = -1;
        pthread_mutex_unlock(&c->mu);
        return erllama_error(env, enif_make_atom(env, "seq_cp_failed"));
    }
    c->decode_ready = 0;
    if (!m) {
        erllama_ctx_mtp_seq_reset(c, dst);
    }
    c->per_seq[dst].next_pos = (int32_t) (dst_max + 1);
    c->per_seq[dst].last_logits_idx = -1;
    pthread_mutex_unlock(&c->mu);
    return atom_ok;
}

/* =========================================================================
 * Checkpoints of a model split over a tensor-parallel group
 *
 * Each rank holds its share of the KV. A checkpoint is every rank's
 * share at the same committed token: the serving rank puts a command in
 * its sink's stream (nif_tp_send), after every batch it decoded, and
 * each rank packs or restores its own share (nif_tp_kv_pack,
 * nif_tp_kv_unpack) when it reaches that command. The shares are
 * gathered and checked in Erlang (erllama_tp_rank).
 * ========================================================================= */

/* nif_tp_send(Ctx, Cmd) -> ok | {error, not_supported}: send `Cmd' to
 * the serving rank's sink with the next sequence number. */
ERL_NIF_TERM nif_tp_send(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    (void) argc;
    erllama_context_t *c;
    if (!enif_get_resource(env, argv[0], CTX_RT, (void **) &c)) {
        return enif_make_badarg(env);
    }
    if (!ERLLAMA_IS_TP(c) || !c->tp_sink_set) {
        return erllama_error(env, atom_not_supported);
    }
    if (!erllama_lock_ctx(c)) {
        return erllama_error(env, atom_released);
    }
    const ERL_NIF_TERM *cmd;
    int arity;
    if (enif_get_tuple(env, argv[1], &arity, &cmd) && arity == 3 &&
        enif_is_identical(cmd[0], enif_make_atom(env, "reset_context"))) {
        /* Detaching can send nextn/draft_layer commands. The reset marker
         * must be this context's last command even if a drafter is still held. */
        erllama_ctx_mtp_release(env, c);
    }
    ErlNifEnv *menv = enif_alloc_env();
    erllama_tp_send(env, c, menv, enif_make_copy(menv, argv[1]));
    pthread_mutex_unlock(&c->mu);
    return atom_ok;
}

/* nif_tp_kv_pack(Ctx, SeqId) -> Bin | {error, Reason}: this rank's
 * share of `SeqId''s KV. */
ERL_NIF_TERM nif_tp_kv_pack(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    (void) argc;
    erllama_context_t *c;
    int sid;
    if (!enif_get_resource(env, argv[0], CTX_RT, (void **) &c) ||
        !enif_get_int(env, argv[1], &sid) || sid < 0) {
        return enif_make_badarg(env);
    }
    if (!ERLLAMA_IS_TP(c)) {
        return erllama_error(env, atom_not_supported);
    }
    return kv_pack_seq(env, c, (llama_seq_id) sid);
}

/* nif_tp_kv_unpack(Ctx, Bin, SeqId) -> ok | {error, Reason}: restore
 * this rank's share of `SeqId''s KV. */
ERL_NIF_TERM nif_tp_kv_unpack(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    (void) argc;
    erllama_context_t *c;
    ErlNifBinary in;
    int sid;
    if (!enif_get_resource(env, argv[0], CTX_RT, (void **) &c) ||
        !enif_inspect_binary(env, argv[1], &in) || !enif_get_int(env, argv[2], &sid) || sid < 0) {
        return enif_make_badarg(env);
    }
    if (!ERLLAMA_IS_TP(c)) {
        return erllama_error(env, atom_not_supported);
    }
    return kv_unpack_seq(env, c, &in, sid);
}

/* nif_kv_seq_pos_max(Ctx, SeqId) -> Pos | {error, Reason}: the highest
 * position the sequence holds, -1 when it is empty. */
ERL_NIF_TERM nif_kv_seq_pos_max(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    (void) argc;
    erllama_context_t *c;
    int seq;
    if (!enif_get_resource(env, argv[0], CTX_RT, (void **) &c) || !enif_get_int(env, argv[1], &seq) ||
        seq < 0 || seq >= ERLLAMA_N_SEQ_MAX_CAP) {
        return enif_make_badarg(env);
    }
    if (!erllama_lock_ctx(c)) {
        return erllama_error(env, atom_released);
    }
    long p = erllama_safe_memory_seq_pos_max(c->ctx, seq);
    pthread_mutex_unlock(&c->mu);
    if (p == -2) {
        return erllama_error(env, atom_exception);
    }
    return enif_make_long(env, p);
}
