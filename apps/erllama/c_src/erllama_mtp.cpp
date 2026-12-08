/* Copyright (c) 2026 Benoit Chesneau. Licensed under the MIT License.
 * See the LICENSE file at the project root. */

/* Rank 0 owns the draft context and feeds it after every target decode. */

#include "erllama_mtp.h"

#include "common.h"
#include "speculative.h"

#include <charconv>
#include <chrono>
#include <cstring>
#include <vector>

struct erllama_mtp {
    common_speculative *spec = nullptr;
    llama_context *dft = nullptr;
    llama_context *tgt = nullptr;
    uint32_t n_seq = 0;
    int32_t n_max = 0;
    bool dspark = false;
    std::vector<int32_t> layers;
    common_batch batch;
    std::vector<llama_tokens> prompts;
    std::vector<llama_tokens> results;
    std::vector<int32_t> first_pos;
    std::vector<uint8_t> skip;
    erllama_mtp_counters_t counters = {};
};

namespace {

uint64_t now_us() {
    return (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

const char *configure_dspark(const llama_model *draft, const llama_model *target, int32_t n_max, bool split,
                             llama_context_params &cp, std::vector<int32_t> &layers) {
    const uint32_t n = llama_model_target_layer_ids_n(draft);
    const auto *ids = llama_model_target_layer_ids(draft);
    const int32_t target_layers = llama_model_n_layer(target);
    // DeepSeek exposes the final residual stream at the extraction index n_layer.
    if (!ids || !n || n > (uint32_t) target_layers + 1 ||
        llama_model_n_embd(draft) != llama_model_n_embd(target) ||
        llama_vocab_n_tokens(llama_model_get_vocab(draft)) < llama_vocab_n_tokens(llama_model_get_vocab(target)) ||
        !common_speculative_are_compatible(target, draft)) {
        return "incompatible_draft_model";
    }
    for (uint32_t i = 0; i < n; ++i) {
        if (ids[i] < 0 || ids[i] > target_layers ||
            std::find(layers.begin(), layers.end(), ids[i]) != layers.end()) {
            return "invalid_draft_layers";
        }
        layers.push_back(ids[i]);
    }
    uint32_t block;
    char meta[32] = {};
    const int32_t length = llama_model_meta_val_str(draft, "dflash.block_size", meta, sizeof(meta));
    if (length <= 0 || (size_t) length >= sizeof(meta)) {
        return "invalid_draft_block";
    }
    const auto parsed = std::from_chars(meta, meta + length, block);
    if (parsed.ec != std::errc() || parsed.ptr != meta + length || block == 0 ||
        block > (uint32_t) llama_model_n_ctx_train(draft)) {
        return "invalid_draft_block";
    }
    bool anchor_first = llama_model_meta_val_str(draft, "dflash.sample_from_anchor", meta, sizeof(meta)) < 0 ||
                        std::strcmp(meta, "true") == 0;
    if (!anchor_first && block == 1) {
        return "invalid_draft_block";
    }
    const auto output_rows = std::min<uint32_t>(block, (uint32_t) n_max + (anchor_first ? 0 : 1));
    if (output_rows > cp.n_ubatch || output_rows > cp.n_batch) {
        return "draft_batch_too_small";
    }
    cp.n_outputs_max_per_seq = output_rows;
    cp.n_outputs_max = (uint32_t) std::min<uint64_t>((uint64_t) output_rows * cp.n_seq_max, cp.n_batch);
    // A standalone head must never execute operations on the split target's remote tensor shards.
    if (split) {
        cp.ctx_other = nullptr;
    }
    return nullptr;
}

} /* namespace */

extern "C" enum erllama_draft_variant erllama_mtp_model_variant(const llama_model *model) {
    switch (llama_model_dflash_variant(model)) {
    case LLAMA_DFLASH_VARIANT_DSPARK:
        return ERLLAMA_DRAFT_DSPARK;
    case LLAMA_DFLASH_VARIANT_NONE:
        return llama_model_n_layer_nextn(model) > 0 ? ERLLAMA_DRAFT_MTP : ERLLAMA_DRAFT_NONE;
    default:
        return ERLLAMA_DRAFT_NONE;
    }
}

extern "C" int erllama_mtp_is_dspark(const erllama_mtp *m) {
    return m && m->dspark;
}

extern "C" const int32_t *erllama_mtp_target_layers(const erllama_mtp *m, uint32_t *count) {
    *count = (uint32_t) m->layers.size();
    return m->layers.data();
}

extern "C" int erllama_mtp_target_layer(llama_context *tgt, int32_t layer, int on) {
    if (layer < 0 || layer > llama_model_n_layer(llama_get_model(tgt))) {
        return -1;
    }
    try {
        llama_set_embeddings_layer_inp(tgt, (uint32_t) layer, on != 0);
        return 0;
    } catch (...) {
        return -1;
    }
}

extern "C" void erllama_mtp_disable_target(const erllama_mtp *m) {
    if (!m->dspark) {
        erllama_mtp_target_nextn(m->tgt, 0);
        return;
    }
    try {
        llama_set_embeddings_layer_inp_dev(m->tgt, false);
        for (auto layer : m->layers) {
            llama_set_embeddings_layer_inp(m->tgt, (uint32_t) layer, false);
        }
    } catch (...) {
    }
}

extern "C" struct erllama_mtp *erllama_mtp_new(struct llama_model *draft, struct llama_context *tgt,
                                               int32_t n_max, int split, const char **why) {
    *why = "exception";
    erllama_mtp *m = nullptr;
    try {
        const auto variant = erllama_mtp_model_variant(draft);
        if (variant == ERLLAMA_DRAFT_NONE) {
            *why = "no_mtp_layers";
            return nullptr;
        }
        const bool dspark = variant == ERLLAMA_DRAFT_DSPARK;
        const auto *target = llama_get_model(tgt);
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = llama_n_ctx(tgt);
        cp.n_batch = llama_n_batch(tgt);
        cp.n_ubatch = llama_n_ubatch(tgt);
        cp.n_seq_max = llama_n_seq_max(tgt);
        cp.n_rs_seq = 0;
        cp.kv_unified = true;
        cp.no_perf = true;
        cp.ctx_other = tgt;
        std::vector<int32_t> layers;
        if (dspark) {
            if (const char *error = configure_dspark(draft, target, n_max, split, cp, layers)) {
                *why = error;
                return nullptr;
            }
        } else {
            // common_speculative_init asserts on this, which aborts the VM.
            if (llama_model_n_embd_out(draft) != llama_model_n_embd_out(target)) {
                *why = "incompatible_draft_model";
                return nullptr;
            }
            cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        }
        m = new erllama_mtp();
        m->tgt = tgt;
        m->dspark = dspark;
        m->layers = std::move(layers);
        m->n_seq = cp.n_seq_max;
        m->n_max = n_max;
        llama_context *dft = llama_init_from_model(draft, cp);
        if (!dft) {
            *why = dspark && split ? "standalone_draft_context_failed" : "mtp_context_failed";
            delete m;
            return nullptr;
        }
        m->dft = dft;
        m->batch = common_batch(dft);
        m->prompts.resize(m->n_seq);
        m->results.resize(m->n_seq);
        m->first_pos.assign(m->n_seq, -1);
        m->skip.resize(m->n_seq);

        common_params_speculative params;
        params.types = {dspark ? COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK : COMMON_SPECULATIVE_TYPE_DRAFT_MTP};
        params.draft.device_features = !split;
        params.draft.ctx_tgt = tgt;
        params.draft.ctx_dft = dft;
        params.draft.n_max = n_max;
        params.draft.n_min = 0;
        /* Every round drafts n_max tokens, so the verify batch keeps one
         * shape and its graph is reused. */
        params.draft.p_min = 0.0f;
        m->spec = common_speculative_init(params, m->n_seq);
        if (!m->spec) {
            *why = "spec_init_failed";
            erllama_mtp_disable_target(m);
            llama_free(dft);
            delete m;
            return nullptr;
        }
        m->n_max = common_speculative_n_max(m->spec);
        return m;
    } catch (...) {
        if (m) {
            if (m->dft) {
                erllama_mtp_disable_target(m);
            }
            if (m->spec) {
                common_speculative_free(m->spec);
            }
            if (m->dft) {
                llama_free(m->dft);
            }
            delete m;
        }
        return nullptr;
    }
}

extern "C" void erllama_mtp_free(struct erllama_mtp *m) {
    if (!m) {
        return;
    }
    try {
        common_speculative_free(m->spec);
        llama_free(m->dft);
    } catch (...) {
    }
    delete m;
}

extern "C" void erllama_mtp_target_nextn(struct llama_context *tgt, int on) {
    try {
        llama_set_embeddings_nextn(tgt, on != 0, false);
    } catch (...) {
    }
}

extern "C" void erllama_mtp_process(struct erllama_mtp *m, const struct erllama_batch *b) {
    if (!m || !b || b->n_tokens <= 0 || !b->rows) {
        return;
    }
    const uint64_t t0 = now_us();
    bool ok = false;
    std::fill(m->first_pos.begin(), m->first_pos.end(), -1);
    std::fill(m->skip.begin(), m->skip.end(), 0);
    try {
        m->batch.clear();
        bool skipped = false;
        llama_memory_t mem = llama_get_memory(m->dft);
        for (int32_t i = 0; i < b->n_tokens; i++) {
            const auto &row = b->rows[i];
            const llama_seq_id s = row.seq;
            if (s < 0 || (uint32_t) s >= m->n_seq) {
                m->counters.process_failures++;
                return;
            }
            if (m->first_pos[s] < 0) {
                m->first_pos[s] = row.pos;
                if (m->dspark && row.pos > 0 && llama_memory_seq_pos_max(mem, s) < row.pos - 1) {
                    m->skip[s] = 1;
                }
            } else if (m->dspark && (b->rows[i - 1].seq != s || b->rows[i - 1].pos + 1 != row.pos)) {
                m->skip[s] = 1;
            }
            skipped = skipped || m->skip[s];
            m->batch.add(row.token, row.pos, s, row.output);
        }
        for (uint32_t s = 0; s < m->n_seq; s++) {
            if (m->first_pos[s] >= 0) {
                erllama_mtp_seq_rm(m, static_cast<llama_seq_id>(s), m->skip[s] ? 0 : m->first_pos[s], -1);
            }
        }
        if (skipped) {
            // DSpark reads each sequence's contiguous slice of target features.
            // Keep the original row offsets when omitting an incomplete sequence.
            for (auto &row : m->batch.tokens) {
                if (m->skip[row.seq_id]) {
                    row.seq_id = -1;
                }
            }
            m->counters.process_failures++;
        }
        ok = common_speculative_process(m->spec, m->batch);
    } catch (...) {
    }
    if (!ok) {
        m->counters.process_failures++;
        // A sequence left behind fails llama.cpp's position check on every
        // later batch it joins, and takes the batch's other sequences with it.
        for (uint32_t s = 0; s < m->n_seq; ++s) {
            if (m->first_pos[s] >= 0) {
                erllama_mtp_seq_rm(m, static_cast<llama_seq_id>(s), 0, -1);
            }
        }
    }
    m->counters.process_calls++;
    m->counters.process_us += now_us() - t0;
}

extern "C" int32_t erllama_mtp_draft(struct erllama_mtp *m, int32_t seq, llama_token id_last,
                                     int32_t pos0, int32_t n_max, llama_token *out) {
    if (!m || seq < 0 || (uint32_t) seq >= m->n_seq || n_max <= 0) {
        return 0;
    }
    if (m->dspark && (pos0 <= 0 || erllama_mtp_seq_pos_max(m, seq) != pos0 - 1)) {
        return 0;
    }
    const uint64_t t0 = now_us();
    int32_t n = 0;
    try {
        auto &dp = common_speculative_get_draft_params(m->spec, seq);
        m->results[seq].clear();
        dp.drafting = true;
        dp.n_max = n_max < m->n_max ? n_max : m->n_max;
        dp.pos0 = pos0;
        dp.id_last = id_last;
        dp.prompt = &m->prompts[seq];
        dp.result = &m->results[seq];
        common_speculative_draft(m->spec);
        const auto &r = m->results[seq];
        for (size_t i = 0; i < r.size() && n < dp.n_max; i++) {
            out[n++] = r[i];
        }
    } catch (...) {
        n = 0;
    }
    m->counters.drafts++;
    m->counters.draft_us += now_us() - t0;
    return n;
}

extern "C" void erllama_mtp_draft_many(struct erllama_mtp *m, int32_t n, const int32_t *seqs,
                                       const llama_token *id_last, const int32_t *pos0, int32_t n_max,
                                       llama_token *out, int32_t *n_out) {
    for (int32_t i = 0; i < n; i++) {
        n_out[i] = 0;
    }
    if (!m || m->dspark || n <= 0 || n_max <= 0) {
        return;
    }
    const uint64_t t0 = now_us();
    try {
        const int32_t cap = n_max < m->n_max ? n_max : m->n_max;
        for (int32_t i = 0; i < n; i++) {
            if (seqs[i] < 0 || (uint32_t) seqs[i] >= m->n_seq) {
                continue;
            }
            auto &dp = common_speculative_get_draft_params(m->spec, seqs[i]);
            m->results[seqs[i]].clear();
            dp.drafting = true;
            dp.n_max = cap;
            dp.pos0 = pos0[i];
            dp.id_last = id_last[i];
            dp.prompt = &m->prompts[seqs[i]];
            dp.result = &m->results[seqs[i]];
        }
        common_speculative_draft(m->spec);
        for (int32_t i = 0; i < n; i++) {
            if (seqs[i] < 0 || (uint32_t) seqs[i] >= m->n_seq) {
                continue;
            }
            const auto &r = m->results[seqs[i]];
            for (size_t k = 0; k < r.size() && n_out[i] < cap; k++) {
                out[(size_t) i * (size_t) n_max + (size_t) n_out[i]++] = r[k];
            }
        }
    } catch (...) {
        for (int32_t i = 0; i < n; i++) {
            n_out[i] = 0;
        }
    }
    m->counters.drafts++;
    m->counters.draft_us += now_us() - t0;
}

extern "C" void erllama_mtp_accept(struct erllama_mtp *m, int32_t seq, int32_t n_acc) {
    if (!m || seq < 0 || (uint32_t) seq >= m->n_seq || n_acc < 0) {
        return;
    }
    try {
        common_speculative_accept(m->spec, seq, (uint16_t) n_acc);
    } catch (...) {
    }
}

extern "C" void erllama_mtp_seq_rm(struct erllama_mtp *m, int32_t seq, int32_t p0, int32_t p1) {
    if (!m || seq < 0 || (uint32_t) seq >= m->n_seq) {
        return;
    }
    try {
        (void) llama_memory_seq_rm(llama_get_memory(m->dft), seq, p0, p1);
        if (m->dspark && p0 <= 0 && p1 < 0) {
            common_speculative_set_state(m->spec, seq, {});
        }
    } catch (...) {
    }
}

extern "C" int32_t erllama_mtp_seq_pos_max(struct erllama_mtp *m, int32_t seq) {
    if (!m || seq < 0 || (uint32_t) seq >= m->n_seq) {
        return -1;
    }
    try {
        return (int32_t) llama_memory_seq_pos_max(llama_get_memory(m->dft), seq);
    } catch (...) {
        return -1;
    }
}

extern "C" void erllama_mtp_counters(const struct erllama_mtp *m, erllama_mtp_counters_t *out) {
    if (m) {
        *out = m->counters;
    } else {
        std::memset(out, 0, sizeof(*out));
    }
}

extern "C" int erllama_mtp_chain_is_greedy(struct llama_sampler *chain) {
    static const char *keeps_max[] = {"top-k", "top-p", "min-p", "typical", "top-n-sigma"};
    try {
        const int32_t n = llama_sampler_chain_n(chain);
        if (n < 1 || std::strcmp(llama_sampler_name(llama_sampler_chain_get(chain, n - 1)), "greedy") != 0) {
            return 0;
        }
        for (int32_t i = 0; i < n - 1; i++) {
            const char *name = llama_sampler_name(llama_sampler_chain_get(chain, i));
            bool ok = false;
            for (const char *k : keeps_max) {
                ok = ok || std::strcmp(name, k) == 0;
            }
            if (!ok) {
                return 0;
            }
        }
        return 1;
    } catch (...) {
        return 0;
    }
}


extern "C" int erllama_dspark_state_sizes(struct erllama_mtp *m, int seq, int end, size_t *kv, size_t *aux) {
    try {
        std::vector<uint8_t> features;
        if (end < 0 || erllama_mtp_seq_pos_max(m, seq) != end || !common_speculative_get_state(m->spec, seq, features)) {
            return 0;
        }
        *kv = llama_state_seq_get_size(m->dft, seq);
        *aux = features.size();
        return *kv > 0 && *aux > 0;
    } catch (...) {
        return 0;
    }
}

extern "C" int erllama_dspark_state_write(struct erllama_mtp *m, int seq, int end, uint8_t *kv, size_t nkv,
                                          uint8_t *aux, size_t naux) {
    try {
        std::vector<uint8_t> features;
        if (erllama_mtp_seq_pos_max(m, seq) != end || !common_speculative_get_state(m->spec, seq, features) ||
            features.size() != naux || llama_state_seq_get_data(m->dft, kv, nkv, seq) != nkv) {
            return 0;
        }
        std::memcpy(aux, features.data(), naux);
        return 1;
    } catch (...) {
        return 0;
    }
}

extern "C" int erllama_dspark_state_read(struct erllama_mtp *m, int seq, int end, const uint8_t *kv, size_t nkv,
                                         const uint8_t *aux, size_t naux) {
    try {
        std::vector<uint8_t> features;
        // The freshly cleared slot gives the expected feature allocation for this head.
        if (end < 0 || !common_speculative_get_state(m->spec, seq, features) || naux != features.size() ||
            llama_state_seq_set_data(m->dft, kv, nkv, seq) != nkv || erllama_mtp_seq_pos_max(m, seq) != end) {
            return 0;
        }
        std::memcpy(features.data(), aux, naux);
        common_speculative_set_state(m->spec, seq, features);
        return 1;
    } catch (...) {
        return 0;
    }
}

extern "C" int erllama_dspark_seq_copy(struct erllama_mtp *m, int src, int dst, int end) {
    try {
        std::vector<uint8_t> features;
        if (erllama_mtp_seq_pos_max(m, src) != end || !common_speculative_get_state(m->spec, src, features)) {
            return 0;
        }
        erllama_mtp_seq_rm(m, dst, 0, -1);
        llama_memory_seq_cp(llama_get_memory(m->dft), src, dst, -1, -1);
        if (erllama_mtp_seq_pos_max(m, dst) != end) {
            return 0;
        }
        common_speculative_set_state(m->spec, dst, features);
        return 1;
    } catch (...) {
        return 0;
    }
}
