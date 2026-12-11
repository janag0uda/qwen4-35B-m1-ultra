#pragma once
#include "model_weights.hpp"
#include "ple_streamer.hpp"
#include "tokenizer.hpp"
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace qflash {

struct SamplingParams {
    float temperature = 0.0f; // <= 0 -> zero-overhead GPU argmax
    float top_p = 1.0f;
    int top_k = 0;            // <= 0 -> disabled
    uint64_t seed = 0;        // 0 -> random seed
};

struct PrefillResult {
    int32_t first_token = -1;
    int cached_tokens = 0;
    int computed_tokens = 0;
    double prefill_ms = 0.0;
    double ple_ms = 0.0;
};

struct BenchProfile {
    double hc_ms = 0;
    double ple_ms = 0;
    double linear_attn_ms = 0;
    double full_attn_ms = 0;
    double moe_ms = 0;
    double lm_head_ms = 0;
    double ple_cpu_ms = 0;
    double total_ms = 0;
};

struct GenStats {
    int prompt_tokens = 0;
    int gen_tokens = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double ple_cpu_ms = 0.0;
    uint64_t ple_hits = 0;
    uint64_t ple_misses = 0;
};

class Qwen4Engine {
    struct Impl;
    Impl* impl_ = nullptr;

public:
    Qwen4Engine();
    ~Qwen4Engine();

    bool load(const std::string& model_dir, int max_ctx = 8192, bool warm_pages = true, bool lock_core = false);
    void reset();
    void clear_prefix_cache();

    const Qwen4Config& config() const;
    const QwenTokenizer& tokenizer() const;
    uint64_t core_weight_bytes() const;
    uint64_t ple_hits() const;
    uint64_t ple_misses() const;
    int current_pos() const;
    int max_ctx() const;

    // Prefill prompt tokens (uses AMX batched prefill for M > 1), returns next greedy token id.
    int32_t prefill(const std::vector<int32_t>& tokens, double* prefill_ms_out = nullptr, double* ple_ms_out = nullptr);

    // Batched prompt prefill with automatic exact prefix-state caching across turns and optional sampling.
    PrefillResult prefill_cached(const std::vector<int32_t>& tokens,
                                 const std::vector<int>& checkpoint_hints = {},
                                 const SamplingParams& sampling = {});

    // Single-token M=1 decode (ONE single MTLCommandBuffer, ZERO CPU syncs inside!), returns next token id.
    int32_t decode_step(int32_t tok_id, double* ple_ms_out = nullptr, const SamplingParams& sampling = {});

    // Profile a single M=1 decode step broken down by component (uses per-stage GPU waits; debug/opt only).
    BenchProfile profile_decode_step(int32_t tok_id);

    // High-level greedy generation with optional streaming callback.
    std::string generate(
        const std::vector<int32_t>& prompt_ids,
        int max_new_tokens,
        GenStats* stats_out = nullptr,
        const std::function<void(const std::string&)>& on_token = nullptr);
};

} // namespace qflash
