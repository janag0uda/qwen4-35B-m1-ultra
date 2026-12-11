#import "engine.hpp"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>

namespace qflash {

namespace {

static constexpr uint32_t MAX_BATCH = 1536;

struct Multi4Params {
    uint32_t n0, n1, n2, n3;
    uint32_t tg1, tg2, tg3;
};

struct ExpertTile32 {
    uint32_t eid;
    uint32_t cnt;
    uint32_t tok[32];
    uint32_t slot[32];
};

struct IndirectArgs {
    uint32_t x, y, z;
};

static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

static std::string load_text_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return "";
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

} // namespace

struct Qwen4Engine::Impl {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;

    ModelWeights weights;
    QwenTokenizer tokenizer;
    PLENgramStreamer ple;

    int max_ctx = 8192;
    uint32_t seq_pos = 0;

    // M=1 Decode PSOs
    id<MTLComputePipelineState> pso_embed_q8 = nil;
    id<MTLComputePipelineState> pso_hc_norm = nil;
    id<MTLComputePipelineState> pso_hc_down_inj = nil;
    id<MTLComputePipelineState> pso_hc_up_red = nil;
    id<MTLComputePipelineState> pso_qgemv_q8 = nil;
    id<MTLComputePipelineState> pso_multi4_q8 = nil;
    id<MTLComputePipelineState> pso_multi4_lin_q8 = nil;
    id<MTLComputePipelineState> pso_ple_gc = nil;
    id<MTLComputePipelineState> pso_dn_conv = nil;
    id<MTLComputePipelineState> pso_dn_rec_st = nil;
    id<MTLComputePipelineState> pso_dn_rec_nm = nil;
    id<MTLComputePipelineState> pso_attn_prep_all = nil;
    id<MTLComputePipelineState> pso_qsa_score = nil;
    id<MTLComputePipelineState> pso_qsa_sel = nil;
    id<MTLComputePipelineState> pso_attn_sdpa = nil;
    id<MTLComputePipelineState> pso_moe_router = nil;
    id<MTLComputePipelineState> pso_moe_topk8 = nil;
    id<MTLComputePipelineState> pso_moe_gu9 = nil;
    id<MTLComputePipelineState> pso_moe_dn9 = nil;
    id<MTLComputePipelineState> pso_lm1_q8 = nil;
    id<MTLComputePipelineState> pso_lm2 = nil;
    id<MTLComputePipelineState> pso_cast_f16 = nil;

    // M>1 Prefill PSOs
    id<MTLComputePipelineState> pso_b_embed_q8 = nil;
    id<MTLComputePipelineState> pso_b_hc_norm = nil;
    id<MTLComputePipelineState> pso_b_sgmm64_q8 = nil;
    id<MTLComputePipelineState> pso_b_hc_up_epi = nil;
    id<MTLComputePipelineState> pso_b_ple_gc = nil;
    id<MTLComputePipelineState> pso_b_dn_conv = nil;
    id<MTLComputePipelineState> pso_b_dn_prep = nil;
    id<MTLComputePipelineState> pso_b_dn_scan = nil;
    id<MTLComputePipelineState> pso_b_dn_ng = nil;
    id<MTLComputePipelineState> pso_b_attn_q = nil;
    id<MTLComputePipelineState> pso_b_attn_kv = nil;
    id<MTLComputePipelineState> pso_b_qsa_idx = nil;
    id<MTLComputePipelineState> pso_b_qsa_cmp = nil;
    id<MTLComputePipelineState> pso_b_qsa_score = nil;
    id<MTLComputePipelineState> pso_b_qsa_sel = nil;
    id<MTLComputePipelineState> pso_b_attn_sdpa = nil;
    id<MTLComputePipelineState> pso_b_moe_router = nil;
    id<MTLComputePipelineState> pso_b_moe_topk8 = nil;
    id<MTLComputePipelineState> pso_b_moe_grp16 = nil;
    id<MTLComputePipelineState> pso_b_moe_amx_gu = nil;
    id<MTLComputePipelineState> pso_b_moe_amx_dn = nil;
    id<MTLComputePipelineState> pso_b_swiglu = nil;
    id<MTLComputePipelineState> pso_b_moe_red = nil;

    // Persistent states (1 per layer where applicable)
    std::vector<id<MTLBuffer>> dn_conv_state; // 30 linear layers: [3, 8192] FP32
    std::vector<id<MTLBuffer>> dn_rec_state;  // 30 linear layers: [32, 128, 128] FP32
    std::vector<id<MTLBuffer>> k_cache;       // 10 full layers: [2, max_ctx, 256] FP16
    std::vector<id<MTLBuffer>> v_cache;       // 10 full layers: [2, max_ctx, 256] FP16
    std::vector<id<MTLBuffer>> qsa_raw_k;     // 10 full layers: [max_ctx, 128] FP16
    std::vector<id<MTLBuffer>> qsa_blk_k;     // 10 full layers: [max_ctx/4, 128] FP16
    id<MTLBuffer> ple_conv_state = nil;       // [9, 8192] FP32

    // Scratch buffers (sized for MAX_BATCH=512 so M=1 and M>1 share seamlessly!)
    id<MTLBuffer> buf_tok_ids = nil;    // [MAX_BATCH] uint32
    id<MTLBuffer> buf_hc = nil;         // [MAX_BATCH, 8192] FP32
    id<MTLBuffer> buf_hc_norm = nil;    // [MAX_BATCH, 8192] FP32
    id<MTLBuffer> buf_hc_norm_h = nil;  // [8192] FP16 (M=1 peak-BW!)
    id<MTLBuffer> buf_hc_down = nil;    // [MAX_BATCH, 256] FP32
    id<MTLBuffer> buf_hc_down_h = nil;  // [256] FP16 (M=1 peak-BW!)
    id<MTLBuffer> buf_hc_up = nil;      // [MAX_BATCH, 8192] FP32 (prefill only)
    id<MTLBuffer> buf_hc_inj = nil;     // [MAX_BATCH, 4] FP32
    id<MTLBuffer> buf_x = nil;          // [MAX_BATCH, 2048] FP32
    id<MTLBuffer> buf_x_h = nil;        // [2048] FP16 (M=1 peak-BW!)
    id<MTLBuffer> buf_out_h = nil;      // [4096] FP16 (M=1 attn/gdn -> out_proj!)

    // PLE scratch
    id<MTLBuffer> buf_ple_emb = nil;    // [MAX_BATCH, 2048] FP32
    id<MTLBuffer> buf_ple_emb_h = nil;  // [2048] FP16
    id<MTLBuffer> buf_ple_k = nil;      // [MAX_BATCH, 8192] FP32
    id<MTLBuffer> buf_ple_v = nil;      // [MAX_BATCH, 2048] FP32

    // Attention / DeltaNet scratch
    id<MTLBuffer> buf_qkv = nil;        // [MAX_BATCH, 8192] FP32
    id<MTLBuffer> buf_conv_out = nil;   // [MAX_BATCH, 8192] FP32
    id<MTLBuffer> buf_z = nil;          // [MAX_BATCH, 4096] FP32 (also Q_out/attn_out)
    id<MTLBuffer> buf_gate = nil;       // [MAX_BATCH, 4096] FP32 (also dn y_out)
    id<MTLBuffer> buf_a = nil;          // [MAX_BATCH, 512] FP32 (also k_raw / iq_out)
    id<MTLBuffer> buf_b = nil;          // [MAX_BATCH, 512] FP32 (also v_raw)
    id<MTLBuffer> buf_idx_qk = nil;     // [MAX_BATCH, 640] FP32
    id<MTLBuffer> buf_idx_iq = nil;     // [MAX_BATCH, 512] FP32
    id<MTLBuffer> buf_qsa_scores = nil; // [MAX_BATCH, max_ctx/4] FP32
    id<MTLBuffer> buf_qsa_sel = nil;    // [MAX_BATCH, 512] uint32

    // MoE scratch
    id<MTLBuffer> buf_router_logits = nil; // [MAX_BATCH, 256] FP32
    id<MTLBuffer> buf_top_idx = nil;       // [MAX_BATCH, 8] uint32
    id<MTLBuffer> buf_top_w = nil;         // [MAX_BATCH, 8] FP32
    id<MTLBuffer> buf_shared_w = nil;      // [MAX_BATCH] FP32
    id<MTLBuffer> buf_moe_act = nil;       // [MAX_BATCH, 9, 512] FP16
    id<MTLBuffer> buf_moe_tiles = nil;     // [MAX_BATCH * 8 + 256] ExpertTile16
    id<MTLBuffer> buf_ind_gu = nil;        // IndirectArgs
    id<MTLBuffer> buf_ind_dn = nil;        // IndirectArgs
    id<MTLBuffer> buf_slot_out = nil;      // [MAX_BATCH, 8, 2048] FP32
    id<MTLBuffer> buf_sh_gate = nil;       // [MAX_BATCH, 512] FP32
    id<MTLBuffer> buf_sh_up = nil;         // [MAX_BATCH, 512] FP32
    id<MTLBuffer> buf_sh_out = nil;        // [MAX_BATCH, 2048] FP32

    // LM Head scratch
    id<MTLBuffer> buf_lm_val = nil;        // [32768] FP32
    id<MTLBuffer> buf_lm_idx = nil;        // [32768] uint32
    id<MTLBuffer> buf_logits = nil;        // [vocab_size] FP32 (shared, only written when temperature > 0)
    id<MTLBuffer> buf_out_tok = nil;       // [1] uint32
    id<MTLBuffer> buf_out_val = nil;       // [1] FP32
    id<MTLBuffer> buf_dummy = nil;         // [64] FP32

    // Exact prefix-state checkpoints (~63 MB each: 30x DeltaNet conv+rec + PLE conv+hist)
    // KV & QSA caches are append-only by seq_pos; any checkpoint above restore_pos is pruned!
    struct PrefixCheckpoint {
        std::vector<int32_t> tokens;
        int64_t ple_hist[2] = {0, 0};
        std::vector<uint8_t> ple_conv;
        std::vector<std::vector<uint8_t>> dn_conv;
        std::vector<std::vector<uint8_t>> dn_rec;
    };
    static constexpr size_t MAX_CHECKPOINTS = 4;
    std::vector<PrefixCheckpoint> checkpoints;
    std::mt19937_64 rng{std::random_device{}()};
    std::vector<std::pair<float, int32_t>> samp_buf;

    id<MTLComputePipelineState> make_pso(const char* name) {
        NSString* ns = [NSString stringWithUTF8String:name];
        id<MTLFunction> fn = [library newFunctionWithName:ns];
        if (!fn) {
            fprintf(stderr, "Missing Metal kernel: %s\n", name);
            return nil;
        }
        NSError* err = nil;
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            fprintf(stderr, "Failed PSO %s: %s\n", name, [[err localizedDescription] UTF8String]);
            return nil;
        }
        return pso;
    }

    id<MTLBuffer> alloc_shared(size_t bytes) {
        size_t sz = std::max<size_t>(bytes, 256);
        id<MTLBuffer> b = [device newBufferWithLength:sz options:MTLResourceStorageModeShared];
        if (b) std::memset([b contents], 0, sz);
        return b;
    }

    id<MTLBuffer> alloc_private(size_t bytes) {
        size_t sz = std::max<size_t>(bytes, 256);
        return [device newBufferWithLength:sz options:MTLResourceStorageModePrivate];
    }

    bool compile_kernels(const std::string& base_dir) {
        std::vector<std::string> search_paths = {
            base_dir + "/src",
            "/Users/admin/projects/qwen4-m1-engine/src",
            "src",
            "."
        };
        std::string k1, k2;
        for (const auto& d : search_paths) {
            k1 = load_text_file(d + "/kernels.metal");
            k2 = load_text_file(d + "/kernels_batch.metal");
            if (!k1.empty() && !k2.empty()) break;
        }
        if (k1.empty() || k2.empty()) {
            fprintf(stderr, "Failed to locate kernels.metal / kernels_batch.metal\n");
            return false;
        }
        std::string combined = k1 + "\n" + k2;
        NSString* src = [NSString stringWithUTF8String:combined.c_str()];
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeFast;
        } else {
            #pragma clang diagnostic push
            #pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = YES;
            #pragma clang diagnostic pop
        }
        NSError* err = nil;
        library = [device newLibraryWithSource:src options:opts error:&err];
        if (!library) {
            fprintf(stderr, "Metal compile error:\n%s\n", [[err localizedDescription] UTF8String]);
            return false;
        }

        // M=1 PSOs
        pso_embed_q8    = make_pso("embed_tile_hc_q8");
        pso_hc_norm     = make_pso("hc_norm_only");
        pso_hc_down_inj = make_pso("hc_mix_down_and_inj_q8");
        pso_hc_up_red   = make_pso("hc_mix_up_reduce_q8");
        pso_qgemv_q8    = make_pso("qgemv_q8_g64");
        pso_multi4_q8   = make_pso("qgemv_multi4_2048_q8");
        pso_multi4_lin_q8 = make_pso("qgemv_multi4_lin_2048_q8");
        pso_ple_gc      = make_pso("ple_gate_conv_add");
        pso_dn_conv     = make_pso("deltanet_conv1d_silu");
        pso_dn_rec_st   = make_pso("deltanet_rec_state_128tg");
        pso_dn_rec_nm   = make_pso("deltanet_rec_norm_32tg");
        pso_attn_prep_all = make_pso("attn_prep_all_m1");
        pso_qsa_score   = make_pso("qsa_score_blocks");
        pso_qsa_sel     = make_pso("qsa_select_top512");
        pso_attn_sdpa   = make_pso("attn_gqa_sdpa_gated");
        pso_moe_router  = make_pso("moe_router_bf16_and_shared_gate");
        pso_moe_topk8   = make_pso("moe_topk8_fast");
        pso_moe_gu9     = make_pso("moe_all9_gate_up_swiglu_q8");
        pso_moe_dn9     = make_pso("moe_down9_reduce_hc_inject_q8");
        pso_lm1_q8      = make_pso("lm_head_argmax_stage1_q8");
        pso_lm2         = make_pso("lm_head_argmax_stage2");
        pso_cast_f16    = make_pso("cast_f32_to_f16");

        // M>1 Prefill PSOs
        pso_b_embed_q8   = make_pso("embed_tile_hc_batch_q8");
        pso_b_hc_norm    = make_pso("hc_norm_batch");
        pso_b_sgmm64_q8  = make_pso("qgemm_prefill_sgmm64_q8");
        pso_b_hc_up_epi  = make_pso("hc_up_reduce_epilogue");
        pso_b_ple_gc     = make_pso("ple_gate_conv_add_batch");
        pso_b_dn_conv    = make_pso("deltanet_conv1d_batch");
        pso_b_dn_prep    = make_pso("deltanet_prefill_prep");
        pso_b_dn_scan    = make_pso("deltanet_prefill_scan");
        pso_b_dn_ng      = make_pso("deltanet_prefill_norm_gate");
        pso_b_attn_q     = make_pso("attn_prep_q_batch");
        pso_b_attn_kv    = make_pso("attn_prep_kv_batch");
        pso_b_qsa_idx    = make_pso("qsa_indexer_batch");
        pso_b_qsa_cmp    = make_pso("qsa_compress_blocks_batch");
        pso_b_qsa_score  = make_pso("qsa_score_blocks_batch");
        pso_b_qsa_sel    = make_pso("qsa_select_top512_batch");
        pso_b_attn_sdpa  = make_pso("attn_gqa_sdpa_batch");
        pso_b_moe_router = make_pso("moe_router_bf16_batch");
        pso_b_moe_topk8  = make_pso("moe_topk8_batch");
        pso_b_moe_grp16  = make_pso("moe_group_experts32");
        pso_b_moe_amx_gu = make_pso("moe_routed_amx32_gu_q8");
        pso_b_moe_amx_dn = make_pso("moe_routed_amx32_down_q8");
        pso_b_swiglu     = make_pso("swiglu_batch");
        pso_b_moe_red    = make_pso("moe_reduce_hc_batch");

        return pso_embed_q8 && pso_hc_norm && pso_hc_down_inj && pso_hc_up_red &&
               pso_qgemv_q8 && pso_multi4_q8 && pso_multi4_lin_q8 && pso_ple_gc && pso_dn_conv && pso_dn_rec_st && pso_dn_rec_nm &&
               pso_attn_prep_all && pso_qsa_score && pso_qsa_sel &&
               pso_attn_sdpa && pso_moe_router && pso_moe_topk8 && pso_moe_gu9 && pso_moe_dn9 &&
               pso_lm1_q8 && pso_lm2 && pso_cast_f16 && pso_b_embed_q8 && pso_b_hc_norm && pso_b_sgmm64_q8 &&
               pso_b_hc_up_epi && pso_b_ple_gc && pso_b_dn_conv && pso_b_dn_prep && pso_b_dn_scan &&
               pso_b_dn_ng && pso_b_attn_q && pso_b_attn_kv && pso_b_qsa_idx && pso_b_qsa_cmp &&
               pso_b_qsa_score && pso_b_qsa_sel && pso_b_attn_sdpa && pso_b_moe_router &&
               pso_b_moe_topk8 && pso_b_moe_grp16 && pso_b_moe_amx_gu && pso_b_moe_amx_dn &&
               pso_b_swiglu && pso_b_moe_red;
    }

    void alloc_states() {
        const auto& c = weights.cfg;
        dn_conv_state.resize(c.num_layers, nil);
        dn_rec_state.resize(c.num_layers, nil);
        k_cache.resize(c.num_layers, nil);
        v_cache.resize(c.num_layers, nil);
        qsa_raw_k.resize(c.num_layers, nil);
        qsa_blk_k.resize(c.num_layers, nil);

        for (int i = 0; i < c.num_layers; ++i) {
            if (weights.layers[i].is_linear) {
                dn_conv_state[i] = alloc_shared(3ULL * 8192 * sizeof(float));
                dn_rec_state[i]  = alloc_shared(32ULL * 128 * 128 * sizeof(float));
            } else {
                k_cache[i]   = alloc_shared(2ULL * max_ctx * 256 * sizeof(uint16_t));
                v_cache[i]   = alloc_shared(2ULL * max_ctx * 256 * sizeof(uint16_t));
                qsa_raw_k[i] = alloc_shared((uint64_t)max_ctx * 128 * sizeof(uint16_t));
                qsa_blk_k[i] = alloc_shared((uint64_t)(max_ctx / 4 + 4) * 128 * sizeof(uint16_t));
            }
        }
        ple_conv_state = alloc_shared(9ULL * 8192 * sizeof(float));

        buf_tok_ids    = alloc_shared(MAX_BATCH * sizeof(uint32_t));
        buf_hc         = alloc_private((size_t)MAX_BATCH * 8192 * sizeof(float));
        buf_hc_norm    = alloc_private((size_t)MAX_BATCH * 8192 * sizeof(float));
        buf_hc_norm_h  = alloc_private(8192 * sizeof(uint16_t));
        buf_hc_down    = alloc_private((size_t)MAX_BATCH * 256 * sizeof(float));
        buf_hc_down_h  = alloc_private(256 * sizeof(uint16_t));
        buf_hc_up      = alloc_private((size_t)MAX_BATCH * 8192 * sizeof(float));
        buf_hc_inj     = alloc_private((size_t)MAX_BATCH * 4 * sizeof(float));
        buf_x          = alloc_private((size_t)MAX_BATCH * 2048 * sizeof(float));
        buf_x_h        = alloc_private(2048 * sizeof(uint16_t));
        buf_out_h      = alloc_private(4096 * sizeof(uint16_t));

        buf_ple_emb    = alloc_shared((size_t)MAX_BATCH * 2048 * sizeof(float));
        buf_ple_emb_h  = alloc_private(2048 * sizeof(uint16_t));
        buf_ple_k      = alloc_private((size_t)MAX_BATCH * 8192 * sizeof(float));
        buf_ple_v      = alloc_private((size_t)MAX_BATCH * 2048 * sizeof(float));

        buf_qkv        = alloc_private((size_t)MAX_BATCH * 8192 * sizeof(float));
        buf_conv_out   = alloc_private((size_t)MAX_BATCH * 8192 * sizeof(float));
        buf_z          = alloc_private((size_t)MAX_BATCH * 4096 * sizeof(float));
        buf_gate       = alloc_private((size_t)MAX_BATCH * 4096 * sizeof(float));
        buf_a          = alloc_private((size_t)MAX_BATCH * 512 * sizeof(float));
        buf_b          = alloc_private((size_t)MAX_BATCH * 512 * sizeof(float));
        buf_idx_qk     = alloc_private((size_t)MAX_BATCH * 640 * sizeof(float));
        buf_idx_iq     = alloc_private((size_t)MAX_BATCH * 512 * sizeof(float));
        buf_qsa_scores = alloc_private((size_t)MAX_BATCH * (max_ctx / 4 + 4) * sizeof(float));
        buf_qsa_sel    = alloc_private((size_t)MAX_BATCH * 512 * sizeof(uint32_t));

        buf_router_logits = alloc_private((size_t)MAX_BATCH * 256 * sizeof(float));
        buf_top_idx    = alloc_private((size_t)MAX_BATCH * 8 * sizeof(uint32_t));
        buf_top_w      = alloc_private((size_t)MAX_BATCH * 8 * sizeof(float));
        buf_shared_w   = alloc_private((size_t)MAX_BATCH * sizeof(float));
        buf_moe_act    = alloc_private((size_t)MAX_BATCH * 9 * 512 * sizeof(uint16_t));
        buf_moe_tiles  = alloc_private((size_t)((MAX_BATCH * 8) / 32 + 256 + 16) * sizeof(ExpertTile32));
        buf_ind_gu     = alloc_private(sizeof(IndirectArgs));
        buf_ind_dn     = alloc_private(sizeof(IndirectArgs));
        buf_slot_out   = alloc_private((size_t)MAX_BATCH * 8 * 2048 * sizeof(float));
        buf_sh_gate    = alloc_private((size_t)MAX_BATCH * 512 * sizeof(float));
        buf_sh_up      = alloc_private((size_t)MAX_BATCH * 512 * sizeof(float));
        buf_sh_out     = alloc_private((size_t)MAX_BATCH * 2048 * sizeof(float));

        buf_lm_val     = alloc_private(32768 * sizeof(float));
        buf_lm_idx     = alloc_private(32768 * sizeof(uint32_t));
        buf_logits     = alloc_shared((size_t)c.vocab_size * sizeof(float));
        buf_out_tok    = alloc_shared(16);
        buf_out_val    = alloc_shared(16);
        buf_dummy      = alloc_shared(64);
    }

    void reset_states() {
        seq_pos = 0;
        ple.reset();
        for (auto b : dn_conv_state) if (b) std::memset([b contents], 0, [b length]);
        for (auto b : dn_rec_state)  if (b) std::memset([b contents], 0, [b length]);
        if (ple_conv_state) std::memset([ple_conv_state contents], 0, [ple_conv_state length]);
    }

    void clear_checkpoints() {
        checkpoints.clear();
    }

    void prune_checkpoints_above(size_t pos) {
        checkpoints.erase(
            std::remove_if(checkpoints.begin(), checkpoints.end(),
                           [pos](const PrefixCheckpoint& cp) { return cp.tokens.size() > pos; }),
            checkpoints.end());
    }

    void save_checkpoint(const int32_t* tok_data, size_t len) {
        if (len == 0 || len != seq_pos) return;
        for (const auto& cp : checkpoints) {
            if (cp.tokens.size() == len && std::memcmp(cp.tokens.data(), tok_data, len * sizeof(int32_t)) == 0) {
                return; // already saved
            }
        }
        PrefixCheckpoint cp;
        cp.tokens.assign(tok_data, tok_data + len);
        ple.get_hist(cp.ple_hist);
        if (ple_conv_state) {
            size_t sz = [ple_conv_state length];
            cp.ple_conv.resize(sz);
            std::memcpy(cp.ple_conv.data(), [ple_conv_state contents], sz);
        }
        cp.dn_conv.resize(weights.cfg.num_layers);
        cp.dn_rec.resize(weights.cfg.num_layers);
        for (int i = 0; i < weights.cfg.num_layers; ++i) {
            if (weights.layers[i].is_linear) {
                size_t cs = [dn_conv_state[i] length];
                cp.dn_conv[i].resize(cs);
                std::memcpy(cp.dn_conv[i].data(), [dn_conv_state[i] contents], cs);
                size_t rs = [dn_rec_state[i] length];
                cp.dn_rec[i].resize(rs);
                std::memcpy(cp.dn_rec[i].data(), [dn_rec_state[i] contents], rs);
            }
        }
        if (checkpoints.size() >= MAX_CHECKPOINTS) {
            // Keep index 0 (earliest system+tools checkpoint) and evict oldest mid checkpoint
            if (checkpoints.size() > 1) checkpoints.erase(checkpoints.begin() + 1);
            else checkpoints.erase(checkpoints.begin());
        }
        checkpoints.push_back(std::move(cp));
    }

    void restore_checkpoint(const PrefixCheckpoint& cp) {
        seq_pos = (uint32_t)cp.tokens.size();
        ple.set_hist(cp.ple_hist);
        if (ple_conv_state && !cp.ple_conv.empty()) {
            std::memcpy([ple_conv_state contents], cp.ple_conv.data(), cp.ple_conv.size());
        }
        for (int i = 0; i < weights.cfg.num_layers; ++i) {
            if (weights.layers[i].is_linear) {
                if (!cp.dn_conv[i].empty())
                    std::memcpy([dn_conv_state[i] contents], cp.dn_conv[i].data(), cp.dn_conv[i].size());
                if (!cp.dn_rec[i].empty())
                    std::memcpy([dn_rec_state[i] contents], cp.dn_rec[i].data(), cp.dn_rec[i].size());
            }
        }
    }

    int32_t sample_from_logits(const SamplingParams& s) {
        if (s.temperature <= 0.0f) return (int32_t)(*(uint32_t*)[buf_out_tok contents]);
        const int V = weights.cfg.vocab_size;
        const float* lg = (const float*)[buf_logits contents];
        const float inv_t = 1.0f / s.temperature;

        if (s.seed != 0) rng.seed(s.seed + seq_pos * 1315423911ULL);

        // Fast threshold prefilter: anything > 20 nats below max has exp(-20) < 2e-9 probability
        float max_l = *(const float*)[buf_out_val contents];
        float cutoff = max_l - 20.0f * s.temperature;
        samp_buf.clear();
        for (int i = 0; i < V; ++i) {
            if (lg[i] >= cutoff) samp_buf.emplace_back(lg[i], i);
        }
        if (samp_buf.empty()) return (int32_t)(*(uint32_t*)[buf_out_tok contents]);

        int k = (s.top_k > 0 && s.top_k < (int)samp_buf.size()) ? s.top_k : (int)samp_buf.size();
        if (k < (int)samp_buf.size()) {
            std::nth_element(samp_buf.begin(), samp_buf.begin() + k, samp_buf.end(),
                             [](const auto& a, const auto& b) { return a.first > b.first; });
            samp_buf.resize((size_t)k);
        }
        std::sort(samp_buf.begin(), samp_buf.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });

        float max_v = samp_buf[0].first;
        double sum = 0.0;
        for (auto& p : samp_buf) {
            float pr = std::exp((p.first - max_v) * inv_t);
            p.first = pr;
            sum += pr;
        }
        if (s.top_p > 0.0f && s.top_p < 1.0f && samp_buf.size() > 1) {
            double cum = 0.0;
            double thresh = (double)s.top_p * sum;
            size_t keep = 0;
            for (; keep < samp_buf.size(); ++keep) {
                cum += samp_buf[keep].first;
                if (cum >= thresh) { ++keep; break; }
            }
            if (keep > 0 && keep < samp_buf.size()) {
                samp_buf.resize(keep);
                sum = cum;
            }
        }
        std::uniform_real_distribution<double> u01(0.0, sum);
        double r = u01(rng);
        double acc = 0.0;
        for (const auto& p : samp_buf) {
            acc += p.first;
            if (acc >= r) return p.second;
        }
        return samp_buf.back().second;
    }

    // ---- M=1 Encode Helpers (all into ONE MTLComputeCommandEncoder!) ----
    void enc_hc_m1(id<MTLComputeCommandEncoder> enc, const HyperConnectionWeights& hc, bool has_inj) {
        uint32_t D = 2048;
        float eps = weights.cfg.rms_norm_eps;
        [enc setComputePipelineState:pso_hc_norm];
        [enc setBuffer:buf_hc offset:0 atIndex:0];
        [enc setBuffer:hc.hc_norm.buf offset:hc.hc_norm.off atIndex:1];
        [enc setBuffer:buf_hc_norm offset:0 atIndex:2];
        [enc setBuffer:buf_hc_norm_h offset:0 atIndex:3];
        [enc setBytes:&D length:4 atIndex:4];
        [enc setBytes:&eps length:4 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:pso_hc_down_inj];
        [enc setBuffer:buf_hc_norm_h offset:0 atIndex:0];
        [enc setBuffer:hc.input_mix_down.w_buf offset:hc.input_mix_down.w_off atIndex:1];
        [enc setBuffer:hc.input_mix_down.s_buf offset:hc.input_mix_down.s_off atIndex:2];
        [enc setBuffer:hc.input_mix_down.b_buf offset:hc.input_mix_down.b_off atIndex:3];
        [enc setBuffer:buf_hc_down_h offset:0 atIndex:4];
        [enc setBuffer:buf_hc_inj offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(has_inj ? 260 : 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:pso_hc_up_red];
        [enc setBuffer:buf_hc_down_h offset:0 atIndex:0];
        [enc setBuffer:hc.input_mix_up.w_buf offset:hc.input_mix_up.w_off atIndex:1];
        [enc setBuffer:hc.input_mix_up.s_buf offset:hc.input_mix_up.s_off atIndex:2];
        [enc setBuffer:hc.input_mix_up.b_buf offset:hc.input_mix_up.b_off atIndex:3];
        [enc setBuffer:buf_hc_norm offset:0 atIndex:4];
        [enc setBuffer:buf_x_h offset:0 atIndex:5];
        [enc setBytes:&D length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(1024, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }

    void enc_qgemv_m1(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x_h, const QTensor& W,
                      id<MTLBuffer> out, uint32_t op_mode) {
        uint32_t N = (uint32_t)W.out_dim;
        uint32_t K = (uint32_t)W.in_dim;
        [enc setComputePipelineState:pso_qgemv_q8];
        [enc setBuffer:x_h offset:0 atIndex:0];
        [enc setBuffer:W.w_buf offset:W.w_off atIndex:1];
        [enc setBuffer:W.s_buf offset:W.s_off atIndex:2];
        [enc setBuffer:W.b_buf offset:W.b_off atIndex:3];
        [enc setBuffer:out offset:0 atIndex:4];
        [enc setBuffer:buf_hc_inj offset:0 atIndex:5];
        [enc setBytes:&N length:4 atIndex:6];
        [enc setBytes:&K length:4 atIndex:7];
        [enc setBytes:&op_mode length:4 atIndex:8];
        uint32_t n_tg = (N + 3) / 4; // 2 SGs x 2 rows = 4 rows/TG -> 512 TGs for out_proj!
        [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }

    void enc_multi4_m1(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x_h,
                       const QTensor& Q0, id<MTLBuffer> O0,
                       const QTensor& Q1, id<MTLBuffer> O1,
                       const QTensor& Q2, id<MTLBuffer> O2,
                       const QTensor& Q3, id<MTLBuffer> O3) {
        uint32_t t0 = ((uint32_t)Q0.out_dim + 1) / 2; // 2 rows/TG (k5c_2r_32 -> 672 GB/s!)
        uint32_t t1 = ((uint32_t)Q1.out_dim + 1) / 2;
        uint32_t t2 = ((uint32_t)Q2.out_dim + 1) / 2;
        uint32_t t3 = ((uint32_t)Q3.out_dim + 1) / 2;
        Multi4Params p{(uint32_t)Q0.out_dim, (uint32_t)Q1.out_dim, (uint32_t)Q2.out_dim, (uint32_t)Q3.out_dim,
                       t0, t0 + t1, t0 + t1 + t2};
        [enc setComputePipelineState:pso_multi4_q8];
        [enc setBuffer:x_h offset:0 atIndex:0];
        [enc setBuffer:Q0.w_buf offset:Q0.w_off atIndex:1];
        [enc setBuffer:Q0.s_buf offset:Q0.s_off atIndex:2];
        [enc setBuffer:Q0.b_buf offset:Q0.b_off atIndex:3];
        [enc setBuffer:O0 offset:0 atIndex:4];
        [enc setBuffer:Q1.w_buf offset:Q1.w_off atIndex:5];
        [enc setBuffer:Q1.s_buf offset:Q1.s_off atIndex:6];
        [enc setBuffer:Q1.b_buf offset:Q1.b_off atIndex:7];
        [enc setBuffer:O1 offset:0 atIndex:8];
        [enc setBuffer:Q2.w_buf offset:Q2.w_off atIndex:9];
        [enc setBuffer:Q2.s_buf offset:Q2.s_off atIndex:10];
        [enc setBuffer:Q2.b_buf offset:Q2.b_off atIndex:11];
        [enc setBuffer:O2 offset:0 atIndex:12];
        [enc setBuffer:Q3.w_buf offset:Q3.w_off atIndex:13];
        [enc setBuffer:Q3.s_buf offset:Q3.s_off atIndex:14];
        [enc setBuffer:Q3.b_buf offset:Q3.b_off atIndex:15];
        [enc setBuffer:O3 offset:0 atIndex:16];
        [enc setBytes:&p length:sizeof(p) atIndex:17];
        [enc dispatchThreadgroups:MTLSizeMake(t0 + t1 + t2 + t3, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    void enc_ple_m1(id<MTLComputeCommandEncoder> enc, const PLEWeights& P) {
        uint32_t D = 2048;
        [enc setComputePipelineState:pso_cast_f16];
        [enc setBuffer:buf_ple_emb offset:0 atIndex:0];
        [enc setBuffer:buf_ple_emb_h offset:0 atIndex:1];
        [enc setBytes:&D length:4 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        enc_qgemv_m1(enc, buf_ple_emb_h, P.key_proj, buf_ple_k, 0);
        enc_qgemv_m1(enc, buf_ple_emb_h, P.value_proj, buf_ple_v, 0);
        float eps = weights.cfg.rms_norm_eps;
        [enc setComputePipelineState:pso_ple_gc];
        [enc setBuffer:buf_hc offset:0 atIndex:0];
        [enc setBuffer:buf_ple_k offset:0 atIndex:1];
        [enc setBuffer:buf_ple_v offset:0 atIndex:2];
        [enc setBuffer:P.norm_key.buf offset:P.norm_key.off atIndex:3];
        [enc setBuffer:P.norm_query.buf offset:P.norm_query.off atIndex:4];
        [enc setBuffer:P.norm_conv.buf offset:P.norm_conv.off atIndex:5];
        [enc setBuffer:P.conv1d_weight.buf offset:P.conv1d_weight.off atIndex:6];
        [enc setBuffer:ple_conv_state offset:0 atIndex:7];
        [enc setBytes:&D length:4 atIndex:8];
        [enc setBytes:&eps length:4 atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void enc_linear_attn_m1(id<MTLComputeCommandEncoder> enc, int i) {
        const auto& LA = weights.layers[i].linear_attn;
        uint32_t t0 = 8192 / 2, t1 = 4096 / 2, t2 = 32 / 2, t3 = 32 / 2;
        Multi4Params p{8192, 4096, 32, 32, t0, t0 + t1, t0 + t1 + t2};
        [enc setComputePipelineState:pso_multi4_lin_q8];
        [enc setBuffer:buf_x_h offset:0 atIndex:0];
        [enc setBuffer:LA.in_proj_qkv.w_buf offset:LA.in_proj_qkv.w_off atIndex:1];
        [enc setBuffer:LA.in_proj_qkv.s_buf offset:LA.in_proj_qkv.s_off atIndex:2];
        [enc setBuffer:LA.in_proj_qkv.b_buf offset:LA.in_proj_qkv.b_off atIndex:3];
        [enc setBuffer:buf_conv_out offset:0 atIndex:4];
        [enc setBuffer:LA.in_proj_z.w_buf offset:LA.in_proj_z.w_off atIndex:5];
        [enc setBuffer:LA.in_proj_z.s_buf offset:LA.in_proj_z.s_off atIndex:6];
        [enc setBuffer:LA.in_proj_z.b_buf offset:LA.in_proj_z.b_off atIndex:7];
        [enc setBuffer:buf_z offset:0 atIndex:8];
        [enc setBuffer:LA.in_proj_a.w_buf offset:LA.in_proj_a.w_off atIndex:9];
        [enc setBuffer:LA.in_proj_a.s_buf offset:LA.in_proj_a.s_off atIndex:10];
        [enc setBuffer:LA.in_proj_a.b_buf offset:LA.in_proj_a.b_off atIndex:11];
        [enc setBuffer:buf_a offset:0 atIndex:12];
        [enc setBuffer:LA.in_proj_b.w_buf offset:LA.in_proj_b.w_off atIndex:13];
        [enc setBuffer:LA.in_proj_b.s_buf offset:LA.in_proj_b.s_off atIndex:14];
        [enc setBuffer:LA.in_proj_b.b_buf offset:LA.in_proj_b.b_off atIndex:15];
        [enc setBuffer:buf_b offset:0 atIndex:16];
        [enc setBytes:&p length:sizeof(p) atIndex:17];
        [enc setBuffer:dn_conv_state[i] offset:0 atIndex:18];
        [enc setBuffer:LA.conv1d_weight.buf offset:LA.conv1d_weight.off atIndex:19];
        [enc setBuffer:LA.A_log.buf offset:LA.A_log.off atIndex:20];
        [enc setBuffer:LA.dt_bias.buf offset:LA.dt_bias.off atIndex:21];
        [enc dispatchThreadgroups:MTLSizeMake(t0 + t1 + t2 + t3, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        float eps = weights.cfg.rms_norm_eps;
        [enc setComputePipelineState:pso_dn_rec_st];
        [enc setBuffer:buf_conv_out offset:0 atIndex:0];
        [enc setBuffer:buf_a offset:0 atIndex:1];
        [enc setBuffer:buf_b offset:0 atIndex:2];
        [enc setBuffer:dn_rec_state[i] offset:0 atIndex:3];
        [enc setBuffer:buf_gate offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(128, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:pso_dn_rec_nm];
        [enc setBuffer:buf_gate offset:0 atIndex:0];
        [enc setBuffer:buf_z offset:0 atIndex:1];
        [enc setBuffer:LA.norm_weight.buf offset:LA.norm_weight.off atIndex:2];
        [enc setBuffer:buf_out_h offset:0 atIndex:3];
        [enc setBytes:&eps length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        enc_qgemv_m1(enc, buf_out_h, LA.out_proj, buf_hc, 2);
    }

    void enc_full_attn_m1(id<MTLComputeCommandEncoder> enc, int i, uint32_t pos) {
        const auto& FA = weights.layers[i].self_attn;
        float theta = weights.cfg.rope_theta;
        float eps = weights.cfg.rms_norm_eps;
        uint32_t mseq = (uint32_t)max_ctx;

        enc_multi4_m1(enc, buf_x_h,
                      FA.q_proj,          buf_qkv,
                      FA.k_proj,          buf_a,
                      FA.v_proj,          buf_b,
                      FA.indexer_qk_proj, buf_idx_qk);

        [enc setComputePipelineState:pso_attn_prep_all];
        [enc setBuffer:buf_qkv offset:0 atIndex:0];
        [enc setBuffer:buf_a offset:0 atIndex:1];
        [enc setBuffer:buf_b offset:0 atIndex:2];
        [enc setBuffer:buf_idx_qk offset:0 atIndex:3];
        [enc setBuffer:FA.q_norm.buf offset:FA.q_norm.off atIndex:4];
        [enc setBuffer:FA.k_norm.buf offset:FA.k_norm.off atIndex:5];
        [enc setBuffer:FA.indexer_q_norm.buf offset:FA.indexer_q_norm.off atIndex:6];
        [enc setBuffer:FA.indexer_k_norm.buf offset:FA.indexer_k_norm.off atIndex:7];
        [enc setBuffer:buf_z offset:0 atIndex:8];
        [enc setBuffer:buf_gate offset:0 atIndex:9];
        [enc setBuffer:k_cache[i] offset:0 atIndex:10];
        [enc setBuffer:v_cache[i] offset:0 atIndex:11];
        [enc setBuffer:buf_idx_iq offset:0 atIndex:12];
        [enc setBuffer:qsa_raw_k[i] offset:0 atIndex:13];
        [enc setBuffer:qsa_blk_k[i] offset:0 atIndex:14];
        [enc setBytes:&pos length:4 atIndex:15];
        [enc setBytes:&mseq length:4 atIndex:16];
        [enc setBytes:&theta length:4 atIndex:17];
        [enc setBytes:&eps length:4 atIndex:18];
        [enc dispatchThreadgroups:MTLSizeMake(23, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        uint32_t seq_len = pos + 1;
        uint32_t num_blks = seq_len >> 2;
        uint32_t use_sparse = (num_blks > 512u) ? 1u : 0u;
        if (use_sparse) {
            [enc setComputePipelineState:pso_qsa_score];
            [enc setBuffer:buf_idx_iq offset:0 atIndex:0];
            [enc setBuffer:qsa_blk_k[i] offset:0 atIndex:1];
            [enc setBuffer:buf_qsa_scores offset:0 atIndex:2];
            [enc setBytes:&num_blks length:4 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(num_blks, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            [enc setComputePipelineState:pso_qsa_sel];
            [enc setBuffer:buf_qsa_scores offset:0 atIndex:0];
            [enc setBuffer:buf_qsa_sel offset:0 atIndex:1];
            [enc setBytes:&num_blks length:4 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        [enc setComputePipelineState:pso_attn_sdpa];
        [enc setBuffer:buf_z offset:0 atIndex:0];
        [enc setBuffer:buf_gate offset:0 atIndex:1];
        [enc setBuffer:k_cache[i] offset:0 atIndex:2];
        [enc setBuffer:v_cache[i] offset:0 atIndex:3];
        [enc setBuffer:buf_qsa_sel offset:0 atIndex:4];
        [enc setBuffer:buf_out_h offset:0 atIndex:5];
        [enc setBytes:&seq_len length:4 atIndex:6];
        [enc setBytes:&mseq length:4 atIndex:7];
        [enc setBytes:&use_sparse length:4 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        enc_qgemv_m1(enc, buf_out_h, FA.o_proj, buf_hc, 2);
    }

    void enc_moe_m1(id<MTLComputeCommandEncoder> enc, const MoeWeights& M) {
        [enc setComputePipelineState:pso_moe_router];
        [enc setBuffer:buf_x_h offset:0 atIndex:0];
        [enc setBuffer:M.gate_bf16.buf offset:M.gate_bf16.off atIndex:1];
        [enc setBuffer:M.shared_expert_gate.w_buf offset:M.shared_expert_gate.w_off atIndex:2];
        [enc setBuffer:M.shared_expert_gate.s_buf offset:M.shared_expert_gate.s_off atIndex:3];
        [enc setBuffer:M.shared_expert_gate.b_buf offset:M.shared_expert_gate.b_off atIndex:4];
        [enc setBuffer:buf_router_logits offset:0 atIndex:5];
        [enc setBuffer:buf_shared_w offset:0 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(257, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:pso_moe_topk8];
        [enc setBuffer:buf_router_logits offset:0 atIndex:0];
        [enc setBuffer:buf_top_idx offset:0 atIndex:1];
        [enc setBuffer:buf_top_w offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setComputePipelineState:pso_moe_gu9];
        [enc setBuffer:buf_x_h offset:0 atIndex:0];
        [enc setBuffer:buf_top_idx offset:0 atIndex:1];
        [enc setBuffer:M.switch_gate.w_buf offset:M.switch_gate.w_off atIndex:2];
        [enc setBuffer:M.switch_gate.s_buf offset:M.switch_gate.s_off atIndex:3];
        [enc setBuffer:M.switch_gate.b_buf offset:M.switch_gate.b_off atIndex:4];
        [enc setBuffer:M.switch_up.w_buf offset:M.switch_up.w_off atIndex:5];
        [enc setBuffer:M.switch_up.s_buf offset:M.switch_up.s_off atIndex:6];
        [enc setBuffer:M.switch_up.b_buf offset:M.switch_up.b_off atIndex:7];
        [enc setBuffer:M.shared_gate.w_buf offset:M.shared_gate.w_off atIndex:8];
        [enc setBuffer:M.shared_gate.s_buf offset:M.shared_gate.s_off atIndex:9];
        [enc setBuffer:M.shared_gate.b_buf offset:M.shared_gate.b_off atIndex:10];
        [enc setBuffer:M.shared_up.w_buf offset:M.shared_up.w_off atIndex:11];
        [enc setBuffer:M.shared_up.s_buf offset:M.shared_up.s_off atIndex:12];
        [enc setBuffer:M.shared_up.b_buf offset:M.shared_up.b_off atIndex:13];
        [enc setBuffer:buf_moe_act offset:0 atIndex:14];
        [enc dispatchThreadgroups:MTLSizeMake(512, 9, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setComputePipelineState:pso_moe_dn9];
        [enc setBuffer:buf_moe_act offset:0 atIndex:0];
        [enc setBuffer:buf_top_idx offset:0 atIndex:1];
        [enc setBuffer:buf_top_w offset:0 atIndex:2];
        [enc setBuffer:buf_shared_w offset:0 atIndex:3];
        [enc setBuffer:M.switch_down.w_buf offset:M.switch_down.w_off atIndex:4];
        [enc setBuffer:M.switch_down.s_buf offset:M.switch_down.s_off atIndex:5];
        [enc setBuffer:M.switch_down.b_buf offset:M.switch_down.b_off atIndex:6];
        [enc setBuffer:M.shared_down.w_buf offset:M.shared_down.w_off atIndex:7];
        [enc setBuffer:M.shared_down.s_buf offset:M.shared_down.s_off atIndex:8];
        [enc setBuffer:M.shared_down.b_buf offset:M.shared_down.b_off atIndex:9];
        [enc setBuffer:buf_hc_inj offset:0 atIndex:10];
        [enc setBuffer:buf_hc offset:0 atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(1024, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    void enc_lm_head_m1(id<MTLComputeCommandEncoder> enc, bool save_logits_flag = false) {
        uint32_t V = (uint32_t)weights.cfg.vocab_size;
        uint32_t save_logits = save_logits_flag ? 1u : 0u;
        uint32_t n_blks = (V + 7) / 8; // k5b_4r_64: 8 rows/TG -> 729 GB/s!
        [enc setComputePipelineState:pso_lm1_q8];
        [enc setBuffer:buf_x_h offset:0 atIndex:0];
        [enc setBuffer:weights.lm_head.w_buf offset:weights.lm_head.w_off atIndex:1];
        [enc setBuffer:weights.lm_head.s_buf offset:weights.lm_head.s_off atIndex:2];
        [enc setBuffer:weights.lm_head.b_buf offset:weights.lm_head.b_off atIndex:3];
        [enc setBuffer:(save_logits_flag ? buf_logits : buf_dummy) offset:0 atIndex:4];
        [enc setBuffer:buf_lm_val offset:0 atIndex:5];
        [enc setBuffer:buf_lm_idx offset:0 atIndex:6];
        [enc setBytes:&V length:4 atIndex:7];
        [enc setBytes:&save_logits length:4 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(n_blks, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        [enc setComputePipelineState:pso_lm2];
        [enc setBuffer:buf_lm_val offset:0 atIndex:0];
        [enc setBuffer:buf_lm_idx offset:0 atIndex:1];
        [enc setBuffer:buf_out_tok offset:0 atIndex:2];
        [enc setBuffer:buf_out_val offset:0 atIndex:3];
        [enc setBytes:&n_blks length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // ---- M > 1 Batched AMX Prefill Helpers ----
    void enc_sgmm64(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, const QTensor& W,
                    id<MTLBuffer> out, id<MTLBuffer> aux, uint32_t M, uint32_t op_mode) {
        uint32_t N = (uint32_t)W.out_dim;
        uint32_t K = (uint32_t)W.in_dim;
        [enc setComputePipelineState:pso_b_sgmm64_q8];
        [enc setBuffer:x offset:0 atIndex:0];
        [enc setBuffer:W.w_buf offset:W.w_off atIndex:1];
        [enc setBuffer:W.s_buf offset:W.s_off atIndex:2];
        [enc setBuffer:W.b_buf offset:W.b_off atIndex:3];
        [enc setBuffer:out offset:0 atIndex:4];
        [enc setBuffer:(aux ? aux : buf_dummy) offset:0 atIndex:5];
        [enc setBytes:&N length:4 atIndex:6];
        [enc setBytes:&K length:4 atIndex:7];
        [enc setBytes:&M length:4 atIndex:8];
        [enc setBytes:&op_mode length:4 atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, (M + 63) / 64, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void enc_hc_batch(id<MTLComputeCommandEncoder> enc, const HyperConnectionWeights& hc, uint32_t M) {
        uint32_t D = 2048;
        float eps = weights.cfg.rms_norm_eps;
        [enc setComputePipelineState:pso_b_hc_norm];
        [enc setBuffer:buf_hc offset:0 atIndex:0];
        [enc setBuffer:hc.hc_norm.buf offset:hc.hc_norm.off atIndex:1];
        [enc setBuffer:buf_hc_norm offset:0 atIndex:2];
        [enc setBytes:&D length:4 atIndex:3];
        [enc setBytes:&eps length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(4, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // op_mode=3: rows 0..255 -> buf_hc_down (silu), rows 256..259 -> buf_hc_inj (2*sigmoid)
        enc_sgmm64(enc, buf_hc_norm, hc.input_mix_down, buf_hc_down, buf_hc_inj, M, 3);
        enc_sgmm64(enc, buf_hc_down, hc.input_mix_up, buf_hc_up, nil, M, 0);

        [enc setComputePipelineState:pso_b_hc_up_epi];
        [enc setBuffer:buf_hc_up offset:0 atIndex:0];
        [enc setBuffer:buf_hc_norm offset:0 atIndex:1];
        [enc setBuffer:buf_x offset:0 atIndex:2];
        [enc setBytes:&D length:4 atIndex:3];
        [enc setBytes:&M length:4 atIndex:4];
        [enc dispatchThreads:MTLSizeMake(D, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    int32_t run_batch_chunk(const int32_t* toks, uint32_t M, bool need_logits, double* ple_ms_acc,
                            const SamplingParams& sampling = {}) {
        uint32_t pos0 = seq_pos;
        double tp0 = now_ms();
        ple.lookup_batch(toks, M, (float*)[buf_ple_emb contents]);
        if (ple_ms_acc) *ple_ms_acc += (now_ms() - tp0);

        uint32_t* td = (uint32_t*)[buf_tok_ids contents];
        for (uint32_t m = 0; m < M; ++m) td[m] = (uint32_t)toks[m];

        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };

            uint32_t D = 2048;
            float eps = weights.cfg.rms_norm_eps;
            float theta = weights.cfg.rope_theta;
            uint32_t mseq = (uint32_t)max_ctx;

            [enc setComputePipelineState:pso_b_embed_q8];
            [enc setBuffer:weights.embed_tokens.w_buf offset:weights.embed_tokens.w_off atIndex:0];
            [enc setBuffer:weights.embed_tokens.s_buf offset:weights.embed_tokens.s_off atIndex:1];
            [enc setBuffer:weights.embed_tokens.b_buf offset:weights.embed_tokens.b_off atIndex:2];
            [enc setBuffer:buf_tok_ids offset:0 atIndex:3];
            [enc setBuffer:buf_hc offset:0 atIndex:4];
            [enc setBytes:&D length:4 atIndex:5];
            [enc setBytes:&M length:4 atIndex:6];
            [enc dispatchThreads:MTLSizeMake(D, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();

            for (int i = 0; i < weights.cfg.num_layers; ++i) {
                const auto& L = weights.layers[i];

                if (L.ple.present) {
                    // key_proj and value_proj run CONCURRENTLY!
                    enc_sgmm64(enc, buf_ple_emb, L.ple.key_proj, buf_ple_k, nil, M, 0);
                    enc_sgmm64(enc, buf_ple_emb, L.ple.value_proj, buf_ple_v, nil, M, 0);
                    barrier();
                    [enc setComputePipelineState:pso_b_ple_gc];
                    [enc setBuffer:buf_hc offset:0 atIndex:0];
                    [enc setBuffer:buf_ple_k offset:0 atIndex:1];
                    [enc setBuffer:buf_ple_v offset:0 atIndex:2];
                    [enc setBuffer:L.ple.norm_key.buf offset:L.ple.norm_key.off atIndex:3];
                    [enc setBuffer:L.ple.norm_query.buf offset:L.ple.norm_query.off atIndex:4];
                    [enc setBuffer:L.ple.norm_conv.buf offset:L.ple.norm_conv.off atIndex:5];
                    [enc setBuffer:L.ple.conv1d_weight.buf offset:L.ple.conv1d_weight.off atIndex:6];
                    [enc setBuffer:ple_conv_state offset:0 atIndex:7];
                    [enc setBytes:&D length:4 atIndex:8];
                    [enc setBytes:&M length:4 atIndex:9];
                    [enc setBytes:&eps length:4 atIndex:10];
                    [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();
                }

                // Attn HC
                [enc setComputePipelineState:pso_b_hc_norm];
                [enc setBuffer:buf_hc offset:0 atIndex:0];
                [enc setBuffer:L.attn_hc.hc_norm.buf offset:L.attn_hc.hc_norm.off atIndex:1];
                [enc setBuffer:buf_hc_norm offset:0 atIndex:2];
                [enc setBytes:&D length:4 atIndex:3];
                [enc setBytes:&eps length:4 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(4, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
                enc_sgmm64(enc, buf_hc_norm, L.attn_hc.input_mix_down, buf_hc_down, buf_hc_inj, M, 3);
                barrier();
                enc_sgmm64(enc, buf_hc_down, L.attn_hc.input_mix_up, buf_hc_up, nil, M, 0);
                barrier();
                [enc setComputePipelineState:pso_b_hc_up_epi];
                [enc setBuffer:buf_hc_up offset:0 atIndex:0];
                [enc setBuffer:buf_hc_norm offset:0 atIndex:1];
                [enc setBuffer:buf_x offset:0 atIndex:2];
                [enc setBytes:&D length:4 atIndex:3];
                [enc setBytes:&M length:4 atIndex:4];
                [enc dispatchThreads:MTLSizeMake(D, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();

                if (L.is_linear) {
                    const auto& LA = L.linear_attn;
                    // ALL 4 projections run CONCURRENTLY (keeps all 48 cores full during tiny a & b)!
                    enc_sgmm64(enc, buf_x, LA.in_proj_qkv, buf_qkv, nil, M, 0);
                    enc_sgmm64(enc, buf_x, LA.in_proj_z,   buf_z,   nil, M, 0);
                    enc_sgmm64(enc, buf_x, LA.in_proj_a,   buf_a,   nil, M, 0);
                    enc_sgmm64(enc, buf_x, LA.in_proj_b,   buf_b,   nil, M, 0);
                    barrier();

                    uint32_t C = 8192;
                    [enc setComputePipelineState:pso_b_dn_conv];
                    [enc setBuffer:buf_qkv offset:0 atIndex:0];
                    [enc setBuffer:dn_conv_state[i] offset:0 atIndex:1];
                    [enc setBuffer:LA.conv1d_weight.buf offset:LA.conv1d_weight.off atIndex:2];
                    [enc setBuffer:buf_conv_out offset:0 atIndex:3];
                    [enc setBytes:&C length:4 atIndex:4];
                    [enc setBytes:&M length:4 atIndex:5];
                    [enc dispatchThreads:MTLSizeMake(C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();

                    [enc setComputePipelineState:pso_b_dn_prep];
                    [enc setBuffer:buf_conv_out offset:0 atIndex:0];
                    [enc setBuffer:buf_a offset:0 atIndex:1];
                    [enc setBuffer:buf_b offset:0 atIndex:2];
                    [enc setBuffer:LA.A_log.buf offset:LA.A_log.off atIndex:3];
                    [enc setBuffer:LA.dt_bias.buf offset:LA.dt_bias.off atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(16, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    barrier();

                    [enc setComputePipelineState:pso_b_dn_scan];
                    [enc setBuffer:buf_conv_out offset:0 atIndex:0];
                    [enc setBuffer:buf_a offset:0 atIndex:1];
                    [enc setBuffer:buf_b offset:0 atIndex:2];
                    [enc setBuffer:dn_rec_state[i] offset:0 atIndex:3];
                    [enc setBuffer:buf_gate offset:0 atIndex:4];
                    [enc setBytes:&M length:4 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    barrier();

                    [enc setComputePipelineState:pso_b_dn_ng];
                    [enc setBuffer:buf_gate offset:0 atIndex:0];
                    [enc setBuffer:buf_z offset:0 atIndex:1];
                    [enc setBuffer:LA.norm_weight.buf offset:LA.norm_weight.off atIndex:2];
                    [enc setBytes:&eps length:4 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(32, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    barrier();

                    enc_sgmm64(enc, buf_gate, LA.out_proj, buf_hc, buf_hc_inj, M, 2);
                    barrier();
                } else {
                    const auto& FA = L.self_attn;
                    // ALL 4 projections run CONCURRENTLY!
                    enc_sgmm64(enc, buf_x, FA.q_proj,          buf_qkv,    nil, M, 0);
                    enc_sgmm64(enc, buf_x, FA.k_proj,          buf_a,      nil, M, 0);
                    enc_sgmm64(enc, buf_x, FA.v_proj,          buf_b,      nil, M, 0);
                    enc_sgmm64(enc, buf_x, FA.indexer_qk_proj, buf_idx_qk, nil, M, 0);
                    barrier();

                    // Q prep, KV prep, and QSA indexer prep run CONCURRENTLY!
                    [enc setComputePipelineState:pso_b_attn_q];
                    [enc setBuffer:buf_qkv offset:0 atIndex:0];
                    [enc setBuffer:FA.q_norm.buf offset:FA.q_norm.off atIndex:1];
                    [enc setBuffer:buf_z offset:0 atIndex:2];
                    [enc setBuffer:buf_gate offset:0 atIndex:3];
                    [enc setBytes:&pos0 length:4 atIndex:4];
                    [enc setBytes:&theta length:4 atIndex:5];
                    [enc setBytes:&eps length:4 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(16, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:pso_b_attn_kv];
                    [enc setBuffer:buf_a offset:0 atIndex:0];
                    [enc setBuffer:buf_b offset:0 atIndex:1];
                    [enc setBuffer:FA.k_norm.buf offset:FA.k_norm.off atIndex:2];
                    [enc setBuffer:k_cache[i] offset:0 atIndex:3];
                    [enc setBuffer:v_cache[i] offset:0 atIndex:4];
                    [enc setBytes:&pos0 length:4 atIndex:5];
                    [enc setBytes:&mseq length:4 atIndex:6];
                    [enc setBytes:&theta length:4 atIndex:7];
                    [enc setBytes:&eps length:4 atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(2, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:pso_b_qsa_idx];
                    [enc setBuffer:buf_idx_qk offset:0 atIndex:0];
                    [enc setBuffer:FA.indexer_q_norm.buf offset:FA.indexer_q_norm.off atIndex:1];
                    [enc setBuffer:FA.indexer_k_norm.buf offset:FA.indexer_k_norm.off atIndex:2];
                    [enc setBuffer:buf_idx_iq offset:0 atIndex:3];
                    [enc setBuffer:qsa_raw_k[i] offset:0 atIndex:4];
                    [enc setBuffer:qsa_blk_k[i] offset:0 atIndex:5];
                    [enc setBytes:&pos0 length:4 atIndex:6];
                    [enc setBytes:&M length:4 atIndex:7];
                    [enc setBytes:&theta length:4 atIndex:8];
                    [enc setBytes:&eps length:4 atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake(5, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    barrier();

                    uint32_t prev_blks = pos0 >> 2;
                    uint32_t new_blks  = (pos0 + M) >> 2;
                    if (new_blks > prev_blks) {
                        [enc setComputePipelineState:pso_b_qsa_cmp];
                        [enc setBuffer:qsa_raw_k[i] offset:0 atIndex:0];
                        [enc setBuffer:FA.indexer_k_norm.buf offset:FA.indexer_k_norm.off atIndex:1];
                        [enc setBuffer:qsa_blk_k[i] offset:0 atIndex:2];
                        [enc setBytes:&prev_blks length:4 atIndex:3];
                        [enc setBytes:&theta length:4 atIndex:4];
                        [enc setBytes:&eps length:4 atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(new_blks - prev_blks, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        barrier();
                    }
                    if (new_blks > 512u) {
                        uint32_t stride = new_blks;
                        [enc setComputePipelineState:pso_b_qsa_score];
                        [enc setBuffer:buf_idx_iq offset:0 atIndex:0];
                        [enc setBuffer:qsa_blk_k[i] offset:0 atIndex:1];
                        [enc setBuffer:buf_qsa_scores offset:0 atIndex:2];
                        [enc setBytes:&pos0 length:4 atIndex:3];
                        [enc setBytes:&stride length:4 atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(stride, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        barrier();

                        [enc setComputePipelineState:pso_b_qsa_sel];
                        [enc setBuffer:buf_qsa_scores offset:0 atIndex:0];
                        [enc setBuffer:buf_qsa_sel offset:0 atIndex:1];
                        [enc setBytes:&pos0 length:4 atIndex:2];
                        [enc setBytes:&stride length:4 atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        barrier();
                    }

                    [enc setComputePipelineState:pso_b_attn_sdpa];
                    [enc setBuffer:buf_z offset:0 atIndex:0];
                    [enc setBuffer:buf_gate offset:0 atIndex:1];
                    [enc setBuffer:k_cache[i] offset:0 atIndex:2];
                    [enc setBuffer:v_cache[i] offset:0 atIndex:3];
                    [enc setBuffer:buf_qsa_sel offset:0 atIndex:4];
                    [enc setBuffer:buf_conv_out offset:0 atIndex:5];
                    [enc setBytes:&pos0 length:4 atIndex:6];
                    [enc setBytes:&mseq length:4 atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(16, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();

                    enc_sgmm64(enc, buf_conv_out, FA.o_proj, buf_hc, buf_hc_inj, M, 2);
                    barrier();
                }

                // MLP HC
                [enc setComputePipelineState:pso_b_hc_norm];
                [enc setBuffer:buf_hc offset:0 atIndex:0];
                [enc setBuffer:L.mlp_hc.hc_norm.buf offset:L.mlp_hc.hc_norm.off atIndex:1];
                [enc setBuffer:buf_hc_norm offset:0 atIndex:2];
                [enc setBytes:&D length:4 atIndex:3];
                [enc setBytes:&eps length:4 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(4, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
                enc_sgmm64(enc, buf_hc_norm, L.mlp_hc.input_mix_down, buf_hc_down, buf_hc_inj, M, 3);
                barrier();
                enc_sgmm64(enc, buf_hc_down, L.mlp_hc.input_mix_up, buf_hc_up, nil, M, 0);
                barrier();
                [enc setComputePipelineState:pso_b_hc_up_epi];
                [enc setBuffer:buf_hc_up offset:0 atIndex:0];
                [enc setBuffer:buf_hc_norm offset:0 atIndex:1];
                [enc setBuffer:buf_x offset:0 atIndex:2];
                [enc setBytes:&D length:4 atIndex:3];
                [enc setBytes:&M length:4 atIndex:4];
                [enc dispatchThreads:MTLSizeMake(D, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();

                // MoE: Router + Shared Gate + Shared Up ALL run CONCURRENTLY!
                const auto& MO = L.mlp;
                [enc setComputePipelineState:pso_b_moe_router];
                [enc setBuffer:buf_x offset:0 atIndex:0];
                [enc setBuffer:MO.gate_bf16.buf offset:MO.gate_bf16.off atIndex:1];
                [enc setBuffer:MO.shared_expert_gate.w_buf offset:MO.shared_expert_gate.w_off atIndex:2];
                [enc setBuffer:MO.shared_expert_gate.s_buf offset:MO.shared_expert_gate.s_off atIndex:3];
                [enc setBuffer:MO.shared_expert_gate.b_buf offset:MO.shared_expert_gate.b_off atIndex:4];
                [enc setBuffer:buf_router_logits offset:0 atIndex:5];
                [enc setBuffer:buf_shared_w offset:0 atIndex:6];
                [enc setBytes:&M length:4 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(9, (M + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                enc_sgmm64(enc, buf_x, MO.shared_gate, buf_sh_gate, nil, M, 0);
                enc_sgmm64(enc, buf_x, MO.shared_up,   buf_sh_up,   nil, M, 0);
                barrier();

                // topk8 + shared SwiGLU run CONCURRENTLY!
                [enc setComputePipelineState:pso_b_moe_topk8];
                [enc setBuffer:buf_router_logits offset:0 atIndex:0];
                [enc setBuffer:buf_top_idx offset:0 atIndex:1];
                [enc setBuffer:buf_top_w offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                uint32_t sw_tot = M * 512u;
                [enc setComputePipelineState:pso_b_swiglu];
                [enc setBuffer:buf_sh_gate offset:0 atIndex:0];
                [enc setBuffer:buf_sh_up offset:0 atIndex:1];
                [enc setBytes:&sw_tot length:4 atIndex:2];
                [enc dispatchThreads:MTLSizeMake(sw_tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();

                // group_experts16 + shared_down run CONCURRENTLY (fills all 48 cores during 1-TG group_experts16!)
                [enc setComputePipelineState:pso_b_moe_grp16];
                [enc setBuffer:buf_top_idx offset:0 atIndex:0];
                [enc setBuffer:buf_moe_tiles offset:0 atIndex:1];
                [enc setBuffer:buf_ind_gu offset:0 atIndex:2];
                [enc setBuffer:buf_ind_dn offset:0 atIndex:3];
                [enc setBytes:&M length:4 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                enc_sgmm64(enc, buf_sh_gate, MO.shared_down, buf_sh_out, nil, M, 0);
                // Must end concurrent encoder before indirect dispatches so GPU command processor sees buf_ind_gu/dn!
                [enc endEncoding];
                enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

                [enc setComputePipelineState:pso_b_moe_amx_gu];
                [enc setBuffer:buf_x offset:0 atIndex:0];
                [enc setBuffer:buf_moe_tiles offset:0 atIndex:1];
                [enc setBuffer:MO.switch_gate.w_buf offset:MO.switch_gate.w_off atIndex:2];
                [enc setBuffer:MO.switch_gate.s_buf offset:MO.switch_gate.s_off atIndex:3];
                [enc setBuffer:MO.switch_gate.b_buf offset:MO.switch_gate.b_off atIndex:4];
                [enc setBuffer:MO.switch_up.w_buf offset:MO.switch_up.w_off atIndex:5];
                [enc setBuffer:MO.switch_up.s_buf offset:MO.switch_up.s_off atIndex:6];
                [enc setBuffer:MO.switch_up.b_buf offset:MO.switch_up.b_off atIndex:7];
                [enc setBuffer:buf_moe_act offset:0 atIndex:8];
                [enc dispatchThreadgroupsWithIndirectBuffer:buf_ind_gu indirectBufferOffset:0
                                      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier();

                [enc setComputePipelineState:pso_b_moe_amx_dn];
                [enc setBuffer:buf_moe_act offset:0 atIndex:0];
                [enc setBuffer:buf_moe_tiles offset:0 atIndex:1];
                [enc setBuffer:buf_top_w offset:0 atIndex:2];
                [enc setBuffer:MO.switch_down.w_buf offset:MO.switch_down.w_off atIndex:3];
                [enc setBuffer:MO.switch_down.s_buf offset:MO.switch_down.s_off atIndex:4];
                [enc setBuffer:MO.switch_down.b_buf offset:MO.switch_down.b_off atIndex:5];
                [enc setBuffer:buf_slot_out offset:0 atIndex:6];
                [enc dispatchThreadgroupsWithIndirectBuffer:buf_ind_dn indirectBufferOffset:0
                                      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier();

                [enc setComputePipelineState:pso_b_moe_red];
                [enc setBuffer:buf_slot_out offset:0 atIndex:0];
                [enc setBuffer:buf_sh_out offset:0 atIndex:1];
                [enc setBuffer:buf_shared_w offset:0 atIndex:2];
                [enc setBuffer:buf_hc_inj offset:0 atIndex:3];
                [enc setBuffer:buf_hc offset:0 atIndex:4];
                [enc setBytes:&M length:4 atIndex:5];
                [enc dispatchThreads:MTLSizeMake(2048, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
            }

            if (need_logits) {
                uint64_t last_hc_off = uint64_t(M - 1) * 8192 * sizeof(float);
                [enc setComputePipelineState:pso_hc_norm];
                [enc setBuffer:buf_hc offset:last_hc_off atIndex:0];
                [enc setBuffer:weights.final_hc_mixer.hc_norm.buf offset:weights.final_hc_mixer.hc_norm.off atIndex:1];
                [enc setBuffer:buf_hc_norm offset:0 atIndex:2];
                [enc setBuffer:buf_hc_norm_h offset:0 atIndex:3];
                [enc setBytes:&D length:4 atIndex:4];
                [enc setBytes:&eps length:4 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();

                [enc setComputePipelineState:pso_hc_down_inj];
                [enc setBuffer:buf_hc_norm_h offset:0 atIndex:0];
                [enc setBuffer:weights.final_hc_mixer.input_mix_down.w_buf offset:weights.final_hc_mixer.input_mix_down.w_off atIndex:1];
                [enc setBuffer:weights.final_hc_mixer.input_mix_down.s_buf offset:weights.final_hc_mixer.input_mix_down.s_off atIndex:2];
                [enc setBuffer:weights.final_hc_mixer.input_mix_down.b_buf offset:weights.final_hc_mixer.input_mix_down.b_off atIndex:3];
                [enc setBuffer:buf_hc_down_h offset:0 atIndex:4];
                [enc setBuffer:buf_hc_inj offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier();

                [enc setComputePipelineState:pso_hc_up_red];
                [enc setBuffer:buf_hc_down_h offset:0 atIndex:0];
                [enc setBuffer:weights.final_hc_mixer.input_mix_up.w_buf offset:weights.final_hc_mixer.input_mix_up.w_off atIndex:1];
                [enc setBuffer:weights.final_hc_mixer.input_mix_up.s_buf offset:weights.final_hc_mixer.input_mix_up.s_off atIndex:2];
                [enc setBuffer:weights.final_hc_mixer.input_mix_up.b_buf offset:weights.final_hc_mixer.input_mix_up.b_off atIndex:3];
                [enc setBuffer:buf_hc_norm offset:0 atIndex:4];
                [enc setBuffer:buf_x_h offset:0 atIndex:5];
                [enc setBytes:&D length:4 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(1024, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                barrier();

                uint32_t V = (uint32_t)weights.cfg.vocab_size;
                uint32_t save_logits = (sampling.temperature > 0.0f) ? 1u : 0u;
                uint32_t n_blks = (V + 7) / 8;
                [enc setComputePipelineState:pso_lm1_q8];
                [enc setBuffer:buf_x_h offset:0 atIndex:0];
                [enc setBuffer:weights.lm_head.w_buf offset:weights.lm_head.w_off atIndex:1];
                [enc setBuffer:weights.lm_head.s_buf offset:weights.lm_head.s_off atIndex:2];
                [enc setBuffer:weights.lm_head.b_buf offset:weights.lm_head.b_off atIndex:3];
                [enc setBuffer:(save_logits ? buf_logits : buf_dummy) offset:0 atIndex:4];
                [enc setBuffer:buf_lm_val offset:0 atIndex:5];
                [enc setBuffer:buf_lm_idx offset:0 atIndex:6];
                [enc setBytes:&V length:4 atIndex:7];
                [enc setBytes:&save_logits length:4 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(n_blks, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                barrier();

                [enc setComputePipelineState:pso_lm2];
                [enc setBuffer:buf_lm_val offset:0 atIndex:0];
                [enc setBuffer:buf_lm_idx offset:0 atIndex:1];
                [enc setBuffer:buf_out_tok offset:0 atIndex:2];
                [enc setBuffer:buf_out_val offset:0 atIndex:3];
                [enc setBytes:&n_blks length:4 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] == MTLCommandBufferStatusError) {
                fprintf(stderr, "Metal prefill CB error: %s\n", [[[cb error] localizedDescription] UTF8String]);
            }
        }
        seq_pos += M;
        if (!need_logits) return 0;
        return sample_from_logits(sampling);
    }

    int32_t run_decode_m1(int32_t tok_id, double* ple_ms_out, const SamplingParams& sampling = {}, bool need_logits = true) {
        double tp0 = now_ms();
        ple.lookup_token((int64_t)tok_id, (float*)[buf_ple_emb contents]);
        if (ple_ms_out) *ple_ms_out += (now_ms() - tp0);

        uint32_t pos = seq_pos;
        uint32_t tid_u = (uint32_t)tok_id;
        uint32_t D = 2048, hc_cnt = 4;

        double t_enc0 = now_ms();
        double gpu_ms = 0.0, enc_ms = 0.0, wait_ms = 0.0;
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            [enc setComputePipelineState:pso_embed_q8];
            [enc setBuffer:weights.embed_tokens.w_buf offset:weights.embed_tokens.w_off atIndex:0];
            [enc setBuffer:weights.embed_tokens.s_buf offset:weights.embed_tokens.s_off atIndex:1];
            [enc setBuffer:weights.embed_tokens.b_buf offset:weights.embed_tokens.b_off atIndex:2];
            [enc setBuffer:buf_hc offset:0 atIndex:3];
            [enc setBytes:&tid_u length:4 atIndex:4];
            [enc setBytes:&D length:4 atIndex:5];
            [enc setBytes:&hc_cnt length:4 atIndex:6];
            [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            for (int i = 0; i < weights.cfg.num_layers; ++i) {
                const auto& L = weights.layers[i];
                if (L.ple.present) enc_ple_m1(enc, L.ple);

                enc_hc_m1(enc, L.attn_hc, true);
                if (L.is_linear) enc_linear_attn_m1(enc, i);
                else             enc_full_attn_m1(enc, i, pos);

                enc_hc_m1(enc, L.mlp_hc, true);
                enc_moe_m1(enc, L.mlp);
            }

            if (need_logits) {
                enc_hc_m1(enc, weights.final_hc_mixer, false);
                enc_lm_head_m1(enc, sampling.temperature > 0.0f);
            }

            [enc endEncoding];
            double t_com = now_ms();
            enc_ms = t_com - t_enc0;
            [cb commit];
            [cb waitUntilCompleted];
            double t_done = now_ms();
            wait_ms = t_done - t_com;
            gpu_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
            if ([cb status] == MTLCommandBufferStatusError) {
                fprintf(stderr, "Metal decode CB error: %s\n", [[[cb error] localizedDescription] UTF8String]);
            }
        }
        static int dbg_cnt = 0;
        if (getenv("QWEN4_TIMING") && ++dbg_cnt <= 25 && dbg_cnt >= 16) {
            fprintf(stderr, "[step %2d] enc=%.3fms gpu=%.3fms wait=%.3fms total=%.3fms (%.1f tok/s)\n",
                    dbg_cnt, enc_ms, gpu_ms, wait_ms, enc_ms + wait_ms, 1000.0 / (enc_ms + wait_ms));
        }
        seq_pos++;
        if (!need_logits) return 0;
        return sample_from_logits(sampling);
    }

    BenchProfile run_profile_m1(int32_t tok_id) {
        BenchProfile prof{};
        double tp0 = now_ms();
        ple.lookup_token((int64_t)tok_id, (float*)[buf_ple_emb contents]);
        prof.ple_cpu_ms = now_ms() - tp0;

        auto time_gpu_ms = [&](auto fn) -> double {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                fn(enc);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                return ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
            }
        };

        uint32_t pos = seq_pos;
        uint32_t tid_u = (uint32_t)tok_id;
        uint32_t D = 2048, hc_cnt = 4;

        time_gpu_ms([&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:pso_embed_q8];
            [enc setBuffer:weights.embed_tokens.w_buf offset:weights.embed_tokens.w_off atIndex:0];
            [enc setBuffer:weights.embed_tokens.s_buf offset:weights.embed_tokens.s_off atIndex:1];
            [enc setBuffer:weights.embed_tokens.b_buf offset:weights.embed_tokens.b_off atIndex:2];
            [enc setBuffer:buf_hc offset:0 atIndex:3];
            [enc setBytes:&tid_u length:4 atIndex:4];
            [enc setBytes:&D length:4 atIndex:5];
            [enc setBytes:&hc_cnt length:4 atIndex:6];
            [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });

        for (int i = 0; i < weights.cfg.num_layers; ++i) {
            const auto& L = weights.layers[i];
            if (L.ple.present) prof.ple_ms += time_gpu_ms([&](auto e) { enc_ple_m1(e, L.ple); });
            prof.hc_ms += time_gpu_ms([&](auto e) { enc_hc_m1(e, L.attn_hc, true); });
            if (L.is_linear) prof.linear_attn_ms += time_gpu_ms([&](auto e) { enc_linear_attn_m1(e, i); });
            else             prof.full_attn_ms   += time_gpu_ms([&](auto e) { enc_full_attn_m1(e, i, pos); });
            prof.hc_ms  += time_gpu_ms([&](auto e) { enc_hc_m1(e, L.mlp_hc, true); });
            prof.moe_ms += time_gpu_ms([&](auto e) { enc_moe_m1(e, L.mlp); });
        }
        prof.hc_ms += time_gpu_ms([&](auto e) { enc_hc_m1(e, weights.final_hc_mixer, false); });
        prof.lm_head_ms += time_gpu_ms([&](auto e) { enc_lm_head_m1(e); });
        prof.total_ms = prof.hc_ms + prof.linear_attn_ms + prof.full_attn_ms + prof.moe_ms + prof.ple_ms + prof.lm_head_ms;
        seq_pos++;
        return prof;
    }
};

Qwen4Engine::Qwen4Engine() : impl_(new Impl()) {}
Qwen4Engine::~Qwen4Engine() { delete impl_; }

bool Qwen4Engine::load(const std::string& model_dir, int max_ctx, bool warm_pages, bool lock_core) {
    impl_->max_ctx = max_ctx;
    impl_->device = MTLCreateSystemDefaultDevice();
    if (!impl_->device) {
        fprintf(stderr, "No Metal GPU device available!\n");
        return false;
    }
    impl_->queue = [impl_->device newCommandQueue];

    double t0 = now_ms();
    if (!impl_->compile_kernels(".")) return false;
    double t_k = now_ms() - t0;

    double t1 = now_ms();
    if (!impl_->tokenizer.load(model_dir)) {
        fprintf(stderr, "Failed to load tokenizer from %s\n", model_dir.c_str());
        return false;
    }
    double t_tok = now_ms() - t1;

    double t2 = now_ms();
    if (!impl_->weights.load(model_dir, impl_->device, warm_pages, lock_core)) {
        fprintf(stderr, "Failed to load weights from %s\n", model_dir.c_str());
        return false;
    }
    double t_w = now_ms() - t2;

    const auto& c = impl_->weights.cfg;
    impl_->ple.init_multipliers(c.vocab_size, 0, c.ple_seed, c.eos_token_id);
    std::string ple_prefix = impl_->weights.model_prefix + ".layers." + std::to_string(c.ple_layer_idx) + ".ple";
    if (!impl_->ple.open_from_safetensors(model_dir, ple_prefix, impl_->weights.weight_map)) {
        fprintf(stderr, "Failed to initialize PLE n-gram streamer!\n");
        return false;
    }

    impl_->alloc_states();
    fprintf(stderr, "[qwen4flash] GPU: %s | core weights: %.2f GB (skipped 21.76 GB PLE RAM via streamer)\n",
            [[impl_->device name] UTF8String], impl_->weights.core_weight_bytes / 1e9);
    fprintf(stderr, "[qwen4flash] Loaded in %.2fs (metal=%.0fms, tok=%.0fms, weights=%.0fms) | max_ctx=%d\n",
            (now_ms() - t0) / 1000.0, t_k, t_tok, t_w, max_ctx);
    return true;
}

void Qwen4Engine::reset() { impl_->reset_states(); }
void Qwen4Engine::clear_prefix_cache() { impl_->clear_checkpoints(); }
const Qwen4Config& Qwen4Engine::config() const { return impl_->weights.cfg; }
const QwenTokenizer& Qwen4Engine::tokenizer() const { return impl_->tokenizer; }
uint64_t Qwen4Engine::core_weight_bytes() const { return impl_->weights.core_weight_bytes; }
uint64_t Qwen4Engine::ple_hits() const { return impl_->ple.hits(); }
uint64_t Qwen4Engine::ple_misses() const { return impl_->ple.misses(); }
int Qwen4Engine::current_pos() const { return (int)impl_->seq_pos; }
int Qwen4Engine::max_ctx() const { return impl_->max_ctx; }

int32_t Qwen4Engine::prefill(const std::vector<int32_t>& tokens, double* prefill_ms_out, double* ple_ms_out) {
    if (tokens.empty()) return 0;
    double t0 = now_ms();
    double ple_acc = 0.0;
    int32_t next_tok = 0;
    size_t n = tokens.size();
    if (n == 1) {
        next_tok = impl_->run_decode_m1(tokens[0], &ple_acc);
    } else {
        for (size_t off = 0; off < n; off += MAX_BATCH) {
            uint32_t chunk = (uint32_t)std::min<size_t>(MAX_BATCH, n - off);
            bool last = (off + chunk >= n);
            next_tok = impl_->run_batch_chunk(tokens.data() + off, chunk, last, &ple_acc);
        }
    }
    if (prefill_ms_out) *prefill_ms_out = now_ms() - t0;
    if (ple_ms_out) *ple_ms_out = ple_acc;
    return next_tok;
}

PrefillResult Qwen4Engine::prefill_cached(const std::vector<int32_t>& tokens,
                                          const std::vector<int>& checkpoint_hints,
                                          const SamplingParams& sampling)
{
    PrefillResult res{};
    if (tokens.empty()) return res;
    double t0 = now_ms();
    double ple_acc = 0.0;
    const size_t n = tokens.size();

    // Find longest exact matching prefix checkpoint strictly shorter than `tokens`
    int best_idx = -1;
    size_t best_len = 0;
    for (size_t i = 0; i < impl_->checkpoints.size(); ++i) {
        const auto& cp = impl_->checkpoints[i];
        size_t clen = cp.tokens.size();
        if (clen > best_len && clen < n &&
            std::memcmp(cp.tokens.data(), tokens.data(), clen * sizeof(int32_t)) == 0) {
            best_len = clen;
            best_idx = (int)i;
        }
    }

    size_t cur = 0;
    if (best_idx >= 0) {
        impl_->restore_checkpoint(impl_->checkpoints[best_idx]);
        impl_->prune_checkpoints_above(best_len);
        cur = best_len;
        res.cached_tokens = (int)best_len;
    } else {
        impl_->reset_states();
        impl_->clear_checkpoints();
        cur = 0;
        res.cached_tokens = 0;
    }

    // Build sorted list of intermediate save points strictly inside (cur, n)
    std::vector<size_t> stops;
    for (int h : checkpoint_hints) {
        if (h > (int)cur && h < (int)n) stops.push_back((size_t)h);
    }
    std::sort(stops.begin(), stops.end());
    stops.erase(std::unique(stops.begin(), stops.end()), stops.end());
    stops.push_back(n);

    int32_t next_tok = 0;
    for (size_t target : stops) {
        bool is_final = (target == n);
        while (cur < target) {
            size_t rem = target - cur;
            if (rem == 1) {
                next_tok = impl_->run_decode_m1(tokens[cur], &ple_acc, sampling, is_final);
                cur += 1;
            } else {
                uint32_t chunk = (uint32_t)std::min<size_t>(MAX_BATCH, rem);
                bool need_lg = is_final && (cur + chunk == n);
                next_tok = impl_->run_batch_chunk(tokens.data() + cur, chunk, need_lg, &ple_acc, sampling);
                cur += chunk;
            }
        }
        if (!is_final) {
            impl_->save_checkpoint(tokens.data(), target);
        }
    }

    if (n - (size_t)res.cached_tokens >= 32) {
        impl_->save_checkpoint(tokens.data(), n);
    }

    res.first_token = next_tok;
    res.computed_tokens = (int)(n - (size_t)res.cached_tokens);
    res.prefill_ms = now_ms() - t0;
    res.ple_ms = ple_acc;
    return res;
}

int32_t Qwen4Engine::decode_step(int32_t tok_id, double* ple_ms_out, const SamplingParams& sampling) {
    return impl_->run_decode_m1(tok_id, ple_ms_out, sampling, true);
}

BenchProfile Qwen4Engine::profile_decode_step(int32_t tok_id) {
    return impl_->run_profile_m1(tok_id);
}

std::string Qwen4Engine::generate(
    const std::vector<int32_t>& prompt_ids,
    int max_new_tokens,
    GenStats* stats_out,
    const std::function<void(const std::string&)>& on_token)
{
    reset();
    GenStats st{};
    st.prompt_tokens = (int)prompt_ids.size();
    uint64_t h0 = impl_->ple.hits(), m0 = impl_->ple.misses();

    double ple_ms = 0.0;
    int32_t tok = prefill(prompt_ids, &st.prefill_ms, &ple_ms);

    std::string out;
    if (max_new_tokens <= 0) {
        if (stats_out) *stats_out = st;
        return out;
    }

    auto emit = [&](int32_t t) {
        std::string piece = impl_->tokenizer.decode_token(t);
        out += piece;
        if (on_token) on_token(piece);
    };

    if (tok == impl_->weights.cfg.eos_token_id || tok == impl_->weights.cfg.im_end_token_id) {
        if (stats_out) {
            st.ple_cpu_ms = ple_ms;
            st.ple_hits = impl_->ple.hits() - h0;
            st.ple_misses = impl_->ple.misses() - m0;
            *stats_out = st;
        }
        return out;
    }

    emit(tok);
    st.gen_tokens = 1;

    double td0 = now_ms();
    for (int step = 1; step < max_new_tokens; ++step) {
        tok = decode_step(tok, &ple_ms);
        if (tok == impl_->weights.cfg.eos_token_id || tok == impl_->weights.cfg.im_end_token_id) break;
        emit(tok);
        st.gen_tokens++;
    }
    st.decode_ms = now_ms() - td0;
    st.ple_cpu_ms = ple_ms;
    st.ple_hits = impl_->ple.hits() - h0;
    st.ple_misses = impl_->ple.misses() - m0;
    if (stats_out) *stats_out = st;
    return out;
}

} // namespace qflash
