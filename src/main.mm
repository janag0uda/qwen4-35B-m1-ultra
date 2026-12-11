#import "engine.hpp"
#import "http_server.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void print_usage(const char* prog) {
    fprintf(stderr,
        "qwen4flash — Bare-Metal Apple M1 Ultra Metal 3.0 Engine for Qwen4-35B-A3B-8bit\n"
        "Usage: %s [options]\n"
        "  --model <dir>       Model directory (default: ~/.mlx-serve/models/ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit)\n"
        "  --prompt <text>     Prompt text\n"
        "  --raw               Raw completion mode (no chat template)\n"
        "  --no-think          Append </think> to skip reasoning tokens in chat mode\n"
        "  --max-tokens <n>    Max tokens to generate (default: 128)\n"
        "  --ctx <n>           Max KV context length (default: 8192 CLI, 131072 --serve)\n"
        "  --max-seq <n>       Alias for --ctx\n"
        "  --serve             Run OpenAI-compatible HTTP server (/v1/chat/completions, /v1/models, /health)\n"
        "  --host <ip>         Bind host for --serve (default: 127.0.0.1)\n"
        "  --port <n>          Bind port for --serve (default: 8081)\n"
        "  --bench             Run full standardized benchmark suite (oracle + 256-tok decode + 1371-tok prefill)\n"
        "  --profile           Run per-component GPU breakdown on M=1 decode\n"
        "  --lock              mlock() the 37.25 GB core text weights (default: on)\n"
        "  --no-lock           Skip mlock() for faster startup when RAM is plentiful\n"
        "  --no-warm           Skip initial page warm-up\n",
        prog);
}

int main(int argc, char** argv) {
    std::string model_dir = "/Users/admin/.mlx-serve/models/ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit";
    std::string prompt = "The capital of France is";
    bool raw_mode = false;
    bool no_think = false;
    bool run_bench = false;
    bool run_profile = false;
    bool serve = false;
    bool warm_pages = true;
    bool lock_core = true;
    std::string host = "127.0.0.1";
    int port = 8081;
    int max_tokens = 128;
    int max_ctx = 8192;
    bool ctx_set = false;

    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--model") && i + 1 < argc) model_dir = argv[++i];
        else if (!strcmp(argv[i], "--prompt") && i + 1 < argc) prompt = argv[++i];
        else if (!strcmp(argv[i], "--raw")) raw_mode = true;
        else if (!strcmp(argv[i], "--no-think")) no_think = true;
        else if (!strcmp(argv[i], "--max-tokens") && i + 1 < argc) max_tokens = atoi(argv[++i]);
        else if ((!strcmp(argv[i], "--ctx") || !strcmp(argv[i], "--max-seq")) && i + 1 < argc) { max_ctx = atoi(argv[++i]); ctx_set = true; }
        else if (!strcmp(argv[i], "--serve")) serve = true;
        else if (!strcmp(argv[i], "--host") && i + 1 < argc) host = argv[++i];
        else if (!strcmp(argv[i], "--port") && i + 1 < argc) port = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--bench")) run_bench = true;
        else if (!strcmp(argv[i], "--profile")) run_profile = true;
        else if (!strcmp(argv[i], "--lock")) lock_core = true;
        else if (!strcmp(argv[i], "--no-lock")) lock_core = false;
        else if (!strcmp(argv[i], "--no-warm")) warm_pages = false;
        else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) { print_usage(argv[0]); return 0; }
    }

    if (serve) {
        qflash::ServerConfig scfg;
        scfg.host = host;
        scfg.port = port;
        scfg.model_dir = model_dir;
        scfg.max_ctx = ctx_set ? max_ctx : 131072;
        scfg.warm = warm_pages;
        scfg.lock_core = lock_core;
        qflash::HttpServer server(scfg);
        return server.run();
    }

    qflash::Qwen4Engine eng;
    if (!eng.load(model_dir, max_ctx, warm_pages, lock_core)) return 1;

    if (run_bench) {
        // 1. Warmup
        auto w_ids = eng.tokenizer().encode("Hello");
        qflash::GenStats wst{};
        eng.generate(w_ids, 16, &wst);

        // 2. Oracle #1: raw "The capital of France is"
        printf("\n=== 1. Greedy Raw Oracle #1 (64 tok) ===\n");
        auto ids1 = eng.tokenizer().encode("The capital of France is");
        qflash::GenStats s1{};
        std::string out1 = eng.generate(ids1, 64, &s1);
        double tg1 = (s1.gen_tokens > 1 && s1.decode_ms > 0) ? (s1.gen_tokens - 1) * 1000.0 / s1.decode_ms : 0;
        printf("Prompt (%d tok): \"The capital of France is\"\n", s1.prompt_tokens);
        printf("Output:\n%s\n", out1.c_str());
        printf("[Stats] pp=%.1fms (%.1f tok/s) | tg=%d tok in %.1fms (%.2f tok/s) | PLE cpu=%.2fms (hits=%llu miss=%llu)\n",
               s1.prefill_ms, s1.prompt_tokens * 1000.0 / s1.prefill_ms, s1.gen_tokens, s1.decode_ms, tg1,
               s1.ple_cpu_ms, (unsigned long long)s1.ple_hits, (unsigned long long)s1.ple_misses);

        // 3. Oracle #2: raw "def quicksort(arr):"
        printf("\n=== 2. Greedy Raw Oracle #2 (128 tok) ===\n");
        auto ids2 = eng.tokenizer().encode("def quicksort(arr):");
        qflash::GenStats s2{};
        std::string out2 = eng.generate(ids2, 128, &s2);
        double tg2 = (s2.gen_tokens > 1 && s2.decode_ms > 0) ? (s2.gen_tokens - 1) * 1000.0 / s2.decode_ms : 0;
        printf("Output[:240]:\n%.240s\n", out2.c_str());
        printf("[Stats] pp=%.1fms | tg=%d tok in %.1fms (%.2f tok/s) | PLE cpu=%.2fms\n",
               s2.prefill_ms, s2.gen_tokens, s2.decode_ms, tg2, s2.ple_cpu_ms);

        // 4. Steady-state 256-token Chat Benchmark (exact same prompt as mlx-serve!)
        printf("\n=== 3. Chat 256-Token Decode Benchmark ===\n");
        std::string chat_p = "<|im_start|>user\nWrite a concise Python function to compute the longest increasing subsequence in O(n log n) time, with brief explanation.<|im_end|>\n<|im_start|>assistant\n<think>";
        auto ids3 = eng.tokenizer().encode(chat_p);
        for (int r = 1; r <= 2; ++r) {
            qflash::GenStats s3{};
            std::string out3 = eng.generate(ids3, 256, &s3);
            double tg3 = (s3.gen_tokens > 1 && s3.decode_ms > 0) ? (s3.gen_tokens - 1) * 1000.0 / s3.decode_ms : 0;
            printf("Run %d: pp=%d tok in %.1fms (%.1f tok/s) | tg=%d tok in %.1fms (%.2f tok/s) | PLE=%.2fms (hits=%llu miss=%llu)\n",
                   r, s3.prompt_tokens, s3.prefill_ms, s3.prompt_tokens * 1000.0 / s3.prefill_ms,
                   s3.gen_tokens, s3.decode_ms, tg3, s3.ple_cpu_ms,
                   (unsigned long long)s3.ple_hits, (unsigned long long)s3.ple_misses);
            if (r == 1) printf("Output[:240]: %.240s\n", out3.c_str());
        }

        // 5. Long Prefill (~1371 tokens, exact same prompt as mlx-serve!)
        printf("\n=== 4. Long Prefill Benchmark (~1371 tok + 64 gen) ===\n");
        std::string lp;
        for (int k = 0; k < 40; ++k) {
            lp += "Apple Silicon M1 Ultra unified memory architecture combines two M1 Max dies over UltraFusion with 800 GB/s memory bandwidth and 48 GPU cores. ";
        }
        lp += "\nSummarize the hardware specs in one sentence:";
        auto ids4 = eng.tokenizer().encode(lp);
        qflash::GenStats s4{};
        std::string out4 = eng.generate(ids4, 64, &s4);
        double tg4 = (s4.gen_tokens > 1 && s4.decode_ms > 0) ? (s4.gen_tokens - 1) * 1000.0 / s4.decode_ms : 0;
        printf("pp=%d tok in %.1fms (%.1f tok/s) | tg=%d tok in %.1fms (%.2f tok/s) | PLE=%.2fms\n",
               s4.prompt_tokens, s4.prefill_ms, s4.prompt_tokens * 1000.0 / s4.prefill_ms,
               s4.gen_tokens, s4.decode_ms, tg4, s4.ple_cpu_ms);
        printf("Output[:200]: %.200s\n", out4.c_str());
    }

    if (run_profile) {
        eng.reset();
        auto pids = eng.tokenizer().encode("The capital of France is");
        int32_t tok = eng.prefill(pids);
        // Warm 3 tokens
        for (int i = 0; i < 3; ++i) tok = eng.decode_step(tok);
        // Average over 10 profiled steps
        qflash::BenchProfile avg{};
        constexpr int N = 10;
        for (int i = 0; i < N; ++i) {
            auto p = eng.profile_decode_step(tok);
            avg.hc_ms += p.hc_ms / N;
            avg.ple_ms += p.ple_ms / N;
            avg.linear_attn_ms += p.linear_attn_ms / N;
            avg.full_attn_ms += p.full_attn_ms / N;
            avg.moe_ms += p.moe_ms / N;
            avg.lm_head_ms += p.lm_head_ms / N;
            avg.ple_cpu_ms += p.ple_cpu_ms / N;
            avg.total_ms += p.total_ms / N;
        }
        printf("\n=== Per-Component GPU Decode Profile (avg of %d steps, with sync overhead) ===\n", N);
        printf("  Hyper-Connections (81x): %6.3f ms (%4.1f%%)\n", avg.hc_ms, 100.0 * avg.hc_ms / avg.total_ms);
        printf("  Gated DeltaNet    (30x): %6.3f ms (%4.1f%%)\n", avg.linear_attn_ms, 100.0 * avg.linear_attn_ms / avg.total_ms);
        printf("  Full Attn + QSA   (10x): %6.3f ms (%4.1f%%)\n", avg.full_attn_ms, 100.0 * avg.full_attn_ms / avg.total_ms);
        printf("  MoE 8+1 Experts   (40x): %6.3f ms (%4.1f%%)\n", avg.moe_ms, 100.0 * avg.moe_ms / avg.total_ms);
        printf("  PLE GPU            (1x): %6.3f ms (%4.1f%%)\n", avg.ple_ms, 100.0 * avg.ple_ms / avg.total_ms);
        printf("  PLE CPU lookup     (1x): %6.3f ms (%4.1f%%)\n", avg.ple_cpu_ms, 100.0 * avg.ple_cpu_ms / avg.total_ms);
        printf("  LM Head + Argmax   (1x): %6.3f ms (%4.1f%%)\n", avg.lm_head_ms, 100.0 * avg.lm_head_ms / avg.total_ms);
        printf("  Sum (with syncs):        %6.3f ms\n", avg.total_ms);
    }

    if (!run_bench && !run_profile) {
        std::string full_prompt = prompt;
        if (!raw_mode) {
            full_prompt = "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n<think>";
            if (no_think) full_prompt += "</think>";
        }
        auto ids = eng.tokenizer().encode(full_prompt);
        qflash::GenStats st{};
        eng.generate(ids, max_tokens, &st, [](const std::string& piece) {
            fwrite(piece.data(), 1, piece.size(), stdout);
            fflush(stdout);
        });
        double tg = (st.gen_tokens > 1 && st.decode_ms > 0) ? (st.gen_tokens - 1) * 1000.0 / st.decode_ms : 0;
        fprintf(stderr, "\n[qwen4flash] pp=%d tok in %.1fms (%.1f tok/s) | tg=%d tok in %.1fms (%.2f tok/s) | PLE=%.2fms (hits=%llu miss=%llu)\n",
                st.prompt_tokens, st.prefill_ms, st.prompt_tokens * 1000.0 / std::max(st.prefill_ms, 1e-3),
                st.gen_tokens, st.decode_ms, tg, st.ple_cpu_ms,
                (unsigned long long)st.ple_hits, (unsigned long long)st.ple_misses);
    }
    return 0;
}
