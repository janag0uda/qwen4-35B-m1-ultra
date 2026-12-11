# qwen4flash — Bare-Metal Apple M1 Ultra Metal 3.0 Engine for Qwen4-35B-A3B-8bit

A custom, zero-dependency C++20 / Objective-C++ / Metal 3.0 inference engine built specifically for **`Qwen4-35B-A3B-MLX-Serve-8bit`** on **Apple M1 Ultra** (GPU Family 7, 48 cores, 800 GB/s unified memory, Metal 3.0 only — no Metal 4 MPP, no native `bfloat`).

[![Qwen4Flash vs mlx-serve Dashboard Demo](assets/demo.gif)](assets/demo.mp4)

> Click the animation above to watch the full 1440×810 30fps recording ([`assets/demo.mp4`](assets/demo.mp4)), or open the interactive editorial spec sheet directly in your browser:
> - **[`showcase.html`](showcase.html)** — Zero-scroll 16:9 Swiss/Braun comparison showcase (`Qwen4Flash` vs `mlx-serve`, live `:8081/health` telemetry, synchronized 1,000-token drag-strip chronometer, M1 Ultra Q8 GEMV roofline gauge, stacked unified memory breakdown, and live side-by-side LIS output race)

---

## Head-to-Head Benchmark (`qwen4flash` vs `mlx-serve`)

Measured on **Mac Studio M1 Ultra (128 GB unified memory, macOS 27.2.1)** using the identical `ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit` checkpoint ([`benchmarks/bench_qwen4flash_vs_mlxserve.json`](benchmarks/bench_qwen4flash_vs_mlxserve.json)):

| Benchmark | `mlx-serve` | `qwen4flash` (v8) | Speedup |
| :--- | ---: | ---: | ---: |
| **Chat 256-tok Steady-State Decode** (LIS prompt, warm PLE) | `80.51 tok/s` | **`102.07 tok/s`** | **`+26.8%`** |
| **Long Prefill** (~1.4K prompt tokens) | `928.3 tok/s` | **`1,036.4 tok/s`** | **`+11.6%`** |
| **Long-Context Decode** (~1.4K ctx + 64 gen) | `76.02 tok/s` | **`77.42 – 92.07 tok/s`** *(cold / warm PLE)* | **`+1.8% – +21.1%`** |
| **Greedy Raw Oracle #1** (`"The capital of France is"`, 64 tok) | `59.6 tok/s` | **`97.78 tok/s`** | **`+64.1%`** |
| **Greedy Raw Oracle #2** (`"def quicksort(arr):"`, 128 tok) | `60.02 tok/s` | **`79.92 – 98.63 tok/s`** *(cold / warm PLE)* | **`+33.2% – +64.3%`** |
| **Core Weight RAM Footprint** | `~59 GB` (full) | **`37.25 GB`** *(21.76 GB PLE streamed)* | **`-37% RAM`** |

> **Note:** `qwen4flash` was benchmarked while `mlx-serve` remained resident in memory (~75 GB occupied). Cold PLE misses occur only the first time a 2-gram / 3-gram hash is seen; subsequent steady-state decode hits the 262K-slot in-RAM PLE cache (`4.5 ms` total over 256 tokens).

![Qwen4Flash vs mlx-serve Benchmark Dashboard](assets/dashboard.png)

### Long-Context Endurance & Coding Eval Highlights (`128K` context server)

- **90,000-Token Single-Request Endurance (`roofai-s17`, `xhigh`):** Sustained **`73.4 tok/s`** average across 0 → 90,000 tokens (`20.4 min`), with zero instability or QSA slowdowns (~2× faster than `mlx-serve` Qwen3.8-Flash-Next at `37.46 tok/s`).
- **Full-App Build (`roofai-high-s17`, default `high` effort):** Completed in **`3.1 min`** (`15,491` tokens at **`83.3 tok/s`**), delivering all 6 files (`server.py`, `requirements.txt`, `App.swift`, `ContentView.swift`, `InspectionReport.swift`, `README.md`), passing 5/5 backend checks and scoring **`9/11`** (3 one-line Swift fixes from clean dual-platform `macos13` + `ios16` compilation).
- **Focused Coding (`24K` cap):** Passed `sqlite-import-s17` (`22,846` tokens at `79.1 tok/s`) on first pass.

---

## Qwen4-35B-A3B Architecture Support

- **40 Transformer Layers:** 30 **Gated DeltaNet** linear-attention layers (`16` K heads, `32` V heads, `head_dim=128`, `conv_dim=8192`, `sigmoid` output gate) + 10 **Full Attention + QSA** layers at indices `3,7,11,15,19,23,27,31,35,39` (`16` Q heads with interleaved `[256 Q, 256 gate]`, `2` KV heads, `head_dim=256`, `rotary_dim=64`, `rope_theta=1e7`, 4:1 block-compressed QSA indexer with `budget=2048`).
- **4-Stream Hyper-Connections (81×):** Pre-norm across 4 streams (`4 × 2048 = 8192`), fused `input_mix_weight_down [260, 8192]` (`256` low-rank + `4` block-inject rows), `input_mix_weight_up`, and `final_hc_mixer`.
- **256-Expert Sparse MoE + Shared Expert (40×):** BF16 router `[256, 2048]`, `top_k=8` normalized softmax routing, `inter=512` SwiGLU routed & shared experts, Q8 `shared_expert_gate`.
- **Per-Layer N-gram Embedding (PLE, Layer 1):** Exact splitmix64 prime-modulo hashing (`seed=1234`) across all 16 prime-sized Q8 tables (`10000019..10000339`, `21.76 GB` on disk), including tables split across safetensors shards, followed by dilated-3 causal conv1d + gated residual injection.

---

## Apple M1 Ultra Optimizations

1. **64-Byte-Aligned Parallel Safetensors Loader (`src/model_weights.mm`):** Safetensors `data_base = 8 + header_len` is unaligned (`% 8 != 0`) in 11 of 12 shards, which breaks Metal `uint4` / `ushort4` vector loads on direct `mmap`. Parallel 12-thread `F_NOCACHE` `pread()` loads the `37.25 GB` core text weights into 64-byte-aligned per-shard arenas wrapped via zero-copy `newBufferWithBytesNoCopy:` (`MTLResourceHazardTrackingModeUntracked`).
2. **99.8% Peak-Bandwidth Q8 GEMV (`src/kernels.metal`):** Reading pre-cast `half4* x_h` directly (no `float->half` cast in the inner loop, zero threadgroup memory, zero barriers) with `uint4` 16-byte loads and `half4` FMAs at 2 rows/simdgroup (`32` threads/TG) stays under the Apple GPU Family 7 ~32-register occupancy cliff — microbenchmarked at **`734.8 GB/s`** on `LM_HEAD [248320, 2048]` (99.8% of the M1 Ultra's `736.6 GB/s` raw Metal `uint4` stream bandwidth).
3. **Occupancy-Balanced Small-N & Fused Decode Kernels:**
   - Single-pass register `hc_norm` + Split-K `260×128` `hc_mix_down_and_inj_q8` (2.30× speedup on `N=260`) + Split-K `257×128` `moe_router_bf16_and_shared_gate`.
   - `qgemv_multi4_lin_2048_q8` fuses `in_proj_qkv + conv1d + SiLU + in_proj_z + in_proj_a (decay) + in_proj_b (beta)` into one launch per linear-attention layer (-30 GPU barriers and -30 DRAM round-trips per token).
   - 128-TG DeltaNet state update (`deltanet_rec_state_128tg`) saturates all 48 M1 Ultra GPU cores (41% faster than 32-TG).
4. **Zero-Syscall `mmap` PLE Streamer (`src/ple_streamer.hpp`):** Streams the `21.76 GB` n-gram tables via clean `MAP_SHARED` + `MADV_RANDOM` (no anonymous page pressure, no `pread()` syscalls) backed by a 262,144-slot direct-mapped CPU cache and GCD parallel miss dequantization.
5. **Concurrent `64×64 K=32` Hardware AMX Prefill (`src/kernels_batch.metal`):**
   - `MTLDispatchTypeConcurrent` encoder overlaps independent projections (`qkv/z/a/b`, `q/k/v/idx`, `attn_prep`, `router + shared_gate/up`, `topk8 + SwiGLU`, `group_experts32 + shared_down`) with an explicit encoder boundary before indirect MoE dispatches.
   - `qgemm_prefill_sgmm64_q8` uses `64×64`, `K=32`, 128 threads (`4` SGs, `8 KB` union SRAM, `half4` Q8 dequant, direct global `simdgroup_store` on interior tiles) — hitting `9.60 TFLOPS` (+18.1% over `64×32 K=64`).
   - `MAX_BATCH = 1536` + `ExpertTile32` (`32×64 K=32 128T` AMX MoE) processes 1.4K-token prompts in a single pass over the 37.25 GB weights, pushing prefill from `797.5 tok/s` (v1) to **`1,036.4 tok/s` (v8)**.

---

## Build & Run

```bash
cd /Users/admin/projects/qwen4-m1-engine
make -j4

# Run kernel unit tests against float64 CPU references (8/8 checks)
./test_kernels

# Run full standardized benchmark suite
./qwen4flash --bench

# Interactive prompt generation
./qwen4flash --prompt "Explain Apple Silicon UltraFusion in three sentences." --max-tokens 256

# Run OpenAI-compatible HTTP server (128K context, streaming SSE, tool calling, prefix caching, live showcase at /)
./qwen4flash --serve --host 127.0.0.1 --port 8081 --ctx 131072

# Rebuild showcase.html from build_showcase.py
python3 build_showcase.py

# Endpoints:
#   GET  /                      (serves showcase.html with live /health telemetry)
#   GET  /health
#   GET  /v1/models
#   POST /v1/chat/completions   (streaming SSE, <think> -> reasoning_content, XML <tool_call> -> tool_calls, prefix caching)
#   POST /v1/completions        (raw text completion)

# Optional flags:
#   --model <dir>     Checkpoint directory (defaults to ~/.mlx-serve/models/ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit)
#   --serve           Start OpenAI-compatible HTTP server
#   --host <ip>       Server bind host (default: 127.0.0.1)
#   --port <n>        Server bind port (default: 8081)
#   --raw             Raw completion mode (no chat template)
#   --no-think        Skip <think> block in chat mode
#   --ctx <n>         Max KV context length (default: 8192 CLI, 131072 --serve)
#   --profile         Per-component M=1 GPU decode breakdown
#   --no-lock         Skip mlock() on core weights for faster startup when RAM is plentiful
```
