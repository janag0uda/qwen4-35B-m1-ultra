#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

static uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFF + ((u >> 16) & 1);
    return (uint16_t)(u >> 16);
}
static float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
static double silu_d(double x) { return x / (1.0 + std::exp(-x)); }
static double sig_d(double x) { return 1.0 / (1.0 + std::exp(-x)); }

struct QuantMat {
    int N, K;
    std::vector<uint32_t> W; // [N, K/4]
    std::vector<uint16_t> S; // [N, K/64]
    std::vector<uint16_t> B; // [N, K/64]
    std::vector<double> F;   // dequantized exact reference [N, K]
};

static QuantMat make_q8(int N, int K, std::mt19937& rng, float scale = 0.05f) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    QuantMat q;
    q.N = N; q.K = K;
    q.W.assign((size_t)N * (K / 4), 0);
    q.S.resize((size_t)N * (K / 64));
    q.B.resize((size_t)N * (K / 64));
    q.F.resize((size_t)N * K);
    for (int r = 0; r < N; ++r) {
        for (int g = 0; g < K / 64; ++g) {
            float vals[64];
            float mn = 1e30f, mx = -1e30f;
            for (int j = 0; j < 64; ++j) {
                vals[j] = dist(rng);
                mn = std::min(mn, vals[j]);
                mx = std::max(mx, vals[j]);
            }
            float sc = (mx - mn) / 255.0f;
            if (sc < 1e-8f) sc = 1e-8f;
            uint16_t sb = f32_to_bf16(sc);
            uint16_t bb = f32_to_bf16(mn);
            float sc_q = bf16_to_f32(sb);
            float bi_q = bf16_to_f32(bb);
            q.S[(size_t)r * (K / 64) + g] = sb;
            q.B[(size_t)r * (K / 64) + g] = bb;
            for (int w = 0; w < 16; ++w) {
                uint32_t packed = 0;
                for (int b = 0; b < 4; ++b) {
                    int idx = w * 4 + b;
                    int qi = std::clamp((int)std::lround((vals[idx] - bi_q) / sc_q), 0, 255);
                    packed |= ((uint32_t)qi << (8 * b));
                    q.F[(size_t)r * K + g * 64 + idx] = (double)qi * (double)sc_q + (double)bi_q;
                }
                q.W[(size_t)r * (K / 4) + g * 16 + w] = packed;
            }
        }
    }
    return q;
}

static std::string read_txt(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

int main() {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [dev newCommandQueue];
    std::string src_str = read_txt("src/kernels.metal") + "\n" + read_txt("src/kernels_batch.metal");
    if (src_str.size() < 100) {
        fprintf(stderr, "Failed to read src/kernels.metal\n");
        return 1;
    }
    NSError* err = nil;
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src_str.c_str()]
                                           options:opts error:&err];
    if (!lib) {
        fprintf(stderr, "Metal compile error:\n%s\n", [[err localizedDescription] UTF8String]);
        return 1;
    }
    auto get_pso = [&](const char* name) {
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
        NSError* e = nil;
        id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&e];
        if (!p) { fprintf(stderr, "PSO fail %s: %s\n", name, [[e localizedDescription] UTF8String]); exit(1); }
        return p;
    };
    auto to_buf = [&](const void* data, size_t nbytes) {
        id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(nbytes, 256) options:MTLResourceStorageModeShared];
        if (data && nbytes) std::memcpy([b contents], data, nbytes);
        else std::memset([b contents], 0, [b length]);
        return b;
    };

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> udist(-1.0f, 1.0f);
    int fails = 0;

    auto check = [&](const char* name, const float* got, const std::vector<double>& ref, double tol) {
        double max_err = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) max_err = std::max(max_err, std::abs((double)got[i] - ref[i]));
        bool ok = max_err <= tol;
        printf("[%s] %-36s max_err=%.3e (tol=%.1e)\n", ok ? "PASS" : "FAIL", name, max_err, tol);
        if (!ok) fails++;
    };

    // Test 1: qgemv_q8_g64 (N=512, K=2048, x_half!)
    {
        int N = 512, K = 2048;
        auto qm = make_q8(N, K, rng);
        std::vector<float> x(K);
        std::vector<__fp16> xh(K);
        for (int i = 0; i < K; ++i) { x[i] = udist(rng); xh[i] = (__fp16)x[i]; }
        std::vector<double> ref(N, 0.0);
        for (int r = 0; r < N; ++r)
            for (int k = 0; k < K; ++k) ref[r] += qm.F[r * K + k] * (double)x[k];

        id<MTLBuffer> bx = to_buf(xh.data(), K * 2);
        id<MTLBuffer> bw = to_buf(qm.W.data(), qm.W.size() * 4);
        id<MTLBuffer> bs = to_buf(qm.S.data(), qm.S.size() * 2);
        id<MTLBuffer> bb = to_buf(qm.B.data(), qm.B.size() * 2);
        id<MTLBuffer> bo = to_buf(nullptr, N * 4);
        id<MTLBuffer> bi = to_buf(nullptr, 16);
        uint32_t Nu = N, Ku = K, op = 0;
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:get_pso("qgemv_q8_g64")];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBuffer:bw offset:0 atIndex:1];
        [enc setBuffer:bs offset:0 atIndex:2];
        [enc setBuffer:bb offset:0 atIndex:3];
        [enc setBuffer:bo offset:0 atIndex:4];
        [enc setBuffer:bi offset:0 atIndex:5];
        [enc setBytes:&Nu length:4 atIndex:6];
        [enc setBytes:&Ku length:4 atIndex:7];
        [enc setBytes:&op length:4 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(N / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        check("qgemv_q8_g64 (512x2048, x_half)", (const float*)[bo contents], ref, 3e-3);
    }

    // Test 2: Hyper-Connections (hc_norm_only + hc_mix_down_and_inj_q8 + hc_mix_up_reduce_q8)
    {
        int D = 2048, D4 = 8192;
        std::vector<float> hc_in(D4);
        std::vector<uint16_t> nw(D4);
        for (int i = 0; i < D4; ++i) { hc_in[i] = udist(rng); nw[i] = f32_to_bf16(0.8f + 0.4f * udist(rng)); }
        auto md = make_q8(260, D4, rng, 0.03f);
        auto mu = make_q8(D4, 256, rng, 0.05f);

        // CPU ref
        std::vector<double> normed(D4);
        for (int s = 0; s < 4; ++s) {
            double ss = 0;
            for (int i = 0; i < D; ++i) ss += (double)hc_in[s * D + i] * hc_in[s * D + i];
            double inv = 1.0 / std::sqrt(ss / D + 1e-6);
            for (int i = 0; i < D; ++i) normed[s * D + i] = hc_in[s * D + i] * inv * bf16_to_f32(nw[s * D + i]);
        }
        std::vector<double> down(256), inj(4);
        for (int r = 0; r < 256; ++r) {
            double acc = 0;
            for (int k = 0; k < D4; ++k) acc += md.F[(size_t)r * D4 + k] * normed[k];
            down[r] = silu_d(acc * 0.25);
        }
        for (int r = 0; r < 4; ++r) {
            double acc = 0;
            for (int k = 0; k < D4; ++k) acc += md.F[(size_t)(256 + r) * D4 + k] * normed[k];
            inj[r] = 2.0 * sig_d(acc * 0.25);
        }
        std::vector<double> out_ref(D, 0.0);
        for (int s = 0; s < 4; ++s) {
            for (int d = 0; d < D; ++d) {
                int r = s * D + d;
                double acc = 0;
                for (int k = 0; k < 256; ++k) acc += mu.F[(size_t)r * 256 + k] * down[k];
                out_ref[d] += 0.25 * sig_d(acc) * normed[r];
            }
        }

        id<MTLBuffer> bhc = to_buf(hc_in.data(), D4 * 4);
        id<MTLBuffer> bnw = to_buf(nw.data(), D4 * 2);
        id<MTLBuffer> bnm = to_buf(nullptr, D4 * 4);
        id<MTLBuffer> bnmh = to_buf(nullptr, D4 * 2);
        id<MTLBuffer> bdw = to_buf(md.W.data(), md.W.size() * 4);
        id<MTLBuffer> bds = to_buf(md.S.data(), md.S.size() * 2);
        id<MTLBuffer> bdb = to_buf(md.B.data(), md.B.size() * 2);
        id<MTLBuffer> bdnh = to_buf(nullptr, 256 * 2);
        id<MTLBuffer> bij = to_buf(nullptr, 4 * 4);
        id<MTLBuffer> buw = to_buf(mu.W.data(), mu.W.size() * 4);
        id<MTLBuffer> bus = to_buf(mu.S.data(), mu.S.size() * 2);
        id<MTLBuffer> bub = to_buf(mu.B.data(), mu.B.size() * 2);
        id<MTLBuffer> bouth = to_buf(nullptr, D * 2);
        uint32_t Du = D; float eps = 1e-6f;

        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:get_pso("hc_norm_only")];
        [enc setBuffer:bhc offset:0 atIndex:0]; [enc setBuffer:bnw offset:0 atIndex:1];
        [enc setBuffer:bnm offset:0 atIndex:2]; [enc setBuffer:bnmh offset:0 atIndex:3];
        [enc setBytes:&Du length:4 atIndex:4]; [enc setBytes:&eps length:4 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:get_pso("hc_mix_down_and_inj_q8")];
        [enc setBuffer:bnmh offset:0 atIndex:0]; [enc setBuffer:bdw offset:0 atIndex:1];
        [enc setBuffer:bds offset:0 atIndex:2]; [enc setBuffer:bdb offset:0 atIndex:3];
        [enc setBuffer:bdnh offset:0 atIndex:4]; [enc setBuffer:bij offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(260, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:get_pso("hc_mix_up_reduce_q8")];
        [enc setBuffer:bdnh offset:0 atIndex:0]; [enc setBuffer:buw offset:0 atIndex:1];
        [enc setBuffer:bus offset:0 atIndex:2]; [enc setBuffer:bub offset:0 atIndex:3];
        [enc setBuffer:bnm offset:0 atIndex:4]; [enc setBuffer:bouth offset:0 atIndex:5];
        [enc setBytes:&Du length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(1024, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

        std::vector<float> out_f(D);
        const __fp16* oh = (const __fp16*)[bouth contents];
        for (int i = 0; i < D; ++i) out_f[i] = (float)oh[i];
        check("hc_mix_down_and_inj_q8 (inj[4])", (const float*)[bij contents], inj, 1e-3);
        check("hc_mix_up_reduce_q8 (out[2048])", out_f.data(), out_ref, 3e-3);
    }

    // Test 3: Gated DeltaNet recurrent M=1 vs Prefill Scan M=8 (must match!)
    {
        int M = 8;
        std::vector<float> conv_out(M * 8192), z(M * 4096), a(M * 32), b(M * 32);
        std::vector<uint16_t> Alog(32), dtb(32), nw(128);
        for (auto& v : conv_out) v = 0.2f * udist(rng);
        for (auto& v : z) v = udist(rng);
        for (auto& v : a) v = udist(rng);
        for (auto& v : b) v = udist(rng);
        for (auto& v : Alog) v = f32_to_bf16(0.5f * udist(rng));
        for (auto& v : dtb) v = f32_to_bf16(-1.0f + udist(rng));
        for (auto& v : nw) v = f32_to_bf16(0.95f + 0.1f * udist(rng));

        // Run M=1 recurrent step M times
        id<MTLBuffer> st1 = to_buf(nullptr, 32 * 128 * 128 * 4);
        id<MTLBuffer> bA = to_buf(Alog.data(), 64), bdt = to_buf(dtb.data(), 64), bnw = to_buf(nw.data(), 256);
        id<MTLBuffer> by1 = to_buf(nullptr, 4096 * 4);
        std::vector<double> y1_last(4096);
        float eps = 1e-6f;
        for (int m = 0; m < M; ++m) {
            id<MTLBuffer> bc = to_buf(conv_out.data() + m * 8192, 8192 * 4);
            id<MTLBuffer> bz = to_buf(z.data() + m * 4096, 4096 * 4);
            id<MTLBuffer> ba = to_buf(a.data() + m * 32, 32 * 4);
            id<MTLBuffer> bb = to_buf(b.data() + m * 32, 32 * 4);
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:get_pso("deltanet_recurrent_fused")];
            [enc setBuffer:bc offset:0 atIndex:0]; [enc setBuffer:bz offset:0 atIndex:1];
            [enc setBuffer:ba offset:0 atIndex:2]; [enc setBuffer:bb offset:0 atIndex:3];
            [enc setBuffer:bA offset:0 atIndex:4]; [enc setBuffer:bdt offset:0 atIndex:5];
            [enc setBuffer:bnw offset:0 atIndex:6]; [enc setBuffer:st1 offset:0 atIndex:7];
            [enc setBuffer:by1 offset:0 atIndex:8]; [enc setBytes:&eps length:4 atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
        const float* p1 = (const float*)[by1 contents];
        for (int i = 0; i < 4096; ++i) y1_last[i] = p1[i];

        // Run batched prefill scan
        id<MTLBuffer> st2 = to_buf(nullptr, 32 * 128 * 128 * 4);
        id<MTLBuffer> bc2 = to_buf(conv_out.data(), M * 8192 * 4);
        id<MTLBuffer> bz2 = to_buf(z.data(), M * 4096 * 4);
        id<MTLBuffer> ba2 = to_buf(a.data(), M * 32 * 4);
        id<MTLBuffer> bb2 = to_buf(b.data(), M * 32 * 4);
        id<MTLBuffer> by2 = to_buf(nullptr, M * 4096 * 4);
        uint32_t Mu = M;
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:get_pso("deltanet_prefill_prep")];
        [enc setBuffer:bc2 offset:0 atIndex:0]; [enc setBuffer:ba2 offset:0 atIndex:1];
        [enc setBuffer:bb2 offset:0 atIndex:2]; [enc setBuffer:bA offset:0 atIndex:3]; [enc setBuffer:bdt offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(16, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:get_pso("deltanet_prefill_scan")];
        [enc setBuffer:bc2 offset:0 atIndex:0]; [enc setBuffer:ba2 offset:0 atIndex:1];
        [enc setBuffer:bb2 offset:0 atIndex:2]; [enc setBuffer:st2 offset:0 atIndex:3];
        [enc setBuffer:by2 offset:0 atIndex:4]; [enc setBytes:&Mu length:4 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:get_pso("deltanet_prefill_norm_gate")];
        [enc setBuffer:by2 offset:0 atIndex:0]; [enc setBuffer:bz2 offset:0 atIndex:1];
        [enc setBuffer:bnw offset:0 atIndex:2]; [enc setBytes:&eps length:4 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(32, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

        const float* p2 = (const float*)[by2 contents] + (M - 1) * 4096;
        check("deltanet_prefill_scan vs rec (M=8)", p2, y1_last, 2e-5);
    }

    // Test 4: moe_topk8_fast (256 experts, top-8, norm_topk_prob=true)
    {
        std::vector<float> logits(256);
        for (auto& v : logits) v = 2.0f * udist(rng);
        double lmax = *std::max_element(logits.begin(), logits.end());
        std::vector<std::pair<double, int>> probs(256);
        double esum = 0;
        for (int i = 0; i < 256; ++i) { double p = std::exp(logits[i] - lmax); probs[i] = {p, i}; esum += p; }
        for (auto& kv : probs) kv.first /= esum;
        std::sort(probs.begin(), probs.end(), [](auto a, auto b) { return a.first > b.first; });
        double wtot = 0; for (int k = 0; k < 8; ++k) wtot += probs[k].first;
        std::vector<double> wref(8);
        for (int k = 0; k < 8; ++k) wref[k] = probs[k].first / wtot;

        id<MTLBuffer> bl = to_buf(logits.data(), 256 * 4);
        id<MTLBuffer> bi = to_buf(nullptr, 32), bw = to_buf(nullptr, 32);
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:get_pso("moe_topk8_fast")];
        [enc setBuffer:bl offset:0 atIndex:0]; [enc setBuffer:bi offset:0 atIndex:1]; [enc setBuffer:bw offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        const uint32_t* gi = (const uint32_t*)[bi contents];
        bool idx_ok = true;
        for (int k = 0; k < 8; ++k) if ((int)gi[k] != probs[k].second) idx_ok = false;
        printf("[%s] %-36s top8 indices match\n", idx_ok ? "PASS" : "FAIL", "moe_topk8_fast (indices)");
        if (!idx_ok) fails++;
        check("moe_topk8_fast (weights)", (const float*)[bw contents], wref, 1e-6);
    }

    // Test 5: qgemm_prefill_sgmm64_q8 (M=37, N=260, K=2048, op_mode=3)
    {
        int M = 37, N = 260, K = 2048;
        auto qm = make_q8(N, K, rng, 0.04f);
        std::vector<float> x(M * K);
        for (auto& v : x) v = udist(rng);
        std::vector<double> d_ref(M * 256), i_ref(M * 4);
        for (int m = 0; m < M; ++m) {
            for (int r = 0; r < N; ++r) {
                double acc = 0;
                for (int k = 0; k < K; ++k) acc += qm.F[(size_t)r * K + k] * (double)x[(size_t)m * K + k];
                if (r < 256) d_ref[(size_t)m * 256 + r] = silu_d(acc * 0.25);
                else         i_ref[(size_t)m * 4 + (r - 256)] = 2.0 * sig_d(acc * 0.25);
            }
        }
        id<MTLBuffer> bx = to_buf(x.data(), x.size() * 4);
        id<MTLBuffer> bw = to_buf(qm.W.data(), qm.W.size() * 4);
        id<MTLBuffer> bs = to_buf(qm.S.data(), qm.S.size() * 2);
        id<MTLBuffer> bb = to_buf(qm.B.data(), qm.B.size() * 2);
        id<MTLBuffer> bd = to_buf(nullptr, M * 256 * 4);
        id<MTLBuffer> bi = to_buf(nullptr, M * 4 * 4);
        uint32_t Nu = N, Ku = K, Mu = M, op = 3;
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:get_pso("qgemm_prefill_sgmm64_q8")];
        [enc setBuffer:bx offset:0 atIndex:0]; [enc setBuffer:bw offset:0 atIndex:1];
        [enc setBuffer:bs offset:0 atIndex:2]; [enc setBuffer:bb offset:0 atIndex:3];
        [enc setBuffer:bd offset:0 atIndex:4]; [enc setBuffer:bi offset:0 atIndex:5];
        [enc setBytes:&Nu length:4 atIndex:6]; [enc setBytes:&Ku length:4 atIndex:7];
        [enc setBytes:&Mu length:4 atIndex:8]; [enc setBytes:&op length:4 atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, (M + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        check("sgmm64_q8 op_mode=3 (down[37x256])", (const float*)[bd contents], d_ref, 3e-3);
        check("sgmm64_q8 op_mode=3 (inj[37x4])", (const float*)[bi contents], i_ref, 3e-3);
    }

    printf("\n=== SUMMARY: %s (%d failures) ===\n", fails == 0 ? "ALL TESTS PASSED" : "FAILED", fails);
    return fails ? 1 : 0;
}
