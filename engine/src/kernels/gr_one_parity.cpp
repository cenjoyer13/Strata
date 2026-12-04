// src/kernels/gr_one_parity.cpp - STRATA_GR_ONE (the hyper-connection read's Q8_0 down and up kernels in one launch,
// fused_gr.cu gr_one_q8_kernel) against the two-kernel read, bit for bit.
//
// The switch is read once per process, so the test runs twice and compares files:
//   gr_one_parity two <file>   the two-kernel read (STRATA_GR_ONE=0) writes every output to <file>
//   gr_one_parity one <file>   the one-launch read (STRATA_GR_ONE=1) compares every output with <file>
// Both runs force the HIP gfx12 read this needs (STRATA_TSUM=1, STRATA_GR_Q8_PFS=1, STRATA_QFUSE_HC_LOCAL=1,
// STRATA_GR_Q32_G=2).  Cases: T = 1..8 tokens, the inject rows as Q8_0 or as BF16, the previous half's write applied, each
// read run directly and then captured and replayed three times (the one-launch kernel's counters must reset).  Outputs:
// R_out, rs, inject_out, mixed and the q8_1 image of mixed.  Synthetic data, no model.
#include "strata/core/geometry.hpp"
#include "strata/kernels/fused_gr.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace k = strata::kernels;

namespace {

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}
template <typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)), "malloc");
    return p;
}
uint16_t bf16_of(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3 || (std::strcmp(argv[1], "one") != 0 && std::strcmp(argv[1], "two") != 0)) {
        std::fprintf(stderr, "usage: gr_one_parity one|two <file>\n");
        return 2;
    }
    const bool one = std::strcmp(argv[1], "one") == 0;
    setenv("STRATA_GR_ONE", one ? "1" : "0", 1);
    setenv("STRATA_TSUM", "1", 1);
    setenv("STRATA_GR_Q8_PFS", "1", 1);
    setenv("STRATA_QFUSE_HC_LOCAL", "1", 1);
    setenv("STRATA_GR_Q32_G", "2", 1);
    unsetenv("STRATA_GR_UP_PF");
    constexpr int64_t N = strata::core::kCompiledGeometry.n_embd, HC = strata::core::kCompiledGeometry.hc,
                      LR = strata::core::kCompiledGeometry.hc_lr, D = HC * N, T = 8;
    std::mt19937 rng(77);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto bf_vec = [&](size_t n, float sc) {
        std::vector<uint16_t> v(n);
        for (auto& x : v) x = bf16_of(nd(rng) * sc);
        return v;
    };
    const auto down = bf_vec((size_t) (LR * D), 0.02f), up = bf_vec((size_t) (D * LR), 0.05f),
               inj = bf_vec((size_t) (HC * D), 0.02f);
    std::vector<float> R((size_t) (T * D)), bo((size_t) (T * N)), injp((size_t) (T * HC)), wn((size_t) D);
    for (auto& x : R) x = nd(rng);
    for (auto& x : bo) x = nd(rng);
    for (auto& x : injp) x = nd(rng);
    for (auto& x : wn) x = 1.0f + 0.1f * nd(rng);
    uint16_t* d_down = dalloc<uint16_t>(down.size());
    uint16_t* d_up = dalloc<uint16_t>(up.size());
    uint16_t* d_inj = dalloc<uint16_t>(inj.size());
    ck(cudaMemcpy(d_down, down.data(), down.size() * 2, cudaMemcpyHostToDevice), "up down");
    ck(cudaMemcpy(d_up, up.data(), up.size() * 2, cudaMemcpyHostToDevice), "up up");
    ck(cudaMemcpy(d_inj, inj.data(), inj.size() * 2, cudaMemcpyHostToDevice), "up inj");
    uint8_t* d_qd = dalloc<uint8_t>((size_t) (LR * D / 32) * 34);
    uint8_t* d_qu = dalloc<uint8_t>((size_t) (D * LR / 32) * 34);
    uint8_t* d_qi = dalloc<uint8_t>((size_t) (HC * D / 32) * 34);
    cudaStream_t st;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream");
    k::fused_gr_quantize_q8_0(d_down, d_qd, LR * D / 32, st);
    k::fused_gr_quantize_q8_0(d_up, d_qu, D * LR / 32, st);
    k::fused_gr_quantize_q8_0(d_inj, d_qi, HC * D / 32, st);
    float* d_R = dalloc<float>(R.size());
    float* d_bo = dalloc<float>(bo.size());
    float* d_injp = dalloc<float>(injp.size());
    float* d_wn = dalloc<float>(wn.size());
    float* d_lo = dalloc<float>((size_t) (T * LR));
    float* d_rs = dalloc<float>((size_t) (T * HC));
    float* d_io = dalloc<float>((size_t) (T * HC));
    float* d_mixed = dalloc<float>((size_t) (T * N));
    uint8_t* d_q = dalloc<uint8_t>((size_t) (T * (N / 32) * 36));
    float* d_xn = dalloc<float>((size_t) (k::kFusedGrWideT * D) + 4096);
    ck(cudaMemcpy(d_bo, bo.data(), bo.size() * 4, cudaMemcpyHostToDevice), "bo");
    ck(cudaMemcpy(d_injp, injp.data(), injp.size() * 4, cudaMemcpyHostToDevice), "injp");
    ck(cudaMemcpy(d_wn, wn.data(), wn.size() * 4, cudaMemcpyHostToDevice), "wn");

    std::vector<uint8_t> out;   // every case's outputs, in order
    auto grab = [&](int tt) {
        const size_t qb = (size_t) tt * (N / 32) * 36;
        std::vector<uint8_t> b((size_t) tt * D * 4 + (size_t) tt * HC * 8 + (size_t) tt * N * 4 + qb);
        uint8_t* p = b.data();
        ck(cudaMemcpy(p, d_R, (size_t) tt * D * 4, cudaMemcpyDeviceToHost), "R");  p += (size_t) tt * D * 4;
        ck(cudaMemcpy(p, d_rs, (size_t) tt * HC * 4, cudaMemcpyDeviceToHost), "rs"); p += (size_t) tt * HC * 4;
        ck(cudaMemcpy(p, d_io, (size_t) tt * HC * 4, cudaMemcpyDeviceToHost), "io"); p += (size_t) tt * HC * 4;
        ck(cudaMemcpy(p, d_mixed, (size_t) tt * N * 4, cudaMemcpyDeviceToHost), "mixed"); p += (size_t) tt * N * 4;
        ck(cudaMemcpy(p, d_q, qb, cudaMemcpyDeviceToHost), "q");
        return b;
    };
    int bad = 0, nonfinite = 0, cases = 0;
    for (int tt = 1; tt <= T; ++tt)
        for (int qinj = 0; qinj < 2; ++qinj) {
            std::vector<k::FusedGrArgs> a((size_t) tt);
            for (int t = 0; t < tt; ++t) {
                auto& x = a[(size_t) t];
                x.R = d_R + (size_t) t * D; x.R_out = d_R + (size_t) t * D;
                x.apply = true; x.bo_prev = d_bo + (size_t) t * N; x.inj_prev = d_injp + (size_t) t * HC;
                x.w_norm = d_wn; x.w_down = d_down; x.w_up = d_up;
                x.w_inject = qinj ? nullptr : d_inj; x.q8_inject = qinj ? d_qi : nullptr;
                x.q8_down = d_qd; x.q8_up = d_qu;
                x.lo = d_lo + (size_t) t * LR; x.rs = d_rs + (size_t) t * HC; x.inject_out = d_io + (size_t) t * HC;
                x.mixed = d_mixed + (size_t) t * N;
                x.q8_mixed = d_q + (size_t) t * (N / 32) * 36; x.q8_cnt = nullptr;
            }
            std::vector<uint8_t> first;
            for (int rep = 0; rep < 4; ++rep) {   // rep 0 direct, 1..3 graph replays
                ck(cudaMemcpyAsync(d_R, R.data(), R.size() * 4, cudaMemcpyHostToDevice, st), "R");
                ck(cudaMemsetAsync(d_q, 0x5a, (size_t) T * (N / 32) * 36, st), "poison q");
                ck(cudaMemsetAsync(d_mixed, 0x5a, (size_t) T * N * 4, st), "poison mixed");
                ck(cudaMemsetAsync(d_io, 0, (size_t) T * HC * 4, st), "zero io");
                if (rep == 0) {
                    if (!k::fused_gr_read_multi(a.data(), tt, d_xn, st)) ++bad;
                } else {
                    static cudaGraphExec_t gx = nullptr;
                    if (rep == 1) {
                        cudaGraph_t g = nullptr;
                        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "capture");
                        if (!k::fused_gr_read_multi(a.data(), tt, d_xn, st)) ++bad;
                        ck(cudaStreamEndCapture(st, &g), "end capture");
                        ck(cudaGraphInstantiate(&gx, g, nullptr, nullptr, 0), "instantiate");
                        cudaGraphDestroy(g);
                    }
                    ck(cudaGraphLaunch(gx, st), "replay");
                    if (rep == 3) { cudaGraphExecDestroy(gx); gx = nullptr; }
                }
                ck(cudaStreamSynchronize(st), "sync");
                auto b = grab(tt);
                if (rep == 0) first = b;
                else if (b != first) ++bad;
            }
            const float* mx = reinterpret_cast<const float*>(first.data() + (size_t) tt * D * 4 + (size_t) tt * HC * 8);
            for (int i = 0; i < tt * N; ++i) if (!std::isfinite(mx[i])) ++nonfinite;
            out.insert(out.end(), first.begin(), first.end());
            ++cases;
        }
    std::printf("gr_one_parity %s: %d cases, %d replay mismatches, %d non-finite mixed values, %zu bytes\n",
                one ? "one" : "two", cases, bad, nonfinite, out.size());
    if (!one) {
        FILE* f = std::fopen(argv[2], "wb");
        if (!f || std::fwrite(out.data(), 1, out.size(), f) != out.size()) { std::fprintf(stderr, "write failed\n"); return 2; }
        std::fclose(f);
    } else {
        std::vector<uint8_t> ref(out.size() + 1);
        FILE* f = std::fopen(argv[2], "rb");
        const size_t got = f ? std::fread(ref.data(), 1, ref.size(), f) : 0;
        if (f) std::fclose(f);
        ref.resize(got);
        const bool same = ref == out;
        size_t first_diff = 0;
        if (!same) while (first_diff < std::min(ref.size(), out.size()) && ref[first_diff] == out[first_diff]) ++first_diff;
        std::printf("  bitwise equal to the two-kernel read: %s%s\n", same ? "yes" : "NO",
                    same ? "" : (", first difference at byte " + std::to_string(first_diff)).c_str());
        if (!same) ++bad;
    }
    std::printf(bad || nonfinite ? "gr_one_parity: FAIL\n" : "gr_one_parity OK\n");
    return bad || nonfinite ? 1 : 0;
}
