// src/kernels/router_fused_parity.cpp - router_fused (strata/kernels/router_fused.hpp) against a double-precision host
// reference.
//   1. logits: |gpu - ref| <= 1e-5 * (sum_i |x_i w_i| + 1) for every token and expert.
//   2. ids: the reference's top-k in rank order; a pick may differ only where the reference's two logits involved are
//      closer than the logit tolerance (a near-tie that the FP32 sum order can decide either way).
//   3. weights: |gpu - ref| <= 5e-5 (the logits' own FP32 error moves them), ref = exp(l_r - l_0) / sum over the k picked, in double; they sum to 1.
//   4. exact ties (duplicated rows): the lower expert index first.
//   5. repeated launches on one slot (the completion counter resets itself) and a mix of token counts.
// Shapes: Qwen4-35B-A3B (2048 inputs, 256 experts, top-8) and Flash-Next (2560, 512, top-10), 1..8 tokens.

#include "strata/kernels/router_fused.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

void check(bool ok, const char* what) {
    std::printf("  %-72s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

uint16_t bf16_of(float f) {   // round to nearest even
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
float f_of_bf16(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct Case {
    int n_in, n_exp, k;
};

void run(const Case& c, int n_tok, int slot, std::mt19937& rng, bool dup_rows, int reps, const char* label) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> w((size_t) c.n_exp * c.n_in);
    for (auto& v : w) v = bf16_of(nd(rng) * 0.03f);
    if (dup_rows)   // exact ties: rows 5 and 9, 40 and 41 identical, and made large so they are picked
        for (int i = 0; i < c.n_in; ++i) {
            const uint16_t a = bf16_of(std::fabs(f_of_bf16(w[(size_t) 5 * c.n_in + i])) * 3.0f);
            w[(size_t) 5 * c.n_in + i] = w[(size_t) 9 * c.n_in + i] = a;
            w[(size_t) 41 * c.n_in + i] = w[(size_t) 40 * c.n_in + i];
        }
    uint16_t* dw = nullptr;
    float *dx = nullptr, *dl = nullptr, *dwt = nullptr;
    int32_t* di = nullptr;
    ck(cudaMalloc(&dw, w.size() * 2), "malloc w");
    ck(cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice), "up w");
    const int64_t ldx = c.n_in + 64;   // a row stride larger than the row
    ck(cudaMalloc(&dx, (size_t) n_tok * ldx * 4), "malloc x");
    ck(cudaMalloc(&dl, (size_t) n_tok * c.n_exp * 4), "malloc l");
    ck(cudaMalloc(&di, (size_t) n_tok * c.k * 4), "malloc i");
    ck(cudaMalloc(&dwt, (size_t) n_tok * c.k * 4), "malloc wt");
    double worst_l = 0.0, worst_w = 0.0, worst_sum = 0.0;
    int bad_ids = 0, near_ties = 0, tie_order_bad = 0;
    for (int rep = 0; rep < reps; ++rep) {
        std::vector<float> x((size_t) n_tok * ldx, 0.0f);
        // dup_rows: positive x against the positive rows 5 and 9, so they lead and tie exactly
        for (int t = 0; t < n_tok; ++t)
            for (int i = 0; i < c.n_in; ++i)
                x[(size_t) t * ldx + i] = dup_rows ? 0.5f + 0.5f * std::fabs(nd(rng)) : nd(rng);
        ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "up x");
        ck(cudaMemset(di, 0xff, (size_t) n_tok * c.k * 4), "memset");
        k::router_fused(dx, ldx, dw, c.n_in, c.n_exp, c.k, n_tok, dl, di, dwt, slot, nullptr);
        ck(cudaDeviceSynchronize(), "router_fused");
        std::vector<float> gl((size_t) n_tok * c.n_exp), gw((size_t) n_tok * c.k);
        std::vector<int32_t> gi((size_t) n_tok * c.k);
        ck(cudaMemcpy(gl.data(), dl, gl.size() * 4, cudaMemcpyDeviceToHost), "down l");
        ck(cudaMemcpy(gi.data(), di, gi.size() * 4, cudaMemcpyDeviceToHost), "down i");
        ck(cudaMemcpy(gw.data(), dwt, gw.size() * 4, cudaMemcpyDeviceToHost), "down w");
        for (int t = 0; t < n_tok; ++t) {
            std::vector<double> ref(c.n_exp), mag(c.n_exp);
            for (int e = 0; e < c.n_exp; ++e) {
                double s = 0.0, m = 0.0;
                for (int i = 0; i < c.n_in; ++i) {
                    const double p = (double) f_of_bf16(w[(size_t) e * c.n_in + i]) * x[(size_t) t * ldx + i];
                    s += p;
                    m += std::fabs(p);
                }
                ref[e] = s;
                mag[e] = m;
                const double err = std::fabs((double) gl[(size_t) t * c.n_exp + e] - s) / (m + 1.0);
                worst_l = std::max(worst_l, err);
            }
            std::vector<int> ord(c.n_exp);
            std::iota(ord.begin(), ord.end(), 0);
            std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return ref[a] > ref[b]; });
            double sum = 0.0;
            for (int r = 0; r < c.k; ++r) {
                const int want = ord[r], got = gi[(size_t) t * c.k + r];
                if (got != want) {
                    const double tol = 2e-5 * (mag[want] + mag[got < 0 || got >= c.n_exp ? want : got] + 2.0);
                    if (got >= 0 && got < c.n_exp && std::fabs(ref[got] - ref[want]) <= tol) ++near_ties;
                    else ++bad_ids;
                }
                if (dup_rows && ref[want] == ref[ord[r + 1 < c.n_exp ? r + 1 : r]] && r + 1 < c.k &&
                    gi[(size_t) t * c.k + r] > gi[(size_t) t * c.k + r + 1])
                    ++tie_order_bad;
            }
            // weights from the GPU's own picks (the reference logits of those experts)
            double den = 0.0;
            const int g0 = gi[(size_t) t * c.k];
            for (int r = 0; r < c.k; ++r) {
                const int g = gi[(size_t) t * c.k + r];
                if (g >= 0 && g < c.n_exp && g0 >= 0 && g0 < c.n_exp) den += std::exp(ref[g] - ref[g0]);
            }
            for (int r = 0; r < c.k; ++r) {
                const int g = gi[(size_t) t * c.k + r];
                const double want = (g >= 0 && g < c.n_exp && g0 >= 0 && g0 < c.n_exp) ? std::exp(ref[g] - ref[g0]) / den : -1.0;
                worst_w = std::max(worst_w, std::fabs((double) gw[(size_t) t * c.k + r] - want));
                sum += gw[(size_t) t * c.k + r];
            }
            worst_sum = std::max(worst_sum, std::fabs(sum - 1.0));
        }
    }
    char buf[256];
    std::printf("%s: n_in %d, %d experts, top-%d, %d tokens, %d launches on slot %d\n", label, c.n_in, c.n_exp, c.k, n_tok,
                reps, slot);
    std::printf("    max rel |logit err| %.3g, max |weight err| %.3g, max |sum - 1| %.3g, near-tie swaps %d\n", worst_l,
                worst_w, worst_sum, near_ties);
    std::snprintf(buf, sizeof buf, "logits within 1e-5 of the double sum (relative to sum |x w|)");
    check(worst_l < 1e-5, buf);
    std::snprintf(buf, sizeof buf, "ids are the reference top-%d (%d wrong outside near-ties)", c.k, bad_ids);
    check(bad_ids == 0, buf);
    check(worst_w < 5e-5 && worst_sum < 2e-6, "weights: softmax over the picked (ref logits), within 5e-5; sum 1");
    if (dup_rows) check(tie_order_bad == 0, "exact ties: lower index first");
    cudaFree(dw);
    cudaFree(dx);
    cudaFree(dl);
    cudaFree(di);
    cudaFree(dwt);
}

}  // namespace

int main() {
    std::mt19937 rng(20261204);
    const Case qwen4{2048, 256, 8}, flash{2560, 512, 10};
    for (int n = 1; n <= 8; ++n) run(qwen4, n, 3, rng, false, 3, "qwen4");
    run(qwen4, 2, 3, rng, true, 2, "qwen4 ties");
    for (int n : {1, 2, 5, 8}) run(flash, n, 7, rng, false, 2, "flash-next");
    run(flash, 3, 7, rng, true, 2, "flash-next ties");
    // a mix of token counts on one slot, back to back on one stream (the counter must reset each time)
    for (int n : {2, 1, 4, 2, 8, 1}) run(qwen4, n, 0, rng, false, 1, "mixed sequence");
    std::printf(g_fail ? "router_fused_parity: %d FAILURES\n" : "router_fused_parity OK\n", g_fail);
    return g_fail ? 1 : 0;
}
