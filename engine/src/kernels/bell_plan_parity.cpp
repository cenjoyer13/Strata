// src/kernels/bell_plan_parity.cpp - STRATA_BELL_PLAN's doorbell_hits_plan (strata/kernels/verify_kernels.hpp) against
// the host reference build_device_hits_plan (strata/core/device_hits_plan.hpp), and resident_hits_plan against the same.
//   1. the plan: counts, group starts and pointers, entry rows and tokens, start2, exactly the reference's.
//   2. the doorbell: the ids copied, the ring stored, the rows copied when some entry is not resident (and not
//      written when every entry is).
//   Residency 0% to 100%, 1 to 8 tokens of 8 experts, repeated experts.

#include "strata/core/device_hits_plan.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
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

bool same_plan(const std::vector<int32_t>& a, const std::vector<int32_t>& b, long long capx) {
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    const int groups = a[0], entries = a[1];
    if (a[0] != b[0] || a[1] != b[1] || a[2] != b[2]) return false;
    for (int i = 0; i <= groups; ++i) if (a[4 + i] != b[4 + i]) return false;
    for (int i = 0; i < entries; ++i)
        if (a[4 + capx + 1 + i] != b[4 + capx + 1 + i] || a[4 + 2 * capx + 1 + i] != b[4 + 2 * capx + 1 + i]) return false;
    const unsigned long long* pa = (const unsigned long long*) (a.data() + ptr_off);
    const unsigned long long* pb = (const unsigned long long*) (b.data() + ptr_off);
    for (int i = 0; i < groups; ++i) if (pa[i] != pb[i]) return false;
    if (a[ptr_off + 4 * capx] != b[ptr_off + 4 * capx]) return false;   // start2[0]
    return true;
}

}  // namespace

int main() {
    constexpr int K = 8, NE = 256, N = 2048, MAXT = 8;
    constexpr long long capx = (long long) MAXT * K;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    const size_t plan_words = (size_t) (ptr_off + 4 * capx + capx + 16);
    const long long blob = 2580480;
    std::vector<unsigned long long> slot_off(4096);
    for (size_t s = 0; s < slot_off.size(); ++s) slot_off[s] = (unsigned long long) s * (unsigned long long) blob + (s % 3) * 256;
    const uint8_t* cache_base = (const uint8_t*) (uintptr_t) 0x7f0000000000ull;

    int32_t *d_ids, *d_res, *d_plan, *d_plan2;
    float* d_x;
    unsigned long long* d_slot;
    ck(cudaMalloc(&d_ids, capx * 4), "m"); ck(cudaMalloc(&d_res, NE * 4), "m");
    ck(cudaMalloc(&d_plan, plan_words * 4), "m"); ck(cudaMalloc(&d_plan2, plan_words * 4), "m");
    ck(cudaMalloc(&d_x, (size_t) MAXT * N * 4), "m"); ck(cudaMalloc(&d_slot, slot_off.size() * 8), "m");
    ck(cudaMemcpy(d_slot, slot_off.data(), slot_off.size() * 8, cudaMemcpyHostToDevice), "c");
    float* h_xo; int32_t* h_ido; uint32_t* h_seq;
    ck(cudaHostAlloc(&h_xo, (size_t) MAXT * N * 4, cudaHostAllocMapped), "h");
    ck(cudaHostAlloc(&h_ido, capx * 4, cudaHostAllocMapped), "h");
    ck(cudaHostAlloc(&h_seq, 64, cudaHostAllocMapped), "h");
    float* m_xo; int32_t* m_ido; uint32_t* m_seq;
    ck(cudaHostGetDevicePointer((void**) &m_xo, h_xo, 0), "p");
    ck(cudaHostGetDevicePointer((void**) &m_ido, h_ido, 0), "p");
    ck(cudaHostGetDevicePointer((void**) &m_seq, h_seq, 0), "p");

    std::mt19937 rng(20261204u);
    std::vector<float> x((size_t) MAXT * N);
    for (auto& v : x) v = (float) (rng() % 2001) * 0.001f - 1.0f;
    ck(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "c");
    int cases = 0;
    for (int pct : {0, 20, 40, 60, 80, 100}) {
        for (int T = 1; T <= MAXT; ++T) {
            for (int rep = 0; rep < 6; ++rep) {
                std::vector<int32_t> res(NE, -1);
                for (int e = 0; e < NE; ++e) if ((int) (rng() % 100) < pct) res[(size_t) e] = (int32_t) (rng() % slot_off.size());
                const int n = T * K;
                std::vector<int32_t> ids((size_t) n);
                for (int t = 0; t < T; ++t)          // distinct within a token, shared across tokens (a small pool)
                    for (int r = 0; r < K; ++r) {
                        int32_t e;
                        bool dup;
                        do {
                            e = (int32_t) (rng() % (rep < 3 ? 24 : NE));
                            dup = false;
                            for (int q = 0; q < r; ++q) dup |= ids[(size_t) (t * K + q)] == e;
                        } while (dup);
                        ids[(size_t) (t * K + r)] = e;
                    }
                bool any_miss = false;
                for (int i = 0; i < n; ++i) any_miss |= res[(size_t) ids[(size_t) i]] < 0;
                std::vector<int32_t> ref(plan_words, 0);
                strata::core::build_device_hits_plan(ids.data(), n, K, res.data(), NE, (uintptr_t) cache_base, slot_off.data(),
                                                     blob, ref.data(), capx);
                ck(cudaMemcpy(d_ids, ids.data(), (size_t) n * 4, cudaMemcpyHostToDevice), "c");
                ck(cudaMemcpy(d_res, res.data(), NE * 4, cudaMemcpyHostToDevice), "c");
                ck(cudaMemset(d_plan, 0, plan_words * 4), "z"); ck(cudaMemset(d_plan2, 0, plan_words * 4), "z");
                std::memset(h_xo, 0, (size_t) MAXT * N * 4);
                std::memset(h_ido, 0xff, capx * 4);
                *h_seq = 0;
                const uint32_t ring = (uint32_t) (cases + 1);
                k::doorbell_hits_plan(d_x, (int64_t) T * N, d_ids, n, K, d_res, NE, m_xo, m_ido, m_seq, ring, cache_base, d_slot,
                                      blob, d_plan, capx, nullptr);
                k::resident_hits_plan(d_ids, n, K, d_res, NE, cache_base, d_slot, blob, d_plan2, capx, nullptr);
                ck(cudaDeviceSynchronize(), "sync");
                std::vector<int32_t> got(plan_words), got2(plan_words);
                ck(cudaMemcpy(got.data(), d_plan, plan_words * 4, cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(got2.data(), d_plan2, plan_words * 4, cudaMemcpyDeviceToHost), "c");
                bool ok = same_plan(got, ref, capx) && same_plan(got2, ref, capx) && *(volatile uint32_t*) h_seq == ring;
                for (int i = 0; i < n; ++i) ok &= h_ido[i] == ids[(size_t) i];
                if (any_miss) ok &= std::memcmp(h_xo, x.data(), (size_t) T * N * 4) == 0;
                else for (int i = 0; i < T * N; ++i) ok &= h_xo[i] == 0.0f;
                if (!ok) {
                    ++g_fail;
                    std::printf("FAIL pct %d T %d rep %d (groups ref %d got %d / %d, entries ref %d got %d / %d, seq %u)\n", pct, T, rep,
                                ref[0], got[0], got2[0], ref[1], got[1], got2[1], *h_seq);
                }
                ++cases;
            }
        }
    }
    std::printf("bell_plan_parity: %d cases, %d failed\n", cases, g_fail);
    return g_fail == 0 ? 0 : 1;
}
