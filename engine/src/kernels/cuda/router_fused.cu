// src/kernels/cuda/router_fused.cu - see include/strata/kernels/router_fused.hpp.
#include "strata/kernels/router_fused.hpp"
#include "strata/kernels/bf16_bits.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {

constexpr int RF_WAVES = 2;               // waves per block
constexpr int RF_ROWS = 2;                // expert rows per wave (they share the activation loads)
constexpr int RF_ROWS_PER_BLOCK = RF_WAVES * RF_ROWS;
constexpr int RF_SLOTS = 128;

// one completion counter per slot; zero at module load, and the last block of every launch sets its slot back to zero,
// so a captured graph can replay the launch
__device__ unsigned g_rf_count[RF_SLOTS];

__device__ __forceinline__ float rf_wave_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, 32);
    return v;
}

__device__ __forceinline__ float rf_lo(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float rf_hi(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }

// the logit of row e for token t, read after the other blocks' writes (agent-scope load: not from a stale cache line)
__device__ __forceinline__ float rf_load(const float* p) {
#if defined(__HIPCC__)
    return __uint_as_float(__hip_atomic_load(reinterpret_cast<const unsigned*>(p), __ATOMIC_RELAXED,
                                             __HIP_MEMORY_SCOPE_AGENT));
#else
    return *reinterpret_cast<const volatile float*>(p);
#endif
}

// CH: 16-byte weight chunks (8 bf16) per lane and row, n_in = 256 * CH.  NT: tokens.
template <int CH, int NT>
__global__ void __launch_bounds__(32 * RF_WAVES) router_fused_kernel(const float* __restrict__ x, int64_t ldx,
                                                                     const uint16_t* __restrict__ w, int n_expert, int k,
                                                                     float* logits, int* __restrict__ ids,
                                                                     float* __restrict__ weights, unsigned* count) {
    constexpr int n_in = 256 * CH;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int row0 = (blockIdx.x * RF_WAVES + wave) * RF_ROWS;
    // ---- the projection: every weight load of the wave's rows issued before the first FMA
    uint4 wq[RF_ROWS][CH];
#pragma unroll
    for (int r = 0; r < RF_ROWS; ++r) {
        const int row = row0 + r < n_expert ? row0 + r : n_expert - 1;   // a duplicate row past the end, not stored
        const uint4* wr = reinterpret_cast<const uint4*>(w + (size_t) row * n_in);
#pragma unroll
        for (int j = 0; j < CH; ++j) wq[r][j] = __ldg(wr + lane + 32 * j);
    }
    // one token at a time (not unrolled: the activation loads of all tokens at once would not fit the registers);
    // a token's 2 CH float4 activation loads are issued together
#pragma unroll 1
    for (int t = 0; t < NT; ++t) {
        const float4* xp = reinterpret_cast<const float4*>(x + (size_t) t * ldx);
        float4 xa[CH], xb[CH];
#pragma unroll
        for (int j = 0; j < CH; ++j) { xa[j] = __ldg(xp + 2 * (lane + 32 * j)); xb[j] = __ldg(xp + 2 * (lane + 32 * j) + 1); }
#pragma unroll
        for (int r = 0; r < RF_ROWS; ++r) {
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < CH; ++j) {   // chunk lane + 32 j: inputs 8 (lane + 32 j) .. + 7
                const uint4 q = wq[r][j];
                const float4 a = xa[j], b = xb[j];
                s = fmaf(rf_lo(q.x), a.x, s); s = fmaf(rf_hi(q.x), a.y, s);
                s = fmaf(rf_lo(q.y), a.z, s); s = fmaf(rf_hi(q.y), a.w, s);
                s = fmaf(rf_lo(q.z), b.x, s); s = fmaf(rf_hi(q.z), b.y, s);
                s = fmaf(rf_lo(q.w), b.z, s); s = fmaf(rf_hi(q.w), b.w, s);
            }
            s = rf_wave_sum(s);
            if (lane == 0 && row0 + r < n_expert) logits[(size_t) t * n_expert + row0 + r] = s;
        }
    }
    // ---- the last block to finish does the top-k of every token
    __shared__ unsigned s_last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) s_last = atomicAdd(count, 1u) == gridDim.x - 1 ? 1u : 0u;
    __syncthreads();
    if (s_last == 0u) return;
    __threadfence();
    constexpr int PER = 16;   // n_expert <= 512: experts lane + 32 j
    for (int t = wave; t < NT; t += RF_WAVES) {
        float v[PER];
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            const int e = lane + 32 * j;
            float l = -INFINITY;
            if (e < n_expert) {
                l = rf_load(logits + (size_t) t * n_expert + e);
                if ((__float_as_uint(l) & 0x7fffffffu) > 0x7f800000u) l = -INFINITY;   // NaN: never picked before a number (a bit test: fast math)
            }
            v[j] = l;
        }
        unsigned live = 0;
#pragma unroll
        for (int j = 0; j < PER; ++j)
            if (lane + 32 * j < n_expert) live |= 1u << j;
        float my_v = -INFINITY;
        int my_id = 0;
        for (int i = 0; i < k; ++i) {
            float bv = -INFINITY;
            int bi = 0x7fffffff;
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                const int e = lane + 32 * j;
                if (((live >> j) & 1u) && (v[j] > bv || (v[j] == bv && e < bi))) { bv = v[j]; bi = e; }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o, 32);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o, 32);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if ((bi & 31) == lane && bi < n_expert) live &= ~(1u << (bi >> 5));
            if (lane == i) { my_v = bv; my_id = bi; }
        }
        // weights: softmax over the k picked, in double (the full softmax's denominator cancels in the renormalisation)
        const float top = __shfl_sync(0xffffffffu, my_v, 0, 32);
        double e = 0.0;
        if (lane < k) e = (my_v == -INFINITY) ? 0.0 : exp((double) my_v - (double) top);
        double s = e;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o, 32);
        if (lane < k) {
            ids[(size_t) t * k + lane] = my_id < n_expert ? my_id : 0;
            weights[(size_t) t * k + lane] = s > 0.0 ? (float) (e / s) : 0.0f;
        }
    }
    if (threadIdx.x == 0) *count = 0u;
}

template <int CH>
void launch_ch(const float* x, int64_t ldx, const uint16_t* w, int n_expert, int k, int n_tok, float* logits, int* ids,
               float* weights, unsigned* count, cudaStream_t st) {
    const unsigned blocks = (unsigned) ((n_expert + RF_ROWS_PER_BLOCK - 1) / RF_ROWS_PER_BLOCK);
    const dim3 thr(32 * RF_WAVES);
#define RF_CASE(T) \
    case T: router_fused_kernel<CH, T><<<blocks, thr, 0, st>>>(x, ldx, w, n_expert, k, logits, ids, weights, count); break
    switch (n_tok) {
        RF_CASE(1); RF_CASE(2); RF_CASE(3); RF_CASE(4); RF_CASE(5); RF_CASE(6); RF_CASE(7); RF_CASE(8);
        default: throw std::runtime_error("router_fused: n_tok must be 1..8");
    }
#undef RF_CASE
}

}  // namespace

bool router_fused_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_ROUTER_FUSED");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
}

bool router_fused_supported(int64_t n_in, int64_t n_expert, int64_t k, int n_tok) {
    return (n_in == 2048 || n_in == 2560) && n_expert >= 64 && n_expert <= 512 && n_expert % 2 == 0 && k >= 1 &&
           k <= 32 && k <= n_expert && n_tok >= 1 && n_tok <= 8;
}

void router_fused(const float* x, int64_t ldx, const uint16_t* w, int64_t n_in, int64_t n_expert, int64_t k, int n_tok,
                  float* logits, int32_t* ids, float* weights, int slot, void* stream) {
    if (!router_fused_supported(n_in, n_expert, k, n_tok)) throw std::runtime_error("router_fused: unsupported shape");
    if (slot < 0 || slot >= RF_SLOTS) throw std::runtime_error("router_fused: slot out of range");
    if (((uintptr_t) x & 15u) != 0 || (ldx & 3) != 0 || ((uintptr_t) w & 15u) != 0)
        throw std::runtime_error("router_fused: x and w must be 16-byte aligned");
    static unsigned* base = nullptr;   // one device per process here
#if defined(__HIPCC__)
    if (base == nullptr && (hipGetSymbolAddress((void**) &base, HIP_SYMBOL(g_rf_count)) != hipSuccess || base == nullptr)) {
#else
    if (base == nullptr && (cudaGetSymbolAddress((void**) &base, g_rf_count) != cudaSuccess || base == nullptr)) {
#endif
        base = nullptr;
        throw std::runtime_error("router_fused: no counter");
    }
    unsigned* count = base + slot;
    const cudaStream_t st = (cudaStream_t) stream;
    if (n_in == 2048) launch_ch<8>(x, ldx, w, (int) n_expert, (int) k, n_tok, logits, ids, weights, count, st);
    else launch_ch<10>(x, ldx, w, (int) n_expert, (int) k, n_tok, logits, ids, weights, count, st);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("router_fused: ") + cudaGetErrorString(e));
}

}  // namespace strata::kernels
