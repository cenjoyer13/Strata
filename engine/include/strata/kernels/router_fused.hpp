// include/strata/kernels/router_fused.hpp - the router's BF16 projection and its top-k in ONE launch.
//
// STRATA_ROUTER_FUSED=1 (opt-in): `moe_route` / `moe_route_window` take this kernel instead of the BF16 projection
// (bf16_gemv_fp32_mmvf / _cols) followed by router_top10.  Why: for a 1 MB router (256 experts x 2048) the projection
// kernel is one block per expert row with 4-byte loads in a loop of unknown trip count, so it waits for one memory
// latency per pass; the top-k is a second launch that does the full softmax in double precision.  Here each wave holds
// two expert rows with all of their 16-byte weight loads issued at once, and the last block to finish (an atomic
// counter) picks the top-k of the window's rows and writes their weights.
//
// The result is NOT bitwise the two-kernel path: the projection sums in another order (FP32), and the weights are
// computed as exp(l_i - l_max) / sum over the k picked of exp(l_j - l_max) in double precision, which is the same value
// as softmax-over-all-experts then renormalise-over-the-k (the full softmax denominator cancels), rounded once instead
// of twice.  router_fused_parity checks it against a double-precision host reference.
#pragma once

#include <cstdint>

namespace strata::kernels {

/// True when STRATA_ROUTER_FUSED=1 (read once).
bool router_fused_enabled();

/// True when router_fused can take this shape: n_in 2048 or 2560, n_expert even and 64..512, 1 <= k <= 32,
/// 1 <= n_tok <= 8.
bool router_fused_supported(int64_t n_in, int64_t n_expert, int64_t k, int n_tok);

/// For each token t < n_tok: logits[t * n_expert + e] = sum_i x[t * ldx + i] * bf16(w[e * n_in + i]); then the top k
/// experts by logit (ties: lower index), ids[t * k + r] in rank order, and weights[t * k + r] =
/// exp(l_r - l_0) / sum_j exp(l_j - l_0) over the k picked.  `slot` (0..127) selects the completion counter: two
/// launches that can run at the same time must use different slots.  Throws on a launch error.
void router_fused(const float* x, int64_t ldx, const uint16_t* w, int64_t n_in, int64_t n_expert, int64_t k, int n_tok,
                  float* logits, int32_t* ids, float* weights, int slot, void* stream);

}  // namespace strata::kernels
