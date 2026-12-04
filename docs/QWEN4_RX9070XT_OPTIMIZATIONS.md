# Qwen4-35B-A3B on an RX 9070 XT: four opt-in kernel and config changes

Unofficial community notes and patches, measured on one machine. Everything here is built on upstream `main`
(commit 067c61cde, 2026-12-04, Qwen4 supported since 0.2.26): the tree is upstream plus 7 small commits on top. Nothing
in it changes a default: each change is an environment switch, off unless set.

## Machine and setup
- AMD RX 9070 XT (RDNA4, gfx1201, 16 GiB), 64 GB RAM, Linux, ROCm 7.2.4, HIP build with `-DSTRATA_GEOMETRY=q4_lite`.
- Unsloth UD-Q6_K of Qwen4-35B-A3B (the n-gram table on the SSD, `--ple-io direct`), MTP draft from the Q8_0 sidecar.
  The conversion steps are the ones of `docs/QWEN4_35B.md`.
- Run: `--spec 3 --spec-min-p 0.3`, `STRATA_ADAPT_FETCH=2`, `STRATA_ROUTE_WIN=1`, int8 KV at 262,144 cells, one slot.

## What is in the 7 commits
| switch | what it does | files |
|---|---|---|
| `STRATA_ROUTER_FUSED=1` | the router's BF16 projection and top-k in one launch (one 1 MB matrix: 13 us in the old path) | `router_fused.cu/.hpp`, `layer.cpp` |
| `STRATA_Q8_WAVE=1` | the dense Q8_0 GEMV of 1 to 4 columns as one wave32 per row; bitwise the default kernel | `native_mmvq.cu` |
| `STRATA_MMVF_WAVE=1` | the 256-thread BF16 GEMV as one wave32 per row; bitwise the default kernel | `native_bf16.cu` |
| control vector, a second direction per layer | `direction_b.<layer>` tensors in a control-vector GGUF, orthogonalized at load; the old format works unchanged | `cvec.cu`, `generate.cpp` |
Each kernel has a parity test against a double-precision reference (`router_fused_parity`, `q8_wave_parity`,
`mmvf_wave_parity`, `cvec_parity`). The last commit of each switch also says what the others do not.

## A configuration change that needs no code
`--spec 3` only pays with a draft-vocabulary subset. Without one, the MTP head reads all 248,320 rows (540 MB, about 0.84 ms)
for every draft token. With `terminal/data/draft_vocab_latin.bin` (62k tokens) as `mtp/rt/draft_vocab.bin` (or `--mtp-draft-vocab`) the head costs
about 0.15 ms. Measured on an earlier base (103.2 T/s with `--spec 2`, full head): 107.6 T/s with `--spec 3` and the Latin subset (three passes).
The draft cannot propose tokens outside the subset: for Cyrillic text use `draft_vocab_cyrillic.bin` (not measured). The output is unchanged: the target model checks every draft.

## Measured (T/s, six prompts of `mix_bench`: Qwen's thinking sampler, 500 tokens each, mean of three passes after a warm-up pass)
| build | T/s |
|---|---|
| this tree, the three kernel switches off | 106.2 (106.3, 106.2, 106.2) |
| this tree, the three kernel switches on | 114.3 (114.6, 112.2, 116.1) |
That is +7.6% from the kernel switches. One pass varies by about 1.5 T/s in my runs, and the `on` runs varied more than the `off` runs. 57% of the drafts are accepted.
Checks on the `on` build: a needle test (a secret in a fresh 8K and 24K token prompt) found every secret, and the engine log had no non-finite value.
All four parity tests pass on this tree.

## Not tested
- CUDA and SYCL builds. The new `.cu` files are compiled by the CUDA build too: I only built and ran HIP on gfx1201.
- Other GPUs, other quants, Flash-Next's shapes (the parity tests cover the shape of Flash-Next, the engine run does not), Cyrillic text with the Latin subset, long agent sessions.
- The engine is not bit-repeatable at temperature 0 on my machine, so I could not compare outputs with a hash. The wave kernels are bitwise equal to the default kernels in their parity tests.

## Credit
This is Strata (MIT); all the Qwen4 support, the packs and the tools are upstream's. The 7 commits are the only addition.
