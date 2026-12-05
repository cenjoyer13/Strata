# About this fork

This repository is a personal fork of [Niko1221/Strata](https://github.com/Niko1221/Strata) (MIT, copyright 2026 Niko1221 and the Strata
contributors; see `LICENSE`, which is unchanged). It is not affiliated with the upstream authors. It exists to keep the changes that make
Qwen4-35B-A3B faster on one card, the AMD RX 9070 XT (gfx1201, 16 GB), where anyone can read, use and take them.

If you want Strata, use the upstream repository. If you have a bug that is not about this card, report it upstream.

## Branches
| branch | what it is |
|---|---|
| `qwen4-main` | upstream `main` (v0.2.28, f60fcb314) plus the patches below. The branch to start from. It follows upstream: it is rebased or re-picked when upstream moves |
| `qwen4-best` | the build that the author runs. An older base (upstream 781d7d55a of 2026-12-03 plus the Qwen4 pull requests #7774, #7784, #7779, #7786 and #7782, open at that time; #7774 is in upstream now) with the same kernel patches. Kept so that the measured numbers can be repeated |
| `qwen4-archive` | experiments that did not pay or are not finished (`STRATA_EARLY_HITS`, `STRATA_BELL_PLAN`, `STRATA_SH_PAIR`, `STRATA_GR_UP_PF`, `STRATA_GR_ONE`). Not for use. Kept as a record |
| `main` | a mirror of upstream `main`. It has no changes of ours |

## What is ours, and what is not
- Every patch of this fork is a normal commit on top of upstream, so `git log main..qwen4-main` lists all of them.
  The patches are opt-in switches: with the environment variable unset, the code path of upstream runs.
  - `STRATA_ROUTER_FUSED`: the router projection and top-k in one launch.
  - `STRATA_Q8_WAVE`, `STRATA_MMVF_WAVE`: the small Q8_0 and BF16 matrix-vector kernels as one wave32 per row (bitwise equal to the default; parity tests `q8_wave_parity`, `mmvf_wave_parity`).
  - A second control-vector direction per layer (`cvec`, project mode) and a `cvec_parity` test that takes its sizes from the compiled geometry.
- Some commits in `qwen4-best` come from other people's pull requests to upstream. They keep their original author. They are not our work.
- `STRATA_GU_NT512` in `qwen4-best` is upstream commit c0120dde4 (author Niko1221), picked as it is for the kernel file. Upstream turns it on by default only for CUDA 12.0 and 8.9; the author's profile turns it on for the RX 9070 XT.
- `STRATA_SMALL_UNR_N` in `qwen4-best` is a port of upstream pull request #7796. Upstream has its own version now.
- Nothing here changes the weights, the licenses of the models, or the files in `notices/`.

## Measured
One RX 9070 XT (16 GB), Qwen4-35B-A3B UD-Q6_K (Unsloth), the n-gram table read from the SSD, MTP drafting with `--spec 3`, six varied prompts, Qwen's
agent sampler, 2026-12-04: `qwen4-best` gives 117.2 T/s (116.6 to 118.2, three passes), 57% of the drafts accepted. The same build before the kernel
switches and `--spec 3` gave 101.6 T/s. These numbers are for this card and this model only. Other cards are not tested. Numbers for `qwen4-main` are not published here yet.

## Contributions
- This fork takes no pull requests as a rule: it follows one person's setup. Fixes that help everyone belong upstream. Anything here is MIT, so you may
  send it to upstream yourself. A mention of the source is welcome and not required.
- Issues are welcome for the RX 9070 XT only, with the exact command, the commit and the log lines.
- If a commit here misses credit that is due to you, open an issue. It will be fixed.
