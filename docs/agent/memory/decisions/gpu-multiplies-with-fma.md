---
name: gpu-multiplies-with-fma
description: the GPU kernels keep cuda-oxide's fused multiply-add, so a GPU sum differs from the CPU's in the last bits; right means check passes at 0.1%; one test fails under --no-fmad by design, and another needs it to tell the one-thread kernel from the warp kernel
about: src/gpu, any GPU build or run
source: v5 spec Decisions (planner, the user said not to ask); v5 T2 engineer, 2026-12-12: `a_bf16_expert_on_the_gpu_is_multiplied_by_the_gpu` gave CPU 0.0 and GPU -2^-30 on the unmutated code and failed on both mutants; `original gpu` ran 3 times (engineer, simplifier, reviewer) with no router tie; v9 T1 engineer, 2026-12-12: `a_matrix_in_vram_is_added_by_lane_and_then_by_warp` failed first on the one-thread kernel (left -9.313226e-10, right 0.0) and passed on `bf16_matvec_warp`; at v9 close `original gpu` ran within 0.1% three times on the warp kernels with no router tie; read in the code at the v10 to v24 close: both tests and their helpers (`src/gpu/mod.rs`); the v10 to v24 acceptance ran `original gpu` to the end with no router tie
since: v5
---

Every kernel keeps cuda-oxide's fused multiply-add (`sum += w * x` in one rounding) and adds in its own order: `bf16_matvec` (one thread a row) in column order as the CPU does, the other BF16 and int8 kernels and the two expert kernels by lane, then across the warp or the block. So the last bits differ from the CPU's, and a GPU result is right when `check` passes: within 0.1% of the largest wanted value. Two tests use that difference as their proof. `a_bf16_expert_on_the_gpu_is_multiplied_by_the_gpu` runs a BF16 expert through `bf16_matvec` (test-only `Gpu::matvec_bf16`): CPU exactly 0.0, GPU exactly -2^-30, so a test run built with `--no-fmad` fails it by design. `a_matrix_in_vram_is_added_by_lane_and_then_by_warp` multiplies a 1 x 2 matrix through `Gpu::multiply` (test-only `Gpu::matvec`), which picks the warp kernel, and wants exactly 0.0, the bits of the lane-then-warp order. A BF16 kernel that reads two values a word keeps two sums a lane for the same reason: with one, the fused multiply-add left a product unrounded and the warp test gave 9.313226e-10 (v10 T7).

Why: the first working GPU engine in the fewest lines. A counter or a VRAM reading in `Gpu` would give a test a cleaner proof, but it is production code for a test, and the user did not pick it.
Instead: when `original gpu` stops at a router tie, keep the 0.1% rule and the key, rebuild with `cargo oxide build --arch sm_120a --no-fmad`, run again, and replace the FMA test with the user.
Look again when: `original gpu` stops at a router tie, or `--no-fmad` becomes the default.

Links: because [[whole-run-meets-router-ties]] · see [[check-feeds-each-layer-the-keys-input]]
