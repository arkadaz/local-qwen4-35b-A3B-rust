---
name: optimize-steps-keep-the-bits
description: every optimize step of v20 to v24 had to keep every bit - no sum in a new order, no atomics, no f16 or tensor cores - and was judged by the count answer equal to /home/user/v16-count-before.txt; the planner's rule, taken for the user
about: src/gpu, scripts/profile-check.sh, /home/user/v16-count-before.txt, every optimize version
source: v20 spec ("same bits by construction"), v22 spec B1 and Design (tensor cores not taken: "x would round to f16, the bits change: answer C"; `--unchecked-indexing` "the user's to decide"), v20 to v24 tasks "Rules for this version"; each answer was the recommended one, taken for the user (not their word)
since: v20
---

A step was kept only when `cargo oxide test --arch sm_120a -- gpu::` said `0 failed`, every profile run's answer equalled `/home/user/v16-count-before.txt` (the count answer of v16 T1, written with no drafter), and its figure fell by at least 2% (the rule of v22 and v23). A step that changed a bit was written once more with the same operations in the same order, and undone if it still differed. So no sum changed its order, no kernel used atomics, nothing rounded to f16 and no tensor-core multiply was tried; `--unchecked-indexing` was left to the user. The kernels still differ from the CPU in the last bits through the fused multiply-add ([[gpu-multiplies-with-fma]]); the rule is about bits against the GPU code before the step.

The harness of v22 to v24 (save and restore the touched files, compare two states, run `profile` on the count question and check the answer) is kept in `docs/agent/reference/optimize-state.sh` and `optimize-profile-step.sh`.

Why: with every bit kept, the text of an answer proves a step without a new run of `check_model` against the key, and drafting keeps the answer the same as plain decoding.
Look again when: a step ported from Basalt ([[optimize-on-from-basalt]]) needs a new sum order, atomics, f16 or tensor cores: then the check becomes `check_model ours gpu` within its range and the user is told the bits change.

Links: because [[gpu-multiplies-with-fma]] · see [[whole-run-meets-router-ties]]
