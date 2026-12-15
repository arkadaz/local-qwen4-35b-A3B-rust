---
name: one-tensor-scale-per-expert
description: quantize gives each of an experts tensor's 256 experts its own tensor scale (amax ÷ 2688), not one scale for the whole tensor
about: src/bin/quantize.rs, src/bin/compare_radixark.rs, src/gpu
source: v3 understand reply, 2026-12-11 (decided for the user, marked [default], not asked); v3 reviewer, 2026-12-11: RadixArk's `weight_scale_2` for layer 0 expert 0 equals ours (gate and up 0.0002179827, down 0.00031680154)
since: v3
---

An `experts` tensor `[256, out, in]` is written with `NAME.tensor_scales` F32 `[256]`: one tensor scale for each expert, each its own largest absolute value ÷ 2688. The block scales then use FP8's range inside every expert.

Why: RadixArk's file does the same for each expert (the reviewer compared layer 0 expert 0), and the tensor scale exists to keep the block scales inside FP8's range, which one scale for 256 experts of different sizes would not do for the small ones. That last part was not measured: the v2 report on what goes wrong without a tensor scale was cut (memory `cut-the-learning-work`). Our relative error is 0.0941 to 0.0950 on 6 experts of layers 17 and 39 and 0.0942 to 0.0947 on layer 0 expert 0, against RadixArk's 0.0849 to 0.0887 on layer 0 expert 0.
Look again when: a Phase 10 kernel wants one tensor scale for a whole tensor, or a layer's error is far above 0.1.

Links: see [[resume-by-size-only]] · see [[cut-the-learning-work]]
