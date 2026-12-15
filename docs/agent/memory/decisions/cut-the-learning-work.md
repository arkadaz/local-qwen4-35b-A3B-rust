---
name: cut-the-learning-work
description: the user cut the learning-only steps of PLAN.md to reach the first sentence from the model sooner; every version still goes through the simplifier and the review
about: everywhere
source: user, v2 ("ตัดงานเรียนรู้", chosen over "also skip the checks" and "keep the plan"), after asking when it would finish and asking for it to work first; user, v4 ("ใช้ทุก core + gpu ดิ", 2026-12-11) asked for Phase 5 step 11 back
since: v2
---

These steps are not built, and no version plans them unless the user asks: Phase 3 step 3's "show what goes wrong without the tensor scale"; Phase 3 step 4, the `expert_error` program with its table of 6 methods and the two things the user picked for it (the "blocks with scale 0" column and `<layer> <expert>`); Phase 3 step 8's error report for each layer; Phase 4 step 1's one page per block in `docs/blocks/`. `PLAN.md` still lists them as steps: editing it is the user's, not the agents'.

Phase 5 step 11, spreading the work over all cores, was on this list until v4, when the user asked for it ("ใช้ทุก core"): the two multiplies of `src/cpu/` (`matvec_bf16`, which every BF16 projection goes through, and the 4-bit expert multiply) run one rayon job for each row on all 12 cores, and norms, convs, the DeltaNet memory and attention scores stay on one core.

Why: the user wanted the model to work before the learning extras, so the first sentence comes out sooner. They did not cut the checks: every version still goes through the simplifier and the review.
Look again when: the first sentence comes out of the engine, or the user asks for any of the cut steps back.

Links: see [[simple-code]]
