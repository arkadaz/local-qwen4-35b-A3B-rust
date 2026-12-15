---
name: gpu-first-then-generate-then-server
description: the order of the next versions is v5 the GPU, v6 generate (the model answers), v7 the server; the server no longer comes before the GPU
about: everywhere
source: user, v4 ("ทำตอนนี้เลย gpu", "ใช้ทุก core + gpu ดิ", then "ปิด v4 ก่อน"), 2026-12-11; the answer A of v5 is the planner's, v4 spec Out of scope
since: v4
---

After v4 (the answer key and the model on the CPU) come: v5, the GPU engine; v6, `generate` with the tokenizer and chat text in Rust; v7, the server. Before this, `PLAN.md` put the server ahead of the GPU.

v5's first question was not answered by the user, so the v4 planner took the recommended answer A for them (not the user's word, the v5 planner may ask again): the GPU does every matrix multiply, BF16 and 4-bit, and the 12 cores do the rest.

Why: the user wanted the GPU as soon as the CPU model was right, and asked for v4 to be closed first.
Look again when: v5 starts, or the user changes the order.

Links: see [[cut-the-learning-work]] · see [[check-feeds-each-layer-the-keys-input]]
