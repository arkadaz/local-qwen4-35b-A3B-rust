---
name: fetched-experts-stay-on-the-card
description: every expert is in pinned RAM, the busiest also in VRAM, and each layer lends its 64 least used VRAM slots to the experts it fetched last; the card itself picks which one leaves
about: src/gpu/mod.rs (pick_experts, gate_up_fetched_tiles, live_table), src/gpu/tiles.rs, src/gpu/stage.rs, src/gpu/model.rs
source: v33 (`pin_all`), v34 measurements: experts 20.75 to 5.39 ms a round, PCIe 280 to 101 MB a round; test `fetched_experts_stay_on_the_card_and_change_no_bit`
since: v34
---

A round that needs a pinned expert copies it into a live slot of its layer, at most 24 a round, and later rounds find it there. The slot unused for the longest time is taken. Nothing is copied back, because pinned RAM keeps every record (17.3 GiB). An expert past the 24 is still read in place over PCIe, as before.

Why: an answer uses the same experts again and again, so the same records crossed PCIe in almost every round. The choice runs inside `pick_experts`, so the round stays one CUDA graph; the earlier tries that chose on the CPU between rounds (v23, the step `swaps`) cost more than they saved.
Look again when: the placement moves to another scheme, a layer has fewer than 64 experts in VRAM for long (very long contexts), or the card has room for all experts.

Links: replaces [[pinned-experts-are-read-in-place]] · see [[freed-vram-comes-back-late]] · see [[optimize-on-from-basalt]]
