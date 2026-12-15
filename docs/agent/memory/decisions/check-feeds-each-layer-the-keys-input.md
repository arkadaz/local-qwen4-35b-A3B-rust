---
name: check-feeds-each-layer-the-keys-input
description: check_model original runs each layer on the key's own layer before it, not on our output; ours still runs the whole model; the 0.1% rule and the key are unchanged
about: src/bin/check_model.rs, src/cpu/model.rs, any later check of an engine against the key
source: planner, v4 spec Decisions, 2026-12-11 (the user had said not to ask); v4 T11 gap run, v4 T12 (A3 passed on all 3 prompts); v5, 2026-12-12: `original gpu` passed three times with the same feed
since: v4
---

`check_original` calls `run_layers_fed`: layer 0 runs on the embedding and layer i on the key's `layer<i-1>` row, then every layer's numbers and the scores of our last layer are checked within 0.1%. `check_ours` calls `run_layers` and prints a match share and a mean KL, with no pass mark. With the word `gpu` both do the same on the GPU engine.

Why: the first whole run stopped at prompt 1, position 16, layer 25 with an error of 2.5e-2, and the cause is not a block. Alone on the key's input, all 40 layers at all 35 positions of prompt 1 are within 4e-6. The router's 8th and 9th logits there, experts 104 (-4.29617071) and 192 (-4.29617500), are 4.3e-6 apart, and the rounding of 3e-6 to 8e-6 that layers 0 to 24 carry swaps them, so another expert is summed. Any other order of summing moves the logits as much, so no code of ours can promise the key's pick. Not chosen: the key's routing stored for the real prompts (it changes the key), sums in f64 (it may not flip the same expert; needs a run), keeping the rule and calling the original unable to pass. Prompts 2 and 3 ran with the feed and passed, so there was no second tie.
Look again when: `original gpu` stops at a router tie (v5's three runs, GPU sums in another order, met none), or a whole run of the original files is wanted.

Links: because [[whole-run-meets-router-ties]] · see [[gpu-first-then-generate-then-server]] · see [[gpu-multiplies-with-fma]]
