---
name: whole-run-meets-router-ties
description: a layer of a whole run that is off by about 1e-2 at one position, while every layer is right on the key's own input, is a router tie, not a block bug; do not loosen the 0.1% rule or change the key
about: src/cpu/router.rs, src/bin/check_model.rs, any engine checked against the key
source: v4 T11 gap engineer, 2026-12-11: prompt 1 position 16, layer 24 at 2.1e-6 and layer 25 at 2.5e-2 in the whole run, 7.8e-7 for layer 25 alone on the key's input; the router's top ten there with experts 104 at -4.29617071 and 192 at -4.29617500
since: v4
---

The router keeps the 8 largest of 256 logits. When the 8th and the 9th are about 1e-5 apart or closer, the rounding noise of a whole run (3e-6 to 8e-6 after layers 0 to 24, in f32) can swap them, a different expert is summed, and the layer's output moves by 1e-2 while no block is wrong.

Why: shown by running every layer alone on the key's input (all within 4e-6) and printing the router's ten largest logits at the failing position.
Instead: for a layer with a router, print the ten largest router logits at that position on the key's input in a temporary test (remove it after). A gap of 1e-5 or less between the 8th and the 9th is a tie: stop and tell the user. Never loosen the 0.1% rule and never change the key. Any other fault is in that layer's block.
Look again when: a GPU run with FMA on stops at a tie. v5's three `original gpu` runs did not; the way round is then `--no-fmad` (see [[gpu-multiplies-with-fma]]).

Links: because [[check-feeds-each-layer-the-keys-input]] · see [[gpu-multiplies-with-fma]]
