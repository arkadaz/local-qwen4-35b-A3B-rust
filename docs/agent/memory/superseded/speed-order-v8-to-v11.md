---
name: speed-order-v8-to-v11
description: after v7 the speed work is v8 the experts in VRAM and pinned RAM (done, 941 ms a token), v9 faster multiply kernels (done, 447 ms), v10 the whole token on the GPU (target 50 ms), v11 the biggest slice left in v10's profile; the order and the targets are the planner's, taken for the user
about: everywhere
source: v8 spec request (answers 1 to 4), v9 spec request (answers 1 and 2) and v10 spec request (answers 1 and 2, the target of 50 ms and the read-ahead); v9 close, 2026-12-12: `bash scripts/speed-check.sh` printed 447 (T2), 434 (acceptance) and 452 (reviewer) ms a token: the planner took the recommended answers because the user said "good continue until all done do not ask me i go to sleep now"; the user's own words: "Why it is so slow it must be like 100 token/sec at least", "Why basalt is a lot faster than us", "Do it fasts", "Go fast to v11"
since: v8
---

Replaced by [[code-first-then-measure-then-optimize]] in v24: after v14 the user set the order in their own words (features to v18, then measure every part, then optimize), and v10 to v24 were built that way; then [[optimize-on-from-basalt]].

v8 placed the experts at open (22 of 40 layers in VRAM, 18 in pinned RAM) and measured 941 ms a token, from 12,383 ms; its target was 1,000. v9 rewrote the two multiply kernels (a warp for each row) and measured 447 ms a token (434 to 463 in its runs; target 500, met). v10 moves the whole token to the GPU, target 50 ms a token. v11 takes the biggest slice of v10's profile (copies that overlap the compute, 8-bit matrices, or the MTP draft). The user's own target is about 100 tokens a second, 10 ms a token; the targets of the versions are steps toward it. v9's plan replaced v8's first order, in which v9 was the whole token on the GPU, because the v8 profile put 538 of 1,033 ms in two kernels that read 2% of the card's bandwidth.

Why: the user wants speed and left the order to the planner. The targets and the order are the planner's guesses, not the user's word.
Look again when: the user names another target or order, or a version's profile shows the next step is somewhere else.

Links: see [[gpu-first-then-generate-then-server]] · because [[no-forget-after-a-token]] · see [[cuda-oxide-pinned]]
