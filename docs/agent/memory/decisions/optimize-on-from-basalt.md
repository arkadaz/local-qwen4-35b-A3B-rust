---
name: optimize-on-from-basalt
description: after v24 the user wants optimizing to go on, reading Basalt and copying from it is allowed; the planner's 5% stop rule, met by v23 and v24, no longer ends the work
about: everywhere, src/gpu, scripts/profile-check.sh
source: user, 2026-12-14, after v24 reached 7.68 ms an answer token: "Keep the v24" and "Optimize ต่อเลยอ่าน basalt แล้วลอกมาก็ได้มันจะได้ไว" (optimize on, read Basalt, copying it is fine, it will be faster), recorded in the user's own session memory; v19 spec Decisions (the stop rule was answer 1, taken for the user, not their word)
since: v24
---

The v19 stop rule (stop at 3.35 ms an answer token, Basalt's reported 298.6 t/s on this card, or when two optimize versions in a row each gain under 5%) ended v20 to v24: v23 gained 0% and v24 3.9% (8.03 to 7.72 ms; the final `speed-check` runs 7.69 and 7.68 ms, about 130 t/s, 98% of drafts accepted). The user's older wish, about 100 t/s ("it must be like 100 token/sec at least"), is met; Basalt's figure is not. The user then said to keep optimizing and that Basalt may be copied. Basalt's code is under the MIT licence (C++ and CUDA), so its kernels and techniques may be ported into our Rust and cuda-oxide code, with the MIT notice kept where code is ported closely. The 298.6 t/s is one person's peak figure from a forum post, not measured here.

Why: the user wants Basalt's speed on this card and sees the gap as work left, not as a limit.
Instead: start each optimize version from a fresh `bash scripts/profile-check.sh` table (the final one put the experts at 24.44 ms of an 82.67 ms answering round, then `host: stage` 8.23, the DeltaNet conv and step 6.80, its projections 5.94, the mixes 5.79), and keep the rules of [[optimize-steps-keep-the-bits]] unless the user drops them.
Look again when: the user names a target or a stop, or says to stop copying Basalt.

Links: see [[code-first-then-measure-then-optimize]] · see [[optimize-steps-keep-the-bits]] · see [[dflash-use-the-latest]]
