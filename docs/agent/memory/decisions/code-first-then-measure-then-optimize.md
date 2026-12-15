---
name: code-first-then-measure-then-optimize
description: the user's order after v14 - build the features to v18 with no tuning, then measure every part of a token, then optimize by that table, and leave the full tests, simplify, review and close to one pass at the end; steps are written first and measured at the end
about: everywhere
source: user, v16 to v18 spec request lines: "Why cant we finished the code first then just measure each part then optimize" · "I mean the code until v18 done" · "Do it until all fast then simplify it" · "Do v12 so when tokens are very fast then just test it"; v23 and v24 spec request lines: "While testing write the code do not wait for a long time" · "Just write all things first do not wait like this so we can test each at the end"
since: v16
---

After v14 (10 to 12 ms a token) the user set the order of the speed work: first the features, with no tuning (v16 rounds of several tokens, v17 the MTP drafter, v18 the DFlash drafter), then one version that times every part of a token (v19, CUDA events, since no profiler may run), then optimize versions that take the biggest row of that table first (v20 to v24). The full acceptance, the simplifier, the review, the fixes and the close came once, for v10 to v24 together. Inside an optimize version every step is written first, each state saved as its own copy, and the steps are measured one after another at the end, so no one waits idle on a GPU run.

Why: the user cares about speed first, and each version's acceptance, simplify, review and close cost hours; they found the waits on measurements too long ("Why so long").
Look again when: the user asks for a version to be tested, simplified or closed on its own again.

Links: replaces [[speed-order-v8-to-v11]] · see [[optimize-on-from-basalt]] · see [[cut-the-learning-work]] · see [[profilers-blue-screen-windows]]
