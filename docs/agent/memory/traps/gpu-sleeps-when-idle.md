---
name: gpu-sleeps-when-idle
description: an idle GPU sits in P8 with memory at 405 MHz; time nothing until it has worked for about half a second
about: src/bin/bench/gpu.rs, any GPU timing
source: journal.md, "GPU หลับอยู่": try4_warp at n=1 first measured 1.58 ms, 16 times slower than after a wake-up
since: v1
---

The first GPU measurement after a quiet moment is slow: the GPU is in power state P8, and its memory runs at 405 MHz instead of 13,801 MHz.

Why: the driver raises the clocks only after about half a second of steady work.
Instead: launch the work in a loop for 500 ms before timing it, as `run` in `src/bin/bench/gpu.rs` does with `WAKE_UP`.
