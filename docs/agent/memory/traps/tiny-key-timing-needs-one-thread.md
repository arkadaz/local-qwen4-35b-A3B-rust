---
name: tiny-key-timing-needs-one-thread
description: time the tiny model with RAYON_NUM_THREADS=1; on 12 threads the wake-up cost of its small matrices hides any change in compute
about: src/cpu, any timing that runs the tiny key
source: v5 simplifier, 2026-12-12: 200 repeats of run_layers over the tiny key took about 75 s on 12 threads and 2.4 s on 1 thread
since: v5
---

The tiny model's matrices are 64 numbers wide. Waking 12 rayon threads costs far more than their share of the work, so a timing at the default 12 threads measures the wake-up and shows no change from a real saving.

Why: measured by the simplifier, about 30 times slower on 12 threads.
Instead: `RAYON_NUM_THREADS=1`, best of 5 alternating runs of before and after. Only a run on the real files (A3 and A4) says how the 12 cores behave.
