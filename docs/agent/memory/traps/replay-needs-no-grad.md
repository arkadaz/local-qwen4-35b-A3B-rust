---
name: replay-needs-no-grad
description: the answer key's replay must run under torch.no_grad() and drop each layer's file pages; with autograd on, the 40 layers' f32 weights stay in memory and the run needs 55.7 GB
about: answer-key/layerwise.py, answer-key/real.py
source: v4 T2 engineer, 2026-12-11: run 1 was OOM-killed by the kernel (dmesg: python anon-rss 55,761,080 kB on a 56 GB VM); with `@torch.no_grad()` and `forget(files)` after each layer the real run held `used` 4,761 MB and `buff/cache` 10,621 MB at most
since: v4
---

`replay` carries `@torch.no_grad()` and calls `forget(files)` after `del layer`. Without the decorator, each layer's f32 weights (about 3.3 GB) stay in the autograd graph and 40 layers do not fit; without the `forget`, the file pages pile up in `buff/cache` (+1.7 GB a layer, +12 GB at layer 1 for the n-gram rows).

Why: the OOM kill and the memory readings in `source`.
Instead: keep both. `real.py` has no decorator of its own, since `replay` holds the rule.

Links: see [[cache-stays-full-after-a-killed-run]]
