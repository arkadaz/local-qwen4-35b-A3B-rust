---
name: expert-test-needs-free-vram
description: with no budget the open places experts by the free VRAM less a reserve (3,456 MiB since v28, 256 MiB more with a drafter), so a test that opens 4-bit experts with no budget and asserts where they went fails while another process holds the GPU; no test does so today
about: src/gpu/mod.rs (expert_budget, reserve_bytes), src/gpu/model.rs, every cargo oxide test run
source: v8 T2 engineer report, Learned (the first such test assumed more than 1 GiB plus a tiny group free); read in the code at the v10 to v24 close: `Gpu::open` is `open_with_use(weights, None, None)`, `expert_budget(None, reserve)` is `free_vram_bytes()` (`cuMemGetInfo_v2`) less `reserve_bytes(dflash)` (`VRAM_RESERVE_BYTES` 1 GiB, + `DFLASH_RESERVE_BYTES` 512 MiB with a drafter); docs/agent/behavior/gpu.md (no test opens 4-bit experts without a budget). Not run with a busy GPU
since: v8
---

With `serve`, `generate`, `profile` or `check_model` running (about 15 GB held), nothing is free, the budget is 0 and every expert goes to pinned RAM, so an assert on a placement fails with a message about the placement, not about a busy card. The tests that place experts today pass a budget (`Some(0)`, `Some(usize::MAX)` or a part of the experts' bytes); `Gpu::open` with no budget is used only on BF16 test folders, which have no 4-bit experts to place.

Why: the budget follows the card's state at that moment, which is right for the real open and wrong for a test.
Instead: a new test that places experts passes a budget. Before `cargo oxide test`, `pgrep -x serve`, `-x generate`, `-x profile` and `-x check_model` print nothing, and `nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits` reads about 1,300 MiB.
Look again when: the open stops reading the free VRAM.

Links: see [[gpu-sleeps-when-idle]] · see [[plain-cargo-cannot-link-the-gpu-library]]
