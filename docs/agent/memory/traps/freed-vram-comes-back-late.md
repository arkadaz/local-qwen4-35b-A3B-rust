---
name: freed-vram-comes-back-late
description: cuda-core frees a dropped DeviceBuffer on its own worker thread, so the free VRAM reads too low right after a drop, and a stream synchronize does not help; call finish_vram_frees before reading it
about: src/gpu/mod.rs (finish_vram_frees, make_room_for_kv, restore_expert_vram, rebalance_expert_vram), src/gpu/kv.rs, any use of cuMemGetInfo
source: v34: two long conversations in turns moved gigabytes of experts out and back at each switch; a stream synchronize changed nothing; cuda-core's source has the thread `cuda-resource-retirement`; after `finish_vram_frees` the moves were gone
since: v34
---

Dropping a `DeviceBuffer` only hands it to the thread `cuda-resource-retirement`. Until that thread has run, `cuMemGetInfo` still counts the memory as used, and code that makes room on that reading moves experts out for nothing.

Why: `cuda-core` must not free memory that the card may still use, so it waits for the stream's work on another thread.
Instead: `finish_vram_frees` sends a marker through the same queue with `retain_until_complete` and waits for it, twice, because the first pass can still queue frees.
Look again when: cuda-oxide is updated ([[cuda-oxide-pinned]]).

Links: see [[fetched-experts-stay-on-the-card]] · see [[conversations-are-parked-in-ram]]
