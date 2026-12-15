---
name: one-expert-slot
description: a pinned-RAM expert is copied into one device slot per multiply, run and waited for alone; matvec_expert takes &self but writes that shared slot, so it is safe only on one thread and one stream
about: src/gpu/mod.rs
source: v8 spec Decisions (planner: one slot, not the eight of the understand reply); v8 simplifier report, `Hidden` (src/gpu/mod.rs:447 and :483 at the time)
since: v8
---

Replaced by [[pinned-experts-are-read-in-place]] in v24: since v12 the kernels read a pinned expert straight from pinned RAM, so the slot, its copies and `matvec_expert` are gone.

`Gpu` holds one `Slot` (one device buffer for codes, one for block scales, each sized for the largest expert matrix of any group). `matvec_expert` on a pinned expert copies that expert's bytes into the slot, launches the kernel on the same stream and copies y back, so the copy, the kernel and the read end before the next multiply starts. The method takes `&self`, yet it writes the slot: two calls at once, from two threads or on two streams, would share it.

Why: every multiply waits for its own y, so a second slot would have nothing to do until copies overlap the compute. The one thread and the one stream (`serve`'s main thread owns the model) are what keep it safe, and the types do not say so.
Look again when: a version overlaps the copies with the compute (v11 at the earliest, in the order of [[speed-order-v8-to-v11]]), or any call to `matvec_expert` can run from another thread.

Links: because [[serve-main-thread-owns-the-model]]
