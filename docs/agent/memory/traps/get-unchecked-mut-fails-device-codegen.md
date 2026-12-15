---
name: get-unchecked-mut-fails-device-codegen
description: DisjointSlice::get_unchecked_mut does not build in a kernel in the dev profile (device codegen "Verification failed ... disjoint.rs line 439"); a kernel writes through get_mut, or through as_mut_ptr().add(i) in unsafe under an index guard
about: src/gpu/mod.rs kernels
source: v10 T2 and T3 engineers, 2026-12-13: the first green attempt failed with device codegen "Verification failed ... cuda-device disjoint.rs line 439" (inside the call's debug_assert!), exit 101, in the dev-profile test build; v20 to v24 tasks "Rules for this version" (get_mut or as_mut_ptr under a guard; get_unchecked_mut never used)
since: v10
---

The release build may accept the call, but `cargo oxide test` builds the dev profile, where its `debug_assert!` reaches device code and fails verification. The safe `get_mut` gives one element to a thread. A thread that writes several elements, or an element chosen by its data, writes through the buffer's `as_mut_ptr().add(i)` in `unsafe`, after a check that `i` is under the buffer's length.

Why: cuda-oxide v0.5.0 cannot lower that assert for the device.
Instead: `get_mut` where one thread owns one element, else `as_mut_ptr().add(i)` under an `i < len` guard; without the guard a stray write is DriverError 719 ([[a-bad-kernel-read-fails-every-gpu-test]]).
Look again when: cuda-oxide moves off v0.5.0.

Links: see [[cuda-oxide-pinned]] · see [[a-bad-kernel-read-fails-every-gpu-test]]
