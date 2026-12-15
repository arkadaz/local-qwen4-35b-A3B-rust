---
name: a-bad-kernel-read-fails-every-gpu-test
description: a kernel that reads outside its buffer fails its launch with DriverError 719 and the CUDA context of the test process stays broken, so every later GPU test fails with it; removing a row guard failed 11 to 13 tests, not just the one that proves the guard
about: src/gpu/mod.rs, every mutation check of a kernel, every cargo oxide test run after a kernel edit
source: v9 T1 engineer, mutant M4 (the row guard of `bf16_matvec_warp` removed: `unspecified launch failure (DriverError 719)`, and the other GPU tests failed as well); v9 reviewer, `/home/user/rev9-mut-B4-no-row-guard.txt` (`test result: FAILED. 47 passed; 13 failed` and 14 lines `DriverError(719, "unspecified launch failure")`, one of them `load the kernels` in a test that never ran the mutated kernel) and `/home/user/rev9-mut-N5-no-row-guard.txt` (11 failed); v10 T4 engineer, Learned: `kv_append` checked only the lower bound, so the threads that `LaunchConfig::for_num_elems` rounds up read past `src` (DriverError 719, mutant M8); v10 T5 engineer, Learned: `bf16_matvec` takes its length from `x.len()`, not from `cols`, so a wrong-sized input reads past the weight bytes (719, mutant M4)
since: v9
---

When a thread reads or writes outside a device buffer, as the warp kernels do once their row guard is gone, the launch fails with `DriverError(719, "unspecified launch failure")`. The failure does not stay with the test that launched it: every later GPU test of the same `cargo oxide test` run fails too, even `Gpu::start` (`load the kernels: Driver(DriverError(719 ...))`).

Two ways in: `LaunchConfig::for_num_elems` rounds the thread count up to whole blocks, so every kernel needs an upper-bound guard on its index (`kv_append` once had only the lower one); and a kernel that takes a length from its input (`bf16_matvec` reads `x.len()` columns) reads past the weights when a caller hands it the wrong size.

Why: the library's tests run in one process, and the failed launch breaks the CUDA context that all of them use. The count of failed tests under such a mutant is not the count of tests that prove the guard.
Instead: to learn which test proves a bounds rule, run the mutant with one test name after the `--` (`cargo oxide test --arch sm_120a -- <test name>`), and read the other failures as fallout.
Look again when: cuda-oxide gives each test its own context, or a launch can be bounds-checked.

Links: see [[gpu-multiplies-with-fma]] · see [[cargo-misses-edits-from-windows]]
