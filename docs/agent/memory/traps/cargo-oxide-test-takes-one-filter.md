---
name: cargo-oxide-test-takes-one-filter
description: `cargo oxide test` takes one name filter after `--` and refuses a second name, --exact, --no-run, --test-threads, --ignored and --lib; --nocapture works only after a second `--`
about: every cargo oxide test run, the verify lines of tasks.md
source: v6 T1 (`unexpected argument '--lib'`); v11 T3 retry 2 (`--ignored` and `--nocapture` refused after `--`); v18 T3 (`takes one name filter and rejects --no-run and --test-threads`); v19 T1 (`error: unexpected argument 'timer_marks_outside' found` for a four-name command); v22 T1 (`--exact` after the filter: "unexpected argument"); v19 T4: `cargo oxide test --arch sm_120a -- <filter> -- --nocapture` works
since: v6
---

The wrapper passes one filter to the test binaries; a command with several test names, as a task's verify line often has, stops with `unexpected argument`. The filter matches the full name, which starts with the module (`gpu::tests::`, `gpu::model::tests::`), so a shared prefix such as `timer_` or `gpu::` runs every test that holds it.

Why: cuda-oxide's command line, not cargo's: plain `cargo test` takes these flags but cannot link the GPU library.
Instead: one command per filter, or one prefix shared by the wanted tests; `-- <filter> -- --nocapture` to see a test's prints; a timing test writes its result to a file. Write verify lines that way.
Look again when: cuda-oxide is updated.

Links: see [[plain-cargo-cannot-link-the-gpu-library]] · see [[cuda-oxide-pinned]] · see [[a-bad-kernel-read-fails-every-gpu-test]]
