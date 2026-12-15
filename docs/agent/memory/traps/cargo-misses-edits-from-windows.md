---
name: cargo-misses-edits-from-windows
description: cargo in WSL can print "Finished" in 0.05 s and run the code from before an edit made from Windows; `cargo clean -p local-llm` makes it rebuild
about: every cargo run in WSL right after an edit, mutation checks
source: v2 T3, T3b and fix engineers, 2026-12-11: after an edit of src/weights.rs and of src/formats.rs, `cargo oxide test` and `cargo test --lib` printed `Finished ... in 0.05s` or `0.07s` with no `Compiling local-llm` line and ran the old text (a mutant kept failing after it was restored, and a mutated line gave 16 passed); `cargo clean -p local-llm` made the same command print `Compiling local-llm` and the new result; v2 T2: `cargo clippy` after a `touch` printed `Finished` and checked nothing, after `cargo clean -p local-llm` it checked the crate; v3 simplifier: the `--release` build still printed `Finished` in 0.05 s after the plain clean, with a binary newer than the edit; v9 T1 engineer and reviewer: `cargo clean -p local-llm --release` made the release build compile; v20 to v24 tasks ("Build and frames": both cleans, then `cargo oxide build --arch sm_120a`, then `ls -l --time-style=full-iso local_llm.ptx` newer than the edit) and v19 T3 (`cargo oxide build` also builds the release binaries under /home/user/target/local-llm/release)
since: v2
---

An edit made to a file under `/mnt/d` from the Windows side is sometimes not seen by cargo inside WSL. It reports the build as fresh and runs the old code. In v2 it happened with `cargo oxide test`, `cargo test --lib` and `cargo clippy`.

Why: not traced. Each engineer found it by the output: no `Compiling local-llm` line, a build time under 0.1 s, a result that contradicts the text of the file.
Instead: run `cargo clean -p local-llm` before the run that must see an edit, and look for `Compiling local-llm` in its output. Do this at the end of every mutation check (edit, run, restore, run), or the last run uses the mutant. `touch` fixed it once (v2 T3) and failed once (v2 T2): do not rely on it.
`cargo clean -p local-llm` clears the dev profile only: for `cargo build --release` or `cargo run --release` the clean is `cargo clean -p local-llm --release` (cargo's own flag; tried in v9: after it `cargo oxide build --arch sm_120a` printed `Compiling local-llm` (6.5 s in the reviewer's run) and the speed run showed the change, 944 → 664 ms a token in T1). In v3 a release build after the plain clean printed `Finished` in 0.05 s, and the release binary's time was newer than the edit, so that run did not show a missed edit.
`scripts/speed-check.sh` and `scripts/profile-check.sh` build nothing: they run `/home/user/target/local-llm/release/generate` and `profile` as they are. Before timing an edit, run `cargo clean -p local-llm && cargo clean -p local-llm --release && cargo oxide build --arch sm_120a`, and check that the binaries and `local_llm.ptx` are newer than the edit (`ls -l --time-style=full-iso`), or the timing is of the old code.
Look again when: the project moves to the Linux disk, or the cause is found.

Links: see [[wsl-from-git-bash]] · see [[mnt-d-is-slow]]
