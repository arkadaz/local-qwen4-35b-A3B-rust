---
name: cuda-oxide-pinned
description: cuda-oxide stays at tag cuda-oxide/v0.5.0 in ~/cuda-rust; update it only on purpose
about: Cargo.toml, src/bin/bench/gpu.rs, src/gpu
source: PLAN.md section 7 ("Pin its git version"); `git -C /home/user/cuda-rust describe --tags` printed cuda-oxide/v0.5.0, commit 32b93c1, on 2026-12-11
since: v1
---

`Cargo.toml` reaches cuda-oxide by path in `/home/user/cuda-rust`, which is checked out at tag `cuda-oxide/v0.5.0` (commit `32b93c1`). Nobody pulls or switches it as a side effect of a task.

Why: cuda-oxide is alpha, and its API changes between versions. A change of version is its own step, measured.
Look again when: a phase needs something v0.5.0 lacks, such as FP4 tensor-core instructions in Phase 10.
