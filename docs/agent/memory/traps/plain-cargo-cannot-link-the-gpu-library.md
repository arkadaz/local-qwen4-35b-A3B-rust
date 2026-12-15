---
name: plain-cargo-cannot-link-the-gpu-library
description: since v5 plain cargo cannot link the library's tests, check_model, generate, serve, profile or record_expert_use (undefined symbol cuda_oxide_artifact_anchor_...); use cargo oxide for them; inventory, quantize and compare_radixark still build with plain cargo
about: src/lib.rs, src/gpu, src/bin/check_model.rs, src/bin/generate.rs, src/bin/serve.rs, src/bin/profile.rs, src/bin/record_expert_use.rs, every cargo run
source: v5 reviewer, 2026-12-12: `cargo test --lib` and `cargo build --release --bin check_model` failed to link with an undefined symbol `cuda_oxide_artifact_anchor_…`, while `inventory`, `quantize` and `compare_radixark` built and passed with plain cargo; v5 spec Decisions (a program that never calls the library's `kernels::load` does not link its kernel bundle); v7 reviewers: `generate` (v6) and `serve` reach `Gpu::start` through `Model::open_gpu` and are built and tested with `cargo oxide`, and the v7 Checks run (`cargo oxide test`) names every test binary, `generate` and `serve` included; read in the code at the v10 to v24 close: `profile` (v19) and `record_expert_use` (v14) open the model on the GPU as well
since: v5
---

A program that reaches the kernel bundle through `Gpu::start` (`check_model`, `generate`, `serve`, `profile`, `record_expert_use` and the library's own test binary) needs the kernel bundle that only `cargo oxide` links. With plain `cargo` it fails at the link step.

Why: cuda-oxide links the bundle only into a program that calls `kernels::load`; the library crate and `bench` share the package name `local-llm`.
Instead: `cargo oxide test --arch sm_120a` for the tests and `cargo oxide build --arch sm_120a` for those programs (it builds the release binaries too, under `/home/user/target/local-llm/release`). The three other programs still run with `cargo run --release --bin <name>`.
Look again when: cuda-oxide is updated (see `cuda-oxide-pinned`).

Links: see [[cuda-oxide-pinned]]
