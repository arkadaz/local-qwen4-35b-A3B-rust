---
name: simple-code
description: the simplest code that still shows the idea; the user's list in PLAN.md section 1 wins over the skills' defaults
about: everywhere
source: user, 2026-12-10 ("make sure all code is simplest as much as possible but the core concept must still there"), PLAN.md section 1 "Keep the code simple"
since: v1
---

Every piece of code is the simplest version that still shows the idea. The full list is `PLAN.md` section 1, "Keep the code simple". Where it differs from a skill, the list wins:

- plain functions and structs; no traits, generics or macros unless a step cannot work without them
- settings are constants at the top of a file, not environment settings
- errors stop the program with a clear message: `expect("…")`. A pure function may return `Result<_, String>` for its caller to `expect`, as `check` in `src/bin/bench/cpu.rs` does
- few crates: `memmap2`, `serde_json`, `rayon`, `tokenizers`, `minijinja`, `axum`, and cuda-oxide
- f32 for all CPU math; every kernel starts as one thread per output
- the fast version sits beside the simple one, never replacing it

Why: the code is for learning; extra structure hides the idea being taught.

Links: see [[no-rust-shorthand]] · see [[git-since-2026-12-15]]
