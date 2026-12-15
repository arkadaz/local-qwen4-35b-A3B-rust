---
name: no-rust-shorthand
description: write Rust the long way - a full match with every arm, no if let, let-else or ? chains
about: src
source: user, 2026-12-10 (rejected `if let Some(a) = f() && let Some(b) = g(a)` and plain `if let`, asking for "a normal person" way, "not abbreviated")
since: v1
---

Use a full `match` with every arm written out. To stay flat, write `let x = match f() { Some(x) => x, None => return };`. No `if let`, no `let ... else`, no `?` chains, and no other sugar of that kind unless the user agrees to it. `src/bin/bench/gpu.rs` shows the form.

Why: the user reads every line to learn, and the short forms hide what happens.

Links: see [[simple-code]]
