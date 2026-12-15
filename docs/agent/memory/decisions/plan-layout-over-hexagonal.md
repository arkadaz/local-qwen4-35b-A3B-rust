---
name: plan-layout-over-hexagonal
description: the folders are PLAN.md section 5's (formats, weights, cpu, gpu, bin), not domain/application/adapters
about: src
source: PLAN.md section 5 and "Keep the code simple" (the user's plan), and user, 2026-12-10 (no traits); applied by the planner at the first map, 2026-12-11
since: v1
---

Source files go in the folders `PLAN.md` section 5 names: `src/formats.rs`, `src/weights.rs`, `src/cpu/`, `src/gpu/`, `src/bin/`, with `src/lib.rs` holding only `pub mod` lines. The hexagonal folders are not used, and no port traits are made. The architecture check in `architecture.md` enforces this layout, and keeps file, process, network and GPU imports out of the pure parts (`src/formats.rs`, `src/cpu/`).

Why: the user chose this layout, and asked for plain functions and structs with no traits. The hexagonal folders and ports would add both.
Look again when: the user asks for the hexagonal folders.

Links: because [[simple-code]]
