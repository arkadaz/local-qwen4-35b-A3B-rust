---
name: kernel-arrays-spill-to-local-memory
description: in a cuda-oxide kernel an array indexed by a loop variable, or a launch bound that cuts registers, spills to local memory and slows the kernel, and cuda-oxide prints no warning; read the frame with ptxas -v
about: src/gpu/mod.rs kernels, every kernel edit for speed
source: v11 T3 retry 2, Learned: an array indexed by a loop variable spilled to local memory and took the eight-slot version to 91 µs; v23 tasks Built: `#[launch_bounds(256, 3)]` on `experts_gate_up` gave 80 registers, 288 B stack, 148 B spill stores and was slower, `(256, 5)` on `experts_down` 48 registers, 184 B stack, 116 B spill stores, slower, and "cuda-oxide printed no warning for the spills"; v22 R4, Learned: fewer stack-frame bytes did not make the kernel faster
since: v11
---

A local array whose index is only known at run time cannot live in registers, so the compiler puts it in local memory (`ld.local` and `st.local` in the PTX), which is slow device memory. A launch bound that asks for more blocks a multiprocessor forces fewer registers and spills the same way. The build succeeds silently. The opposite does not hold: a smaller frame is not always faster.

Why: cuda-oxide hands the PTX to the driver and shows none of ptxas's reports.
Instead: after `cargo oxide build --arch sm_120a`, check `local_llm.ptx` is newer than the edit, then `/usr/local/cuda/bin/ptxas -v -arch=sm_120a -o /dev/null local_llm.ptx 2>&1 | grep -A3 "Compiling entry function .*<kernel>"` for `bytes stack frame`, spill stores and loads, and `Used N registers`; index arrays only with constants or unrolled loops; judge a change by the timing, not by the frame. Today: `experts_gate_up` 160 B and 128 registers, `experts_down` 96 B and 62.
Look again when: cuda-oxide is updated (it may print ptxas's warnings).

Links: see [[profilers-blue-screen-windows]] · see [[cuda-oxide-pinned]]
