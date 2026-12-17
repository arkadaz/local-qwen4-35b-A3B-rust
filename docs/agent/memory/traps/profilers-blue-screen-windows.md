---
name: profilers-blue-screen-windows
description: running nsys or ncu from WSL blue-screened Windows three times in the NVIDIA driver's profiler code; no profiler runs on this machine until the user updates the driver and agrees
about: every GPU timing, src/gpu/timer.rs, src/bin/profile.rs
source: user, relayed 2026-12-13 ("why my computer restart again"), v11 spec and v11 sheet (row "a profiler (nsys, ncu) to measure? never run: Windows blue-screened 3 times [user, relayed]"): bugcheck 0x7E at 2026-12-12 06:47, 2026-12-13 06:28 and 10:30, fault bucket `AV_nvlddmkm!_profilerPmaStreamUpdateGetPut`, driver 32.0.16.1088, RTX 5070 Ti, each during a burst of `nsys profile` or `ncu` runs; plain runs of generate, check_model, serve and the tests never crashed it
since: v11
---

A crash reboots the user's whole computer and can lose their work in other programs. The bucket names the driver's profiler (PMA stream) code, so anything that turns that path on, `nsys`, `ncu` or another CUPTI tool, is the risk; the engine's own runs are not.

Why: a bug in this NVIDIA driver's profiler path, not in our code.
Instead: time with CUDA events: `profile` gives the table of every part of a token, and `bash scripts/speed-check.sh` the ms an answer token. For a kernel's registers and stack, read the PTX with `ptxas -v` (it runs nothing on the card). To find a crash's bucket without admin: the Windows Application log, provider "Windows Error Reporting", line "Fault bucket".
The driver is 621.47 since 2026-12-17. No profiler has run on it, and the user has not said one may.
Look again when: the user says profilers may run again; then one run at a time, with pauses.

Links: see [[windows-load-skews-speed]] · see [[kernel-arrays-spill-to-local-memory]]
