---
name: windows-load-skews-speed
description: the user's own heavy jobs on Windows (a Python research job) made the same code time 2 to 6 times slower; print the load before a timing, never stop their jobs, run again later
about: scripts/speed-check.sh, scripts/profile-check.sh, any timing
source: v11 spec and sheet, 2026-12-13: v10 T7's code measured 100 ms a token, then 207, 425, 575 and 190 ms while the user's Python job held about 8 of the 16 Windows threads ("งาน Python ของคุณ"; not ours, never stopped); user: "I just stop other work do it" (v16 to v18 request lines); v13 understand: Windows CPU at 100% from the user's `python` processes; v20 to v24 tasks print `cat /proc/loadavg` before each run and judge by the lowest of up to 3 runs
since: v11
---

The engine still does work on the CPU every round (staging the rows, the DFlash selector, launching the graph), so a busy host slows a token though the GPU is idle. A figure taken under load looks like a regression when it is not. Correctness checks (`check_model`, the tests) are not affected.

Why: the user runs their own jobs on the same Windows machine; they are theirs, and only they stop them.
Instead: before a timing, print `cat /proc/loadavg` in WSL (or `Get-Counter '\Processor(_Total)\% Processor Time'` on Windows) and say the number; over 1.0, write the figure down as noisy and run again later; judge by the lowest of up to 3 runs. Never stop a process you did not start.
Look again when: the engine does no host work in a round.

Links: see [[profilers-blue-screen-windows]] · see [[gpu-sleeps-when-idle]]
