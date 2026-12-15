---
name: disk-writes-slowly
description: the Linux disk under /home/user writes at about 237 MB/s while it reads at 1.6 GB/s, so writing the 47.5 GB of qwen4-ours takes at least 200 s
about: src/bin/quantize.rs, any program that writes GBs
source: planner, v3 spec Decisions, 2026-12-11: `dd conv=fdatasync` wrote 3.4 GB in 14.2 s (237 MB/s) and `dd iflag=direct` read 1.6 GB/s on /home/user; the first full `quantize` run took 12:28.46 at 516% of 12 cores
since: v3
---

Reading is about 7 times faster than writing on the Linux disk. `quantize` writes each tensor in one `write_all` after converting it, and converts the next tensor only after that write returns.

Why: shown by the `dd` runs in `source`. That the idle cores of the first run (516% instead of 1200%) wait for these writes is the probable cause, not timed phase by phase.
Look again when: a writer thread, or a change in what `convert_file` does between tensors, is tried: time read, convert and write apart first.

Links: see [[mnt-d-is-slow]]
