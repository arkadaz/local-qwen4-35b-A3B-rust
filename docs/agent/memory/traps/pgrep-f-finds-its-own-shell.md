---
name: pgrep-f-finds-its-own-shell
description: `pgrep -f <name>` run through bash -lc matches the shell that runs it, so it reports a process that is not there; `pgrep -x` sees only the first 15 characters of a name and sees a script as bash; use `pgrep -x` on short names, `ps -e -o comm` or the pid
about: every check that a background run still lives
source: v4 T11 gap engineer and v4 T13 engineer, 2026-12-11: `pgrep -f watch-cache` and `pgrep -f` on a diagnostic's name each reported a process that was not running; v14 T1 engineer: `pgrep -x watch-cache.sh` never matches (a script run through bash shows as `bash`), `ps -C record_expert_u` works; v15 T1 engineer: `pgrep -x` cannot match a name over 15 characters, so a check by name misses `record_expert_use`
since: v4
---

The pattern is part of the command line of the shell that carries it, so `-f` finds that shell. `pgrep -x` matches the kernel's short name of the process instead, which is cut to 15 characters, and a script started by `bash` is named `bash`.

Why: `-f` matches the whole command line, not the program's name.
Instead: `pgrep -x check_model` (exact program name, 15 characters or fewer), the first 15 characters for a longer one (`ps -C record_expert_u`), or keep the pid the shell printed, or read the `.watch` file written by `scripts/watch-cache.sh`, which gets a line every 10 s while the run lives.

Links: see [[wsl-from-git-bash]]
