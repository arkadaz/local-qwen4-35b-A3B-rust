---
name: plain-bash-has-no-cargo
description: a plain bash in WSL has no cargo on its PATH; every command, also a script file that calls cargo, runs through bash -lc
about: every command run from Windows, any script that calls cargo
source: v1 T3 engineer, 2026-12-11: `wsl.exe -d Ubuntu-24.04 -u user -- bash /mnt/d/Local-LLM/docs/agent/v1/verify.sh a3` printed `a3 FAIL: inventory exited with 127`, the same script under `bash -lc` printed `a3 ok`; planner, 2026-12-11: `bash -c 'command -v cargo'` printed nothing, `bash -lc` printed /home/user/.cargo/bin/cargo, and line 28 of /home/user/.profile is `. "$HOME/.cargo/env"`
since: v1
---

`cargo` and `cargo oxide` are found only by a login shell. A plain `bash` (no `-l`) does not read `~/.profile`, so a command that calls cargo ends with status 127.

Why: rustup adds `/home/user/.cargo/bin` to PATH in `~/.profile`, and only a login shell reads it.
Instead: `MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-24.04 -u user -- bash -lc 'bash /mnt/d/Local-LLM/<script>'` for a script file. Do not add a `BASH_ENV` file or edit the machine to make the plain form work: v1's plan chose to change the command, not the machine.

Links: see [[wsl-from-git-bash]]
