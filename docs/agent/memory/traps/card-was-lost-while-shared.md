---
name: card-was-lost-while-shared
description: on 2026-12-17 the GPU was lost and the screen went black while check_model opened the model, minutes after a Windows program had held 3.7 GB of VRAM; look at nvidia-smi before every GPU run
about: every GPU run, check_model, serve, scripts/start-serve.sh
source: 2026-12-17 about 17:57, driver 610.88: `nvidia-smi` in WSL said `GPU is lost. Reboot the system to recover this GPU`, CUDA calls gave DriverError 999; a reboot brought the card back. The cause is not proven. Windows has 26 `nvlddmkm` errors (id 153) from 2026-12-12 to 16 and none logged for this event
since: v34
---

The engine fills the card to within a few hundred MiB, so it cannot share it with ComfyUI or another CUDA program. A lost card takes the user's screen and all their programs with it.

Why: not known. The run was the only new load on the card at that moment, so treat a shared card as the risk.
Instead: before a GPU run, `bash scripts/card-is-free.sh` passes; `speed-check.sh` and `serve-check.sh` call it first. It refuses over 2,500 MiB of VRAM in use (the idle desktop holds about 1,300). If it is in use, wait; never stop the user's programs. DriverError 999 at open can mean a lost card: run `nvidia-smi` before looking for a bug.
Look again when: it happens on driver 621.47 (installed 2026-12-17) or with nothing else on the card.

Links: see [[profilers-blue-screen-windows]] · see [[windows-load-skews-speed]]
