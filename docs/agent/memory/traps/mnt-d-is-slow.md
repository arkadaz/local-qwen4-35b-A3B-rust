---
name: mnt-d-is-slow
description: /mnt/d reads at 0.29 GB/s, six times slower than the Linux disk; big files go under /home/user
about: model files, answer keys, build output, any script that reads or writes GBs
source: bench/disk.sh, run 1796927464 in bench/results.csv: disk read linux 1.67 GB/s, disk read mnt_d 0.29 GB/s
since: v1
---

`/mnt/d` (where the source lives) reaches WSL through the 9P protocol and reads at 0.29 GB/s. The Linux disk reads at 1.67 GB/s.

Why: WSL hands Windows files over a file-sharing protocol.
Instead: keep model files in `/home/user/models`, answer keys in `/home/user/golden`, and build output in `/home/user/target` (already set in `.cargo/config.toml`). Only source, docs and small results stay on `D:`.
