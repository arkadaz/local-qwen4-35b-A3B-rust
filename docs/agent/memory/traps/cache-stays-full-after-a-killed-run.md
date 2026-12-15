---
name: cache-stays-full-after-a-killed-run
description: reading the model files fills buff/cache at about 190 MB/s and WSL went down at about 42 GB; the cache stays full after the process is killed, so every run goes through the watch script after a drop
about: any run that reads /home/user/models, scripts/watch-cache.sh, scripts/serve-check.sh, src/bin/check_model.rs, src/bin/generate.rs, src/bin/serve.rs
source: v4 T8 engineer, 2026-12-11: `buff/cache` 34,592 MB at 21:20:00 and 46,701 MB at 21:21:04 in the first `original` run, still 46,701 MB after the watch killed it (`free`: 8,988 MB free, 1,075 MB used); v4 T2 engineer: run 2 of the real key took WSL down (`Catastrophic failure E_UNEXPECTED`, vmmem about 42 GB); v4 spec Decisions: the host has 61.6 GB and lends WSL 56; v6 A3 and the reviewers' runs: `generate` drops the pages after each token and peaked at 10,076, 13,449 and 14,556 MB; v7: `generate` peaked at 13,090 MB (A3, 461 s) and `serve` at 8,917 MB over a whole `serve-check.sh full` run; v8 T1, T2, T3 and the reviewers: `speed-check.sh` runs peaked at 12,831 to 17,731 MB, `check_model ours gpu` at 15,005 MB and `original gpu` at 13,221 MB (A3 and A4 of v8), and the T2 engineer found `buff/cache` near 10 GB after a finished run until the documented drop
since: v4
---

A program that touches 113 GB of model files fills the page cache with them, and WSL stopped answering once at about 42 GB of it. Killing the program does not empty the cache, so the next run starts high and the watch stops it in its first minute.

Why: the page cache is the kernel's, not the process's. Why WSL dies at 42 GB and not at 56 was not traced.
Instead:
- run each such program as `bash scripts/watch-cache.sh 45000 <log prefix> <command>`, in the background, and read `<log prefix>.watch`;
- before it, `free -m` must show `buff/cache` under 5,000 MB; if not, `MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-24.04 -u root -- sh -c 'sync && echo 3 > /proc/sys/vm/drop_caches'`;
- never lower or skip the 45,000, and never edit the user's `.wslconfig` or move its memory limit;
- `check_model` drops the files' pages after every position, so a real run stays near 12,000 MB (10,000 to 16,400 MB on the GPU engine, v5 and v8);
- since v8 `generate` and `serve` do not drop after a token, only once per expert group at open, so the cache grows with the answer: 13,164 to 17,731 MB for the 35-token France question, and flat at 24.5 GB after about 120 generated tokens of a long one (the v8 reviewer; [[no-forget-after-a-token]]). Before v8 `generate` stayed between 10,000 and 14,600 MB (v6, v7);
- after a finished run `buff/cache` stays near 10 GB until the drop, and `scripts/speed-check.sh` refuses to start at 5,000 MB or more, so drop it between runs;
- `serve` runs through the same `answer`, and `scripts/serve-check.sh` runs it behind the watch.

Look again when: the `.wslconfig` memory limit changes, or the cause of the 42 GB is found.

Links: see [[mapped-file-cache-needs-both-calls]] · see [[mnt-d-is-slow]] · see [[no-forget-after-a-token]]
