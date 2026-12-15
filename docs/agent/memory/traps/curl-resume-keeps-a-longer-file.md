---
name: curl-resume-keeps-a-longer-file
description: `curl -C -` exits 0 and leaves a local file that is longer than the remote one; download.sh checks the size after every download for this
about: scripts/download.sh
source: v1 T1 engineer, 2026-12-11: a LICENSE with one byte added, then `bash scripts/download.sh`, printed `wrong size after the download: LICENSE` and exited 1 (curl itself had exited 0); the v1 reviewer saw the same stop with a local file longer than the remote one
since: v1
---

Resuming with `curl -C -` on a file that is already longer than the remote one is not an error for curl: it exits 0 and changes nothing.

Why: shown by the commands in `source`; what curl does inside was not looked into.
Instead: keep the size check that follows the `curl` in `get_file` (`[ "$(local_size "$name")" -eq "$want" ] || stop ...`). It looks redundant after a download that succeeded, and is not. A longer local file is a stop, not a repair: the user deletes it.
