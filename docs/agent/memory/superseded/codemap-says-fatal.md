---
name: codemap-says-fatal
description: building the code map prints "fatal: not a git repository"; the map is still written
about: docs/agent/codemap.mjs
source: planner, 2026-12-11: the code map line printed the message, exited 0, and wrote a 135-line docs/agent/codemap.md
since: v1
---

Replaced in v34: the repository exists ([[git-since-2026-12-15]]), so the message is gone. The map now needs `codegraph init -y` once and `codegraph sync` before it, and the folder `.codegraph/` is ignored by git.

`node docs/agent/codemap.mjs` asks `git check-attr` which files are generated or vendored, and git answers "fatal: not a git repository".

Why: the project has no git repository, so no file is marked.
Instead: ignore the message. The map is complete when the command exits 0.

Links: because [[no-git]]
