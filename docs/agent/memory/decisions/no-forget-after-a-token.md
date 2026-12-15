---
name: no-forget-after-a-token
description: generate, serve and profile never drop the weight files' pages after a token (only once per expert group at open), and since v24 open reads 1.91 GB of tables into the cache on purpose; the per-token drop cost 2,010 ms a token against 940
about: src/answer.rs, src/gpu/mod.rs, src/gpu/model.rs (advise_random_reads, read_warm_tables), src/weights.rs, scripts/speed-check.sh, scripts/serve-check.sh, any long answer on generate or serve
source: v8 spec Decisions (planner, the recommended answer taken for the user, not their word); v8 review finding 5 (reviewer, measured on the 35-token France run and on a long answer); v8 acceptance A2: `highest buff/cache` 17,292 MB and 13,890 MB on the 35-token run; v10 T7 and the v10 reviewer (mutant `open_never_advises`: 243 to 249 against 97 to 99 ms a token); v24 spec and H1 (`host: stage` + `host: selector` 11.98 → 8.34 ms a round, `speed-check` 8.03 → 7.72); the v10 to v24 acceptance: `highest buff/cache` 7,432 to 7,585 MB
since: v8
---

`GpuEngine::feed` runs the layers and keeps the last streams; nothing calls `forget` after a token (only `check_model` drops every page after each position). The open drops the files' pages once after each expert group it places, so the 18.1 GB of experts never sit in the cache. Since v10 the open advises the embedding and the n-gram shards as random reads (`advise_random_reads`), so a touched row pulls one page and not a read-ahead window: that cut a token from about 245 to 100 ms, and no test catches its removal. Since v24 the open ends with `read_warm_tables`: it reads the embedding, the 128 n-gram row-scale tensors and the two DFlash codebooks, 1,911,412,736 B, through the file, so they sit in `buff/cache` from the open on and a round never waits on the disk for them.

Why: the v8 reviewer put the per-token drop back and the run took 2,010 ms a token against about 940; the rows read for each token are better kept than read again. The warm reads cost 1.9 GB of cache and saved 3.6 ms a round.
Look again when: a `serve` session or a long answer passes 30,000 MB of `buff/cache`, or the user wants `buff/cache` held under a limit.

Links: because [[cache-stays-full-after-a-killed-run]] · see [[mapped-file-cache-needs-both-calls]] · see [[optimize-on-from-basalt]]
