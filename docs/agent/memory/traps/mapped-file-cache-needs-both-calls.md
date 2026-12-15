---
name: mapped-file-cache-needs-both-calls
description: a mapped file's pages leave the page cache only when madvise(DONTNEED) on the map and posix_fadvise(DONTNEED) on the file are both called; either alone frees nothing
about: src/weights.rs
source: v4 planner probe on a 3 GB mapped file, 2026-12-11: fadvise alone 4,306 → 4,306 MB of cache, madvise alone the same, both together → 1,226 MB; v4 T9 engineer: with `POSIX_FADV_DONTNEED` set to 0, or the madvise step skipped, `forget_frees_the_page_cache_of_a_mapped_file` failed with `forget moved the cache from 3257 to 3257 MB`; v7 recheck reviewer: after the test began to count the file's own pages with `mincore`, 25 of 25 runs passed beside a job that moved big files, and with `posix_fadvise` set to 0 or the `madvise` step removed the test failed at `src/weights.rs:757` (`reading the file moved the cache` is the first assert, `forget moved the cache` the second)
since: v4
---

`WeightFile::forget` calls `unchecked_advise(UncheckedAdvice::DontNeed)` on the map, then `posix_fadvise(DONTNEED)` on the file. Dropping either call, or "simplifying" to one, leaves `buff/cache` where it was. The Python `forget` in `answer-key/layerwise.py` needs only `posix_fadvise` because it reads with `safe_open` and holds no map.

Why: the probe in `source`. The first call takes the pages out of this process's map, the second out of the page cache; the kernel rule behind it was not read. The test fails if either goes; since v7 it counts the file's own resident pages with `mincore`, not the machine's `Cached:` line, so another job's file reads no longer fail it.
Instead: keep both, in this order.

Links: because [[cache-stays-full-after-a-killed-run]]
