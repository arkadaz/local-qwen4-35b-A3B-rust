---
name: conversations-are-parked-in-ram
description: a conversation that another one pushes off the card is copied whole to host RAM (KV and states, 8 GiB in all) and comes back with one copy; this replaced the session LRU, the KV ring and the RadixCache of v28 to v32
about: src/sessions.rs, src/answer.rs, src/gpu/kv.rs, src/bin/serve.rs
source: the user's serve.log of 2026-12-16 and 17 (many reads of 75K to 183K tokens that were read before), v34 measurements: requests 2 to 6 of a 75K conversation beside a 183K prompt 73.1, 4.8, 71.6, 6.1, 6.4 s to 4.8, 2.9, 6.0, 4.2, 4.3 s
since: v34
---

A prompt can start at token n only where a saved state (DeltaNet, PLE, drafter ring) and the KV of the same n tokens both exist. The KV alone, which the RadixCache shared, is not enough, because the DeltaNet memory cannot be cut back to an earlier token. So the unit that is kept is the whole conversation with three of its states.

`serve` also saves the live conversation to disk, but only after 60 s without a request: each save writes the whole conversation (about 0.8 GB for 75K tokens), and this disk writes about 237 MB/s ([[disk-writes-slowly]]).

Why: the user's agent has a main conversation and side ones, and each switch read the whole prompt again.
Look again when: more than one long conversation is in use most of the time (then 8 GiB may be too little; one of 183K tokens takes about 2.3 GB), or the host has less RAM free.

Links: see [[serve-main-thread-owns-the-model]] · see [[freed-vram-comes-back-late]]
