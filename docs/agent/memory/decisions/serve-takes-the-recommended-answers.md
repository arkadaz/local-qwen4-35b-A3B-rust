---
name: serve-takes-the-recommended-answers
description: serve listens on 127.0.0.1:8000 only, with no key, no rate or time limit and no Host check, reads the whole conversation again for each request and follows max_tokens; the planner took these answers for the user, so they are defaults, not the user's choices
about: src/bin/serve.rs, scripts/serve-check.sh
source: v7 spec Decisions, planner; the v7 request said "yes just make it works first why so long i still cant use that model", "ทำให้ครบจบเลยไม่ต้องถามแล้วเอาจนเสร็จ" and "good continue until all done do not ask me i go to sleep now", so the three questions of the understand step got their recommended answers and no idea was picked; v7 reviewer: `ss -ltn` shows only `127.0.0.1:8000`; an unknown `Host` header is answered like any other (no check built)
since: v7
---

Since v28 to v34 the server does keep what it read ([[conversations-are-parked-in-ram]]) and its limit is 1,048,576 tokens. The rest below still holds.

`serve` binds `127.0.0.1:8000` and nothing else, asks for no key, limits no rate, no time and no queue, sends no CORS header and does not look at the `Host` or `Origin` header. Each request carries the whole conversation and the server keeps nothing between requests, so a 3-turn chat reads all its ids again. `max_tokens` (or `max_completion_tokens`) is followed and ends the run with `finish_reason: length`; without it the run goes to a stop token or the 2,048 limit. One run goes at a time and the others wait.

Why: the user asked not to be asked and wanted the model usable first. The planner answered with the choices that build least: one caller on this PC, loopback only. They are not the user's word. The loopback bind is the one wall: any program on this PC, and any page that a browser here flips to `127.0.0.1` by DNS, can reach the model.
Look again when: the server must listen on another address, a second caller or a browser app is wanted (then a `Host` and `Origin` check, and CORS on purpose), several requests must wait or run together, or the user answers any of these themselves.

Links: see [[generate-takes-the-recommended-answers]] · see [[chat-text-is-built-by-hand]] · see [[serve-main-thread-owns-the-model]]
