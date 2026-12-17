---
name: generate-takes-the-recommended-answers
description: generate and serve pick the highest score (greedy) and keep thinking off; generate prints each piece as it is chosen; the planner took these answers for the user, so they are defaults, not the user's choices
about: src/bin/generate.rs, src/bin/serve.rs, src/answer.rs
source: v6 spec Decisions, planner; the v6 request said "ทำให้ครบจบเลยไม่ต้องถามแล้วเอาจนเสร็จ" and "do not ask me i go to sleep now", so the three questions of the understand step got their recommended answers; v7 spec Decisions: `serve` takes the same two (greedy, thinking off) and ignores `temperature`
since: v6
---

Since v28 this holds for `generate` and `profile` only: `serve` samples, thinks and calls tools as the request says, because the user runs it from Pi.

`answer` takes the token with the highest score, the lowest index on a tie (`argmax`). The frame ends `<think></think>`, so thinking is always off. `generate` prints a piece as soon as its token is chosen, with a progress line on stderr while it reads the question; `serve` ignores `temperature`, `top_p` and the other sampling fields of a request.

Why: the user asked not to be asked, so the planner answered the questions (how to pick, thinking, when to print) with the recommended answer. They are not the user's word. The progress line is the planner's addition, so a silence of about 7 minutes is not silent; deleting its one `eprintln!` takes it out.
Look again when: a caller needs a temperature or thinking on, or the user answers any of the three themselves.

Links: because [[gpu-first-then-generate-then-server]] · see [[cut-the-learning-work]] · see [[serve-takes-the-recommended-answers]]
