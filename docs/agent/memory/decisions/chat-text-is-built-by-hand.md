---
name: chat-text-is-built-by-hand
description: chat_ids builds the ids of a whole conversation piece by piece with thinking off; it does not render chat_template.jinja, so tools, role tool, thinking on and parts that are not text are not built
about: src/chat.rs, src/bin/generate.rs, src/bin/serve.rs
source: v6 spec Decisions, planner; `grep -n generation /home/user/models/qwen4-original/tokenizer-compat/chat_template.jinja` printed lines 12, 207, 213 and 221 (the blocks `{%- generation -%}` and `{%- endgeneration -%}` at 207 and 213); v6 reviewer, 2026-12-12: 23 questions equal to the model's own encoder id for id; v7: `answer-key/chat.py` wrote 13 conversations with the model's own encoder to `/home/user/golden/chat/conversations.json` and `a_conversation_gets_the_ids_of_the_models_own_encoder` passes on all 13; the v7 reviewer set 24 more (blank first, last and all parts, U+0085, U+00A0, U+2003, U+3000, U+2028, U+200B, U+FEFF, U+180E, empty parts, two assistants in a row, ending on an assistant), all equal
since: v6, widened by v7
---

`chat_ids(plain, messages)` writes the frame in code for a whole conversation: the system line `Reasoning effort is set to off.`, each system, user and assistant message (an assistant turn gets `<think></think>`, and its outer blanks are cut as Python's `strip` does), and the assistant opening `<think></think>`. `developer` is read as `system`. It gives the same ids as the model's own encoder for the 13 conversations of the key and the reviewers' 24 more. It has no tools, no `tool` role, no thinking on and no part that is not text; `serve` refuses a request that needs them.

Why: the spec judged that `minijinja` cannot read the template, which holds Hugging Face's own `generation` blocks (`chat_template.jinja:207`, `:213`). Nobody tried it. Writing the frame by hand took the fewest lines, and the key pins every shape.
Look again when: a caller needs tools, thinking on or a context past 2,048. Then follow `encoding_qwen4.py` for each shape and prove it against it id for id, with a new row in `answer-key/chat.py`.

Links: see [[chat-protocol-is-encoding-qwen4]] · see [[simple-code]] · see [[serve-takes-the-recommended-answers]]
