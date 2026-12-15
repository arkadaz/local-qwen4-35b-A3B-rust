---
name: chat-protocol-is-encoding-qwen4
description: the model's own chat encoder is /home/user/models/qwen4-original/encoding_qwen4.py, a file of the model folder, not of the repo or answer-key/; chat_ids equals its output id for id on the 13 conversations of answer-key/chat.py
about: src/chat.rs, answer-key/chat.py, /home/user/models/qwen4-original, /home/user/golden/chat
source: v6 reviewer, 2026-12-12: 23 questions (control-token text, NUL, right-to-left marks, decomposed Thai, emoji, a 300-character word) equal `chat_ids` id for id when encoded with `encoding_qwen4.py` and tiktoken in a scratch venv; `ls /home/user/models/qwen4-original` shows the file. The v6 T1 engineer first reported it missing, having looked in the repo. v7 T1: `answer-key/chat.py` renders 13 conversations with it and writes `/home/user/golden/chat/conversations.json`; it stops unless `question` and `thai question` equal prompts 1 and 3 of the real key
since: v6
---

`encoding_qwen4.py` takes OpenAI-style messages and optional tools and gives text segments, each marked `allow_special`. Only the protocol's own delimiters are special, so a user's text cannot inject a control token. `chat_ids` keeps that rule with its `plain` tokenizer (no `added_tokens`) and writes the delimiters as ids. A message part with no `text` is an empty string to the encoder, while `serve` refuses it (`a text part has no text`).

Why: the v6 spec said "as `encoding_qwen4.py` does" with no path. The file came down with the model files and sits beside them. `chat.py` imports `real.py`, so running it loads torch and transformers, and it leaves `answer-key/__pycache__` and `qwen4-original/__pycache__` behind: delete both.
Look again when: the model files are downloaded again at another revision (`c93e56b8` today).

Links: see [[chat-text-is-built-by-hand]] · see [[model-repo]]
