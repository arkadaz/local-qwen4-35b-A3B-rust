---
name: model-repo
description: Qwen/Qwen4-35B-A3B on Hugging Face needs no token; revision c93e56b8 is the one already in the local cache
about: downloads, ~/models/qwen4-original
source: planner, 2026-12-11: `curl https://huggingface.co/api/models/Qwen/Qwen4-35B-A3B/revision/main?blobs=true` gave gated false, sha c93e56b88723044caa5fb44d752795e41f7a0cc8; /home/user/.cache/huggingface has config.json of that snapshot and no token file
since: v1
---

The repository `Qwen/Qwen4-35B-A3B` is public and not gated: files download with plain `curl`, without a token. Its newest revision on 2026-12-11, `c93e56b88723044caa5fb44d752795e41f7a0cc8`, is the one whose `config.json` sits in `/home/user/.cache/huggingface`. It holds 33 weight files, `model-00001-of-00033.safetensors` to `model-00033-of-00033.safetensors`, with `total_size` 113,646,523,896 bytes in `model.safetensors.index.json`.

Why: shown by the commands in `source`.
Look again when: the repository gets a new revision.
