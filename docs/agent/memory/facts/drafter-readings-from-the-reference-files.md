---
name: drafter-readings-from-the-reference-files
description: three choices of the drafters come only from reading upstream code kept in docs/agent/reference (MTP's slot p-1, DFlash's taps at target_layer_ids + 1, DFlash norms stored as w - 1); no answer key holds them, only the acceptance rate proves them
about: src/gpu/model.rs (MTP_LAYER, the MTP draft), src/gpu/dflash.rs (tap_layers_of, dflash_small), docs/agent/reference
source: v17 spec Decisions (vLLM's `mtp.py`, `hyperconnection.py`, `fused_pre_fc_norms.py`: slot q holds the final streams at q and the token at q + 1); v18 spec Decisions (SGLang's `sglang-taps.py` reads `target_layer_ids` each + 1; `zlab-model.py` and `vllm-qwen3_dflash2.py`: the drafter's norm is plain `w`, ours is `1 + w`; `drafter-config.json`); v18 acceptance: `drafts: 165 of 168 accepted` on the count answer
since: v18
---

The files are copies of the upstream code the versions read: `mtp.py`, `hyperconnection.py` and `fused_pre_fc_norms.py` (vLLM, the MTP layer), `zlab-model.py`, `vllm-qwen3_dflash2.py`, `sglang-taps.py` and `drafter-config.json` (DFlash 2). Our answer key replays only the main model, so no test can tell a right reading from a wrong one: a wrong slot, tap layer or norm still gives the same answer, because every kept token is the main model's argmax, and only the share of accepted drafts drops (today 98%, `speed-check` fails under 70%).

Why: the drafters' authors published code, not a reference output for this model.
Instead: when the acceptance falls after a change near the drafters, check these three readings first against the files; when a newer release comes ([[dflash-use-the-latest]]), copy its code into `docs/agent/reference` and read it again.
Look again when: an upstream release publishes reference outputs that a key could hold.

Links: see [[dflash-use-the-latest]] · see [[optimize-steps-keep-the-bits]]
