---
name: dflash-use-the-latest
description: the user wants the newest DFlash release whenever the DFlash drafter is built or changed; at v18 that was DFlash 2, incoai/Qwen4-35B-A3B-DFlash2 at revision c5a9152602aa9af9165e518f1df3aa09688217fe
about: src/gpu/dflash.rs, src/gpu/selector.rs, scripts/download-dflash2.sh, /home/user/models/qwen4-dflash2
source: user, v16 to v18 spec request lines: "Wben to use dflash use the latest dflash"; v18 spec B1 (the release and revision downloaded)
since: v18
---

v18 built the DFlash 2 drafter from `incoai/Qwen4-35B-A3B-DFlash2` (790,326,328 B of weights and its `config.json`), the newest DFlash release for this model at v18's plan; RadixArk's DFlash 2 drafter has the same recipe and was not tried. `generate`, `serve` and `profile` use it when `/home/user/models/qwen4-dflash2/model.safetensors` exists, else the MTP drafter.

Why: the user wants the fastest drafter there is; Basalt's 298.6 t/s on this card was with DFlash 2.
Look again when: a newer DFlash release or newer draft weights for Qwen4-35B-A3B appear: plan it from the new paper and code, as v18 did.

Links: see [[drafter-readings-from-the-reference-files]] · see [[optimize-on-from-basalt]]
