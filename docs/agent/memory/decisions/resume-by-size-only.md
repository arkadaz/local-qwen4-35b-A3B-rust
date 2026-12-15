---
name: resume-by-size-only
description: quantize keeps an output file of exactly the planned size and rewrites any other; no temp file, no hash, so a changed quantizing rule needs the output folder deleted
about: src/bin/quantize.rs, /home/user/models/qwen4-ours
source: planner, v3 spec Decisions, 2026-12-11 (the user picked the idea of a run that goes on where it stopped; "by size only, no temp file, as download.sh" is the planner's); v3 reviewer, 2026-12-11: a file of the planned size with one byte changed is kept, a file one byte longer or shorter is written over
since: v3
---

`convert_file` compares the output file's size with the planned size (header plus data). Equal: `have`, the file is not read. Any other size, or none: written over from the start. A run killed halfway leaves a shorter file, which the next run rewrites.

Why: the user wanted a run that can go on after WSL or Windows stops it, and the 33 files take 12 minutes, so redoing the finished ones is waste. The size is the cheapest mark, the same as `scripts/download.sh`. A temp file and a rename would be crash-safe and was left out.
Instead: after any change to how tensors are quantized, delete `/home/user/models/qwen4-ours` before running again, because a file of the right size and the old rule is kept without a word.
Look again when: a bad file of the right size is found in `qwen4-ours`, or the quantizing rule changes often.

Links: see [[one-tensor-scale-per-expert]] · see [[curl-resume-keeps-a-longer-file]]
