---
name: pinned-experts-are-read-in-place
description: since v12 the expert kernels read a pinned-RAM expert straight from pinned RAM through a borrowed device view, with no copy into a device slot; PCIe reads at about 35 GB/s, not the copies, set that time
about: src/gpu/mod.rs (pinned_view, PINNED_HOME, experts_gate_up, experts_down)
source: v12 T1 engineer, Learned: `cuMemAllocHost` memory is readable by kernels, bit-equal to VRAM; a pair from VRAM 52.3 µs, from pinned RAM in place 405.2, 405.1 and 407.5 µs (34.7 to 35 GB/s), against 400.1 µs for the 8 copies and two kernels; v12 spec B5 ("No slot, no 8 copies"); read in the code at the close: `pinned_view` borrows the records with `RawDeviceBuffer::borrowed_from_raw_parts`
since: v12
---

Replaced by [[fetched-experts-stay-on-the-card]] in v34: a fetched expert is now copied into a live slot in VRAM and stays there. Reading in place is only what happens past 24 fetches a round.

`Gpu` keeps the records of every expert placed in pinned RAM in pinned host memory and hands the kernels a device view of it, so a pinned expert is read over PCIe by the kernel itself; an expert's home with the `PINNED_HOME` bit (1 << 31) says it lives there. There is no slot, no copy before the multiply and no wait between experts, so a whole round can be one CUDA graph.

Why: the in-place read took the same time as the copies (about 405 against 400 µs a pair) and lets the graph hold every multiply; the copies were never the bottleneck, the PCIe reads are. Since v20 each chosen expert is read once a round, which cut the pinned reads.
Look again when: the experts move to another home (more VRAM, a swap between rounds - tried in v23 and undone), or the card changes.

Links: replaces [[one-expert-slot]] · see [[optimize-on-from-basalt]]
