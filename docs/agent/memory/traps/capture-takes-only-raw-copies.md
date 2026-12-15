---
name: capture-takes-only-raw-copies
description: inside a CUDA graph capture, cuda-core's safe copies (copy_from_device_async) break the graph with DriverError 901, and the default stream cannot be captured (900); use the raw memcpy_*_async calls on the model's own stream
about: src/gpu/mod.rs, src/gpu/model.rs, any work queued inside capture_round, capture_block or the draft capture
source: v12 T5 engineer, Learned: `copy_from_device_async` (cuda-core `device_buffer.rs:944`) goes through `enqueue_access`, which records a stream event; inside a capture that invalidated the graph and the next launch failed with `DriverError 901`; raw `memcpy_dtod_async` removed it ("any copy inside a captured token must be a raw memcpy"; the event record is the likely cause, not isolated); v12 T1 probe B: `begin the capture` on the default stream failed with driver error 900
since: v12
---

`copy_back`, `upload` and `read_router` use raw `memcpy_dtod_async`, `memcpy_htod_async` and `memcpy_dtoh_async`, and `Gpu::start` makes its own stream with `ctx.new_stream()`. A new copy written with cuda-core's safe call compiles and runs outside a capture, then fails the first launch of the graph, which reads as a kernel bug. The timer's marks are different: an event recorded with `CU_EVENT_RECORD_EXTERNAL` becomes a node of the graph (v19 T1).

Why: cuda-core v0.5.0 records an event on every safe copy to keep its buffers alive, and a plain event record inside a capture is not allowed.
Instead: every copy inside a capture is a raw `memcpy_*_async` on `gpu.stream`, and its buffers must outlive the graph (the state's buffers are made once and never move).
Look again when: cuda-oxide or cuda-core is updated.

Links: see [[cuda-oxide-pinned]] · see [[a-bad-kernel-read-fails-every-gpu-test]]
