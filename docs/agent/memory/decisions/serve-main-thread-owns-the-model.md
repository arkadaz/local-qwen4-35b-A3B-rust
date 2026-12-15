---
name: serve-main-thread-owns-the-model
description: in serve the main thread owns the model and runs one job at a time, axum runs on a spawned thread with its own tokio runtime, and the main thread joins that thread so a dead server ends the process (exit 101)
about: src/bin/serve.rs
source: v7 spec Decisions, planner (the GPU context and the model stay on one thread; requests reach it through a `std::sync::mpsc` queue and each gets its own `tokio::sync::mpsc` channel for `Piece` and `Done` events); v7 review, medium finding: the first build dropped the server thread's handle, so a panic there left `main` waiting for a job for ever; v7 fix: `server.join().expect("the server thread stopped")`, proved by an injected panic at the recheck (exit 101, `the server thread stopped`); read in the code at the v10 to v24 close: `main` opens the model before it spawns the server thread
since: v7
---

`main` of `serve` binds the port, opens the model, spawns the thread that runs axum, then takes jobs from the queue in order and runs `answer` on each. The server thread holds the queue's sender, so when it dies the queue closes and the job loop ends. `main` then joins the thread and panics with `the server thread stopped`, so a broken server stops the process instead of leaving it up and silent.

Why: the model and the GPU are not shared between threads; one run at a time is the whole concurrency of this server. Without the join, a dead server thread left the process alive and nothing answering on the port.
Look again when: more than one run at a time is wanted, or the model must be reloaded without ending the process.

Links: see [[serve-takes-the-recommended-answers]] · see [[gpu-multiplies-with-fma]]
