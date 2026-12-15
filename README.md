# Local-LLM — Qwen4-35B-A3B in Rust

A from-scratch Rust inference engine and OpenAI-compatible local API for **Qwen4-35B-A3B** (4-bit NVFP4 experts, hybrid DeltaNet + sparse attention) running on an RTX 5070 Ti 16 GB under WSL2 Ubuntu 24.04.

**Current status: v28 complete** — long-context KV stays in VRAM, Tensor-Core chunk prefill, resilient multi-point prefix cache, live API + Pi integration verified.

## Quick start

```bash
# Build the release server (WSL2 Ubuntu 24.04)
cd /mnt/d/Local-LLM
source ~/.cargo/env
cargo oxide build -- --release --bin serve

# Run the API server
LOCAL_LLM_STEPS=stage_rows,attention,delta,dense,expert_tiles \
  /home/user/target/local-llm/release/serve
```

Persistent launch (survives shell exit):

```bash
cd /mnt/d/Local-LLM
setsid nohup env LOCAL_LLM_STEPS=stage_rows,attention,delta,dense,expert_tiles \
  /home/user/target/local-llm/release/serve \
  >> /home/user/serve-v28.log 2>&1 < /dev/null &
echo $! > /home/user/serve-v28.pid
```

Check health:

```bash
curl http://127.0.0.1:8000/health
# {"model":"qwen4-35b-a3b-ours","status":"healthy"}
curl http://127.0.0.1:8000/v1/models
```

## Use with Pi (Windows)

Provider config lives in `C:\Users\User\.pi\agent\models.json`:

```json
{
  "providers": {
    "local-llm": {
      "name": "Local-LLM (Qwen4-35B-A3B)",
      "baseUrl": "http://127.0.0.1:8000/v1",
      "api": "openai-completions",
      "apiKey": "local",
      "models": [{ "id": "qwen4-35b-a3b-ours", "name": "Qwen4 35B-A3B (Local RTX 5070 Ti)", "contextWindow": 1048576, "maxTokens": 32768 }]
    }
  }
}
```

Run Pi from Windows CMD/PowerShell:

```cmd
C:\Users\User\AppData\Roaming\npm\pi.cmd --provider local-llm --model qwen4-35b-a3b-ours
```

## Current tuning (v29)

| Constant | Value | Why |
|---|---|---|
| `PREFILL_CHUNK` | `3072` | fastest tested chunk with full 40-layer chunk CUDA graph (`ChunkScratch.full_graph`) |
| `CHUNK_COLUMNS` | `64` | Tensor-Core dense/expert micro batch width |
| `PREFILL_Q_COLS` / `PREFILL_ATTN_MIN_COLS` | `4` / `16` | tiled WMMA f16 prefill attention (`4x` fewer KV reads, `0` spills) |
| `VRAM_RESERVE_BYTES` | `3456 MiB` | keeps KV for 100K+ context in VRAM |
| `VRAM_KV_PAGES_PER_LAYER` | `512` | dynamic VRAM allocation, host fallback only when full |
| `CHECKPOINT_STRIDE` | `3072` | delta/PLE/DFlash ring checkpoint every chunk (`48` entries) |
| `KV_CHECKPOINT_STRIDE` / `MAX_KV_RING_BYTES` | `8192` / `4 GiB` | bounded KV snapshot ring (`8` entries max, evicted by byte cap) |
| `MAX_SESSION_CHECKPOINTS` / `MAX_SESSION_KV_BYTES` | `4` / `6 GiB` | multi-session LRU + disk persistence (`session-kv.ckpt`) |
| `MAX_KV_CHECKPOINT_TOKENS` | `65536` | session/static disk KV snapshot threshold |
| `LOCAL_LLM_PROFILE_CHUNK=1` | optional | prints per-chunk dense/ple/mix/delta/attn/moe/experts timings |

## Measured performance

| Workload | Time | Rate |
|---|---|---|
| Short 64-tok decode (v29) | `0.8 s` (`0.825 s` wall) | ~`77.6 tok/s` |
| 52,031 tokens cold prefill (v29) | `106.6 s` | `488.1 tok/s` |
| 52K-context 64-tok decode (v29) | `3.1 s` (`52,031` hit) | ~`20.6 tok/s` |
| 49.2K–104.0K prefill (`54,866` new, v29) | `192.7 s` | `284.7 tok/s` |
| 104K-context 64-tok decode (v29) | `1.8 s` (`104,031` hit) | ~`35.5 tok/s` |
| 100,524 tokens cold (v28 baseline) | `338.94 s` | `296.6 tok/s` |

- `104K` context finishes with KV in VRAM (`264 MiB` free at end, no host spill).
- `check_model ours gpu`: `84.9%` top-1 match (93 positions), `0.1962` mean KL.
- Pi static prefix `22,301` tokens hits (`LOCAL_V29_OK`, `1.6 s`), and `session-kv.ckpt` reloads across restarts.

## Repository layout

| Path | Contents |
|---|---|
| `src/` | Rust engine: CPU reference, CUDA kernels, KV cache, serve API, tool calls |
| `src/gpu/model.rs` | Model loading, layers, chunk prefill, checkpoints |
| `src/gpu/kv.rs` | Paged KV cache (VRAM + pinned host fallback) |
| `src/gpu/dense.rs` | INT8 dense Tensor-Core matmul dispatch |
| `src/answer.rs` | Sampling, decoding, prefix cache ring/session checkpoints |
| `src/bin/serve.rs` | OpenAI-compatible HTTP server |
| `docs/human/` | Thai user notes per version (`v28.md` latest, `README.md` changelog) |
| `docs/agent/` | English technical notes, memory, architecture (`v28.md` latest) |
| `PLAN.md` | Historical learning plan from 2026-12-10 (see `README.md` for current state) |
| `scripts/`, `bench/`, `answer-key/` | Speed checks, benchmarks, reference tools |

## Verification

```bash
cd /mnt/d/Local-LLM
source ~/.cargo/env
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo oxide build -- --release --bin serve
cargo oxide test --arch sm_120a -- feed_chunk_and_prefix_checkpoint_match_cold_round_prefill
```

## Limits

- All 10,240 experts cannot fit in 16 GB VRAM at 4-bit (`~17.3 GB` experts alone); current placement is `5,234` VRAM / `5,006` pinned RAM.
- KV spills to host RAM above roughly 100K–110K context with current reserve.
- Tiny-model F32 reference tests (`tiny_model_on_the_gpu_matches_the_key_layer_by_layer` and DFlash tiny host tolerances) still reflect pre-v29 FP16 KV storage vs F32 golden tolerances.

## Documentation

- [docs/human/v29.md](docs/human/v29.md) — Thai summary of v29 work and benchmarks
- [docs/agent/v29.md](docs/agent/v29.md) — English technical details (v29)
- [docs/human/v28.md](docs/human/v28.md) — Thai summary of v28 work and benchmarks
- [docs/agent/v28.md](docs/agent/v28.md) — English technical details (v28)
- [docs/human/README.md](docs/human/README.md) — all versions changelog
- [docs/agent/memory.md](docs/agent/memory.md) — agent memory index
