# Local-LLM — Qwen4-35B-A3B in Rust

A from-scratch Rust inference engine and OpenAI-compatible local API for **Qwen4-35B-A3B** (4-bit NVFP4 experts, hybrid DeltaNet + sparse attention) running on an RTX 5070 Ti 16 GB under WSL2 Ubuntu 24.04.

**Current status: v29 complete** — tiled Tensor-Core prefill attention, fused elementwise+quantize kernels, full-chunk CUDA graph, long-context KV in VRAM (104K verified), persistent disk session/static prefix cache, and live Pi API integration.

## Optimization Techniques

Every layer of the engine is tuned end-to-end across all iterations for a 16 GB RTX 5070 Ti (`sm_120a`) paired with pinned host RAM (see [docs/human/README.md](docs/human/README.md) for the full `v1`–`v29` history):

1. **Model Quantization, Placement & Prewarming**
   - **4-bit NVFP4 MoE experts** (`47.5 GB` model on disk vs `113.6 GB` BF16) with per-expert tensor scales.
   - **INT8 dense weights** quantized at open (`multiply_dense` / `dp4a` / INT8 Tensor Cores), freeing VRAM for experts and KV.
   - **Profile-guided hot expert placement & in-place PCIe reads** (`expert-use.txt` via `record_expert_use`): hot experts (`5,234`) stay in VRAM (`8,832 MiB`) while cold experts (`5,006`) stay in pinned host RAM and are read directly in-place over PCIe (`pinned-experts-are-read-in-place`) without staging copies or per-token page eviction.
   - **Startup page-cache prewarming**: advises `ngram_embedding` and drafter tables (`1.91 GB`) into OS cache at open.

2. **Speculative Decoding**
   - **DFlash 2 drafter** (5-layer model predicting 7 draft tokens verified in one 8-column `ROUND_WIDTH` pass) with lossless greedy and stochastic verification; falls back to native MTP drafter if DFlash is absent, or `--draft N` to tune width.

3. **CUDA Graphs, Pooling & Host Overlap**
   - **Decode round CUDA graphs** (`capture_round` / `feed_overlapped`): captures an entire 8-token decode/verify pass (all 40 layers + head) into a single CUDA graph, overlapping PLE row staging with GPU execution.
   - **Full-chunk prefill CUDA graph**: `ChunkScratch.full_graph` captures all 40 layers of a `PREFILL_CHUNK = 3072` chunk (`48` micro-batches of 64 columns + routed experts + post-inject) into one graph when `!run_dflash`.
   - **DeltaNet pooling & multi-block state**: window/commit state pooling (`delta_net_columns`), 128-block state updates, and concurrent CPU n-gram row staging across threads.

4. **Tensor-Core Kernels & Elementwise Fusion**
   - **Warp-per-row BF16 & INT8 dense Tensor-Core matmuls** (`dense_matmul_tiles` / `dense_matmul_pair_tiles` and split-column occupancy variants `dense_matmul_split_tiles` & `dense_matmul_pair_split_tiles`) using `mma_m16n8k32_s32_s8` on `CHUNK_COLUMNS = 64` micro-batches.
   - **WMMA FP16 MoE expert chunking** (`experts_gate_up_chunk_tiles` with `GATE_UP_TOKEN_GROUPS = 4` / 32 slots per pass at `188` regs, `experts_down_chunk_tiles` at `142` regs): batches all tokens per active expert across a 3,072-token chunk (`pick_experts_chunk`) so each pinned-RAM expert is read once per chunk instead of once per token.
   - **Fused activation + INT8 quantization**: `scaled_silu_quantize`, `swiglu_quantize`, `rms_norm_groups_quantize`, and warp-parallel `gated_rms_norm_quantize` eliminate intermediate VRAM round-trips and thousands of kernel launches per chunk.

5. **Paged FP16 KV Cache & Tiled Long-Context Attention**
   - **FP16 paged KV in VRAM** (`src/gpu/kv.rs`): dynamically allocates `256`-token pages in VRAM until `VRAM_KV_MIN_FREE_BYTES = 64 MiB` with `VRAM_RESERVE_BYTES = 3456 MiB`, fitting **104K+** context in VRAM without PCIe host spill.
   - **Split-K FlashDecoding for decode** (`attend_paged_gqa_split` with `#[launch_bounds(256, 3)]`, packed FP16 reads, `ATTN_SPLITS = 16`).
   - **Tiled Tensor-Core prefill attention**: `attend_paged_gqa_prefill_split` processes `PREFILL_Q_COLS = 4` query columns per block (`256` threads, `18,176` B smem, `0` spills) using `mma_m16n8k16_f32_f16` for both `QK^T` and `PV` over shared `16`-token KV tiles, cutting prefill KV reads 4×.

6. **Multi-Point & Disk-Persisted Prefix Caching**
   - **Live KV prefix match** (`live_lcp`): zero-copy continuation when extending the current conversation.
   - **Strided checkpoint rings**: `48` delta/PLE/DFlash checkpoints every `3,072` tokens + `8` KV-snapshot checkpoints every `8,192` tokens, bounded by `MAX_KV_RING_BYTES = 4 GiB`.
   - **Multi-session LRU + disk persistence**: keeps up to `4` distinct sessions (`MAX_SESSION_KV_BYTES = 6 GiB`) in RAM so side requests don't evict active sessions, persists `static-prefix.ckpt` (protected against shorter unrelated overwrites) plus `session-kv.ckpt` to disk across server restarts, and sends `5 s` SSE keepalives during long prefills.

## Quick start

```bash
# Build the release server (WSL2 Ubuntu 24.04)
cd /mnt/d/Local-LLM
source ~/.cargo/env
cargo oxide build --arch sm_120a -- --release --bin serve

# Run the API server
LOCAL_LLM_STEPS=stage_rows,attention,delta,dense,expert_tiles \
  /home/user/target/local-llm/release/serve
```

Persistent launch (survives shell exit):

```bash
cd /mnt/d/Local-LLM
setsid nohup env LOCAL_LLM_STEPS=stage_rows,attention,delta,dense,expert_tiles \
  /home/user/target/local-llm/release/serve \
  >> /home/user/serve-v29.log 2>&1 < /dev/null &
echo $! > /home/user/serve-v29.pid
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
| `docs/human/` | Thai user notes per version (`v29.md` latest, `README.md` changelog) |
| `docs/agent/` | English technical notes, memory, architecture (`v29.md` latest) |
| `PLAN.md` | Historical learning plan from 2026-12-10 (see `README.md` for current state) |
| `scripts/`, `bench/`, `answer-key/` | Speed checks, benchmarks, reference tools |

## Verification

```bash
cd /mnt/d/Local-LLM
source ~/.cargo/env
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo oxide build --arch sm_120a -- --release --bin serve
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
