# Local-LLM — Qwen4-35B-A3B in Rust

A from-scratch Rust inference engine and OpenAI-compatible local API for **Qwen4-35B-A3B** (4-bit NVFP4 experts, hybrid DeltaNet + sparse attention) running on an RTX 5070 Ti 16 GB under WSL2 Ubuntu 24.04.

**Current status: v29 complete** — tiled Tensor-Core prefill attention, fused elementwise+quantize kernels, full-chunk CUDA graph, long-context KV in VRAM (104K verified), persistent disk session/static prefix cache, and live Pi API integration.

## Optimization Techniques

Every layer of the engine is tuned end-to-end across `v1`–`v29`—from disk and OS page cache, across pinned host RAM and PCIe DMA, down to GPU VRAM, shared memory, and registers—for a 16 GB RTX 5070 Ti (`sm_120a`) paired with host memory:

```text
[Disk NVMe safetensors (47.5 GB NVFP4)]
   ├─ mmap + Advice::Random (sparse embed_tokens, 128 n-gram shards, DFlash codebooks)
   ├─ 8 MiB read_through prewarm (~1.91 GB scales & codebooks pinned in OS page cache)
   └─ WeightSet::forget() per layer (madvise DONTNEED + posix_fadvise DONTNEED -> zero buff/cache bloat)
          │
          ├──▶ [Pinned Host RAM: PinnedHostBuffer]
          │       ├─ 5,006 cold experts (8,447 MiB) ── pinned_view zero-copy PCIe read ──┐
          │       ├─ Host KvSlab fallback (above ~104K context)                            │
          │       └─ Prefix caches: 48-slot ring, 4 GiB KV ring, 4-session 6 GiB LRU      │
          │          + Disk ckpts (~/.cache/local-llm/static-prefix.ckpt & session-kv.ckpt)│
          ▼                                                                                ▼
[GPU VRAM (16,303 MiB RTX 5070 Ti)] ◀─────────── Zero-Copy PCIe / Async HtoD ────────────┘
   ├─ At-load INT8 dense weights (Int8Rows, ~2× smaller vs 4.63 GB BF16) + 5,234 hot experts (8,832 MiB)
   ├─ PagedAttentionLayer (FP16 256-tok pages in VRAM up to 104K+; 896 GB/s)
   ├─ DeltaNet window/commit buffers (no 2 MB/col snapshot copies) + 40-layer CUDA graphs
   └─ Shared Memory & Registers: 16-tok KV_SH tiles, WMMA INT8/FP16 Tensor Cores, fused quantize, 0 spills
```

### 1. Disk, `mmap` & OS Page-Cache Movement
- **Zero-OOM streaming load (`madvise` + `posix_fadvise`)**: safetensors files are `mmap`-opened ([src/weights.rs](file:///D:/Local-LLM/src/weights.rs)); right after each layer finishes placing dense matrices and experts into VRAM or pinned RAM, `WeightSet::forget()` calls `madvise(DontNeed)` + `posix_fadvise(POSIX_FADV_DONTNEED)` ([src/gpu/mod.rs](file:///D:/Local-LLM/src/gpu/mod.rs)), preventing a `47.5 GB` open from filling Linux `buff/cache` and OOM-killing WSL2.
- **Startup sequential prewarming (`read_through`, `~1.91 GB`)**: `read_warm_tables` sequentially reads `embed_tokens`, `ple_embedding.ngram_embedding.shard_*.row_scales`, and DFlash `PREDECESSOR`/`SUCCESSOR` codebooks in `8 MiB` (`READ_CHUNK_BYTES`) chunks at open so page faults never stall token generation.
- **Read-ahead suppression (`Advice::Random`)**: `advise_random_reads` disables kernel read-ahead on giant sparse-lookup tables (`embed_tokens`, `128` n-gram shards, DFlash codebooks) so per-token row lookups don't pull cold neighbors into RAM (avoiding the `7 ms → 14 ms` per-row `madvise` regression).
- **Parallel CPU n-gram decoding (`stage_rows`)**: PLE n-gram rows (`F8_E4M3` + F32 `row_scales` via `quantize_fp8_rows`) for up to `8` tokens per round are decoded concurrently across CPU threads with `rayon` (`ple_rows_of_round`).

### 2. Weight Compression, Layout Packing & Tiered Placement
- **4-bit NVFP4 MoE experts (`47.5 GB` vs `113.6 GB` BF16)**: two `E2M1` codes/byte + one `F8_E4M3` scale per `16` weights + per-expert F32 tensor scale ([src/formats.rs](file:///D:/Local-LLM/src/formats.rs)), quantized offline in parallel across 12 CPU cores (`quantize`).
- **At-load INT8 dense quantization (`Int8Rows`)**: dense 2D BF16 matrices (`>=256`-col non-embedding/non-vision/non-indexer weights + `lm_head` + DFlash layers) quantize on load to `i8` + one `f32` scale/row (`max_abs / 127`), roughly halving dense VRAM vs `4.63 GB` BF16, halving memory traffic, freeing ~`2 GB` VRAM for experts/KV, and improving `check_model` accuracy (`79.6% → 84.9%`).
- **Profile-guided hot/cold expert placement & contiguous packing**: `record_expert_use` profiles 24 English/Thai prompts into `expert-use.txt`; at open (`place_by_budget`), each expert packs `gate_up` codes/scales and `down` codes/scales side-by-side into contiguous `u32` records. The `5,234` hottest experts across all `40` layers pack into VRAM (`8,832 MiB`) up to `VRAM_RESERVE_BYTES = 3456 MiB`, while the `5,006` cold experts pack into page-locked `PinnedHostBuffer` (`8,447 MiB`) indexed by a GPU-resident `homes` table.

### 3. Zero-Copy PCIe Access, Activation Compression & Chunk Batching
- **In-place PCIe zero-copy reads (`pinned_view`)**: cold experts in `PinnedHostBuffer` are mapped directly into CUDA virtual memory (`RawDeviceBuffer::borrowed_from_raw_parts`); kernels read host weights directly over PCIe without staging copies or host eviction.
- **Optional dynamic swap & CPU-expert paths (`LOCAL_LLM_STEPS`)**: background second-stream VRAM/RAM expert swapping ([src/gpu/swaps.rs](file:///D:/Local-LLM/src/gpu/swaps.rs): decay `0.85`, margin `1.5`, up to `96` swaps/round) and a `PinnedHostBuffer` mailbox `AVX-512 VNNI` CPU expert worker pool ([src/gpu/host_experts.rs](file:///D:/Local-LLM/src/gpu/host_experts.rs)) remain selectable via `LOCAL_LLM_STEPS` flags, gated off by default after chunked Tensor Cores won.
- **100% GPU-resident forward pass**: routing (`pick_experts` / `pick_experts_chunk`), `homes` resolution, and all `40` layers + `lm_head` execute on GPU with zero intermediate CPU round-trips; only final scores/token IDs return to host.
- **Chunked expert batching (`PREFILL_CHUNK = 3072`)**: `pick_experts_chunk` groups all active tokens per expert across a `3,072`-token chunk in global `token_slots`/`token_weights` scratch (bypassing the `48 KB` static SMEM cap), streaming each cold PCIe expert **once per chunk** instead of once per token (`20,150 MB → 10,852 MB` even per decode round).
- **INT8 activation quantization**: hidden activations are quantized to INT8 per `32`-element block (`max_abs / 127`) before dense Tensor-Core matmuls (`2×` fewer activation bytes moved).

### 4. CUDA Graphs, Host–GPU Overlap & Kernel Fusion
- **Decode round graphs & head/tail PLE overlap (`feed_overlapped`)**: each round width (`1..8`) is captured once into a `TokenGraph`. Pre-PLE GPU layers run in the captured head graph while CPU threads decode PLE n-gram rows concurrently (`stage_ple_rows`), overlapping CPU table reads with GPU execution before launching the tail graph.
- **Full 40-layer chunk prefill CUDA graph (`ChunkScratch.full_graph`)**: captures all `40` layers of a `PREFILL_CHUNK = 3072` chunk (`48` micro-batches of `CHUNK_COLUMNS = 64` + routed experts + post-inject) into one graph launch when `!run_dflash`.
- **Zero-copy rollback DeltaNet window/commit (`delta_net_columns`, `128` blocks)**: during speculative verification, DeltaNet evaluates draft columns in window buffers without overwriting persistent recurrent `delta_memory`, avoiding ~`2 MB/col` state copies per round; only accepted leading tokens commit state (`keep(count)`), paired with lightweight conv/PLE/recent-ID rollbacks.
- **Fused norm/activation + INT8 quantize kernels**: `scaled_silu_quantize`, `swiglu_quantize`, `rms_norm_groups_quantize`, and warp-parallel `gated_rms_norm_quantize` quantize outputs in-register (`0` spills), eliminating intermediate VRAM round-trips and thousands of launches per chunk.

### 5. Tensor-Core Compute & Tiled Paged Attention (`PagedAttentionLayer`)
- **INT8 Tensor-Core dense & WMMA FP16 MoE**: `>=256`-col dense projections run split-column occupancy `mma_m16n8k32_s32_s8` kernels (`dense_matmul_split_tiles`, `dense_matmul_pair_split_tiles`) and register-resident `int8_matvec` (2 rows/warp, fused 7-col draft `lm_head`). MoE `experts_gate_up_chunk_tiles` (`GATE_UP_TOKEN_GROUPS = 4`, `32` slots/pass, `188` regs) and `experts_down_chunk_tiles` (`142` regs) unpack NVFP4 weights to FP16 fragments directly in registers.
- **FP16 Paged KV cache in VRAM + seamless pinned-host fallback ([src/gpu/kv.rs](file:///D:/Local-LLM/src/gpu/kv.rs))**: `256`-token pages (`KV_PAGE_TOKENS = 256`, up to `512` pages/layer) allocate dynamically in VRAM (`KvSlab::Vram`) while free VRAM stays above `VRAM_KV_MIN_FREE_BYTES = 64 MiB` (`VRAM_RESERVE_BYTES = 3456 MiB`), keeping **104K+** context at `896 GB/s` VRAM bandwidth and spilling individual overflow pages to `KvSlab::Host` pinned RAM only when full.
- **Split-K FlashDecoding & Tiled Tensor-Core prefill attention**: decode (`attend_paged_gqa_split`) uses packed FP16 loads across `ATTN_SPLITS = 16` (`#[launch_bounds(256, 3)]`, `80` regs, `16.6 KB` smem) + `attend_paged_gqa_reduce`; prefill (`columns >= 16`, `attend_paged_gqa_prefill_split`) tiles `PREFILL_Q_COLS = 4` query columns against shared `16`-token `KV_SH` tiles in smem (`18,176` B, `179` regs, `0` spills) using `mma_m16n8k16_f32_f16` for both `QK^T` and `PV` with per-column causal masking (`ROW_LIMIT`), cutting prefill KV reads **4×**.

### 6. Speculative Decoding (DFlash 2 + MTP Fallback)
- **DFlash 2 block drafter**: 5-layer auxiliary model (`790 MB`, `DFLASH_WINDOW = 2048`) taps hidden states from layers `20, 24, 28, 32, 36`, predicts **7 draft tokens** in parallel (`ROUND_WIDTH = 8`), scores rank-`256` token paths via `top_k = 16` `PREDECESSOR`/`SUCCESSOR` codebooks (`selector::select`), and verifies all `8` tokens in one captured round (~`98%` acceptance on structured output; falls back to native `mtp.layers.0` 1-token drafter or `--draft N`).

### 7. Multi-Tier Prefix Caching, Checkpoint Rings, Disk Persistence & Serving
- **Live LCP continuation (`live_lcp`)**: matches incoming prompt tokens against the GPU's live conversation state via `common_prefix_len` so extending turns reuse resident VRAM KV and DeltaNet state with zero copies.
- **Dual strided checkpoint rings ([src/answer.rs](file:///D:/Local-LLM/src/answer.rs))**:
  - **Lightweight state ring (`48` slots, `CHECKPOINT_STRIDE = 3072`)**: stores only DeltaNet/PLE/DFlash state (`save_kv = false`, zero KV movement) whenever GPU KV remains valid.
  - **Bounded KV-snapshot ring (`8` slots, `KV_CHECKPOINT_STRIDE = 8192`, `MAX_KV_RING_BYTES = 4 GiB`)**: `push_kv_ring_bounded` evicts oldest snapshots by total host RAM byte budget and lets edited/branched prompts jump near the divergence point without full re-prefill.
- **Multi-session LRU & protected disk persistence**: keeps up to `4` distinct conversation KV checkpoints (`MAX_SESSION_KV_BYTES = 6 GiB`) so side requests/subagents don't evict active chats; protects `~/.cache/local-llm/static-prefix.ckpt` (`static_prefix_len` detected automatically by [src/tool_calls.rs](file:///D:/Local-LLM/src/tool_calls.rs) + `should_save_static` overwrite guard); persists `session-kv.ckpt` (`<= 65,536` tokens) across restarts.
- **Low-overhead API serving & diagnostics**: OpenAI-compatible Axum server ([src/bin/serve.rs](file:///D:/Local-LLM/src/bin/serve.rs)) with `Qwen4StreamParser` (`<think>` + `<tool_call>`), tool-result normalization, `5 s` SSE keepalives during long prefills, instant client-disconnect abort (`Progress`), `64 MiB` body cap + security headers, plus in-graph CUDA-event profiling (`profile`, `LOCAL_LLM_PROFILE_CHUNK=1`) without triggering `nsys`/`ncu` Windows BSODs.

### How It Evolved (`v1`–`v29`)

| Era | Versions | Key Breakthroughs | Impact |
|---|---|---|---|
| **Foundation & Quantize** | `v1`–`v4` | Rust safetensors loader (`mmap`), 12-core NVFP4 (`47.5 GB` vs `113.6 GB`), CPU baseline + Python golden keys | `0.1%` original parity, `79.6%` top-1 4-bit |
| **GPU Bring-Up** | `v5`–`v10` | Port to RTX 5070 Ti (`sm_120a`), `generate` & `serve`, fixed VRAM/pinned-RAM placement, warp matvec, zero host round-trips + `Advice::Random` | `12.4 s → ~100 ms/tok` |
| **Kernels & Placement** | `v11`–`v15` | Custom shape kernels, CUDA graphs + `pinned_view`, `Int8Rows` dense (`4.63 GB → ~2.3 GB` VRAM), `expert-use.txt` hot placement (`95.6%` hit), 128-blk DeltaNet | `~100 ms → 9.33 ms/tok`, `84.9%` top-1 |
| **Speculative & Batching** | `v16`–`v24` | 8-col rounds, MTP & DFlash 2 (7 drafts/round), CUDA-event profiler, per-chunk PCIe expert reuse (`-46%` PCIe bytes), 2-row INT8 warp + fused `lm_head`, `1.91 GB` table prewarm | `7.68 ms/tok` (~`130 tok/s`), `98%` accept |
| **Long Context & Serving** | `v25`–`v29` | `--draft N`, parallel `stage_rows` + PLE overlap, DeltaNet window/commit, INT8/FP16 Tensor Cores, KV in VRAM (`104K+`), 4-col tiled prefill attn (`4×` less KV traffic), fused quantize, chunk CUDA graph, bounded rings + 4-session LRU + disk `session-kv.ckpt` | `488 tok/s` cold prefill, `285 tok/s` at `49K–104K`, `104K` cached decode `1.8 s` |

See [docs/human/README.md](docs/human/README.md) for every individual version note (`v1`–`v29`).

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
- Prefix reuse uses multi-point LCP matching over live state, strided checkpoint rings, and a 4-session LRU rather than a zero-copy page-sharing RadixAttention tree; restoring a non-live KV checkpoint copies its saved pages back into `PagedAttentionLayer`.
- Tiny-model F32 reference tests (`tiny_model_on_the_gpu_matches_the_key_layer_by_layer` and DFlash tiny host tolerances) still reflect pre-v29 FP16 KV storage vs F32 golden tolerances.

## Documentation

- [docs/human/v29.md](docs/human/v29.md) — Thai summary of v29 work and benchmarks
- [docs/agent/v29.md](docs/agent/v29.md) — English technical details (v29)
- [docs/human/v28.md](docs/human/v28.md) — Thai summary of v28 work and benchmarks
- [docs/agent/v28.md](docs/agent/v28.md) — English technical details (v28)
- [docs/human/README.md](docs/human/README.md) — all versions changelog
- [docs/agent/memory.md](docs/agent/memory.md) — agent memory index
