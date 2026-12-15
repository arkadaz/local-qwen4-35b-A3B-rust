# Local-LLM — Qwen4-35B-A3B in Rust

A from-scratch Rust inference engine and OpenAI-compatible local API for **Qwen4-35B-A3B** (4-bit NVFP4 experts, hybrid DeltaNet + sparse attention) running on an RTX 5070 Ti 16 GB under WSL2 Ubuntu 24.04.

**Current status: v29 complete** — tiled Tensor-Core prefill attention, fused elementwise+quantize kernels, full-chunk CUDA graph, long-context KV in VRAM (104K verified), persistent disk session/static prefix cache, and live Pi API integration.

## Optimization Techniques

Every layer of the engine is tuned end-to-end across all iterations—from disk and OS page cache, across pinned host RAM and PCIe DMA, down to GPU VRAM, shared memory, and registers—for a 16 GB RTX 5070 Ti (`sm_120a`) paired with host memory (see [docs/human/README.md](docs/human/README.md) for the full `v1`–`v29` history):

1. **Disk, `mmap` & OS Page-Cache Management**
   - **Zero-OOM streaming load (`madvise` + `posix_fadvise`)**: safetensors shards are `mmap`-opened (`src/weights.rs`), and as each layer's matrices and experts are placed into VRAM or pinned RAM, `WeightSet::forget()` immediately calls `madvise(DontNeed)` and `posix_fadvise(POSIX_FADV_DONTNEED)` (`src/gpu/mod.rs`) so loading a `47.5 GB` model never bloats `buff/cache` or triggers WSL2 OOM.
   - **Startup sequential prewarming (`read_through`, `~1.91 GB`)**: `read_warm_tables` sequentially reads `embed_tokens`, all `ple_embedding.ngram_embedding.shard_*.row_scales` tables, and DFlash's `PREDECESSOR`/`SUCCESSOR` codebooks in `8 MiB` (`READ_CHUNK_BYTES`) chunks at startup so OS page faults don't stall generation tokens.
   - **Read-ahead suppression (`Advice::Random`)**: `advise_random_reads` disables kernel read-ahead on giant sparse-lookup tables (`embed_tokens`, `128` n-gram shards, and DFlash codebooks) so per-token lookups don't waste host RAM pulling neighboring cold rows (avoids the `7 ms → 14 ms` regression seen with per-row `madvise`).

2. **Weight Compression, Layout Packing & Tiered Placement (Disk → Pinned RAM → VRAM)**
   - **4-bit NVFP4 MoE experts (`47.5 GB` vs `113.6 GB` BF16)**: two `E2M1` codes packed per byte + one `F8_E4M3` block scale per `16` weights + per-expert F32 tensor scale (`src/formats.rs`), plus `F8_E4M3` row-quantized n-gram tables (`quantize_fp8_rows`).
   - **At-load INT8 dense quantization (`Int8Rows`)**: dense 2D BF16 projections (`>=256`-col non-embedding/non-vision/non-indexer matrices + `lm_head` + DFlash layers) quantize at open to `i8` + one `f32` scale/row (`max_abs / 127`), roughly halving dense VRAM footprint (from `4.63 GB` BF16), cutting memory traffic `2×`, and freeing ~`2 GB` VRAM for hot experts and KV cache.
   - **Profile-guided hot/cold expert placement & contiguous packing**: `record_expert_use` profiles 24 English/Thai prompts into `expert-use.txt`; at open (`place_by_budget`), each expert's `gate_up` codes/scales and `down` codes/scales are packed side-by-side into contiguous `u32` records. The `5,234` hottest experts stay in VRAM (`8,832 MiB`) up to `VRAM_RESERVE_BYTES = 3456 MiB`, while the `5,006` cold experts pack into page-locked `PinnedHostBuffer` (`8,447 MiB`) indexed by a GPU-resident `homes` table.

3. **Zero-Copy PCIe Access, Activation Compression & Chunk Bandwidth Amortization**
   - **In-place PCIe zero-copy reads (`pinned_view`)**: cold experts in `PinnedHostBuffer` are mapped directly into CUDA's virtual address space (`RawDeviceBuffer::borrowed_from_raw_parts`); kernels read host experts directly over PCIe without intermediate `HtoD` staging buffers or per-token eviction. (Runtime hot-expert `swaps` across a second stream in `src/gpu/swaps.rs` and `AVX-512 VNNI` `cpu_experts` in `src/gpu/host_experts.rs` remain compiled behind `LOCAL_LLM_STEPS` flags, gated off by default after chunked Tensor Cores won.)
   - **100% GPU-resident forward pass**: routing (`pick_experts` / `pick_experts_chunk`), `homes` resolution, and all `40` layers + `lm_head` run on GPU with zero intermediate CPU round-trips; only final top logits / chosen token IDs cross back to host.
   - **Chunked expert batching (`PREFILL_CHUNK = 3072`)**: `pick_experts_chunk` groups all active tokens per expert across a 3,072-token chunk in global `token_slots`/`token_weights` scratch (bypassing the 48 KB static SMEM cap), so each cold pinned-RAM expert crosses PCIe **once per 3K chunk** instead of once per token.
   - **INT8 activation quantization & parallel CPU row staging**: activations are quantized to INT8 per 32-element block before dense Tensor-Core matmuls (`2×` fewer activation bytes moved), while `stage_rows` decodes up to 8 FP8 PLE n-gram rows concurrently across CPU threads with `rayon`.

4. **CUDA Graphs, Host–GPU Overlap & Kernel Fusion**
   - **Decode round CUDA graphs & head/tail PLE overlap (`feed_overlapped`)**: each active round width (`1..8`) is captured once into a `TokenGraph`. Pre-PLE GPU layers run in the captured head graph while CPU threads decode n-gram PLE rows in parallel (`stage_ple_rows`), overlapping disk/host row work with GPU compute before launching the tail graph.
   - **Full-chunk prefill CUDA graph (`ChunkScratch.full_graph`)**: captures all `40` layers of a `PREFILL_CHUNK = 3072` chunk (`48` micro-batches of `CHUNK_COLUMNS = 64` + routed experts + post-inject) into a single graph launch when `!run_dflash`.
   - **Zero-copy rollback DeltaNet window/commit (`delta_net_columns`, `128` blocks)**: during speculative checks, DeltaNet evaluates draft columns in window buffers without overwriting persistent recurrent state (`delta_memory`), avoiding copying ~`2 MB/col` state buffers on every draft round; only accepted leading tokens commit state via `keep(count)`, paired with fast rollbacks for conv/PLE/recent IDs.
   - **Fused activation/norm + INT8 quantize kernels**: `scaled_silu_quantize`, `swiglu_quantize`, `rms_norm_groups_quantize`, and warp-parallel `gated_rms_norm_quantize` quantize outputs in-register (`0` spills), eliminating intermediate VRAM round-trips and thousands of kernel launches per chunk.

5. **Tensor-Core Compute & Tiled Paged Attention (`PagedAttentionLayer`)**
   - **Warp-per-row / Tensor-Core INT8 dense & WMMA FP16 MoE**: dense projections (`>=256` cols) run split-column occupancy `mma_m16n8k32_s32_s8` kernels (`dense_matmul_split_tiles`, `dense_matmul_pair_split_tiles`) and register-resident `int8_matvec` (2 rows/warp) with fused 7-column draft `lm_head`. MoE `experts_gate_up_chunk_tiles` (`GATE_UP_TOKEN_GROUPS = 4`, 32 slots/pass, `188` regs) and `experts_down_chunk_tiles` (`142` regs) convert NVFP4 weights to FP16 fragments in-register without global temp expansion.
   - **FP16 Paged KV cache in VRAM + seamless pinned-host fallback (`src/gpu/kv.rs`)**: `256`-token pages (`KV_PAGE_TOKENS = 256`, up to `512` pages/layer) allocate dynamically in VRAM (`KvSlab::Vram`) while free VRAM stays above `VRAM_KV_MIN_FREE_BYTES = 64 MiB` (`VRAM_RESERVE_BYTES = 3456 MiB`), keeping **104K+** context at VRAM bandwidth (`896 GB/s`) and falling back cleanly to page-locked `KvSlab::Host` slabs over PCIe only when full.
   - **Split-K FlashDecoding & Tiled Tensor-Core prefill attention**: decode (`attend_paged_gqa_split`) uses packed FP16 loads across `ATTN_SPLITS = 16` (`#[launch_bounds(256, 3)]`, `80` regs, `16.6 KB` smem) + `attend_paged_gqa_reduce`; prefill (`columns >= 16`, `attend_paged_gqa_prefill_split`) tiles `PREFILL_Q_COLS = 4` query columns against shared `16`-token `KV_SH` tiles in smem (`18,176` B, `179` regs, `0` spills) using `mma_m16n8k16_f32_f16` for both `QK^T` and `PV` with per-column causal masking (`ROW_LIMIT`), cutting KV memory traffic **4×**.

6. **Speculative Decoding (DFlash 2 + MTP Fallback)**
   - **DFlash 2 block drafter**: 5-layer auxiliary model (`790 MB`, `DFLASH_WINDOW = 2048`) taps hidden states from layers `20, 24, 28, 32, 36`, predicts **7 draft tokens** per round (`ROUND_WIDTH = 8`), scores rank-`256` token paths via `top_k = 16` `PREDECESSOR`/`SUCCESSOR` codebooks (`selector::select`), and verifies all 8 tokens in one captured graph round (~`98%` acceptance on structured/counting decode; falls back to native `mtp.layers.0` 1-token drafter or `--draft N`).

7. **Multi-Tier Prefix Caching, Checkpoint Rings & Disk Persistence**
   - **Live LCP continuation (`live_lcp`)**: detects Longest-Common-Prefix matches against tokens already live on GPU so extending turns reuse resident VRAM KV and recurrent state with zero copies.
   - **Dual strided checkpoint rings (`src/answer.rs`)**:
     - `48`-entry lightweight state ring every `3,072` tokens (`CHECKPOINT_STRIDE`) storing only DeltaNet/PLE/DFlash state (`save_kv = false`, zero host KV movement) when KV stays live on GPU.
     - `8`-entry KV-snapshot ring every `8,192` tokens (`KV_CHECKPOINT_STRIDE`) bounded by `MAX_KV_RING_BYTES = 4 GiB` (`push_kv_ring_bounded`, evicting oldest entries on total byte budget) so edited/branched prompts jump to the closest prior snapshot without full re-prefill.
   - **4-session LRU, protected static prefix & disk persistence**: retains up to `4` distinct conversation KV checkpoints in RAM (`MAX_SESSION_KV_BYTES = 6 GiB`) so side requests/subagents don't evict active sessions, protects `~/.cache/local-llm/static-prefix.ckpt` (`should_save_static` guards against shorter unrelated overwrites), persists `session-kv.ckpt` (`<= 65,536` tokens) across server restarts (`LOCAL_LLM_SESSION_CACHE`), and sends `5 s` SSE keepalives during long prefills.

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
