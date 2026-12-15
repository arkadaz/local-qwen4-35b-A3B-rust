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
- **Zero-OOM streaming load (`madvise` + `posix_fadvise`)**
  - *Why*: Opening `47.5 GB` of `mmap`ped safetensors fills the Linux OS page cache (`buff/cache`), which previously crashed WSL2 around `~42 GB`.
  - *How*: As each layer finishes placing weights into VRAM or pinned RAM, `WeightSet::forget()` immediately calls `madvise(DontNeed)` + `posix_fadvise(POSIX_FADV_DONTNEED)` ([src/weights.rs](file:///D:/Local-LLM/src/weights.rs), [src/gpu/mod.rs](file:///D:/Local-LLM/src/gpu/mod.rs)).
  - *Measured*: Peak `buff/cache` stays at **`7,432–7,680 MB`** under full `generate`/`speed-check` runs (well below the `20,000 MB` safety limit).
- **Startup sequential prewarming (`read_through`, `~1.91 GB`)**
  - *Why*: Random-advised lookup tables stalled CPU staging and draft selection on cold OS page faults (`W = host: stage + selector` took `11.98 ms/round`).
  - *How*: `read_warm_tables` sequentially streams `embed_tokens` (`1.02 GB`), all `128` `ple_embedding.ngram_embedding.shard_*.row_scales` (`0.64 GB`), and DFlash's `PREDECESSOR`/`SUCCESSOR` codebooks (`0.25 GB`, `1,911,412,736 B` total) in `8 MiB` (`READ_CHUNK_BYTES`) chunks at open.
  - *Measured*: `host: stage` dropped **`8.49 → 6.98 ms`**, `host: selector` dropped **`3.46 → 1.29 ms`**, combined `W` fell **`11.98 → 8.34 ms/round (-30%)`**, and decode improved **`8.03 → 7.72 ms/tok (+3.9%)`**.
- **Read-ahead suppression (`Advice::Random`) & parallel CPU row decoding (`stage_rows`)**
  - *Why*: Kernel read-ahead on giant sparse tables wastes RAM pulling cold adjacent rows (`20.5 GB` n-gram shards), while issuing explicit per-row `madvise` (~`270` calls/round) cost more syscall overhead than disk wait.
  - *How*: `advise_random_reads` sets `Advice::Random` on `embed_tokens`, `128` n-gram shards, and codebooks; `ple_rows_of_round` decodes up to `8` `F8_E4M3` n-gram rows in parallel with `rayon`.
  - *Measured*: Keeping `Advice::Random` avoids OS bloat while rejecting per-row `madvise` (which regressed `host: stage` **`7 → 14 ms`** and `W` to **`15.33 ms`**).

### 2. Weight Compression, Layout Packing & Tiered Placement
- **4-bit NVFP4 MoE experts & FP8 n-gram tables**
  - *Why*: The `113.6 GB` BF16 checkpoint cannot fit in 16 GB VRAM + host working memory.
  - *How*: [src/formats.rs](file:///D:/Local-LLM/src/formats.rs) packs two `E2M1` codes/byte + one `F8_E4M3` scale per `16` weights + per-expert F32 scale (`quantize` across 12 CPU cores); n-gram tables pack as `F8_E4M3` + per-row `f32` scales (`quantize_fp8_rows`).
  - *Measured*: Model footprint shrinks **`113.6 GB → 47.5 GB`** (`46,343,419,384` data bytes in 33 files); `compare_radixark` error `0.094` vs RadixArk's `0.085–0.089`.
- **At-load INT8 dense quantization (`Int8Rows`)**
  - *Why*: Before `v13`, `634` dense BF16 matmuls read `3.6 GB` per token at only `~362 GB/s` (out of `896 GB/s` peak), eating half of decode time and `4.63 GB` VRAM.
  - *How*: Dense 2D projections (`>=256`-col non-embedding/non-vision/non-indexer matrices + `lm_head` + DFlash layers) quantize at open to `i8` + per-row `f32` scale (`max_abs / 127`).
  - *Measured*: Vectorized INT8 matvec cut 634 dense launches **`6.540 → 3.638 ms`** (note: scalar loads regressed to `7.020 ms`), halved dense VRAM/traffic, freed VRAM for 5 more expert layers (in v13), cut decode **`18–20 → 13.7 ms/tok`**, and improved `check_model` parity **`79.6% → 84.9%`** top-1 (`0.1976 → 0.1772` mean KL).
- **Fixed VRAM/pinned-RAM split + profile-guided hot placement (`expert-use.txt`)**
  - *Why*: Early disk streaming + cache flushing took **`12.4 s/tok`** (`v8`), and layer-order VRAM placement kept cold experts in VRAM while active experts spilled over PCIe.
  - *How*: `record_expert_use` counts expert picks over 24 English/Thai prompts; `place_by_budget` packs each expert's `gate_up` + `down` codes/scales contiguously as `u32` records—the `5,234` hottest experts into **`8,832 MiB` VRAM** (up to `VRAM_RESERVE_BYTES = 3456 MiB`) and `5,006` cold experts into page-locked `PinnedHostBuffer` (**`8,447 MiB`**), indexed via GPU `homes`.
  - *Measured*: Pinning once at open cut latency **`12.4 s → 0.94 s/tok` (`13×`)** (`v8`); profile-guided ordering achieved **`95.6%`** held-out expert picks in VRAM (`v14`), cutting decode **`13.7–14 → 10 ms/tok`**.

### 3. Zero-Copy PCIe Access, Activation Compression & Chunk Batching
- **In-place PCIe zero-copy reads (`pinned_view`) & 100% GPU-resident pass**
  - *Why*: Intermediate GPU↔CPU state copies (`v10`: `447 ms`) and staging `HtoD` buffers wasted latency and PCIe bandwidth.
  - *How*: `RawDeviceBuffer::borrowed_from_raw_parts` maps `PinnedHostBuffer` directly into CUDA VA for in-place kernel reads; routing (`pick_experts`), `homes` resolution, and all `40` layers + `lm_head` stay on GPU (only final scores/IDs return). *(Runtime `swaps` in [src/gpu/swaps.rs](file:///D:/Local-LLM/src/gpu/swaps.rs) and `AVX-512 VNNI` `cpu_experts` in [src/gpu/host_experts.rs](file:///D:/Local-LLM/src/gpu/host_experts.rs) remain gated off via `LOCAL_LLM_STEPS` after chunked Tensor Cores outperformed them.)*
  - *Measured*: Zero host round-trips cut **`447 → ~100 ms/tok`** (`v10`); custom kernels + `pinned_view` + CUDA graphs cut **`~100 → 18–20 ms/tok`** (`v11`–`v12`).
- **Round/chunk expert batching (`PREFILL_CHUNK = 3072`) & INT8 activation quantization**
  - *Why*: Processing experts token-by-token pulled the same cold PCIe experts repeatedly (`20,150.7 MB` PCIe reads per counting answer in `v19`, eating `39.11 ms` / `38.2%` of round time), and `48 KB` static SMEM blocked chunk-wide sorting.
  - *How*: Decode rounds (`v20`) and `pick_experts_chunk` (`v28`) batch active tokens per expert in global `token_slots`/`token_weights` scratch so each pinned expert crosses PCIe **once per round/chunk**; dense inputs quantize to INT8 per `32`-element block (`2×` smaller activation reads).
  - *Measured*: Decode PCIe traffic dropped **`20,150.7 → 10,852.2 MB (-46%)`** and decode sped up **`11.06 → 9.81 ms/tok (-11.3%)`** (`v20`).

### 4. CUDA Graphs, Host–GPU Overlap & Kernel Fusion
- **CUDA graph capture & PLE head/tail overlap (`feed_overlapped`, `ChunkScratch.full_graph`)**
  - *Why*: Launching `2,528` kernels/token (`v10`) stalled the GPU on CPU launch overhead, and `serve` / `generate` waited serially on host PLE lookups.
  - *How*: Each decode width (`1..8`) is captured into a `TokenGraph` with a pre-PLE head graph + concurrent CPU `stage_ple_rows` + tail graph; `ChunkScratch.full_graph` (`v29`) captures all `40` layers (`48` `CHUNK_COLUMNS = 64` micro-batches) of a `3,072`-token prefill chunk into a single graph launch when `!run_dflash`.
  - *Measured*: Kernel/graph consolidation cut launches **`2,528 → 1,329`** (`v11`, `~100 → 30–32 ms`) then 1 graph (`v12`, `→ 18–20 ms`); in `v29`, chunk graph + fusions + tiled attention sped 52K prefill **`428.7 → 488.1 tok/s`** and 49K–104K prefill **`222.9 → 284.7 tok/s`**.
- **DeltaNet 128-block state & zero-copy rollback window/commit (`delta_net_columns`)**
  - *Why*: Earlier DeltaNet launched sparse blocks (`51.44 µs/step`) and copied `~2 MB/col` state buffers on every speculative draft round.
  - *How*: Scaled DeltaNet state kernels to `128` blocks (`v15`) and evaluated draft columns in temporary window buffers (`v26`), committing persistent state only for accepted tokens via `keep(count)`.
  - *Measured*: Step time fell **`51.44 → 14.66 µs`** (`-71.5%`) and `speed-check` improved **`10.00 → 9.33 ms/tok`** (`v15`).
- **Fused norm/activation + INT8 quantize kernels**
  - *Why*: Separate RMSNorm/SiLU/SwiGLU and INT8 quantization passes forced thousands of extra kernel launches and intermediate VRAM read/write round-trips per 3K chunk.
  - *How*: `scaled_silu_quantize` (`25` regs), `swiglu_quantize` (`28` regs), `rms_norm_groups_quantize` (`44` regs, `32 B` smem), and warp-parallel `gated_rms_norm_quantize` (`40` regs) — all `0` register spills ([src/gpu/mod.rs](file:///D:/Local-LLM/src/gpu/mod.rs), [src/gpu/dense.rs](file:///D:/Local-LLM/src/gpu/dense.rs)).
  - *Measured*: Combined with `ChunkScratch.full_graph` and tiled attention in `v29`, lifted short 64-tok decode **`1.431 → 0.825 s`** wall (**`~77.6 tok/s`**) and 52K cold prefill **`121.36 → 106.6 s`**.

### 5. Tensor-Core Compute & Tiled Paged Attention (`PagedAttentionLayer`)
- **Register-lean INT8/FP16 Tensor Cores & occupancy tuning**
  - *Why*: Early expert kernels used only part of warps and hit `255` registers (1 block/SM, capping SM occupancy and making `experts` the #1 `profile` bottleneck at `27.24 ms/round`), while scalar dense prefill underutilized `sm_120a` Tensor Cores.
  - *How*: Full 32-thread `down` + fixed `560` blocks (`v21`); register-resident 2-row INT8 warp matvec + fused 7-col `lm_head` (`v22`); split-column `mma_m16n8k32_s32_s8` dense matmuls (`dense_matmul_split_tiles`, `dense_matmul_pair_split_tiles` on `>=256` cols); and `experts_gate_up_chunk_tiles` trimmed to `GATE_UP_TOKEN_GROUPS = 4` (`32` slots/pass) / `experts_down_chunk_tiles`.
  - *Measured*: `v21` cut expert row **`27.24 → 22.17 ms/round`** (`9.87 → 9.31 ms/tok`); `v22` cut decode **`9.54 → 8.03 ms/tok (-15.8%)`**; `v29` dropped `experts_gate_up_chunk_tiles` registers **`255 → 188`** (`142` regs on `down`, `0` spills), removing dead `dense_matmul*_columns`.
- **FP16 Paged KV cache in VRAM + seamless pinned-host fallback ([src/gpu/kv.rs](file:///D:/Local-LLM/src/gpu/kv.rs))**
  - *Why*: Host-pinned KV forces PCIe reads across every attention step, collapsing long-context prefill/decode throughput.
  - *How*: Dynamically allocates `256`-token FP16 pages (`KV_PAGE_TOKENS = 256`, up to `512` pages/layer) in `KvSlab::Vram` (`896 GB/s`) while free VRAM stays above `VRAM_KV_MIN_FREE_BYTES = 64 MiB` (`VRAM_RESERVE_BYTES = 3456 MiB`), falling back to `KvSlab::Host` pinned pages only past capacity.
  - *Measured*: Fits **`104,031` tokens** completely in VRAM with **`264 MiB` free** and **zero host spill** (`104K` 64-tok decode runs in **`1.8 s` server / `~35.5 tok/s`**).
- **Split-K FlashDecoding & Tiled Tensor-Core prefill attention**
  - *Why*: Single-query-per-block prefill re-read the entire KV history per token (~`100 TB` total KV reads at 100K context), limiting 52K–100.5K prefill to `222.9 tok/s`.
  - *How*: Decode (`attend_paged_gqa_split`, `ATTN_SPLITS = 16`, `#[launch_bounds(256, 3)]`, `80` regs, `16.6 KB` smem) uses packed FP16 loads; prefill (`columns >= 16`, `attend_paged_gqa_prefill_split`) tiles `PREFILL_Q_COLS = 4` query columns against shared `16`-token `KV_SH` tiles in smem (`18,176 B`, `179` regs, `0` spills) with `mma_m16n8k16_f32_f16` for both `QK^T` and `PV` + per-column causal masking (`ROW_LIMIT`).
  - *Measured*: **4× fewer KV VRAM reads** during prefill; lifted 52K cold prefill **`428.7 → 488.1 tok/s (+13.9%)`** and 49.2K–104.0K prefill **`222.9 → 284.7 tok/s (+27.7%)`**.

### 6. Speculative Decoding (DFlash 2 + MTP Fallback)
- **DFlash 2 block drafter (`ROUND_WIDTH = 8`)**
  - *Why*: Standard 1-token-at-a-time decode is PCIe/DRAM-bandwidth bound; native 1-token MTP guessing had `100%` acceptance on counting but actually regressed speed (`12.21 → 14.55 ms/tok`) because a 2-token verify round cost `26–31 ms`.
  - *How*: 5-layer DFlash 2 drafter (`790 MB`, `DFLASH_WINDOW = 2048`) taps hidden states at layers `20, 24, 28, 32, 36`, predicts **7 draft tokens** in parallel, scores rank-`256` paths via `top_k = 16` `PREDECESSOR`/`SUCCESSOR` codebooks (`selector::select`), and verifies `8` tokens in one captured graph round (MTP fallback or `--draft N` tuning retained).
  - *Measured*: **`98%` draft acceptance** (`165/168`) on structured/counting output, speeding answer generation **`14.55 → 11.05 ms/tok`** (`v18`, and down to **`7.68 ms/tok`** / `~130 tok/s` after `v20`–`v24`).

### 7. Multi-Tier Prefix Caching, Incremental Decoding & Serving UX
- **Live LCP + dual strided rings + 4-session LRU + protected disk checkpoints ([src/answer.rs](file:///D:/Local-LLM/src/answer.rs))**
  - *Why*: Re-prefilling `22K–104K` agent prompts on every turn, after short side/subagent requests, or after server restarts wasted minutes per turn, while unbounded KV snapshots risked bloating host RAM (`~10 GB` for 8 × 100K snapshots).
  - *How*:
    - **Live LCP (`live_lcp`)**: zero-copy reuse of live VRAM KV/DeltaNet state on prompt extensions.
    - **Dual rings**: `48`-slot `CHECKPOINT_STRIDE = 3072` zero-KV state ring (DeltaNet/PLE/DFlash only) + `8`-slot `KV_CHECKPOINT_STRIDE = 8192` KV ring capped by `MAX_KV_RING_BYTES = 4 GiB` (`push_kv_ring_bounded`).
    - **Multi-session LRU & disk cache**: `4`-session `MAX_SESSION_KV_BYTES = 6 GiB` LRU (`session_kv_ckpts`); automatic `static_prefix_len` split ([src/tool_calls.rs](file:///D:/Local-LLM/src/tool_calls.rs)) + `should_save_static` overwrite guard for `~/.cache/local-llm/static-prefix.ckpt`; persistent `session-kv.ckpt` (`<= 65,536` tokens) across restarts.
  - *Measured*: Extend turn (`3,024/3,038` hit) in **`0.37 s`**; resume after side request (`3,038/3,052` hit) in **`0.35 s`**; Pi E2E (`22,301`-token `static-prefix.ckpt` hit) in **`1.6 s`** (`LOCAL_V29_OK`, exit `0`); `52K` cached decode in **`3.1 s`** and `104K` cached decode in **`1.8 s`**.
- **Incremental `O(1)` detokenization, SSE keepalives & instant disconnect abort ([src/bin/serve.rs](file:///D:/Local-LLM/src/bin/serve.rs))**
  - *Why*: Re-decoding the full answer buffer every token scaled quadratically (`O(N²)`), taking `1,795 ms` for `2,000` tokens; clients timed out during silent 100K prefills; disconnected clients wasted GPU compute.
  - *How*: Decode only trailing unfinished token bytes (`printable_text`); emit `5 s` SSE `KeepAlive` heartbeats during prefill; abort via `Progress` callback on client disconnect (`<think>` + `<tool_call>` via `Qwen4StreamParser`, `64 MiB` body cap, 6 security headers).
  - *Measured*: `2,040`-token detokenization overhead dropped **`1.53 s → 0.18 s` (`-88%`)**; disconnect (`leave`) test passes `10/10` times while preserving cache/GPU readiness.

### How It Evolved (`v1`–`v29`)

| Era | Versions | Key Breakthroughs | Before → After Metrics |
|---|---|---|---|
| **Foundation & Quantize** | `v1`–`v4` | Rust safetensors `mmap` loader, 12-core NVFP4, CPU baseline + Python golden keys | Weights **`113.6 GB → 47.5 GB`**, `0.1%` original parity, `79.6%` top-1 (`0.1976` KL) |
| **GPU Bring-Up** | `v5`–`v10` | RTX 5070 Ti bring-up, fixed VRAM/pinned-RAM placement, warp matvec, zero host round-trips + `Advice::Random` | **`12.4 s → 0.94 s`** (`v8`) → **`447 ms`** (`v9`) → **`~100 ms/tok`** (`v10`) |
| **Kernels & Placement** | `v11`–`v15` | Custom kernels (`2,528 → 1,329` launches), CUDA graphs + `pinned_view`, `Int8Rows`, `expert-use.txt` (`95.6%` hit), 128-blk DeltaNet | **`~100 ms → 30–32 ms`** (`v11`) → **`18–20 ms`** (`v12`) → **`13.7 ms`** (`v13`, `84.9%` top-1) → **`10 ms`** (`v14`) → **`9.33 ms/tok`** (`v15`) |
| **Speculative & Batching** | `v16`–`v24` | 8-col rounds, DFlash 2 (`7` drafts), CUDA-event profiler, chunk PCIe reuse (`-46%` bytes), 2-row INT8 + fused `lm_head`, `1.91 GB` prewarm, `O(1)` detok | Question **`9.33 → 7.21 ms`** (`v16`); Answer **`14.55 → 11.05 ms`** (`v18`, `98%` accept) → **`9.81 ms`** (`v20`) → **`9.31 ms`** (`v21`) → **`8.03 ms`** (`v22`) → **`7.68 ms/tok`** (`v24`, `~130 tok/s`) |
| **Long Context & Serving** | `v25`–`v29` | `--draft N`, `stage_rows` + overlap, DeltaNet window/commit, Tensor Cores, 104K VRAM KV, 4-col tiled prefill (`4×` less KV read), fused quantize, chunk graph, LRU + disk `session-kv.ckpt` | Cold 52K prefill **`121.36 s (428.7 tok/s) → 106.6 s (488.1 tok/s)`**; 49K–104K **`222.9 → 284.7 tok/s`**; Short 64-tok **`1.431 → 0.825 s`**; `104K` decode **`1.8 s`** (`264 MiB` free); Pi **`1.6 s`** |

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
