# Local-LLM — Qwen4-35B-A3B in Rust

A from-scratch Rust inference engine and OpenAI-compatible local API for **Qwen4-35B-A3B** (4-bit NVFP4 experts, hybrid DeltaNet + sparse attention) running on an RTX 5070 Ti 16 GB under WSL2 Ubuntu 24.04.

**Status: v34.** The base is v33: 500K–1M context support: all experts pinned in host RAM with dynamic VRAM rebalancing between experts and KV pages, full 4096-page/layer (`1,048,576`-token) KV table in VRAM, long-context checkpoint hygiene, CUDA-graph recapture on expert buffer changes (`sync_graph_generation`), and a fast `≤200K` path that restores all `5,234` hot experts after prefill, on top of v30–v32's preemptible prefills, background checkpoint saves, host-KV promotion, FP8 KV + CoW sharing, RadixCache, 8-column `cp.async` FP8 prefill attention, and live Pi API integration.

**v34 (2026-12-17):** recently fetched experts stay on the card, the drafter has its own attention kernel, and whole conversations are parked in host RAM (this replaced the RadixCache). Answers come about twice as fast as before, see [Measured performance](#measured-performance).

## Optimization Techniques

Every layer of the engine is tuned end-to-end across `v1`–`v34` for a **16 GB RTX 5070 Ti (`sm_120a`, `896 GB/s` VRAM)** paired with pinned host RAM over PCIe. Think of execution **as if you live inside the GPU**:

### Living Inside the GPU: First Token → `<|im_end|>`

```mermaid
flowchart TB
    subgraph OUTSIDE["OUTSIDE WORLD — NVMe / Linux OS Page Cache / CPU RAM"]
        NVME["NVMe safetensors<br/>47.5 GB NVFP4"]
        OSCACHE["OS page cache (~7.5 GB cap)<br/>read_through keeps 1.91 GB scales + DFlash codebooks warm"]
        PINNED["PinnedHostBuffer (v33: all 10,240 experts · ~17.3 GiB)<br/>5,006 cold · 5,234 hot demotion copies"]
        PLE["N-gram PLE shards 20.5 GB<br/>CPU rayon decodes FP8 rows"]
        HOSTCKPT["Parked conversations in host RAM (8 GiB) + state ring<br/>+ NVMe .ckpt · LLMCKPT3<br/>static-prefix.ckpt / session-kv.ckpt"]
    end

    subgraph GPU["INSIDE GPU — RTX 5070 Ti · 16,303 MiB VRAM · 896 GB/s"]
        subgraph BOOT["0. BOOT (once)"]
            DENSE["VRAM Static: dense + lm_head + DFlash<br/>Int8Rows ~2.3 GB vs 4.63 GB BF16"]
            HOT["VRAM Static: 5,234 hot NVFP4 experts<br/>8,832 MiB · 95.6% held-out picks"]
            DEMOTE["v33 Expert ↔ KV VRAM rebalance<br/>make_room_for_kv: demote hot experts 256 MiB steps → pinned host<br/>restore_expert_vram: fills VRAM above 768 MiB free with the busiest experts (v34)<br/>expert_vram_generation → sync_graph_generation recaptures CUDA graphs"]
        end
        subgraph ARRIVE["1. TOKEN 1 ARRIVES — Prefill / Cache Hit"]
            HOSTENC["Host encodes ChatML + matches prefix"]
            LIVEKV["VRAM KV + DeltaNet State<br/>live_lcp hit · 0 transfers"]
            RESTORE["VRAM FP8 KV Pages<br/>parked pages copied back from RAM<br/>no cold prefill"]
            SCRATCH["VRAM Scratch Buffers<br/>chunk.streams / ple_rows"]
        end
        subgraph LAYERS["2. INSIDE 40 GPU LAYERS — 0 CPU round-trips · captured CUDA Graphs"]
            SM["WARP REGISTERS + L1/SHARED MEMORY<br/>~100 KB SMEM · 65,536 regs/SM"]
            FUSED["Fused kernels: rms_norm_quantize · gated_rms_norm_quantize · swiglu_quantize<br/>split_query_gate_rms_norm · rotary_qk_columns · 0 spills"]
            DENSEMMA["Dense INT8 Tensor Cores<br/>mma_m16n8k32_s32_s8 · Int8Rows @ 896 GB/s"]
            DELTA["30 DeltaNet layers<br/>128-blk delta_net_columns"]
            ATTN["10 Attention layers<br/>8×64 FP8 cp.async double-buffered prefill tiles<br/>split-K FP8 decode"]
            MOE["MoE 40 layers<br/>GPU pick_experts_chunk sorts 3,072 tokens in global scratch"]
            VRAMDELTA["VRAM delta_pool.memory / history"]
            VRAMKV["VRAM Paged KV (FP8 E4M3 + per-head scale)<br/>Arc&lt;PagePair&gt; CoW shared · 4096 pages/layer = 1,048,576 tokens (v33)"]
        end
        subgraph DECODE["3. SPECULATIVE DECODE LOOP — per step until end-of-turn / max_tokens"]
            LMHEAD["lm_head → DtoH logits/top-1"]
            DFLASH["DFlash 2 · 5 layers · 790 MB<br/>confidence pruning → 1 / 3 / 7 drafts"]
            VERIFY["Verify 8 tokens in 1 CUDA Graph: feed_overlapped<br/>DFlash chunk graph captured"]
            OVERLAP["Head Graph runs in GPU ∥ CPU rayon decodes PLE rows → Tail Graph"]
            COLD["Cold pinned experts read ONCE for all 8 cols<br/>-46% PCIe bytes"]
            FLASHDEC["Split-K FlashDecoding reads FP8 VRAM Paged KV<br/>~2× less KV bandwidth · long context demotes experts to keep KV in VRAM"]
            WINDOW["DeltaNet evaluates drafts in VRAM Window Buffers<br/>state memory untouched until keep"]
            KEEP["keep(accepted + 1): commit winning columns<br/>DFlash appends accepted pieces → SSE Stream"]
        end
    end

    NVME -->|"mmap + DONTNEED"| OSCACHE
    NVME -->|"dense 2D BF16 HtoD → quantize"| DENSE
    NVME -->|"top 5,234 hot experts HtoD"| HOT
    NVME -->|"all 10,240 experts pinned (v33)"| PINNED
    PINNED -.->|"pinned_view UVA · 0 copy"| MOE
    HOT -.->|"KV needs VRAM"| DEMOTE
    DEMOTE -.->|"expert record already pinned"| PINNED
    PINNED -.->|"promote experts back after prefill"| HOT

    HOSTENC -->|"live_lcp hit"| LIVEKV
    HOSTENC -->|"parked / ring / disk hit · HtoD restore"| RESTORE
    HOSTENC -->|"cold tokens: chunks of 3,072 × 64 micro-batch"| PLE
    HOSTCKPT -->|"restore delta + KV pages"| RESTORE
    PLE -->|"HtoD"| SCRATCH
    PLE -.->|"read rows"| OSCACHE

    LIVEKV --> SM
    RESTORE --> SM
    SCRATCH --> SM
    SM --> FUSED --> DENSEMMA
    SM --> DELTA --> VRAMDELTA
    SM --> ATTN --> VRAMKV
    SM --> MOE
    HOT --> MOE
    PINNED -.->|"read ONCE per chunk over PCIe"| MOE

    SM -->|"final hidden state"| LMHEAD
    LMHEAD --> DFLASH --> VERIFY --> OVERLAP
    OVERLAP --> COLD
    OVERLAP --> FLASHDEC
    OVERLAP --> WINDOW
    COLD --> KEEP
    FLASHDEC --> KEEP
    WINDOW --> KEEP
    KEEP -->|"loop until end-of-turn"| LMHEAD
```

#### Memory Residency Ledger (Where Every Byte Physically Lives)

| Data | Physical Home | Bandwidth / Cap | How It Moves During Inference |
|---|---|---|---|
| **Dense weights + `lm_head` + DFlash** | **GPU VRAM** (`Int8Rows`) | `896 GB/s` | Quantized at open once (`4.63 GB → ~2.3 GB`); never leaves VRAM |
| **5,234 hot NVFP4 experts** | **GPU VRAM** (packed `u32`) + pinned copy in host (v33) | `8,832 MiB` VRAM, `896 GB/s` | Read on-die by WMMA kernels (`95.6%` held-out picks); demoted to the pinned copy in `256 MiB` steps when long-context KV needs VRAM and brought back after prefill/clear while `768 MiB` stays free |
| **5,006 cold NVFP4 experts** | **Pinned Host RAM** (`PinnedHostBuffer`) | `8,447 MiB` over PCIe | Direct UVA `pinned_view` read (once/round or once/3K chunk); v33 pins all `10,240` experts (`~17.3 GiB` total) so any hot expert can be demoted without disk I/O |
| **KV Cache (`PagedAttentionLayer`)** | **GPU VRAM** first → **Pinned RAM** overflow | `256`-tok FP8 pages + per-head `f32` scale (`4096` pages/layer = `1,048,576` tokens; v33) | `Arc<PagePair>` CoW pages shared with the static prefix checkpoint (0 copy); written/read in VRAM (`~632 MiB` free at 104K); hot experts are demoted to pinned host (`256 MiB` steps) to keep long-context KV in VRAM, then restored after prefill/clear; host-spilled tail pages promoted back after prefill frees chunk scratch |
| **DeltaNet recurrent memory & conv** | **GPU VRAM** (`delta_pool`) | `30` layers, `128` blks | Window buffer during draft verify; committed in-place on `keep()` |
| **Hidden streams & norm/MLP intermediates** | **GPU VRAM** → **Shared Mem / Regs** | Fused INT8 blocks | Quantized in registers (`scaled_silu_quantize`, `0` spills) before write |
| **N-gram PLE shards (20.5 GB)** | **NVMe / Linux OS Page Cache** | `Advice::Random`, `rayon` | `1.91 GB` scales prewarmed via `read_through`; rows staged HtoD overlapped |
| **Parked conversations, state ring & static prefix** | **Host RAM + NVMe `.ckpt`** | `8 GiB` of parked conversations · `48`-slot state ring | When a prompt leaves the live conversation, `Sessions` ([src/sessions.rs](src/sessions.rs)) parks its KV pages and states in host RAM and frees their VRAM; only pages that are new since the last parking are copied. After `60 s` without a request `DiskWriter` saves the live conversation, of any length, to `session-kv.ckpt` in the background |

### 1. Disk, `mmap` & OS Page-Cache Movement
- **Zero-OOM streaming load (`madvise` + `posix_fadvise`)**
  - *Why*: Opening `47.5 GB` of `mmap`ped safetensors fills the Linux OS page cache (`buff/cache`), which previously crashed WSL2 around `~42 GB`.
  - *How*: As each layer finishes placing weights into VRAM or pinned RAM, `WeightSet::forget()` immediately calls `madvise(DontNeed)` + `posix_fadvise(POSIX_FADV_DONTNEED)` ([src/weights.rs](src/weights.rs), [src/gpu/mod.rs](src/gpu/mod.rs)).
  - *Measured*: Peak `buff/cache` stays at **`7,432–7,680 MB`** under full `generate`/`speed-check` runs (well below the `20,000 MB` safety limit).
- **Startup sequential prewarming (`read_through`, `~1.91 GB`)**
  - *Why*: Random-advised lookup tables stalled CPU staging and draft selection on cold OS page faults (`W = host: stage + selector` took `11.98 ms/round`).
  - *How*: `read_warm_tables` sequentially streams `embed_tokens` (`1.02 GB`), all `128` `ple_embedding.ngram_embedding.shard_*.row_scales` (`0.64 GB`), and DFlash's `PREDECESSOR`/`SUCCESSOR` codebooks (`0.25 GB`, `1,911,412,736 B` total) in `8 MiB` (`READ_CHUNK_BYTES`) chunks at open.
  - *Measured*: `host: stage` dropped **`8.49 → 6.98 ms`**, `host: selector` dropped **`3.46 → 1.29 ms`**, combined `W` fell **`11.98 → 8.34 ms/round (-30%)`**, and decode improved **`8.03 → 7.72 ms/tok (+3.9%)`**.
- **Read-ahead suppression (`Advice::Random`) & parallel CPU row decoding (`stage_rows`)**
  - *Why*: Kernel read-ahead on giant sparse tables wastes RAM pulling cold adjacent rows (`20.5 GB` n-gram shards), while issuing explicit per-row `madvise` (~`270` calls/round) cost more syscall overhead than disk wait.
  - *How*: `advise_random_reads` sets `Advice::Random` on `embed_tokens`, `128` n-gram shards, and codebooks; `ple_rows_of_round` finds the rows through `NgramTable` (shard places resolved once at open), asks `mincore` which pages are missing and requests those together with `WILLNEED` (`read_ahead`), then decodes up to `8` tokens on one thread and longer inputs with `rayon`.
  - *Measured*: Keeping `Advice::Random` avoids OS bloat while rejecting per-row `madvise` (which regressed `host: stage` **`7 → 14 ms`** and `W` to **`15.33 ms`**).

### 2. Weight Compression, Layout Packing & Tiered Placement
- **4-bit NVFP4 MoE experts & FP8 n-gram tables**
  - *Why*: The `113.6 GB` BF16 checkpoint cannot fit in 16 GB VRAM + host working memory.
  - *How*: [src/formats.rs](src/formats.rs) packs two `E2M1` codes/byte + one `F8_E4M3` scale per `16` weights + per-expert F32 scale (`quantize` across 12 CPU cores); n-gram tables pack as `F8_E4M3` + per-row `f32` scales (`quantize_fp8_rows`).
  - *Measured*: Model footprint shrinks **`113.6 GB → 47.5 GB`** (`46,343,419,384` data bytes in 33 files); `compare_radixark` error `0.094` vs RadixArk's `0.085–0.089`.
- **At-load INT8 dense quantization (`Int8Rows`)**
  - *Why*: Before `v13`, `634` dense BF16 matmuls read `3.6 GB` per token at only `~362 GB/s` (out of `896 GB/s` peak), eating half of decode time and `4.63 GB` VRAM.
  - *How*: Dense 2D projections (`>=256`-col non-embedding/non-vision/non-indexer matrices + `lm_head` + DFlash layers) quantize at open to `i8` + per-row `f32` scale (`max_abs / 127`).
  - *Measured*: Vectorized INT8 matvec cut 634 dense launches **`6.540 → 3.638 ms`** (note: scalar loads regressed to `7.020 ms`), halved dense VRAM/traffic, freed VRAM for 5 more expert layers (in v13), cut decode **`18–20 → 13.7 ms/tok`**, and improved `check_model` parity **`79.6% → 84.9%`** top-1 (`0.1976 → 0.1772` mean KL).
- **Fixed VRAM/pinned-RAM split + profile-guided hot placement (`expert-use.txt`)**
  - *Why*: Early disk streaming + cache flushing took **`12.4 s/tok`** (`v8`), and layer-order VRAM placement kept cold experts in VRAM while active experts spilled over PCIe.
  - *How*: `record_expert_use` counts expert picks over 24 English/Thai prompts; `place_by_budget` packs each expert's `gate_up` + `down` codes/scales contiguously as `u32` records—the `5,234` hottest experts into **`8,832 MiB` VRAM** (up to `VRAM_RESERVE_BYTES = 3456 MiB`) and `5,006` cold experts into page-locked `PinnedHostBuffer` (**`8,447 MiB`**), indexed via GPU `homes`; v33 `pin_all` also pins the hot records (`~17.3 GiB` total pinned) and `rebalance_expert_vram` rewrites the compact VRAM buffer + `homes` at runtime.
  - *Measured*: Pinning once at open cut latency **`12.4 s → 0.94 s/tok` (`13×`)** (`v8`); profile-guided ordering achieved **`95.6%`** held-out expert picks in VRAM (`v14`), cutting decode **`13.7–14 → 10 ms/tok`**.

### 3. Zero-Copy PCIe Access, Activation Compression & Chunk Batching
- **In-place PCIe zero-copy reads (`pinned_view`) & 100% GPU-resident pass**
  - *Why*: Intermediate GPU↔CPU state copies (`v10`: `447 ms`) and staging `HtoD` buffers wasted latency and PCIe bandwidth.
  - *How*: `RawDeviceBuffer::borrowed_from_raw_parts` maps `PinnedHostBuffer` directly into CUDA VA for in-place kernel reads; routing (`pick_experts`), `homes` resolution, and all `40` layers + `lm_head` stay on GPU (only final scores/IDs return). *(Runtime `swaps` in [src/gpu/swaps.rs](src/gpu/swaps.rs) and `AVX-512 VNNI` `cpu_experts` in [src/gpu/host_experts.rs](src/gpu/host_experts.rs) remain gated off via `LOCAL_LLM_STEPS` after chunked Tensor Cores outperformed them.)*
  - *Measured*: Zero host round-trips cut **`447 → ~100 ms/tok`** (`v10`); custom kernels + `pinned_view` + CUDA graphs cut **`~100 → 18–20 ms/tok`** (`v11`–`v12`).
- **Round/chunk expert batching (`PREFILL_CHUNK = 3072`) & INT8 activation quantization**
  - *Why*: Processing experts token-by-token pulled the same cold PCIe experts repeatedly (`20,150.7 MB` PCIe reads per counting answer in `v19`, eating `39.11 ms` / `38.2%` of round time), and `48 KB` static SMEM blocked chunk-wide sorting.
  - *How*: Decode rounds (`v20`) and `pick_experts_chunk` (`v28`) batch active tokens per expert in global `token_slots`/`token_weights` scratch so each pinned expert crosses PCIe **once per round/chunk**; dense inputs quantize to INT8 per `32`-element block (`2×` smaller activation reads).
  - *Measured*: Decode PCIe traffic dropped **`20,150.7 → 10,852.2 MB (-46%)`** and decode sped up **`11.06 → 9.81 ms/tok (-11.3%)`** (`v20`).

- **Fetched experts stay on the card (`pick_experts`, `gate_up_fetched_tiles`)**
  - *Why*: The same few pinned experts were read over PCIe round after round, and the expert row was almost half of the answer time.
  - *How*: Each layer gives its `LIVE_SLOTS = 64` least busy VRAM slots to experts fetched lately. `pick_experts` chooses on the card which of them leaves (the longest unused one) and updates `homes`, at most `FETCH_SLOTS = 24` a round. `gate_up_fetched_tiles` copies the fetched experts into their slots in the same launch that multiplies, so there is no extra kernel and the CPU takes no part. An expert that leaves needs no copy back, because host RAM holds all of them.
  - *Measured*: PCIe traffic **`280 → 101 MB` a round** and the expert row **`20.75 → 5.39 ms` a round** on the CSV prompt below (the row also holds the other expert kernel changes of that day).

### 4. CUDA Graphs, Host–GPU Overlap & Kernel Fusion
- **CUDA graph capture & PLE head/tail overlap (`feed_overlapped`, `ChunkScratch.full_graph`)**
  - *Why*: Launching `2,528` kernels/token (`v10`) stalled the GPU on CPU launch overhead, and `serve` / `generate` waited serially on host PLE lookups.
  - *How*: Each decode width (`1..8`) is captured into a `TokenGraph` with a pre-PLE head graph + concurrent CPU `stage_ple_rows` + tail graph; `ChunkScratch.full_graph` (`v29`) captures all `40` layers (`12` `CHUNK_COLUMNS = 256` micro-batches) of a `3,072`-token prefill chunk into a single graph launch when `!run_dflash`, and `ChunkScratch.dflash_graph` (`v30`) captures the same chunk with DFlash enabled (`run_dflash = true`).
  - *Measured*: Kernel/graph consolidation cut launches **`2,528 → 1,329`** (`v11`, `~100 → 30–32 ms`) then 1 graph (`v12`, `→ 18–20 ms`); in `v29`, chunk graph + fusions + tiled attention sped 52K prefill **`428.7 → 488.1 tok/s`** and 49K–104K prefill **`222.9 → 284.7 tok/s`**; in `v30`, FP8 KV + 8-col `cp.async` prefill + DFlash chunk graph sped 52K cold prefill **`488.1 → 651.1 tok/s`** and 49K–104K prefill **`284.7 → 519.3 tok/s`**.
- **DeltaNet 128-block state & zero-copy rollback window/commit (`delta_net_columns`)**
  - *Why*: Earlier DeltaNet launched sparse blocks (`51.44 µs/step`) and copied `~2 MB/col` state buffers on every speculative draft round.
  - *How*: Scaled DeltaNet state kernels to `128` blocks (`v15`) and evaluated draft columns in temporary window buffers (`v26`), committing persistent state only for accepted tokens via `keep(count)`.
  - *Measured*: Step time fell **`51.44 → 14.66 µs`** (`-71.5%`) and `speed-check` improved **`10.00 → 9.33 ms/tok`** (`v15`).
- **Fused norm/activation + INT8 quantize kernels**
  - *Why*: Separate RMSNorm/SiLU/SwiGLU and INT8 quantization passes forced thousands of extra kernel launches and intermediate VRAM read/write round-trips per 3K chunk.
  - *How*: `scaled_silu_quantize` (`25` regs), `swiglu_quantize` (`28` regs), `rms_norm_groups_quantize` (`44` regs, `32 B` smem), warp-parallel `gated_rms_norm_quantize` (`40` regs), plus `split_query_gate_rms_norm` and `rotary_qk_columns` (`v30`) — all `0` register spills ([src/gpu/mod.rs](src/gpu/mod.rs), [src/gpu/dense.rs](src/gpu/dense.rs)).
  - *Measured*: Combined with `ChunkScratch.full_graph` and tiled attention in `v29`, lifted short 64-tok decode **`1.431 → 0.825 s`** wall (**`~77.6 tok/s`**) and 52K cold prefill **`121.36 → 106.6 s`**.

### 5. Tensor-Core Compute & Tiled Paged Attention (`PagedAttentionLayer`)
- **Register-lean INT8/FP16 Tensor Cores & occupancy tuning**
  - *Why*: Early expert kernels used only part of warps and hit `255` registers (1 block/SM, capping SM occupancy and making `experts` the #1 `profile` bottleneck at `27.24 ms/round`), while scalar dense prefill underutilized `sm_120a` Tensor Cores.
  - *How*: Full 32-thread `down` + fixed `560` blocks (`v21`); register-resident 2-row INT8 warp matvec + fused 7-col `lm_head` (`v22`); split-column `mma_m16n8k32_s32_s8` dense matmuls (`dense_matmul_split_tiles`, `dense_matmul_pair_split_tiles` on `>=256` cols); and `experts_gate_up_chunk_tiles` trimmed to `GATE_UP_TOKEN_GROUPS = 4` (`32` slots/pass) / `experts_down_chunk_tiles`.
  - *Measured*: `v21` cut expert row **`27.24 → 22.17 ms/round`** (`9.87 → 9.31 ms/tok`); `v22` cut decode **`9.54 → 8.03 ms/tok (-15.8%)`**; `v29` dropped `experts_gate_up_chunk_tiles` registers **`255 → 188`** (`142` regs on `down`, `0` spills), removing dead `dense_matmul*_columns`.
- **FP8 Paged KV cache + copy-on-write page sharing in VRAM ([src/gpu/kv.rs](src/gpu/kv.rs))**
  - *Why*: FP16 KV capped VRAM context near `~104K` tokens and read 2× the bytes per attention step; restoring a checkpoint also copied full pages back into `PagedAttentionLayer`.
  - *How*: `KvFormat::Fp8` stores E4M3 codes + one `f32` scale per KV head per token (`133,120 B` vs `262,144 B` per `256`-token slab, ~`2×` smaller); `PagedAttentionLayer` pages are `Arc<PagePair>` with copy-on-write (`cow_clone` on write when `Arc::strong_count > 1`), so the static prefix checkpoint shares immutable pages zero-copy (`snapshot_shared_up_to` / `restore_shared_pages`). `VRAM_KV_PAGES_PER_LAYER = 4096` (v33; was `1024` in v30, `512` before), `VRAM_KV_MIN_FREE_BYTES = 64 MiB`, dynamic allocation while free VRAM allows, pinned-host fallback past capacity; v33 adds `pin_all` experts + dynamic expert ↔ KV VRAM rebalancing so `500K–1M` KV stays in VRAM.
  - *Measured*: Fits **`104,024` tokens** in VRAM with **`632 MiB` free** (vs `264 MiB` at `104K` in v29); `104K` 64-tok decode **`1.6 s` server / `1.676 s` wall (`~38.2 tok/s`)**; `check_model` `82.8%` top-1 / `0.1688` mean KL.
- **Split-K FlashDecoding & Tiled Tensor-Core prefill attention**
  - *Why*: Single-query-per-block prefill re-read the entire KV history per token (~`100 TB` total KV reads at 100K context), limiting 52K–100.5K prefill to `222.9 tok/s`.
  - *How*: Decode rounds split each head's history over up to `MOST_ATTN_SPLITS = 64` blocks (`attn_splits`) and `attend_paged_gqa_reduce` adds only the pieces in use; prefill (`columns >= 16`, `attend_paged_gqa_prefill_split_fp8`, `PREFILL8_Q_COLS = 8`, `PREFILL8_ATTN_THREADS = 256`, `PREFILL_KV_TILE = 16`) uses double-buffered `KV8_SH` / `KV8_SCALE_SH` shared tiles filled by `issue_kv8_tile_async` (`cp.async`), multiplies the values as FP16 fragments scaled by `VALUE_GAIN = 1024`, with causal `ROW_LIMIT8`; the FP16 `attend_paged_gqa_prefill_split` (`4` cols) remains the fallback for tiny models.
  - *Measured*: **8× fewer KV reads per block** than per-token attention and **2× smaller FP8 KV bytes**; lifted 52K cold prefill **`106.6 → 79.9 s` (`488.1 → 651.1 tok/s`, +33%)** and 49.2K–104.0K prefill **`192.7 → 105.6 s` (`284.7 → 519.3 tok/s`, +82%)**.

### 6. Speculative Decoding (DFlash 2 + MTP Fallback)
- **DFlash 2 block drafter (`ROUND_WIDTH = 8`)**
  - *Why*: Standard 1-token-at-a-time decode is PCIe/DRAM-bandwidth bound; native 1-token MTP guessing had `100%` acceptance on counting but actually regressed speed (`12.21 → 14.55 ms/tok`) because a 2-token verify round cost `26–31 ms`.
  - *How*: 5-layer DFlash 2 drafter (`790 MB`, `DFLASH_WINDOW = 2048`) taps hidden states at layers `20, 24, 28, 32, 36`, predicts up to **7 draft tokens** in parallel, scores rank-`256` paths via `top_k = 16` `PREDECESSOR`/`SUCCESSOR` codebooks, and verifies `8` tokens in one captured graph round (MTP fallback or `--draft N` tuning retained). `v30` adds `selector::select_adaptive`: per-step candidate probability prunes the tail when step prob `< 0.20` or cumulative prob `< 0.10`, bucketing kept drafts to `1 / 3 / 7`.
  - *Measured*: **`98%` draft acceptance** (`165/168`) on structured/counting output, speeding answer generation **`14.55 → 11.05 ms/tok`** (`v18`, and down to **`7.68 ms/tok`** / `~130 tok/s` after `v20`–`v24`).

- **The drafter's own attention kernel (`attend_ring_split`, `join_ring_splits`)**
  - *Why*: The drafter attends over a ring of the last `2048` positions with `128`-wide heads, which the general attention kernels did not fit.
  - *How*: `RING_SPLITS = 32` blocks share the ring of each head and one warp serves each column; `join_ring_splits` then adds the 32 parts.
  - *Measured*: `draft: five layers` **`2.38 → 1.86 ms` a round**.

### 7. Multi-Tier Prefix Caching, Incremental Decoding & Serving UX
- **Live LCP + state ring + parked conversations + disk checkpoints ([src/answer.rs](src/answer.rs), [src/sessions.rs](src/sessions.rs))**
  - *Why*: Re-prefilling `22K–104K` agent prompts on every turn, after short side/subagent requests, or after server restarts wasted minutes per turn, while unbounded KV snapshots risked bloating host RAM (`~10 GB` for 8 × 100K snapshots).
  - *How*:
    - **Live LCP (`live_lcp`)**: zero-copy reuse of live VRAM KV/DeltaNet state on prompt extensions.
    - **State ring**: `48` slots, one every `CHECKPOINT_STRIDE = 3072` tokens, with the DeltaNet/PLE/DFlash state and no KV; together with KV that still holds the same tokens (live or parked) it restarts a prompt whose middle was rewritten.
    - **Parked conversations**: `park_live` copies the live conversation to host RAM when a new prompt leaves at least `MIN_PARKED_TOKENS = 3072` of its tokens, with its three longest ring states; `best_start` picks the longest usable state among the parked ones, the ring and the static prefix. Conversations past `MOST_PARKED_BYTES = 8 GiB` are dropped, oldest first. This replaced the session LRU, the KV ring and the RadixCache, which kept snapshots in VRAM and lost every conversation over `65,536` tokens once two long ones took turns.
    - **Disk**: `static_prefix_len` split ([src/tool_calls.rs](src/tool_calls.rs)) + `should_save_static` guard `static-prefix.ckpt` (up to `65,536` tokens); `session-kv.ckpt` holds the last conversation of any length with its states, so a restarted server goes on from it.
  - *Measured*: Extend turn (`3,024/3,038` hit) in **`0.37 s`**; resume after side request (`3,038/3,052` hit) in **`0.35 s`**; Pi E2E (`22,301`-token `static-prefix.ckpt` hit) in **`1.6 s`** (`LOCAL_V29_OK`, exit `0`); `52K` cached decode **`1.4 s` server / `2.52 s` wall** and `104K` cached decode **`1.6 s` server / `1.676 s` wall** (`v30`).
- **Incremental `O(1)` detokenization, SSE keepalives & instant disconnect abort ([src/bin/serve.rs](src/bin/serve.rs))**
  - *Why*: Re-decoding the full answer buffer every token scaled quadratically (`O(N²)`), taking `1,795 ms` for `2,000` tokens; clients timed out during silent 100K prefills; disconnected clients wasted GPU compute.
  - *How*: Decode only trailing unfinished token bytes (`printable_text`); emit `2 s` SSE `KeepAlive` heartbeats during prefill (v31, was `5 s`); abort via `Progress` callback on client disconnect (`<think>` + `<tool_call>` via `Qwen4StreamParser`, `64 MiB` body cap, 6 security headers). The SSE forwarder task selects on `tx.closed()` while waiting for events, so when the client drops the stream during a long prefill the task exits immediately, drops the job's event receiver (making `events.is_closed()` true) and `on_progress` stops the prefill at the next chunk boundary (`the client left`). Without that select the forwarder slept on `received.recv()` holding the receiver open and long prefills kept running after the client disconnected.
  - *Background checkpoint saves (v31)*: `save_checkpoints` writes the pages to the file on a dedicated `checkpoint_stream()` inside a `DiskWriter` worker thread; the main loop only queues an `Arc`, one pending save per path. Session/static cache persists without stalling the next turn (`52K` decode wall `2.52 → 1.74 s`).
  - *Host-KV promotion after prefill (v31)*: if any KV page spilled to pinned host, `release_chunk_and_promote` frees `GpuState.chunk` (prefill scratch + chunk graphs) and `promote_host_pages` copies host pages back into VRAM (new `Arc<PagePair>`, pointer table updated); at 200K `1,360` page pairs (~35K tokens) returned to VRAM and `200K` 64-tok decode sped up `5.0 → 3.0 s` server; v32 logs how many host pages remain.
  - *Preemptible prefills (v32)*: `serve` counts queued jobs (`App.queued`); `on_progress` pauses a running job at the next `Progress::Read` chunk boundary when another job waits (`paused` flag), `run_job` returns the paused `Job`, and the loop serves fresh jobs ahead of `waiting` paused ones. The next prompt parks the paused conversation in host RAM like any other, so resume copies it back and continues prefilling; the client's SSE response stays open across the pause. Measured: short `17 * 23` request completed in `1.637 s` wall (`0.4 s` server, `391`) during a 52K cold prefill instead of waiting ~`69 s`; the paused job resumed with `cache hit 6157 of 52024 tokens` and finished in `78.49 s`.
  - *Long-context 500K–1M (v33)*: every non-drafter expert record is pinned in host RAM at open (`pin_all`), and the hottest subset is uploaded into a compact VRAM buffer. `make_room_for_kv` demotes experts to pinned host in `256 MiB` steps when KV pages need VRAM (`moved N MiB of experts to pinned host for KV`), and `restore_expert_vram` brings them back after chunk scratch/KV pages are freed (`moved N MiB of experts into VRAM`). `VRAM_KV_PAGES_PER_LAYER` is now `4096` (`1,048,576` tokens/layer), and `reset_state` clears KV pages for a new conversation. Replacing an expert VRAM buffer bumps `expert_vram_generation`; `sync_graph_generation` drops stale captured CUDA graphs (which embed the old VRAM pointer) so the next round recaptures with the new buffers. In v33, at `≤200K`, the prefill temporarily demoted one step, then after chunk release `restore_expert_vram` returned all `5,234` hot experts to VRAM. Since v34 it fills whatever is free above `768 MiB`, so the count follows the KV size.
  - *Measured*: `2,040`-token detokenization overhead dropped **`1.53 s → 0.18 s` (`-88%`)**; disconnect (`leave`) test passes `10/10` times while preserving cache/GPU readiness; v33 disconnect fix covered by `a_dropped_stream_releases_the_job_receiver_while_prefilling` (14/14 serve tests green).

### How It Evolved (`v1`–`v34`)

| Era | Versions | Key Breakthroughs | Before → After Metrics |
|---|---|---|---|
| **Foundation & Quantize** | `v1`–`v4` | Rust safetensors `mmap` loader, 12-core NVFP4, CPU baseline + Python golden keys | Weights **`113.6 GB → 47.5 GB`**, `0.1%` original parity, `79.6%` top-1 (`0.1976` KL) |
| **GPU Bring-Up** | `v5`–`v10` | RTX 5070 Ti bring-up, fixed VRAM/pinned-RAM placement, warp matvec, zero host round-trips + `Advice::Random` | **`12.4 s → 0.94 s`** (`v8`) → **`447 ms`** (`v9`) → **`~100 ms/tok`** (`v10`) |
| **Kernels & Placement** | `v11`–`v15` | Custom kernels (`2,528 → 1,329` launches), CUDA graphs + `pinned_view`, `Int8Rows`, `expert-use.txt` (`95.6%` hit), 128-blk DeltaNet | **`~100 ms → 30–32 ms`** (`v11`) → **`18–20 ms`** (`v12`) → **`13.7 ms`** (`v13`, `84.9%` top-1) → **`10 ms`** (`v14`) → **`9.33 ms/tok`** (`v15`) |
| **Speculative & Batching** | `v16`–`v24` | 8-col rounds, DFlash 2 (`7` drafts), CUDA-event profiler, chunk PCIe reuse (`-46%` bytes), 2-row INT8 + fused `lm_head`, `1.91 GB` prewarm, `O(1)` detok | Question **`9.33 → 7.21 ms`** (`v16`); Answer **`14.55 → 11.05 ms`** (`v18`, `98%` accept) → **`9.81 ms`** (`v20`) → **`9.31 ms`** (`v21`) → **`8.03 ms`** (`v22`) → **`7.68 ms/tok`** (`v24`, `~130 tok/s`) |
| **Long Context & Serving** | `v25`–`v29` | `--draft N`, `stage_rows` + overlap, DeltaNet window/commit, Tensor Cores, 104K VRAM KV, 4-col tiled prefill (`4×` less KV read), fused quantize, chunk graph, LRU + disk `session-kv.ckpt` | Cold 52K prefill **`121.36 s (428.7 tok/s) → 106.6 s (488.1 tok/s)`**; 49K–104K **`222.9 → 284.7 tok/s`**; Short 64-tok **`1.431 → 0.825 s`**; `104K` decode **`1.8 s`** (`264 MiB` free); Pi **`1.6 s`** |
| **FP8 KV, Radix & Adaptive Draft** | `v30` | FP8 KV + per-head scale, `Arc<PagePair>` CoW zero-copy sharing, `RadixCache` tree, 8-col `cp.async` FP8 prefill, fused Q/K norm+rotary, adaptive DFlash `1/3/7`, DFlash chunk graph | Cold 52K prefill **`106.6 → 79.9 s` (`488.1 → 651.1 tok/s`, +33%)**; 49K–104K **`284.7 → 519.3 tok/s` (+82%)**; 52K decode **`3.1 → 1.4 s` server**; `104K` decode **`1.8 → 1.6 s`**; `104K` free VRAM **`264 → 632 MiB`** |
| **Async cache, KV promotion & chunk tuning** | `v31` | Background `DiskWriter` checkpoint saves on a dedicated stream, host-KV promotion after freeing chunk scratch, chunk sweep (kept `3072`), adaptive-draft switch + `accepted/drafted` log, 2 s SSE keepalive | 52K prefill **`79.9 → 79.6 s` (`651.1 → 653.8 tok/s`)**; 52K decode wall **`2.52 → 1.74 s`**; `200K` prefill **`248.8 → 239.4 s`**; `200K` decode **`5.0 → 3.0 s` server** (`12.5 → 20.5 tok/s` wall); 104K decode wall **`1.676 → 1.338 s`** |
| **Preemptible prefills & promotion log** | `v32` | Pause a long prefill at a chunk boundary for waiting requests (`App.queued`, `paused` job, fresh-before-waiting loop), `save_live_checkpoint()` zero-copy pause checkpoint, promotion remainder log, decode profile analysis | Short side request during 52K prefill: **`1.637 s` wall / `0.4 s` server** (would wait ~`69 s`); paused 52K job resumed at `6,157` cached tokens and finished in `78.49 s`; repeat **`0.366 s`** |
| **500K–1M context** | `v33` | All experts pinned in host RAM (`pin_all`), dynamic expert VRAM ↔ pinned rebalancing for KV (`rebalance_expert_vram`, `make_room_for_kv`, `restore_expert_vram`), KV page cap raised `1024 → 4096` pages/layer (`1,048,576` tokens), `reset_state` clears KV pages, long-context checkpoint protection/eviction, CUDA graph recapture on VRAM buffer change (`sync_graph_generation`), 200K fast path (all hot experts restored after prefill) | `1M` FP8 KV `9.70 GiB` fits in VRAM after demoting all `5,234` hot experts (`14.9 / 15.92 GiB`); `500K` demotes `~2,000` experts; pinned host `~17.3 GiB`; 254 library tests + 13 serve tests green; live `95,537`-token request ran on the new binary; demotion bug at `114,144` tokens fixed |
| **Kept experts & parked conversations** | `v34` | Fetched experts stay on the card, fetch merged into the gate-up launch, drafter attention kernel, 64 attention splits, n-gram read-ahead, conversations parked in host RAM, idle save of any length | CSV prompt **`11.78 → 5.81 ms/tok`**; 47.5K context **`16.01 → 8.15 ms/tok`**; a 75K conversation that interrupts a 183K one answers its later turns in **`3–6 s`** (was `5–73 s`) |

See [docs/human/README.md](docs/human/README.md) for every individual version note (`v1`–`v34`).

## Quick start

One script runs the server **in the foreground**, holding the terminal and streaming logs live (also appended to `/home/user/serve.log`; builds the release binary if missing; Ctrl+C stops it):

```bash
# Inside WSL2 Ubuntu 24.04
bash /mnt/d/Local-LLM/scripts/start-serve.sh

# From Windows CMD / PowerShell (keeps this terminal open with live logs)
wsl -d Ubuntu-24.04 -- bash /mnt/d/Local-LLM/scripts/start-serve.sh
```

The script exports sampling defaults `LOCAL_LLM_TEMPERATURE=0.7` and `LOCAL_LLM_PRESENCE_PENALTY=0.5` (override by setting those env vars before running). The server honors request `temperature`, `top_p`, `presence_penalty` and `frequency_penalty` (`-2..2`, OpenAI semantics); when the request omits them it falls back to `LOCAL_LLM_TEMPERATURE`, `LOCAL_LLM_TOP_P`, `LOCAL_LLM_PRESENCE_PENALTY`, `LOCAL_LLM_FREQUENCY_PENALTY` (defaults `1.0`, `0.95`, `0.0`, `0.0`).

From another terminal you can check or stop it (exact PID from `/home/user/serve.pid`):

```bash
bash scripts/start-serve.sh status    # health + PID
bash scripts/start-serve.sh stop      # stops the running server
```

Manual build and foreground run (alternative):

```bash
# Build the release server (WSL2 Ubuntu 24.04)
cd /mnt/d/Local-LLM
source ~/.cargo/env
cargo oxide build --arch sm_120a -- --release --bin serve

# Run the API server in the foreground
LOCAL_LLM_STEPS=stage_rows,stage_overlap,attention,delta,dense,expert_tiles,mix \
  /home/user/target/local-llm/release/serve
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

## Current tuning (v34)

| Constant | Value | Why |
|---|---|---|
| `PREFILL_CHUNK` | `3072` | v31 sweep on 52K: `3072` `653.8`, `4096` `675.2`, `6144` `646.9 tok/s`; `4096` hurt 200K (`316.3 s` prefill, `3.9 s` decode) by spilling more KV during prefill, so `3072` stays. Full 40-layer chunk CUDA graph (`ChunkScratch.full_graph`) |
| `CHUNK_COLUMNS` | `256` | Tensor-Core dense/expert micro batch width |
| `KvFormat::Fp8` | default on real model | E4M3 KV + per-head `f32` scale, `2×` smaller pages, `4096` pages/layer (`1,048,576` tokens) |
| `PREFILL_Q_COLS` / `PREFILL_ATTN_MIN_COLS` | `4` / `16` | FP16 fallback tile (`4` cols) / threshold for tiled prefill |
| `PREFILL8_Q_COLS` / `PREFILL8_ATTN_THREADS` | `8` / `256` | FP8 `cp.async` double-buffered prefill tile (`KV8_SH` / `KV8_SCALE_SH`) |
| `VRAM_RESERVE_BYTES` | `3456 MiB` | keeps KV for long context in VRAM |
| `VRAM_KV_PAGES_PER_LAYER` / `VRAM_KV_MIN_FREE_BYTES` | `4096` / `64 MiB` | full 1M page table in VRAM when free VRAM allows; host fallback only when VRAM is full |
| `pin_all` / `expert_order` | on when `!swaps_on()` | all 10,240 expert records pinned in host RAM (`~17.3 GiB`) so hot experts can be demoted/promoted without disk I/O |
| `KV_ROOM_MARGIN` / `KV_ROOM_STEP` | `64 MiB` / `256 MiB` | keep `needed + 64 MiB` free; demote experts in `256 MiB` steps (`make_room_for_kv`) |
| `IDLE_VRAM_BYTES` / `LEAST_RESTORE_BYTES` / `CHUNK_SCRATCH_RESERVE_BYTES` | `768 MiB` / `256 MiB` / `640 MiB` | after a prompt is read, idle VRAM above `768 MiB` is filled with the next busiest experts when at least `256 MiB` can be filled, also beyond the open-time `5,234`; experts already in VRAM are copied inside VRAM, not over PCIe; `feed_chunk` reserves `640 MiB` before it allocates its scratch |
| `LOCAL_LLM_TEMPERATURE` / `LOCAL_LLM_PRESENCE_PENALTY` (start-serve.sh) | `0.7` / `0.5` | default sampling when the request omits `temperature`/`presence_penalty`; `frequency_penalty` supported too (`-2..2`), speculative drafts apply penalties row-by-row so acceptance stays consistent |
| `LOCAL_LLM_THINKING_TOKENS` | by effort: low `1024`, high `4096`, other `16384` | most tokens a thought may take; then the server closes the thought and the model answers |
| `LIVE_SLOTS` / `FETCH_SLOTS` | `64` / `24` | VRAM slots per layer that hold recently fetched experts / most experts fetched into them in one round; `pick_experts` replaces the longest unused one on the card |
| `STEP_CONFIDENCE_FLOOR` / `CUM_CONFIDENCE_FLOOR` | `0.20` / `0.10` | adaptive DFlash pruning → buckets `1 / 3 / 7` drafts |
| `LOCAL_LLM_ADAPTIVE_DRAFTS` | default on (`0` = off) | switch adaptive pruning vs fixed 7-token DFlash drafts |
| `CHECKPOINT_STRIDE` | `3072` | delta/PLE/DFlash ring checkpoint every chunk (`48` entries) |
| `MOST_PARKED_BYTES` / `MIN_PARKED_TOKENS` | `8 GiB` / `3072` | host RAM for parked conversations (about `800K` tokens) / the fewest tokens worth parking |
| `IDLE_BEFORE_SAVE` / `MAX_STATIC_PREFIX_TOKENS` | `60 s` / `65536` | quiet time before the live conversation goes to disk / longest static prefix kept |
| `LOCAL_LLM_PROFILE_CHUNK=1` | optional | prints per-chunk dense/ple/mix/delta/attn/moe/experts timings |

## Measured performance

### v34 (2026-12-17)

Taken with `profile` and `serve` on the same PC and the same day, driver `610.88`. "Before" is commit `5fd05b2`. The text of an answer differs a little between the two, because the new kernels add in another order.

| Workload | Before | After |
|---|---|---|
| Short prompt (46 tokens, writes a CSV parser with tests) | `11.78–12.14 ms/tok` | `5.81` and `6.79 ms/tok` in the last two runs, `5.47` at best |
| 47,531 tokens of code, then a review | `16.01 ms/tok` | `8.15 ms/tok` |
| Reading those 47,531 tokens | `37.9 s` | `33.5 s` (other runs `35–40 s`, so about the same) |
| 75K conversation sends 6 requests while a 183K prompt is being read: requests 2 to 6 | `73.1`, `4.8`, `71.6`, `6.1`, `6.4 s` | `4.8`, `2.9`, `6.0`, `4.2`, `4.3 s` |
| The same, until the 183K prompt is answered | `492.7 s` | `328.1 s` |
| First request after a server restart, 75K conversation | — | `2.3 s` (`75,754` of `75,771` tokens kept) |

Where a round of the short prompt goes (`416` rounds before, `424` after):

| Part | Before, ms a round | After, ms a round |
|---|---|---|
| experts: choose, multiply, combine | `20.75` | `5.39` |
| mixes: hyper-connections | `4.30` | `2.46` |
| delta: input projections | `3.01` | `2.25` |
| draft: five layers | `2.38` | `1.86` |
| host: stage n-gram rows | `1.79` | `0.96` (`3.63` in the other run) |
| host: selector and copy scores back | `2.95` | `0.28` |
| answer loop | `1.79` | `0.19` |
| **All parts** | **`44.29`** | **`19.86`** |

The `ms/tok` values, the reading time and the table of parts were taken before the last changes of that day (parked conversations, waiting for freed VRAM and small clean-ups in two kernels) and were not repeated on the final code. The three rows about 75K and 183K conversations come from `serve` with the parked conversations in it.

### Up to v33

| Workload | Time | Rate |
|---|---|---|
| Short 64-tok decode (v31) | `0.8–0.9 s` server (`0.80–0.85 s` wall) | ~`75–80 tok/s`, `61/63` drafts |
| 52,024 tokens cold prefill (v31) | `79.6 s` | `653.8 tok/s` |
| 52K-context 64-tok decode (v31) | `1.7 s` server (`1.74 s` wall, `52,024` hit) | ~`36.8 tok/s` wall |
| 49.2K–104.0K prefill (`54,859` new, v31) | `100.3 s` | `546.9 tok/s` new (`1037.1` total) |
| 104K-context 64-tok decode (v31) | `1.3 s` server (`1.338 s` wall, `104,024` hit) | ~`47.8 tok/s` wall |
| 200K prefill (`101,389` hit, `98,635` new, v31) | `239.4 s` | `412.0 tok/s` new (`835.6` total) |
| 200K-context 64-tok decode (v31) | `3.0 s` server (`3.120 s` wall, `200,024` hit) | ~`20.5 tok/s` wall |
| `200K` promotion (v32) | `promoted 1206 KV pages` (`0` host pages left); decode `2.990 s` wall / `2.9 s` server | prefill `245.6 s` (`401.6 tok/s` new), `21.4 tok/s` wall |
| v33 live serve requests (pre-fix run) | `95,537` tok (hit `57,410`, `5,110` new) `262.0 s` · `100,918` tok (`8,370` new) `316.7 s` · `109,538` tok (`2,899` new) `109.5 s` · `112,603` tok (`1,406` new) `57.8 s` | first demotion at `114,144` tok (`moved 513 MiB of experts to pinned host for KV`) crashed on stale CUDA graph; fixed in `dcb2b23` + regression test |
| v33 `≤200K` fast path | `200K` restores all `5,234` hot experts to VRAM (`64 MiB` restore margin, `free ≈ 150 MiB`) | decode speed same as v32 (`~21.4 tok/s` wall); demotion stays active only above ~200K |
| Live serve with v33 `pin_all` (cold start) | `95,537`-token request prefilled and decoded on the new binary | no OOM; RAM `22.5 GB` used / `33.8 GB` available of `54.9 GiB`; GPU `14.8 GB` used |
| Long-context projections (v33) | `1M` FP8 KV `9.70 GiB` in VRAM after demoting all hot experts | `~30–40 ms/token` decode (`25–30 tok/s`) expected; prefill still O(N²) (`~10–15 min` at 500K, `~40–60 min` at 1M) |
| Preemption: short side request during 52K cold prefill (v32) | `1.637 s` wall (`0.4 s` server, answer `391`) | long job paused at `6,157`, resumed `cache hit 6157`, total `78.49 s`; repeat `0.366 s` |
| 100,524 tokens cold (v28 baseline) | `338.94 s` | `296.6 tok/s` |

- `104K` context finishes with FP8 KV in VRAM (`632 MiB` free at end, vs `264 MiB` in v29). At `200K` v31/v32 spilled the tail KV pages to pinned host during prefill and promoted them back after freeing chunk scratch (`0` host pages left, `150 MiB` free at end); v33 instead demotes hot experts one `512 MiB` step during prefill, then `release_chunk_and_promote` frees chunk scratch and `restore_expert_vram` returns all `5,234` experts to VRAM (`free ≈ 150 MiB`), keeping 200K decode at the v32 speed.
- `check_model ours gpu` at v33: `82.8%` top-1 match (93 positions), `0.1688` mean KL (FP8 KV trades a little top-1 for 2× context headroom). v34: `83.9%` and `0.1873`, measured before the parked conversations were added and not repeated on the final code.
- Pi E2E (`LOCAL_V30_OK`, exit `0`): `9.17 s` wall / `2.2 s` server (`22,301`-token static prefix hit, `32/52` drafts) then `6.89 s` wall / `1.2 s` server (`22,317/22,321` cached, `21/42` drafts, `25` tokens); `static-prefix.ckpt` (`22,301`) and `session-kv.ckpt` (`22,321`) reused.
- Adaptive DFlash on a 220-token coding prompt: adaptive `12.86–13.13 ms/tok` (`177/256` drafts accepted) vs fixed-7 `14.59 ms/tok` (`180/301`).
- Decode profile (`149` tokens, `8.10 ms/tok`): `experts` `56.3%` of wall (`54.3 GB/s` total — latency/occupancy bound), host-side per-round work `~11.7%`, `mixes` `8.1%`, `delta` `8.0%`, `draft` `6.7%`; pinned-expert PCIe `6.8 GB` across 19 rounds (~`10%` of decode time).

## All Metrics

### Hardware, model & measured machine limits

| Metric | Value |
|---|---|
| GPU / VRAM | RTX 5070 Ti 16 GB (`sm_120a`), `16,303 MiB` · peak `896 GB/s` |
| Model | Qwen4-35B-A3B: `40` layers (`30` DeltaNet + `10` full attention), hidden `2,048`, `16` Q heads / `2` KV heads, head dim `256`, vocab `248,320`, `256` experts/layer top-8 = `10,240` experts, context limit `1,048,576` tokens |
| Weights on disk | `47.5 GB` NVFP4 (33 files, `1,466` tensors) vs `113.6 GB` BF16 |
| Placement at open | `5,234` hot experts in VRAM (`8,832 MiB`), `5,006` cold in pinned RAM (`8,447 MiB`); v33 pins copies of all `10,240` experts in host RAM (`~17.3 GiB`) for runtime demotion; dense + `lm_head` + DFlash `Int8Rows` ~`2.3 GB` (vs `4.63 GB` BF16); DFlash 2 drafter `790 MB`; PLE n-gram shards `20.5 GB` mmap (`1.91 GB` scales/codebooks prewarmed) |
| Measured VRAM copy (`bench/results.csv`) | `706.5–759.8 GB/s` (peak `896 GB/s`) |
| Measured RAM read | `52.8–53.8 GB/s` |
| Pinned upload (HtoD) / pageable upload | `54.8–55.4 GB/s` / `17.0–18.0 GB/s` |
| Disk read (WSL ext4 / `/mnt/d`) | `1.67 GB/s` / `0.29 GB/s` |
| Kernel launch latency | `5.0–5.3 ms` per 1,000 empty launches ≈ `~5 µs` each |
| OS page-cache peak during runs | `7,432–7,680 MB` (cap ~`7.5 GB`) |

### Prefill speed & TTFT (time to first token)

| Case | Prompt tokens | New tokens | Prefill time / TTFT | Prefill speed |
|---|---|---|---|---|
| 52K cold prefill | `52,024` | `52,024` | `79.6 s` | `653.8 tok/s` |
| 104K cold prefill | `104,024` | `104,024` | `182.2 s` | `570.8 tok/s` |
| 49.2K→104K extension (cache hit `49,165`) | `104,024` | `54,859` | `100.3 s` | `546.9 tok/s` new (`1037.1` total) |
| 101K→200K extension (cache hit `101,389`) | `200,024` | `98,635` | `245.6 s` | `401.6 tok/s` new (`814.4` total) |
| Short prompt (39 tok) | `39` | `~25` | `~0.25 s` (3-token reply total `0.42 s` wall) | — |
| Pi static prefix hit | `22,321` | `20` | `2.2 s` server for 39 output tokens (`9.17 s` wall incl. Pi CLI) | — |
| Pi cached repeat | `22,321` | `4` | `1.2 s` server for 25 output tokens (`6.89 s` wall) | — |
| Side request during 52K cold prefill (preemption) | `39` | `3` | `0.4 s` server / `1.637 s` wall | long job paused at `6,157`, resumed `cache hit 6157`, finished `78.49 s` |
| Repeat 52K `max_tokens=1` | `52,024` | `0` | `0.366 s` wall (`cache hit 52,020/52,024`) | — |
| Chunk sweep (52K prefill) | — | — | `3072`: `79.6 s` · `4096`: `77.1 s` · `6144`: `80.4 s` | `653.8` / `675.2` / `646.9 tok/s`; kept `3072` because `4096` hurt 200K (`316.3 s` prefill, `3.9 s` decode) |
| v28 cold baseline (100,524 tokens) | `100,524` | `100,524` | `338.94 s` | `296.6 tok/s` |

### Decode speed (tokens/sec & ms/token)

| Case | Context tokens | Output tokens | Time | Decode rate | ms/token | Draft acceptance |
|---|---|---|---|---|---|---|
| Short greedy decode | `35` | `64` | `0.8–0.9 s` server (`0.80–0.85 s` wall) | `75–80 tok/s` | `12.5–13.3` | `61/63` (`96.8%`) |
| Coding prompt, adaptive drafts | `72` | `220` | `2.83–2.89 s` wall warm | `76–78 tok/s` | `12.86–13.13` | `177/256` (`69.1%`) |
| Coding prompt, fixed 7 drafts | `72` | `220` | `3.21 s` wall warm | `68.6 tok/s` | `14.59` | `180/301` (`59.8%`) |
| 52K-context decode | `52,049` | `64` | `1.7 s` server / `1.74 s` wall | `~37–38 tok/s` | `~27.2` (wall) | `56/56` (`100%`) |
| 104K-context decode | `104,049` | `64` | `1.3 s` server / `1.338 s` wall | `~47.8 tok/s` | `~20.9` (wall) | `56/56` (`100%`) |
| 200K-context decode (v32, all KV in VRAM) | `200,049` | `64` | `2.9 s` server / `2.990 s` wall | `~21.4 tok/s` | `~46.7` (wall) | `61/63` (`96.8%`) |
| Pi static-prefix turn | `22,321` | `39` | `2.2 s` server / `9.17 s` wall | — | — | `32/52` (`61.5%`) |
| Pi cached repeat | `22,321` | `25` | `1.2 s` server / `6.89 s` wall | — | — | `21/42` (`50%`) |
| Pi cold static-prefix rebuild (v30) | `22,321` | `208` | `54.0 s` server / `64.4 s` wall | — | — | — |
| Profile run (`Count 1..40`) | `~60` | `149` (19 rounds) | `1.26 s` | — | `8.10` | — |

Long-context changes: 52K decode wall `2.52 → 1.74 s`, 104K decode `1.676 → 1.338 s`, 200K decode `5.12 → 2.99 s` (`v30 → v31/v32`).

After a prompt is read, `restore_expert_vram` fills the VRAM above `768 MiB` free with the next busiest experts, when that is at least `256 MiB` (v34). While a prompt is read, `make_room_for_kv` takes experts out in `256 MiB` steps for scratch and KV. So a short context runs with more than the `5,234` experts of the open, and a long one with fewer while its KV stays in VRAM.

### Quality & accuracy metrics

| Metric | Value |
|---|---|
| `check_model ours gpu` top-1 match | `83.9%` of `93` positions at v34 (v33: `82.8%`; v29 FP16 KV: `84.9%`; v4 CPU baseline: `79.6%`) |
| `check_model ours gpu` mean KL | `0.1873` at v34 (v33: `0.1688`; v29 FP16 KV: `0.1962`; v4 baseline: `0.1976`); run time `44 s` |
| Reference parity | CPU full model vs answer key: all layers within `0.1%`; tiny-model F32 tests pass |
| Quantization relative error (`compare_radixark`) | `gate_proj` `0.0942` (RadixArk `0.0884`), `up_proj` `0.0944` (`0.0887`), `down_proj` `0.0947` (`0.0849`); sampled experts `0.094–0.095`; n-gram tables `0.0257`; tensor scales identical |
| Deterministic checks | `17 * 23 → 391`; capital of France → `Paris`; count `1..50` exact |
| Expert placement hit | `5,234` VRAM / `5,006` pinned (`51.1%` / `48.9%` of experts); held-out router picks `95.6%` VRAM; count-prompt profile picks `41,611` VRAM vs `7,029` pinned (`85.5%` / `14.5%`) |
| Prefix cache hits | static `22,250` tokens; session `57,410` tokens; earlier runs: `22,301/22,321`, `52,024`, 104K extension `49,165/104,024`, 200K `101,389/200,024`, Pi repeat `22,317/22,321`, 52K repeat `52,020/52,024` |
| 200K KV promotion | `promoted 1206 KV pages from pinned host to VRAM (0 host pages left)` |

### VRAM, KV & memory metrics

| Metric | Value |
|---|---|
| VRAM total / free after model open | `16,303 MiB` / `~3,188 MiB` |
| KV format | FP8 E4M3 + per-head `f32` scale: `133,120 B` per 256-token page slab vs `262,144 B` FP16 (`2×` smaller) |
| KV geometry | `10` attention layers, `2` KV heads, head dim `256`, `256`-token pages, `4096` pages/layer (`1,048,576` tokens) |
| Long-context KV size (FP8) | `200K` `1.94 GiB` · `500K` `4.85 GiB` · `1M` `9.70 GiB` (`10,400 B/token` across 10 layers) |
| Pinned expert host memory (v33) | all `10,240` experts `~17.3 GiB` pinned (`5,234` hot `8.6 GiB` demoted on demand); RAM `54.9 GiB` total |
| Free VRAM after 52K | `~1,085 MiB` |
| Free VRAM after 104K | `632 MiB` |
| Free VRAM after 200K (post-promotion) | `150 MiB`, `0` host KV pages left; v33 restores all `5,234` hot experts (`64 MiB` restore margin), so 200K decode matches v32 |
| Host KV spill | hot experts are demoted to pinned host first (`256 MiB` steps) so KV stays in VRAM as long as possible; host spill only if all experts are already demoted; `release_chunk_and_promote` frees chunk scratch then promotes any host KV pages back |
| Chunk scratch | `PREFILL_CHUNK = 3072` tokens × `CHUNK_COLUMNS = 256` micro-batches, full 40-layer CUDA graph; up to `96` pinned experts of the next layer are staged into VRAM while the current layer runs; `feed_chunk` reserves `640 MiB` before allocating it |
| Checkpoint files (`LLMCKPT3`) | `static-prefix.ckpt` (`22,250` tokens loaded), `session-kv.ckpt` (`57,410` tokens loaded); background `DiskWriter` thread on a dedicated CUDA stream |

### Bandwidth & per-part profile (decode, `149` tokens, `19` rounds, `8.10 ms/tok`)

| Part | ms | ms/round | % of wall | MB/round | GB/s |
|---|---|---|---|---|---|
| experts: choose, multiply, combine | `708.8` | `37.30` | `56.3%` | `2,027.07` | `54.3` |
| mixes: hyper-connections | `101.9` | `5.36` | `8.1%` | `340.87` | `63.6` |
| delta: input projections | `68.2` | `3.59` | `5.4%` | `1,012.29` | `281.9` |
| delta: conv and state step | `32.0` | `1.68` | `2.5%` | `131.73` | `78.3` |
| attention: projections | `17.5` | `0.92` | `1.4%` | `273.08` | `295.6` |
| attention: attend over the cache | `10.9` | `0.58` | `0.9%` | `2.36` | `4.1` |
| router: expert scores | `11.7` | `0.61` | `0.9%` | `21.01` | `34.2` |
| shared expert | `27.0` | `1.42` | `2.1%` | `126.40` | `88.8` |
| taps and fill: drafter input | `5.7` | `0.30` | `0.5%` | `26.23` | `87.2` |
| head: logits | `16.6` | `0.87` | `1.3%` | `513.78` | `589.7` |
| draft: five layers | `69.1` | `3.64` | `5.5%` | `246.81` | `67.8` |
| draft: head logits | `14.6` | `0.77` | `1.2%` | `509.55` | `662.9` |
| draft: projection | `0.4` | `0.02` | `0.0%` | `0.53` | `26.7` |
| PLE: per-layer input | `8.8` | `0.47` | `0.7%` | `21.01` | `45.2` |
| Host: stage n-gram rows | `34.7` | `1.83` | `2.8%` | — | — |
| Host: copy scores back | `35.5` | `1.87` | `2.8%` | — | — |
| Host: selector | `26.9` | `1.42` | `2.1%` | — | — |
| Host: commit kept state | `27.6` | `1.46` | `2.2%` | — | — |
| Host: answer loop (argmax/decode/print) | `16.3` | `0.86` | `1.3%` | — | — |
| Host: reading the marks | `6.7` | `0.35` | `0.5%` | — | — |
| Host: graph capture | `8.7` | `0.46` | `0.7%` | — | — |
| Host: stage / roll back / engine rest | `~9.0` | `~0.47` | `0.7%` | — | — |
| **Total** | **`1,259.6`** | **`66.29`** | **`100%`** | — | — |

- Pinned-expert PCIe: `6,812.5 MB` across `19` rounds (`~358 MB/round`, ~`10%` of decode wall at the measured `~35 GB/s` pinned read ceiling).
- Expert pick homes on the count prompt: `41,611` VRAM vs `7,029` pinned; held-out evaluation `95.6%` VRAM.
- Prefill profile (`4K` context chunk): `experts ~0.72 s`, `delta ~0.48 s`, `mix ~0.45 s`, `moe_dense ~0.18 s`, `attn ~0.13–0.22 s` per chunk.

## Repository layout

| Path | Contents |
|---|---|
| `src/` | Rust engine: CPU reference, CUDA kernels, KV cache, serve API, tool calls |
| `src/gpu/model.rs` | Model loading, layers, chunk prefill, checkpoints |
| `src/gpu/kv.rs` | FP8/FP16 Paged KV cache (`Arc<PagePair>` CoW + VRAM/pinned fallback) |
| `src/gpu/dense.rs` | INT8 dense Tensor-Core matmul dispatch |
| `src/gpu/tests.rs` | GPU kernel and model parity tests (split from `mod.rs` in v30) |
| `src/answer.rs` | Sampling, decoding, prefix cache and state ring |
| `src/sessions.rs` | Conversations parked in host RAM and the choice of the best start |
| `src/bin/serve.rs` | OpenAI-compatible HTTP server |
| `docs/human/` | Thai user notes per version (`v34.md` latest, `README.md` changelog) |
| `docs/agent/` | English technical notes, memory, architecture (`v34.md` latest) |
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

- All 10,240 experts cannot fit in 16 GB VRAM at 4-bit (`~17.3 GB` experts alone); placement at open is `5,234` VRAM / `5,006` pinned RAM. With `pin_all` (v33) every expert record is also pinned in host RAM (`~17.3 GiB` total) so hot experts can be demoted/promoted at runtime.
- **500K–1M context (v33)**: the KV page table covers `4096` pages/layer = `1,048,576` tokens. `VRAM_KV_PAGES_PER_LAYER` is now `4096`; VRAM is the only limit. To fit long KV, `make_room_for_kv` demotes hot experts to pinned host (`256 MiB` steps, logs `moved N MiB of experts to pinned host for KV`) and `restore_expert_vram` brings them back after prefill/clear. Memory math: fixed VRAM `~5.2 GiB` + hot experts `8.6 GiB` + chunk scratch `~0.45 GiB`; `500K` KV `4.85 GiB` (demotes `~2,000` experts, `~3,200` stay in VRAM); `1M` KV `9.70 GiB` (demotes all `5,234` hot experts, `14.9 / 15.92 GiB` used, `~500` experts restore after chunk release). `restore_expert_vram` keeps `768 MiB` free (v34). Decode at 1M is expected `~30–40 ms/token` (`25–30 tok/s`), prefill remains O(N²) (`~10–15 min` at 500K, `~40–60 min` at 1M).
- **Freed VRAM comes back late**: `cuda-core` frees dropped buffers on its own thread, so the free VRAM reads too low right after a drop. `finish_vram_frees` waits for that thread before the engine decides how many experts must leave; without it, experts moved out and back on every switch between long conversations.
- **Why only 200K before**: FP8 KV `1024` pages/layer (`262,144` tokens cap) and 16 GB VRAM alongside `5,234` hot experts/scratch meant only `~200K` tokens stayed in VRAM (`150 MiB` free at 200K); beyond that KV spilled to pinned host and every attention read crossed PCIe (`35–55 GB/s`), giving `~0.1–0.3 s/token` decode and hours of prefill at 500K–1M. v33 removes the page cap and frees VRAM by demoting experts instead of spilling KV.
- **Long-context cache**: a conversation of any length is parked in host RAM when another one takes over, and saved to `session-kv.ckpt` after `60 s` of quiet; a server stopped sooner than that after an answer reads the tokens since the last save again. Only the last conversation is saved to disk.
- **Repeated reasoning loops**: at very long context (`~160K+`) the model can spiral on the same planning text until `max_tokens` (`32768`-token run observed at ~`160K` context, finish `length`). `start-serve.sh` now defaults to Qwen-style thinking sampling (`temperature 0.7`, `presence_penalty 0.5`) and the server supports `frequency_penalty` too; keeping Pi `maxTokens` moderate (e.g. `8192–16384`) and starting a fresh/compacted conversation when context grows large bounds any loop. Existing Pi agents/extensions (`tiger-*`, `orca-*`) are untouched.
- FP8 KV reduces top-1 parity slightly (`check_model`: `84.9% → 82.8%`, mean KL `0.1962 → 0.1688`); FP16 KV remains available when captures are off (tiny models).
- Prefix cache files changed to `LLMCKPT3`; older `LLMCKPT1` and `LLMCKPT2` `static-prefix.ckpt` / `session-kv.ckpt` are skipped and rebuilt on first run.
- A parked or saved conversation costs one copy from host RAM to VRAM when it returns (about `1 s` per `75K` tokens).

## Documentation

- [docs/human/v34.md](docs/human/v34.md) — Thai summary of v34 work and benchmarks
- [docs/agent/v34.md](docs/agent/v34.md) — English technical details (v34)
- [docs/human/v33.md](docs/human/v33.md) — Thai summary of v33 work and long-context support
- [docs/agent/v33.md](docs/agent/v33.md) — English technical details (v33)
- [docs/human/v32.md](docs/human/v32.md) — Thai summary of v32 work and benchmarks
- [docs/agent/v32.md](docs/agent/v32.md) — English technical details (v32)
- [docs/human/v31.md](docs/human/v31.md) — Thai summary of v31 work and benchmarks
- [docs/agent/v31.md](docs/agent/v31.md) — English technical details (v31)
- [docs/human/v30.md](docs/human/v30.md) — Thai summary of v30 work and benchmarks
- [docs/agent/v30.md](docs/agent/v30.md) — English technical details (v30)
- [docs/human/v29.md](docs/human/v29.md) — Thai summary of v29 work and benchmarks
- [docs/agent/v29.md](docs/agent/v29.md) — English technical details (v29)
- [docs/human/v28.md](docs/human/v28.md) — Thai summary of v28 work and benchmarks
- [docs/agent/v28.md](docs/agent/v28.md) — English technical details (v28)
- [docs/human/README.md](docs/human/README.md) — all versions changelog
- [docs/agent/memory.md](docs/agent/memory.md) — agent memory index
