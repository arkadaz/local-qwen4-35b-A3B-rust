# Qwen4-35B-A3B in Rust: a learning plan

> **Historical learning plan (2026-12-10).** For the single current reference — what the project is, how to run it, tuning, benchmarks, and docs — see [README.md](README.md). Latest work: [docs/human/v28.md](docs/human/v28.md).

Written 2026-12-10.

**Goal:** run [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) on this PC with our own Rust code, using NVFP4 weights, and reach it from Windows apps at `http://localhost:8000/v1`.

**Why from scratch:** so you understand every part. We write the model, the 4-bit format, the GPU kernels and the memory manager ourselves.

**This PC:** RTX 5070 Ti (16 GB VRAM), Ryzen 7 9700X, 54 GiB RAM and 12 cores given to Ubuntu (WSL2), 331 GB free on C:.

Numbers marked *(estimate)* are my calculations from the model's config. A step later in the plan measures each one.

---

## 1. How to use this plan

- Work from top to bottom. Every phase ends with something that runs.
- **Correct first, then fast.** Every fast version is checked against a slow version that is already correct.
- **Change one thing at a time**, and measure it.
- **Predict before you measure.** The gap between your guess and the result is the lesson.

### The loop for every step

1. **Learn:** the idea, in a few lines.
2. **Predict:** write your guess in `journal.md` (a time, a size or an error).
3. **Build:** small pieces of code, each one readable in a sitting.
4. **Check:** compare with the answer key. A step is not done until it matches.
5. **Measure:** run the benchmark and add a line to `bench/results.csv`.
6. **Explain:** one line in the journal on why your guess was right or wrong.

### Keep the code simple

Every piece of code is the simplest version that still shows the core idea.

- **Plain code:** functions and structs. No traits, generics or macros unless a step can't work without them.
- **Plain names** from the model, such as `expert_forward` or `delta_net_step`.
- **One file per idea**, with short functions.
- **f32 for all CPU math.** Only stored weights use smaller formats.
- **Settings are constants** at the top of a file, not a config system.
- **Errors stop the program** with a clear message (`expect("…")`).
- **Few libraries:** `memmap2`, `serde_json`, `rayon`, `tokenizers`, `minijinja` and `axum`, plus cuda-oxide. We write the number formats ourselves.
- **Every kernel starts simple:** one thread per output, no tricks.
- **The fast version sits beside the simple one**, never replacing it, so you can compare the two and check one against the other.

---

## 2. Where we are

| Status | Item |
|---|---|
| Done | WSL2 and Ubuntu 24.04, with `.wslconfig` (56GB RAM, 12 processors, 32GB swap) |
| Done | CUDA 13.3; a test program for `sm_120` ran on the 5070 Ti |
| Done | LLVM 21 and Clang 21, with the NVIDIA GPU backend |
| Done | Ubuntu account `user` |
| Done | Rust 1.99.1, and cuda-oxide v0.5.0 in `~/cuda-rust`; `vecadd` ran on the 5070 Ti as `sm_120a` |
| Done | Python answer-key tools in `~/venvs/answer-key`; transformers 5.27.0 loads the Qwen4 config |
| Done | Phase 1: feel speed. The numbers are in `journal.md` and `bench/results.csv` |
| Done | Phase 2: read the model files. 1,466 tensors and 113,646,523,896 bytes, matching the index |
| Next | Phase 3: NVFP4 from scratch |

---

## 3. The model on one page

| Fact | Value |
|---|---|
| Layers | 40: 30 Gated DeltaNet layers and 10 sparse attention layers (every 4th: 3, 7, … 39) |
| Hidden size | 2,048 numbers per token |
| Vocabulary | 248,320 tokens |
| Experts | Every layer: 256 experts, 8 chosen per token, plus 1 shared expert. Each expert's inner size is 512 |
| Sparse attention | 16 query heads, 2 key/value heads, head size 256, rotary position on 64 of 256 numbers. An "indexer" picks up to 2,048 past tokens to look at |
| DeltaNet | 16 key heads and 32 value heads of size 128. Keeps a fixed-size memory instead of a growing cache |
| N-gram table | 20.48 billion numbers in 128 parts, inside layer 1. 41 GB in BF16, 20.5 GB in FP8 |
| Also | Hyper-connections (`hc_count` 4), a 1-layer draft module (MTP), a 27-block vision encoder |
| Context | Up to 1,048,576 tokens |
| Original files | 113.6 GB in BF16, 33 files |

**How the experts are stored**

From the model's Python code (`modeling_qwen4_moe.py`, in the answer-key environment), and the shapes match the file headers:

| Tensor in layer N | Shape | Dimensions | Reading it |
|---|---|---|---|
| `mlp.experts.gate_up_proj` | [256, 1024, 2048] | [expert, out, in] | rows 0-511 of `out` are gate, rows 512-1023 are up (`modeling_qwen4_moe.py:676`, `:698`) |
| `mlp.experts.down_proj` | [256, 2048, 512] | [expert, out, in] | `modeling_qwen4_moe.py:677`, `:700` |

The n-gram table is in layer 1, counting from 0: `ple_layer_ids` is `[2]` and counts layers from 1 (`modeling_qwen4_moe.py:1534`).

**One token's path**

```
token id ──► word table lookup (RAM)
             │
             ▼   repeated for 40 layers
   ┌───────────────────────────────────────────────────┐
   │ mixer:  Gated DeltaNet (30 layers)                │
   │     or  sparse attention + KV cache (10 layers)   │
   │ layer 1 only: n-gram table lookup                 │
   │ MoE:    router picks 8 of 256 experts, + 1 shared │
   │ (hyper-connections mix the streams around blocks) │
   └───────────────────────────────────────────────────┘
             │
             ▼
   final norm ──► lm_head ──► 248,320 scores ──► pick the next token
```

---

## 4. Where each part lives

The sizes come from the file headers (`cargo run --release --bin inventory`). NVFP4 sizes count 4.5 bits per weight: 4 bits, plus an 8-bit scale for every 16 weights. A row marked *(estimate)* is still my calculation from the config.

### Sizes that decide everything

| Item | Size |
|---|---|
| One expert in NVFP4 | 3,145,728 weights = 1,769,472 bytes ≈ 1.77 MB |
| All 10,240 experts in NVFP4 | 32,212,254,720 weights ≈ 18.12 GB |
| Experts used per token (8 × 40 layers) | 320 experts ≈ 0.57 GB |
| Always-on 16-bit weights (DeltaNet 2.02 GB, attention 0.57, shared experts and routers 0.29, hyper-connections 0.69, lm_head 1.02, n-gram parts 0.04) | 4,633,586,200 bytes ≈ 4.63 GB |
| KV cache per token (10 layers × K and V × 2 heads × 256 × 2 bytes) *(estimate)* | 20 KB, plus ≈ 2.5 KB of indexer keys |
| DeltaNet memory (30 layers, FP32) *(estimate)* | ≈ 61 MB in total, whatever the context length |

### VRAM: 16 GB *(estimate)*

| Part | Size |
|---|---|
| Already used by Windows | 1.7 GB |
| Always-on 16-bit weights | 4.63 GB |
| KV cache for 16K tokens, and DeltaNet memory | ≈ 0.5 GB |
| CUDA itself and working buffers | ≈ 1 GB |
| **Expert cache** | **≈ 8.2 GB, about 4,600 of the 10,240 experts** |

At first, the vision encoder and the draft module stay out of VRAM. The word table stays in RAM too, since each token needs only one row from it.

### RAM: 54 GiB in Ubuntu *(estimate)*

| Part | Size |
|---|---|
| All experts in NVFP4 | 18.12 GB |
| N-gram table in FP8 | 20.48 GB (one byte per number, the row scales are not counted yet), or read from disk and let Linux keep the used parts in memory |
| Word table in BF16 | 1.02 GB |
| Program, buffers, Linux | ≈ 3–5 GB |

That's about 43 to 45 GB (39.6 GB of tables plus 3–5 GB), so it fits.

### Disk

The original model (113.6 GB), our NVFP4 version (≈ 46.9 GB: 18.12 GB of experts at 4.5 bits, 20.48 GB of n-gram table in FP8, 8.26 GB of everything else unchanged) and the answer keys (a few GB) total about 165 GB. Ubuntu's disk file is on C:. It grows as files are added and does not shrink by itself.

### Speed limits: do this math before optimizing *(estimate)*

- Each new token reads about 5.2 GB from VRAM: 4.63 GB of always-on weights plus 0.57 GB of experts.
- The 5070 Ti reads at most 896 GB/s, so the best possible speed is about **170 tokens/s**, if every expert were already in VRAM. Real engines get a part of that.
- If all 320 experts must come from RAM, the copy runs at the 53.4 GB/s that Phase 1 measured from pinned memory (16.4 GB/s from normal memory), so copying alone takes 10.6 ms. That limits speed to about **94 tokens/s**. **The expert cache hit rate decides the speed.**
- The 16-bit weights are most of the bytes read per token. Making them 8-bit is one of the biggest wins (Phase 10).

---

## 5. Project layout

```
D:\Local-LLM\                (Ubuntu: /mnt/d/Local-LLM)
  PLAN.md                    this plan
  journal.md                 your predictions and results
  Cargo.toml                 one Rust package
  scripts/download.sh        download the original files, resumes what is partly there
  src/
    formats.rs               BF16, FP8, FP4 and NVFP4 blocks
    weights.rs               safetensors reader
    cpu/                     the slow, correct model, one file per block
    gpu/                     cuda-oxide kernels and the GPU engine
    bin/
      inventory.rs           list every tensor
      quantize.rs            original model → our NVFP4 files
      generate.rs            write text from a prompt
      serve.rs               API on port 8000
      bench.rs               speed experiments
  answer-key/                Python scripts that make the answer keys
  bench/results.csv          every measurement
  docs/blocks/               one page per model block, in your words

Inside Ubuntu (fast Linux disk):
  ~/models/qwen4-original/   original files from Hugging Face
  ~/models/qwen4-ours/       our NVFP4 files
  ~/golden/                  answer keys
  ~/target/                  build output (CARGO_TARGET_DIR)
```

Source code stays in `D:\Local-LLM` so you can see it from Windows. Phase 1 measures how much slower `/mnt/d` is. If builds or the editor feel slow, move the source to `~/local-llm`.

**Python is used only to make answer keys**, never in the running program. The Python code in the `transformers` library is the official definition of this model, so it is the only reliable way to check our numbers.

---

## 6. The phases

### Phase 0: Tools

**Goal:** Rust code runs on your GPU.

1. **You:** create the Ubuntu account.
2. Install Rust 1.99.1 with `rust-src`, `rustc-dev` and `llvm-tools`. Install `cargo-oxide` from `github.com/NVIDIA/cuda-rust`, then run `cargo oxide doctor`.
3. Run the `vecadd` example with `--arch sm_120a` on the 5070 Ti. This decides whether cuda-oxide works on WSL2 and your card. If not, see the risks section.
4. Answer-key setup in Python: `uv`, PyTorch for the CPU, a `transformers` version that knows Qwen4, `safetensors`, and `huggingface_hub` (for downloads).
5. Open the folder in VS Code from Ubuntu (`cd /mnt/d/Local-LLM && code .`) so the editor uses the Linux tools.

**Done when:** `vecadd` gives the right answer on the 5070 Ti, and Python can load the Qwen4 config.

### Phase 1: Feel speed

**Goal:** measure this PC's limits. Every later decision uses these numbers.

**Learn:** making new tokens (decode) is limited by memory speed. Reading the prompt (prefill) is limited by math speed. Every kernel launch also has a fixed cost.

1. **Memory speeds:**
   - VRAM read, by a kernel reading a 1 GB buffer. Compare with 896 GB/s.
   - RAM read by the CPU, with all cores.
   - RAM to VRAM copy, from normal memory and from pinned memory.
   - The largest pinned buffer WSL2 allows. NVIDIA's WSL notes say pinned memory is limited.
   - Disk read from the Linux disk and from `/mnt/d`.
2. **Launch cost:** time 1,000 empty kernels.
3. **The ladder.** Use a real model shape: a DeltaNet projection of 8,192 × 2,048.
   - Try 1: one CPU core.
   - Try 2: all cores.
   - Try 3: a simple GPU kernel, one thread per output number.
   - Try 4: a better memory order, where neighboring threads read neighboring addresses.
   - Try 5: tiles in shared memory, so data is read once and used many times.
   - Tries 6 (tensor cores) and 7 (NVFP4) come in Phase 10.

   Run each try twice: the matrix times 1 vector (like decode) and times 512 vectors (like prefill). Predict which tries help which case.
4. Make a chart of every try against the limits from step 1.

**Done when:** all numbers are in `bench/results.csv`, and the journal explains your two biggest surprises.

### Phase 2: Read the model files

**Goal:** know every tensor: its name, shape, type, size and file.

**Learn:** a `.safetensors` file is 8 bytes giving the header length, a JSON header, then raw numbers. BF16 is the top half of an FP32 number.

1. Download only the small files: `config.json`, the tokenizer files and `model.safetensors.index.json`.
2. Fetch only the header of each of the 33 files with `curl --range`, a few MB in total instead of 113.6 GB.
3. Write the safetensors reader by hand, using `memmap2` and no safetensors library. Then compare it with the `safetensors` crate.
4. **Inventory:** group the tensors (experts, n-gram table, attention, DeltaNet, embeddings, vision, MTP) and total each group. The grand total must equal the index's `total_size` of 113,646,523,896 bytes.
5. Download only the files holding layer 0 (the first DeltaNet layer) and layer 3 (the first attention layer).
6. Find the exact layout of the fused expert tensors (`experts.gate_up_proj` and `experts.down_proj`): which dimension is the expert and which is the input.
7. Replace the estimates in section 4 with real numbers.

**Done when:** the inventory matches the total, and the memory map uses real sizes.

### Phase 3: NVFP4 from scratch

**Goal:** our own 4-bit model files, made by our own Rust quantizer.

**Learn:** NVFP4 stores each weight in 4 bits. The only values are ±0, 0.5, 1, 1.5, 2, 3, 4 and 6 (the E2M1 format). Each block of 16 weights shares one 8-bit scale (FP8 E4M3), and each tensor has one 32-bit scale on top. That's about 4.5 bits per weight.

1. **Number formats:** encode and decode BF16, FP8 E4M3 (largest value 448) and FP4 E2M1. Test every possible FP8 and FP4 value.
2. **One block:** the scale is the largest value in the block divided by 6, stored in FP8. Each weight divided by the scale is rounded to the nearest FP4 value.
3. **Two levels:** add the per-tensor scale so the block scales use FP8's range well. Show what goes wrong without it.
4. **One expert from layer 0:** quantize, dequantize and measure the error. Compare blocks of 16, blocks of 64, one scale per tensor, FP8 and plain 4-bit integers. Predict the ranking first.
5. Pack two weights per byte. Write our own files in safetensors format, then read them back.
6. Download the full original (113.6 GB) into `~/models/qwen4-original`.
7. **Streaming quantizer:** process one tensor at a time, so RAM use stays at a few GB. Measure the peak.
   - Experts → NVFP4.
   - N-gram table → FP8, with one scale per row.
   - Everything else → copied unchanged as BF16.
   - This is the same recipe as the ready-made RadixArk NVFP4 version.
8. **Sanity check:** our total should be near RadixArk's 46.9 GB. Write an error report for each layer.
9. *Optional:* compare our error with RadixArk's on the same expert. They tuned their rounding with sample text; we use plain rounding.

**Done when:** `~/models/qwen4-ours` exists, the error report looks sane, and the quantizer's peak RAM is known.

### Phase 4: The answer key

**Goal:** the true numbers to check our Rust code against.

**Learn:** the model's Python code in `transformers` is its real definition. The model card and config only describe it.

1. Read the Qwen4 MoE model code together, one block at a time: DeltaNet, sparse attention and its indexer, the router, experts and the shared expert, hyper-connections, the n-gram table and MTP. Write one page per block in your own words in `docs/blocks/`.
2. **Tiny model:** the same code with random weights, 2 layers (1 DeltaNet, 1 attention) and 8 experts. Save the weights and every intermediate result. It runs in seconds, and it's what our first tests use.
3. **One real layer:** load one layer from the original files, run a fixed input through it, and save the input, the intermediate results and the output.
4. **Whole model, one layer at a time:** load a layer, run it, free it, and move on, for a few short prompts. Save the result after every layer and the final scores. Layer 1 needs the 41 GB n-gram table, so close other programs. It's slow, but it runs only once.
5. **Compare tool in Rust:** for two tensors, report how similar they are (cosine similarity) and the largest difference, and point to the first block that disagrees.

**Done when:** `~/golden` holds answer keys for the tiny model, layers 0 and 3, and 3 full prompts.

### Phase 5: A correct model on the CPU

**Goal:** the first text written by your own code. Slow is fine.

Build in this order. Check each block against the tiny model first, then against the real layer.

1. Word table lookup and RMSNorm.
2. One expert (SwiGLU), reading NVFP4 and dequantizing as it goes. Then the shared expert and its gate.
3. The router: scores, top 8 and their weights.
4. Gated DeltaNet, one token at a time: the convolution state and the delta-rule memory update.
5. Sparse attention:
   - q and k norms.
   - Rotary position on 64 of 256 numbers.
   - The indexer, which picks up to 2,048 past tokens.
   - A KV cache as a plain `Vec`.
6. Hyper-connections.
7. N-gram table lookup in layer 1, with the table read from disk via `mmap`.
8. Final norm, `lm_head` and sampling (temperature, top-p, top-k).
9. Tokenizer (`tokenizers` crate) and chat template (`minijinja` crate), with thinking on and off.
10. **Full check:** compare the scores with the whole-model answer key. Measure what NVFP4 costs in quality: how often our top choice matches the original's, and the KL divergence (a measure of how much the probabilities differ).
11. Measure tokens/s, then spread the work over all cores. Compare with the RAM speed limit from Phase 1.

**Milestone:** the first sentence from your code.

### Phase 6: GPU kernels with cuda-oxide

**Goal:** the same model on the 5070 Ti. The CPU version is now the answer key for each kernel.

1. Upload the always-on weights. Write RMSNorm and the other small kernels.
2. BF16 matrix × vector. Measure the percentage of 896 GB/s it reaches.
3. NVFP4 matrix × vector: unpack and scale inside the kernel, with 4-bit weights and 16- or 32-bit math. Predict the speedup over BF16.
4. MoE: the 8 chosen experts in one kernel launch.
5. The DeltaNet memory update.
6. Attention for one new token across the cache. Split the cache across blocks of threads, then combine the parts (this is called flash-decoding). Add the indexer.
7. Router top-k, hyper-connections and `lm_head` on the GPU.
8. **Baseline expert loading:** copy the 8 chosen experts from RAM for every layer and every token, with no cache yet. Measure tokens/s and how much time is spent copying.

**Done when:** the GPU output matches the CPU output, and a timeline shows where the time goes.

### Phase 7: The RAM and VRAM manager

**Goal:** keep the most used experts in VRAM.

1. **VRAM arena:** allocate one block at startup and hand out pieces of it. Print the VRAM map at startup.
2. **Pinned RAM:** pin all experts in RAM so the GPU can copy from them directly. If WSL2 limits pinning (found in Phase 1), copy through small pinned buffers instead.
3. **Record routing:** save which experts are picked on real text. Then simulate a least-recently-used cache in plain Rust, from 0 to 10,240 slots, and chart the hit rate against the slot count. Predict the curve first.
4. **Expert cache:** on a miss, evict the slot used longest ago. Finding it by scanning every slot is fast enough for a few thousand slots. Its live hit rate must match the simulation.

   ```rust
   struct ExpertCache {
       slots: DeviceBuffer<u8>,            // VRAM for every slot, allocated once
       slot_of: HashMap<ExpertId, usize>,  // which slot holds an expert
       owner: Vec<Option<ExpertId>>,       // which expert each slot holds
       last_used: Vec<u64>,                // when each slot was last used
   }
   ```

5. **Overlap:** copy on one stream while computing on another. Use events so a slot is never evicted while a kernel still reads it.
6. **Experiments:** try other eviction rules (least frequently used, a fixed share per layer). Try prefetching: run the next layer's router early to guess its experts, and measure how often the guess is right.
7. Chart tokens/s against the number of cache slots.

**Done when:** you have the chart and can explain its shape.

### Phase 8: KV cache and prompt processing

**Goal:** long prompts work and start quickly.

1. **GPU KV cache:** one buffer per layer, allocated once for the longest context, including the indexer keys. Rewind by lowering a length counter.
2. **Prefill in chunks of 512 tokens:** now it's matrix × matrix. Measure the time to the first token separately from tokens/s.
3. **DeltaNet over a chunk:** first one token at a time, then the chunked form, which is faster but harder math. Check against the answer key.
4. **Experts during prefill:** a chunk uses many experts, so load each needed expert once per chunk.

**Done when:** a 4,000-token prompt works, and you can explain why prefill and decode hit different limits.

### Phase 9: Serve on port 8000

**Goal:** chat from Windows apps with your engine.

1. An HTTP server (`axum`) with `/v1/models` and `/v1/chat/completions`, with streaming.
2. One request at a time, using a queue.
3. Sampling defaults from the model card:
   - Thinking: temperature 1.0, top-p 0.95, top-k 20.
   - Non-thinking: temperature 0.7, top-p 0.8, top-k 20, presence penalty 1.5.
   - Return the thinking text separately.
4. Test from Windows: first `curl`, then VS Code and Cline pointed at `http://localhost:8000/v1`.

**Milestone:** your engine answers in a Windows app.

### Phase 10: Make it fast

**Rule:** look at the timeline in Nsight Systems (`nsys`, installed with CUDA) first. Fix the biggest slice, then measure again. Use Nsight Compute (`ncu`) to study one kernel. (Changed: on this PC `nsys` and `ncu` crashed Windows three times, so the timeline is now the table of our own `profile` program.)

Ideas to try, in the order the timeline asks for them:

- **Ladder try 6:** BF16 tensor cores (`mma`) for prefill.
- **Ladder try 7:** NVFP4 tensor cores.
  - Your card (`sm_120a`) has warp-level FP4 matrix instructions with block scales.
  - cuda-oxide lists FP4 as partial, so we may write that instruction as inline PTX with `ptx_asm!`.
  - cuda-oxide's `tcgen05` support is for data-center Blackwell, not your card.
  - Activations need scales too, measured on sample text.
- **Weight layout:** repack the weights in the quantizer so neighboring threads read neighboring bytes.
- **Fusion:** combine steps, such as the norm with the matrix multiply, or SwiGLU inside the expert kernel, so data is loaded once and fewer kernels launch.
- **Launch cost:** CUDA graphs, if the CUDA driver bindings allow them.
- **8-bit weights:** make `lm_head` and the DeltaNet projections FP8, since they are most of the bytes per token. Check quality with the KL measure from Phase 5.
- **FP8 KV cache:** half the size, for longer context.
- **Tiled flash attention for prefill:** chart memory use against context length for the simple version and the tiled one.
- **Yardstick:** run FlashInfer's kernels in Python on the same shapes and compare.

**Done when:** you know what percentage of the speed limit each major kernel reaches.

### Phase 11: The draft module (MTP)

**Goal:** more tokens per second by guessing ahead.

1. Quantize the draft module's experts to NVFP4, and load the module.
2. Draft one token, check it with the main model in one 2-token step, then keep it or throw it away.
3. **Rewind on a wrong guess:**
   - KV cache: lower the length.
   - DeltaNet: restore a copy saved before the guess, since its memory is overwritten.
4. Measure how often guesses are accepted and the real speedup. Try 1 to 3 draft tokens.

### Phase 12: Reusing prompts with a prefix tree

**Goal:** don't recompute the same prompt start twice.

1. Split the KV cache into blocks of 256 tokens, so different conversations can share blocks. Build a tree of token runs, each pointing to its blocks.
2. Save DeltaNet memory copies at useful points, such as the end of the system prompt and of each turn. Keep them in RAM.
3. Evict the least recently used leaves first.
4. Measure how many tokens are saved in a Cline-like session, where the same long system prompt repeats.

### Phase 13: Extras

- The vision encoder, for images.
- Longer context, 64K tokens or more, with the FP8 KV cache.
- 3-bit experts or a 4-bit n-gram table: quality against size.
- Several requests at once (batching).

---

## 7. Risks and fallbacks

| Risk | Fallback |
|---|---|
| cuda-oxide doesn't work on WSL2 or on `sm_120a` | Native Windows (cuda-oxide supports it), rust-cuda, or small CUDA C++ kernels called from Rust |
| cuda-oxide is alpha: bugs, changing APIs | Pin its git version, and update only on purpose |
| FP4 tensor-core instructions not usable | Keep unpacking 4-bit weights in the kernel (W4A16). Decode is memory-limited, so it keeps most of the gain |
| WSL2 limits pinned memory | Copy through small pinned buffers |
| RAM is tight (about 45 of 54 GiB) | Read the n-gram table from disk, or make it 4-bit |
| `transformers` doesn't know Qwen4 yet | Install it from its git repository |
| A block is hard to understand | Read the Python code, test with the tiny model, and write the block's page in `docs/blocks/` |
| Downloads are slow | Phase 2 downloads only the 20.4 GB of layer 0 and 3 files (6 files). The rest of the 113.6 GB waits until Phase 3, step 6 |

---

## 8. Words used in this plan

| Word | Meaning |
|---|---|
| Token | A piece of text, often part of a word. The model reads and writes tokens |
| Tensor | A grid of numbers, such as a weight matrix |
| BF16, FP8, FP4 | Number formats with 16, 8 and 4 bits. Fewer bits means smaller and faster, but less exact |
| NVFP4 | NVIDIA's 4-bit format: 4-bit values, plus one 8-bit scale per 16 values |
| Quantize | Convert to fewer bits |
| Expert, MoE | Small networks; the router picks 8 of 256 for each token. MoE is "mixture of experts" |
| KV cache | Saved attention data for earlier tokens, so they are not recomputed |
| Prefill, decode | Reading the prompt (many tokens at once), then making new tokens (one at a time) |
| Kernel | A function that runs on the GPU, on thousands of threads at once |
| Warp | A group of 32 GPU threads that run together |
| Shared memory | Small, very fast memory shared by a block of GPU threads |
| Tensor core | GPU hardware made for multiplying small matrices |
| Pinned memory | RAM locked in place, so the GPU can copy from it directly and faster |
| Bandwidth | How many bytes per second can be moved |
| Hit rate | How often a needed expert is already in VRAM |
| tokens/s | Speed of making new tokens |
| Time to first token | Delay before the answer starts, mostly prefill |
