# Tree

How the app decides, path by path, drawn from the code as "Trees from the code" in `tiger-decision-tree` says, in Mermaid. Redrawn for every entry point and function a version changes. Each outcome names the test that runs it, `no test`, or the bug.

Every `expect` and `panic!` in this project stops the program with its message, on purpose (`memory/conventions/simple-code.md`). Each one is a leaf below.

The graphs are split by area. This file holds the big picture, one graph per entry point, the settings, and the functions outside `src/gpu`. The GPU card (the placement of the weights, the kernel families, the expert selector, the graph capture, the timer) is in `docs/agent/tree/gpu.md`. The GPU model (open, the round, check and keep, the drafters, `feed_fed`) is in `docs/agent/tree/gpu-model.md`.

## The big picture

```mermaid
flowchart LR
  subgraph bench["bench (src/bin/bench)"]
    entry(["cargo oxide run --arch sm_120a"]) --> main["main: memory speeds, largest_pinned_gib,<br/>the ladder for n in 1, 512<br/>main.rs:13"]
    main --> verify{"verify → check:<br/>every try within 0.1%?"}
    verify -- yes --> csv["append_csv, print_bars"]
  end
  subgraph downloads["downloads (scripts)"]
    dentry(["bash scripts/download.sh"]) --> dget{"get_file, get_header:<br/>local size = remote size?"}
    rentry(["bash scripts/download-radixark.sh"]) --> rsize{"file at 5,001,858,732 bytes?"}
    fentry(["bash scripts/download-dflash2.sh"]) --> fsize{"fetch: model.safetensors 790,326,328 bytes,<br/>config.json 2,072 bytes?<br/>download-dflash2.sh:21"}
  end
  subgraph inventory["inventory (src/bin/inventory.rs)"]
    ientry(["cargo run --release --bin inventory"]) --> imain["main: read_headers, Inventory.add, read_index<br/>inventory.rs:123"]
    imain --> iverdict{"check_against_index:<br/>same tensors and bytes?"}
  end
  subgraph quantize["quantize (src/bin/quantize.rs)"]
    qentry(["cargo run --release --bin quantize"]) --> qfile["convert_file for 1 to 33<br/>quantize.rs:159"]
    qfile --> qsize{"output file at the<br/>planned size?<br/>quantize.rs:174"}
    qsize -- no --> qkind{"kind_of: experts of a layer or of mtp.layers,<br/>n-gram rows, or a copy<br/>quantize.rs:63"}
  end
  subgraph compare["compare_radixark (src/bin/compare_radixark.rs)"]
    centry(["cargo run --release --bin compare_radixark"]) --> cmain["main: ours and RadixArk's error on 3 matrices<br/>compare_radixark.rs:13"]
  end
  subgraph checker["check_model (src/bin/check_model.rs)"]
    kentry(["check_model original|ours [gpu]<br/>built with cargo oxide"]) --> kmain{"main: second word, then first<br/>check_model.rs:79"}
    kmain -- "gpu" --> kgpu["GpuModel::open: step_fed = feed_fed + scores,<br/>step = feed + scores<br/>check_model.rs:51"]
    kmain -- "no second word" --> kcpu["Model::open: run_layers_fed or run_layers, then logits<br/>check_model.rs:23"]
    kmain -- "any other word" --> kuse["usage, exit 1"]
    kgpu --> kwhich{"original or ours?"}
    kcpu --> kwhich
    kwhich -- original --> korig["check_original: each layer fed the key's layer before it,<br/>check: every layer and the scores within 0.1%"]
    kwhich -- ours --> kours["check_ours: the whole model,<br/>top_match_and_mean_kl"]
  end
  subgraph generator["generate (src/bin/generate.rs)"]
    gentry(["generate WORD...<br/>built with cargo oxide"]) --> gq{"prompt_of, chat_ids, too_long:<br/>a question under 2,048 ids?"}
    gq -- yes --> gans["answer_on_gpu: open_model, answer;<br/>each piece to stdout, reading, answer token and drafts lines to stderr<br/>generate.rs:43"]
  end
  subgraph profiler["profile (src/bin/profile.rs)"]
    pentry(["profile WORD...<br/>built with cargo oxide"]) --> pq{"prompt_of, chat_ids, too_long:<br/>a question under 2,048 ids?"}
    pq -- yes --> pans["profile_on_gpu: open_model, start_timer,<br/>answer through Profiled<br/>profile.rs:162"]
    pans --> ptab["two tables: reading and answering,<br/>then ms per answer token"]
  end
  subgraph recorder["record_expert_use (src/bin/record_expert_use.rs)"]
    xentry(["record_expert_use<br/>built with cargo oxide"]) --> xrec["GpuModel::open, 24 prompts answered,<br/>at most 256 tokens each<br/>record_expert_use.rs:35"]
    xrec --> xheld["writes expert-use.txt, then report_held_out:<br/>the share of picks in VRAM, by the file and by layer"]
  end
  subgraph server["serve (src/bin/serve.rs)"]
    sentry(["serve<br/>built with cargo oxide"]) --> sbind{"bind 127.0.0.1:8000?<br/>serve.rs:483"}
    sbind -- yes --> smodel["load_tokenizers, open_model, the ready line<br/>serve.rs:470-479"]
    smodel --> srouter{"router: which route?<br/>serve.rs:216"}
    srouter -- "POST /v1/chat/completions" --> scomp["completions: parse_request, chat_ids, too_long, a Job<br/>serve.rs:250"]
    scomp --> sloop["main thread: for job in jobs, run_job, one at a time<br/>serve.rs:481"]
    sloop --> sanswer["answer_job: answer with on_progress<br/>serve.rs:427"]
  end
  subgraph answerloop["answer loop (src/answer.rs)"]
    aopen{"open_model: qwen4-dflash2/model.safetensors there?<br/>answer.rs:13"}
    aans["answer: the question in rounds of 8,<br/>then pick, draft, check, keep<br/>answer.rs:220"]
    achoose{"Run::choose: a stop id, max_tokens<br/>or the context edge?<br/>answer.rs:122"}
    aans --> achoose
  end
  subgraph gpumodel["GPU model (src/gpu/model.rs, tree/gpu-model.md)"]
    mopen["GpuModel::open, open_with_budget, open_with_dflash<br/>model.rs:221, :225, :229"]
    mround["feed, feed_round: up to 8 columns a round<br/>model.rs:1875, :1879"]
    mdraft{"has_dflash?<br/>answer.rs:73"}
    mcheck["check, keep<br/>model.rs:1888, :1948"]
    mfed["feed_fed, scores<br/>model.rs:2428, :858"]
  end
  subgraph gpucard["GPU card (src/gpu/mod.rs, tree/gpu.md)"]
    gopen["Gpu::open, open_with_use, open_with_dflash:<br/>matrices to VRAM, experts to VRAM or pinned RAM by use<br/>mod.rs:1785, :1789, :1797"]
    gkern["kernels: the BF16, int8 and 4-bit expert families,<br/>pick_experts, the layer kernels"]
    ggraph["begin_capture, end_capture, launch_graph<br/>mod.rs:2549, :2563, :2583"]
    gtimer["timer marks: start_timer, mark, take_timings"]
  end
  subgraph cpumodel["CPU model (src/cpu)"]
    copen["Model::open<br/>model.rs:38"]
    crun["run_layers, run_layers_fed, logits<br/>model.rs:78, :90, :117"]
    cblocks["run_layer: PLE, hyper-connection,<br/>DeltaNet or attention, moe<br/>model.rs:130"]
    chost["shared with the GPU model on the host:<br/>embedding_streams, ple_embeddings, pick_experts, top_index"]
    crun --> cblocks
  end
  subgraph reader["file reader (src/weights.rs)"]
    wopen{"WeightFile::open:<br/>file and header fine?"}
    wbytes{"bytes: name known,<br/>inside the data?"}
    wadv["advise_random, read_through, forget"]
  end
  subgraph formats["number formats (src/formats.rs)"]
    fmt["bf16, fp8, fp4, NVFP4, fp8 rows, int8 rows"]
  end
  subgraph chat["chat (src/chat.rs)"]
    cids["load_tokenizers, chat_ids, too_long, real_prompt_ids"]
  end
  subgraph answerkey["answer key (answer-key/, Python)"]
    ktiny(["python answer-key/tiny.py"]) --> replay["replay: one layer at a time,<br/>under no_grad, pages dropped after each"]
    kreal(["python answer-key/real.py"]) --> replay
    kchat(["python answer-key/chat.py"]) --> kenc["the model's own encoder on 13 conversations"]
  end
  subgraph checks["check scripts (scripts)"]
    wentry(["bash scripts/watch-cache.sh LIMIT LOG COMMAND"]) --> wloop{"buff/cache over the limit?"}
    spentry(["bash scripts/speed-check.sh"]) --> spgate{"Paris, then 1, 2, 3;<br/>ms per answer token ≤ 11.94,<br/>drafts ≥ 70%, buff/cache < 20,000 MB?"}
    pcentry(["bash scripts/profile-check.sh"]) --> pcgate{"speed ok, the same count answer,<br/>two tables, profile ≤ 1.10 × speed?"}
    scentry(["bash scripts/serve-check.sh quick|full"]) --> scsteps{"busy, start, local, models, refuse;<br/>full: paris, memory, leave"}
    nentry(["python3 scripts/nsys-table.py FILE TOKENS"]) --> ntab["kernel, API and busy tables of an nsys export"]
  end
  subgraph outside["outside"]
    gpu0[("GPU 0 through cuda-core")]
    results[("bench/results.csv")]
    hub[("huggingface.co")]
    models[("/home/user/models/qwen4-original")]
    ours[("/home/user/models/qwen4-ours")]
    usefile[("qwen4-ours/expert-use.txt")]
    dflashdir[("/home/user/models/qwen4-dflash2")]
    radixdir[("/home/user/models/radixark")]
    golden[("/home/user/golden")]
    tokfile[("qwen4-original/tokenizer-compat/tokenizer.json")]
    port[("127.0.0.1:8000")]
  end
  main --> gpu0
  csv --> results
  dget --> hub
  rsize -- no --> hub
  fsize -- no --> hub
  hub --> models
  hub --> radixdir
  hub --> dflashdir
  imain --> wopen
  imain --> models
  qfile --> wopen
  qfile --> wbytes
  qfile --> fmt
  qfile --> models
  qfile --> ours
  cmain --> wopen
  cmain --> fmt
  cmain --> radixdir
  kcpu --> copen
  kcpu --> crun
  kgpu --> mopen
  kgpu --> mfed
  kgpu --> mround
  korig --> golden
  kours --> golden
  korig --> cids
  kours --> cids
  gq --> cids
  pq --> cids
  xrec --> cids
  scomp --> cids
  cids --> tokfile
  gans --> aopen
  pans --> aopen
  smodel --> aopen
  aopen -- yes --> mopen
  aopen -- no --> mopen
  gans --> aans
  pans --> aans
  xrec --> aans
  sanswer --> aans
  xrec --> mopen
  xheld --> usefile
  aans --> mround
  aans --> mdraft
  aans --> mcheck
  pans --> gtimer
  mdraft -- yes --> mblock["draft_block: the DFlash drafter<br/>model.rs:2419"]
  mdraft -- no --> mmtp["draft: the MTP drafter<br/>model.rs:2074"]
  mopen --> gopen
  mopen --> ours
  mopen --> dflashdir
  mopen --> wadv
  gopen --> usefile
  gopen --> wbytes
  gopen --> fmt
  gopen --> gpu0
  mround --> gkern
  mround --> ggraph
  mround --> chost
  mcheck --> gkern
  mblock --> gkern
  mmtp --> gkern
  mfed --> gkern
  gkern --> gpu0
  ggraph --> gpu0
  copen --> wopen
  copen --> models
  copen --> ours
  cblocks --> wbytes
  cblocks --> fmt
  chost --> wbytes
  replay --> models
  ktiny --> golden
  kreal --> golden
  kenc --> golden
  sbind --> port
  scsteps --> port
  wentry -.-> kentry
  spentry -.-> wentry
  spentry -.-> gentry
  pcentry -.-> spentry
  pcentry -.-> pentry
  scentry -.-> wentry
  scentry -.-> sentry
  verify -- no --> stop["program stops:<br/>every try must match its answer key"]:::gap
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef bug fill:#fdecea,stroke:#c62828,color:#b71c1c
  classDef dead fill:#eee,stroke:#bbb,color:#888
```

An arrow means "calls" or "reads". Who calls what, call by call, is in `docs/agent/codemap.md`, written by a program; this graph shows only where each decision is made. `quantize` calls `WeightFile::open`, `bytes`, `header_bytes`, `nvfp4_tensor_scale`, `quantize_nvfp4`, `bf16_bytes_to_f32` and `quantize_fp8_rows`. `compare_radixark` calls `open`, `bytes`, `bf16_bytes_to_f32` and `dequantize_nvfp4`. `bench` calls `to_bf16` and `from_bf16`. The CPU model reads each weight through `WeightSet::tensor` and `bytes`, and decodes with `from_bf16`, `bf16_bytes_to_f32`, `from_fp8` and `from_fp4`. The GPU card makes its int8 matrices with `quantize_int8_rows` and checks its kernels against `from_bf16`, `from_fp8` and `from_fp4`. The GPU model uses four functions of the CPU model on the host (`embedding_streams`, `ple_embeddings`, `pick_experts`, `top_index`) and nothing else of it: the whole token runs on the card. `generate`, `profile`, `record_expert_use` and `serve` read the tokenizer file with the `tokenizers` crate through `load_tokenizers`. The answer key shares no code with the Rust model: it meets it only in the files under `/home/user/golden`.

## cargo oxide run --arch sm_120a (`main`, src/bin/bench/main.rs)

```mermaid
flowchart TD
  entry(["cargo oxide run --arch sm_120a"]) --> ctx{"GPU 0 opens?<br/>main.rs:18"}
  ctx -- no --> s1["stops: open GPU 0<br/>no test"]:::gap
  ctx -- yes --> mod{"kernels load?<br/>main.rs:20"}
  mod -- no --> s2["stops: load the kernels<br/>no test"]:::gap
  mod -- yes --> launch["launch_cost: 1,000 empty kernels<br/>memory.rs:12"]
  launch --> file{"bench/results.csv exists<br/>under the working folder?<br/>timing.rs:86"}
  file -- no --> s3["stops: open the results file<br/>no test"]:::gap
  file -- yes --> speeds["vram copy 2 GiB moved, ram read 4 GiB,<br/>upload normal and pinned 1 GiB<br/>each allocation stops the program when it fails"]:::gap
  speeds --> pin["largest_pinned_gib"]
  pin --> loop{"for n in 1, 512<br/>main.rs:43"}
  loop --> want["want = try1_one_core"]
  want --> cpu["5 CPU tries, each through measure → verify"]
  cpu --> avx{"CPU has AVX-512?<br/>cpu.rs:114"}
  avx -- no --> s4["stops: this CPU has no AVX-512<br/>no test"]:::gap
  avx -- yes --> ceil["ceiling cpu: the slower of<br/>bytes ÷ RAM speed and flops ÷ 2,560 GFLOP/s"]
  ceil --> gpul["gpu::ladder: 4 GPU tries"]
  gpul --> ceil2["ceiling gpu: bytes ÷ VRAM speed,<br/>flops ÷ 43,900 GFLOP/s"]
  ceil2 --> out["print_bars in GFLOP/s,<br/>append the ladder to results.csv<br/>no test"]:::gap
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef bug fill:#fdecea,stroke:#c62828,color:#b71c1c
  classDef dead fill:#eee,stroke:#bbb,color:#888
```

## bash scripts/download.sh (src: scripts/download.sh)

`set -euo pipefail` is on, so any command that fails without a `stop` message ends the script too, such as `mkdir -p` on a full disk.

```mermaid
flowchart TD
  entry(["bash scripts/download.sh"]) --> small["for each of the 22 small files: get_file<br/>download.sh:91"]
  small --> sdone["prints small files done"]
  sdone --> heads["for 1 to 33: get_header<br/>download.sh:96"]
  heads --> hdone["prints headers done"]
  hdone --> weights["for 1 to 33: get_file<br/>download.sh:101"]
  weights --> wdone["prints weight files done, exit 0<br/>no test: run to the end at v2 close, then again: no get line, 88 files"]:::gap
  small -. "a stop, or a failing command" .-> halt["exit 1, the message on stderr, nothing after it runs<br/>no test"]:::gap
  heads -.-> halt
  weights -.-> halt
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
```

## cargo run --release --bin inventory (`main`, src/bin/inventory.rs:123)

```mermaid
flowchart TD
  entry(["cargo run --release --bin inventory"]) --> rh["read_headers: for 1 to 33<br/>open headers/model-NNNNN-of-00033.safetensors<br/>inventory.rs:115"]
  rh --> opened{"WeightFile.open ok?"}
  opened -- no --> p1["panics: open a header file, the path and reason shown, exit 101<br/>no test: tried by hand"]:::gap
  opened -- yes --> add["Inventory.add for each tensor"]
  add --> grp{"has a group?"}
  grp -- no --> p2["panics: path: tensor NAME is in no group, exit 101<br/>no test"]:::gap
  grp -- yes --> tabs["print_groups, print_layers<br/>no test: checked at v1 close"]:::gap
  tabs --> idx{"read_index ok?"}
  idx -- no --> p3["panics naming the index file and the field, exit 101<br/>no test"]:::gap
  idx -- yes --> verdict{"check_against_index"}
  verdict -- "equal" --> ok["prints matches the index: 1466 tensors, 113646523896 bytes, exit 0<br/>test: check_against_index_refuses_other_totals"]:::tested
  verdict -- "different" --> bad["prints does not match the index with both pairs, exit 1<br/>test: check_against_index_refuses_other_totals<br/>no test of the exit code"]:::tested
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
```

## cargo run --release --bin quantize (`main`, src/bin/quantize.rs:40)

```mermaid
flowchart TD
  entry(["cargo run --release --bin quantize"]) --> dir{"create_dir_all(OUTPUT_DIR) ok?<br/>quantize.rs:41"}
  dir -- no --> s1["panics: create the output folder<br/>no test"]:::gap
  dir -- yes --> cfg{"fs::copy the original config.json<br/>into the output folder<br/>quantize.rs:42"}
  cfg -- fails --> s0["panics: copy config.json into the output folder<br/>no test: proven by cmp → same and ls | wc -l → 34 at v4 close"]:::gap
  cfg -- "ok, an old copy is written over" --> loop{"for file 1 to 33<br/>quantize.rs:51"}
  loop --> cf["convert_file(name)<br/>test: a_converted_file_reads_back_the_same"]:::tested
  cf --> tot["totals_of(output file): its tensors and data bytes, added to the sum<br/>test: a_converted_file_reads_back_the_same"]:::tested
  tot --> loop
  loop -- "after file 33" --> line["prints total: 33 files, 1758 tensors, 46343419384 bytes<br/>(the experts of mtp.layers.0 are 4-bit too) — v17<br/>no test: the final acceptance run, 33 have"]:::gap
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
```

## cargo run --release --bin compare_radixark (`main`, src/bin/compare_radixark.rs:13)

```mermaid
flowchart TD
  entry(["cargo run --release --bin compare_radixark"]) --> hd["prints layer 0 expert 0<br/>compare_radixark.rs:14"]
  hd --> ov["original_values(gate_up_proj) and ours_values(gate_up_proj)"]
  ov --> ow{"open_with: one of the 33 files holds the tensor?<br/>compare_radixark.rs:47"}
  ow -- "a file is missing or bad" --> s1["panics: open a weight file, path and reason<br/>no test"]:::gap
  ow -- "none of the 33 holds it" --> s2["panics: no weight file in DIR holds NAME<br/>no test"]:::gap
  ow -- yes --> ex["expert_of: the tensor's bytes ÷ 256, the slice of expert 0<br/>compare_radixark.rs:42"]
  ex -.-> ex256["the first dimension is not 256: the wrong bytes, no word<br/>no test: this model has 256 in both tensors"]:::gap
  ex --> halves["gate_proj: the first half of the expert's numbers, up_proj: the second half<br/>down_proj: its own tensor<br/>compare_radixark.rs:17"]
  halves --> rx{"RadixArk file opens and holds<br/>weight, weight_scale, weight_scale_2 of layer 0 expert 0?<br/>compare_radixark.rs:83"}
  rx -- no --> s3["panics: open the RadixArk file, or read the RadixArk ...<br/>no test"]:::gap
  rx -- yes --> sc{"a tensor scale of 4 bytes?<br/>compare_radixark.rs:95"}
  sc -- no --> s4["panics: a RadixArk tensor scale is 4 bytes<br/>no test"]:::gap
  sc -- yes --> deq["dequantize_nvfp4 with block 16, low nibble first, the same for ours and RadixArk's"]
  deq --> len{"the original and the result have the same length?<br/>compare_radixark.rs:120"}
  len -- no --> s5["panics: the two sets of numbers have different lengths<br/>no test"]:::gap
  len -- yes --> re["relative_error = √Σ(want − got)² ÷ √Σwant², in f64<br/>test: relative_error_is_the_difference_over_the_original"]:::tested
  re --> pr["prints name (10 wide) ours e RadixArk e, 4 decimals, 3 times<br/>no test: A4 by hand at v3 close, 0.0942 / 0.0884, 0.0944 / 0.0887, 0.0947 / 0.0849"]:::gap
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
```

## bash scripts/download-radixark.sh (src: scripts/download-radixark.sh)

`set -euo pipefail` is on, as in `download.sh`.

```mermaid
flowchart TD
  entry(["bash scripts/download-radixark.sh"]) --> mk["mkdir -p /home/user/models/radixark"]
  mk --> sz{"local size of model-00006-of-00011.safetensors"}
  sz -- "5,001,858,732" --> have["prints have NAME, exit 0<br/>no test: the second run at v3 close"]:::gap
  sz -- "missing, a part, or longer" --> get["prints get NAME: local of 5001858732 bytes,<br/>curl -C - over https only, pinned revision"]
  get --> ok{"curl exits 0?"}
  ok -- no --> s1["stops: download failed: NAME, exit 1<br/>no test"]:::gap
  ok -- yes --> after{"size now 5,001,858,732?"}
  after -- no --> s2["stops: wrong size after the download: NAME, exit 1<br/>a longer local file ends here, curl does not mind<br/>no test: tried by hand on a scratch copy, one byte too long"]:::gap
  after -- yes --> done["the file is kept, exit 0<br/>no test: the first run at v3 close"]:::gap
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
```

## check_model original|ours [gpu] (`main`, src/bin/check_model.rs:79)

No test runs this `main`; its real runs are the proof. The two engines sit behind one trait, `Checkable` (check_model.rs:10): the CPU `Model` (check_model.rs:23) and the `GpuModel` (check_model.rs:51), so `check_original` and `check_ours` are the same code for both. The program is built with `cargo oxide build --arch sm_120a`: plain `cargo build` does not link it. Every `expect` below stops the program with the message shown and the reason after it.

```mermaid
flowchart TD
  entry(["check_model original|ours [gpu]<br/>behind scripts/watch-cache.sh"]) --> w2{"second word<br/>check_model.rs:80"}
  w2 -- "none" --> cpu["the CPU engine: open = Model::open<br/>start = State::new, step = run_layers + logits,<br/>step_fed = run_layers_fed + logits, drop_pages = Model::forget<br/>check_model.rs:23"]
  w2 -- "gpu" --> gpu["the GPU engine: open = GpuModel::open (no budget, no DFlash folder)<br/>start = new_state, step = feed + scores,<br/>step_fed = feed_fed + scores, drop_pages = GpuModel::forget<br/>check_model.rs:51"]
  w2 -- "another word, GPU, an empty word" --> use["usage: check_model original|ours [gpu] on stderr, exit 1<br/>check_model.rs:94<br/>no test: probed at v5 (ours banana, banana gpu, ours GPU)"]:::gap
  w2 -. "a third word" .-> third["ignored: check_model ours gpu banana runs on the GPU<br/>no test"]:::gap
  cpu --> arg
  gpu --> arg
  arg{"first word<br/>check_model.rs:85"}
  arg -- "none, banana, an empty word, ORIGINAL" --> use
  arg -- original --> oopen{"open(qwen4-original) ok?<br/>check_model.rs:100"}
  arg -- ours --> uopen{"open(qwen4-ours) ok?<br/>check_model.rs:157"}
  oopen -- no --> s1["panics: open the original model, the folder and the reason<br/>(on gpu also the CUDA error of the card's open)<br/>no test: probed at v4 and v5, a folder with no config.json is named"]:::gap
  uopen -- no --> s2["panics: open our model, the folder and the reason<br/>no test: the same refusals"]:::gap
  oopen -- yes --> pr{"real_prompt_ids: prompts.json is a JSON list,<br/>each prompt a list of whole numbers that fit in u32?<br/>chat.rs:149"}
  uopen -- yes --> pr
  pr -- no --> s3["panics: read prompts.json, prompts.json is a JSON list,<br/>each prompt has a list of ids, each id is a whole number, each id fits in u32<br/>no test: probed with a file that is not JSON"]:::gap
  pr -- yes --> each{"for each of the 3 prompts: key_file opens pN.safetensors<br/>check_model.rs:184"}
  each -- "a key file is missing or bad" --> s4["panics: open the key file<br/>no test"]:::gap
  each -- ok --> pos{"for each position of the prompt:<br/>35, 29 and 29 tokens"}
  pos -- "original" --> fed["step_fed: layer 0 on the embedding,<br/>layer n on the key's layer n − 1 (key_row_per_layer, check_model.rs:143)<br/>CPU test: a_layer_runs_on_the_input_it_is_fed<br/>GPU tests: tiny_model_on_the_gpu_matches_the_key_layer_by_layer,<br/>scores_after_feeding_the_key_layers_match_the_key"]:::tested
  pos -- "ours" --> whole["step: every layer on our own output<br/>CPU test: tiny_model_matches_the_answer_key_layer_by_layer<br/>GPU test: tiny_model_on_the_gpu_gives_the_key_scores"]:::tested
  fed --> cl{"check_layers: every layer within 0.1% of the key?<br/>check_model.rs:129"}
  cl -- no --> s5["panics: the layer matches the key,<br/>prompt N position P layer L: y[i] = got, want want<br/>no test: check itself is tested,<br/>the main that calls it is not"]:::gap
  cl -- yes --> sc{"the scores within 0.1% of the key's logits?<br/>check_model.rs:117"}
  sc -- no --> s6["panics: the scores match the key,<br/>prompt N position P logits: y[i] = got, want want<br/>no test: as above"]:::gap
  sc -- yes --> fg
  whole --> keep["keeps the key's scores and ours for this position<br/>check_model.rs:168"]
  keep --> fg{"drop_pages ok?<br/>check_model.rs:118, :170"}
  fg -- no --> s7["panics: drop the model's pages from memory<br/>no test: the Err arms of forget have none"]:::gap
  fg -- yes --> next["next position"]
  next -. "after the last position of the last prompt, original" .-> od["prints original: 3 prompts, 40 layers and the scores are within 0.1%, exit 0<br/>check_model.rs:123<br/>no test: the gpu run of the final acceptance (v24 close);<br/>the CPU run last at v4 close"]:::gap
  next -. "after the last position of the last prompt, ours" .-> tops["top_match_and_mean_kl over the 93 rows<br/>check_model.rs:175"]
  tops --> ud["prints top token match: X% of 93 positions and mean KL: Y, exit 0<br/>gpu at the final acceptance: 84.9% and 0.1772; the CPU at v4 close: 79.6% and 0.1976<br/>never stops on a low match: ours has no pass mark<br/>no test"]:::gap
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
```

Why `original` feeds each layer the key's own layer before it: a whole run of the original files meets a router tie at prompt 1, position 16, layer 25 (experts 104 and 192 are 4.3e-6 apart in the router's logits), picks the other expert, and every number after it is off by 2.5e-2. A single layer given the key's input cannot meet that, so this check says whether each layer's own arithmetic is right; `ours` is the only whole run. On the GPU, `feed_fed` leaves the last layer's output in the state's streams, so `scores` after it reads the fed run's last layer (`scores_after_feeding_the_key_layers_match_the_key`).

## generate WORD... (`main`, src/bin/generate.rs:16)

The tests run `prompt_of`, `chat_ids`, `too_long` and `answer` (on an in-memory engine, not the GPU). No test runs `main` or `answer_on_gpu`: `scripts/speed-check.sh` is their proof (the France and the count question). Built with `cargo oxide build --arch sm_120a`. Every `expect` and `panic!` below stops it with the message shown, exit 101.

```mermaid
flowchart TD
  entry(["generate WORD...<br/>alone, or behind scripts/watch-cache.sh"]) --> utf{"every word valid UTF-8?<br/>std::env::args, generate.rs:18"}
  utf -- no --> u8["panics in std, exit 101, not the usage line<br/>no test: probed with a 0xFF argument at v7"]:::gap
  utf -- yes --> pw{"prompt_of: the words joined by one space, not blank?<br/>generate.rs:8"}
  pw -- "no word, or only blanks" --> n1["None<br/>test: no_words_or_only_blanks_give_no_question"]:::tested
  n1 --> us["stderr usage: generate #lt;prompt#gt;, exit 1, nothing on stdout, the tokenizer not read<br/>no test: probed at v7"]:::gap
  pw -. "--help, -x, any word" .-> hp["it is the question<br/>no test"]:::gap
  pw -- "a question" --> lt{"load_tokenizers: the file reads and parses?<br/>chat.rs:40"}
  lt -- no --> t1["panics: PATH: reason<br/>no test: probed at v7 (no file, not a tokenizer, not JSON)"]:::gap
  lt -- yes --> ci["chat_ids: one user message, through the plain tokenizer<br/>chat.rs:68, the graph under Functions<br/>tests: the_chat_ids_of_a_question_are_the_keys,<br/>a_conversation_gets_the_ids_of_the_models_own_encoder,<br/>text_that_looks_like_a_control_token_stays_plain"]:::tested
  ci --> tl{"too_long: 2,048 ids or more?<br/>chat.rs:31"}
  tl -- yes --> t2["stderr the question is N tokens, the limit is 2048, exit 1, before the model opens<br/>test: a_question_or_conversation_of_2048_ids_or_more_is_too_long (the message)<br/>the print and the exit: no test"]:::tested
  tl -- no --> op{"open_model: qwen4-ours, with the DFlash drafter when its folder is there<br/>answer.rs:13, generate.rs:48"}
  op -- Err --> t3["panics: open our model: the reason (a folder, a file, a CUDA error)<br/>no test"]:::gap
  op -- Ok --> ans["answer(full, ids, None, a new GpuEngine, show): the graph under Functions<br/>generate.rs:72<br/>show: each Read as reading the question: i of n tokens, S s on stderr;<br/>each Token as answer token K at S s on stderr;<br/>each Piece written to stdout and flushed; always true<br/>generate.rs:51-71"]
  ans -. "stdout closed or full" .-> wf["panics: write the answer, or flush the answer<br/>no test"]:::gap
  ans --> fin{"the Answer's finish?<br/>generate.rs:79"}
  fin -- Stop --> ok1["a newline on stdout, stderr drafts: A of D accepted, exit 0<br/>generate.rs:74-78<br/>no test: speed-check.sh (Paris; the count question at 7.69 ms per answer token, 98% accepted)"]:::gap
  fin -- Length --> ok2["the same, then stderr the context is full: 2048 tokens, exit 0<br/>generate.rs:80<br/>stdout and the stop: test a_run_stops_at_the_context_limit_after_printing_the_token_chosen_there<br/>the stderr text: no test"]:::gap
  ans -. "answer gives None" .-> d1["x unreachable: show never returns false, so the expect<br/>generate's closure never stops the run never fires"]:::dead
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef dead fill:#eee,stroke:#bbb,color:#888
```

`generate` has no settings and no switch: the words on the command line are its only input. The 35 ids of the example question are 23 of frame and 12 of question. `scripts/speed-check.sh` reads the `answer token` lines from token 10 on to give the milliseconds per answer token. `generate` does not drop the weight files' pages after a token (`memory/decisions/no-forget-after-a-token.md`), so `buff/cache` grows with the answer.

## serve (no arguments; `main`, src/bin/serve.rs:473)

The tests run the routes through `tower`'s `oneshot` against a router whose model is a thread that answers canned `Event`s (`fake_model`): `parse_request`, the two handlers, the header layer, `on_progress` and `run_job` (with a closure in place of the model). No test runs `main`, `answer_job`, `finish_job` or `serve`, and none opens the GPU: the proof of those is `scripts/serve-check.sh` (a real server, `curl`). Built with `cargo oxide build --arch sm_120a`. Every `expect` and `panic!` stops the process with its message, exit 101.

```mermaid
flowchart TD
  entry(["serve<br/>alone, or behind scripts/watch-cache.sh"]) --> bind{"TcpListener::bind(127.0.0.1:8000) ok?<br/>serve.rs:483"}
  bind -- no --> busy["panics: listen on 127.0.0.1:8000: reason, exit 101<br/>before the model opens<br/>no test: serve-check.sh busy (a python server holds the port: exit 101, Address already in use)"]:::gap
  bind -- yes --> op["stderr opening the model<br/>load_tokenizers (panics PATH: reason), open_model().expect(open our model):<br/>qwen4-ours, with the DFlash drafter when its folder is there<br/>serve.rs:487-489<br/>a client that connects now waits in the system's queue<br/>no test: serve-check.sh start"]:::gap
  op --> ready["stderr ready: http://127.0.0.1:8000/v1<br/>serve.rs:496<br/>no test: serve-check.sh start waits for this line"]:::gap
  ready --> two["the server thread (serve, axum on its own tokio runtime) and the main thread (the job loop)<br/>serve.rs:497-500"]
  two --> j["main: for job in jobs, run_job: one job at a time, in the order they were queued<br/>the graph under Functions"]
  two --> http["server thread: router(app) answers every request<br/>the graphs below"]
  http -. "the server thread panics (an expect in serve)" .-> dead["the thread ends, app and its queue drop, the job loop ends,<br/>main panics: the server thread stopped, exit 101<br/>serve.rs:501<br/>no test: proven by hand with an injected panic (v7 recheck)"]:::gap
  j -. "a panic in a run (GPU, tokenizer)" .-> pj["the process ends, exit 101, instead of a server that answers nothing<br/>no test"]:::gap
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
```

```mermaid
flowchart TD
  r(["any request"]) --> route{"router: which method and path?<br/>serve.rs:217"}
  route -- "GET /v1/models" --> m["200, the list with the one model qwen4-35b-a3b-ours, created is the clock's seconds<br/>serve.rs:239<br/>test: the_model_list_has_the_one_model"]:::tested
  route -- "POST /v1/chat/completions" --> p(["the graph below"])
  route -- "another path, or another method" --> o["axum's own 404 or 405, an empty body<br/>test: every_answer_carries_the_headers_and_no_cors (the headers on /nowhere); the 405: probed at v7"]:::tested
  m --> h
  o --> h
  p --> h["with_safety_headers on every answer, the six headers of the list, never a CORS header<br/>serve.rs:228, :30<br/>test: every_answer_carries_the_headers_and_no_cors (a 200, a 400, a 404)"]:::tested
  classDef tested fill:#e6f4ea,stroke:#1e7e34
```

```mermaid
flowchart TD
  entry(["POST /v1/chat/completions"]) --> size{"body over 1,048,576 bytes?<br/>DefaultBodyLimit, serve.rs:222"}
  size -- yes --> r413["413, axum's own text, even when chunked<br/>test: a_body_over_1_mb_is_413_and_a_body_that_is_not_json_is_refused"]:::tested
  size -- no --> ct{"Content-Type application/json, and the body is JSON?<br/>the Json extractor, serve.rs:251"}
  ct -- "no content type, or another one" --> r415["415, axum's own text<br/>no test: probed at v7"]:::gap
  ct -- "not JSON, empty, a number out of range such as 1e400, nested 100,000 deep" --> r400["400, axum's own text, the model not reached<br/>test: the same test (not JSON); the rest probed at v7"]:::tested
  ct -- ok --> id["id = last_id + 1<br/>serve.rs:252"]
  id --> pr{"parse_request(body): the graph under Functions<br/>serve.rs:103"}
  pr -- Err --> ref["400 invalid_request_error with the reason<br/>stderr request N: refused: REASON<br/>serve.rs:385<br/>test: a_refused_request_gets_the_error_body_and_never_reaches_the_model (no job reaches the model)"]:::tested
  pr -- Ok --> ids["chat_ids(plain, messages): the graph under Functions<br/>serve.rs:257"]
  ids --> tl{"too_long conversation: 2,048 ids or more?<br/>serve.rs:258"}
  tl -- yes --> ref
  tl -- no --> q{"queue.send(Job) works?<br/>serve.rs:277"}
  q -- "Err: the job loop ended" --> ms["500 server_error: the model stopped<br/>x not reachable while the process lives (main panics first)<br/>no test"]:::dead
  q -- Ok --> st{"stream is true?<br/>serve.rs:279"}
  st -- yes --> sse["200 text/event-stream: at once a chunk with delta role assistant and empty content,<br/>a chunk with delta content for each Piece,<br/>then a chunk with an empty delta and finish_reason when Done arrives, then data: [DONE],<br/>and axum's keep-alive comment every 15 s<br/>serve.rs:303<br/>test: a_streamed_answer_is_chunks_then_done<br/>the 15 s comment: probed at v7, no test"]:::tested
  st -- no --> whole{"whole_answer: the events, until Done<br/>serve.rs:286"}
  whole -- "Done" --> ok["200 chat.completion: the pieces joined, finish_reason stop or length,<br/>usage prompt_tokens = ids.len(), completion_tokens = new_tokens, total = their sum<br/>test: a_whole_answer_has_the_openai_shape (35, 1, 36 on the France question)"]:::tested
  whole -- "the channel closes without Done" --> ms
  entry -. "the client leaves while it waits or runs" .-> lv["hyper drops the handler, the receiver drops, the job loop sees the closed channel:<br/>a waiting job is skipped, a running one stops at the next token or piece<br/>tests: a_job_whose_client_left_is_not_run, a_dropped_reply_stops_the_run<br/>real: serve-check.sh leave, the log shows the client left"]:::tested
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef dead fill:#eee,stroke:#bbb,color:#888
```

`serve` reads no setting and takes no argument (any words are ignored). Its numbers are constants at the top of `src/bin/serve.rs`: `ADDRESS` `[127, 0, 0, 1]`, `PORT` 8000, `MODEL_NAME` `qwen4-35b-a3b-ours`, `BODY_LIMIT_BYTES` 1,048,576 and the six `SAFETY_HEADERS`. The model folder is `OURS_DIR` of `src/answer.rs`, the limit of 2,048 is `CONTEXT_LIMIT` of `src/cpu/model.rs`. There is no key, no rate limit, no time limit and no Host check, by decision (`memory/decisions/serve-takes-the-recommended-answers.md`): a program on this PC is the only caller.

## python answer-key/chat.py (`main`, answer-key/chat.py:107)

No unit test: the script is the key that `a_conversation_gets_the_ids_of_the_models_own_encoder` reads, and its single run at the v7 close printed `chat key ok`. It imports `encoding_qwen4` from the model folder and `Prompt` from `real.py` (so it loads torch and transformers).

```mermaid
flowchart TD
  entry(["/home/user/venvs/answer-key/bin/python answer-key/chat.py"]) --> enc["Qwen4ChatEncoder(ChatTokenizer): the model's own encoder over the tokenizer file,<br/>special text allowed only where the encoder says so"]
  enc --> rows["for each of the 13 conversations: render_tokens(messages, None, add_generation_prompt=True, reasoning_effort=off)<br/>a message's parts: none → content None, one → the text, more → a list of text parts"]
  rows --> ck{"question equals prompts[0].ids and thai question equals prompts[2].ids<br/>of /home/user/golden/real/prompts.json?"}
  ck -- no --> stop["stops: NAME is not prompts[N].ids of PATH<br/>no test: never seen to fire"]:::gap
  ck -- yes --> wr["writes /home/user/golden/chat/conversations.json: name, messages, ids<br/>prints chat key ok, exit 0<br/>no test: the run at the v7 close; the reviewer reproduced the file byte for byte"]:::gap
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
```

## python answer-key/tiny.py (`main`, answer-key/tiny.py:97)

No test: the script is its own check, and its single run at the v4 close printed `tiny key ok`. Python here has no linter and no unit test.

```mermaid
flowchart TD
  entry(["/home/user/venvs/answer-key/bin/python answer-key/tiny.py"]) --> cfg["seed 1234, a 2-layer model:<br/>layer 0 DeltaNet with the n-gram block, layer 1 attention,<br/>8 experts, 2 for each token, weights rounded to BF16<br/>tiny.py:98"]
  cfg --> wr["write_model: config.json and model.safetensors,<br/>the n-gram table cut into 4 shards<br/>/home/user/golden/tiny/model"]
  wr --> rp["replay: the 12 input ids, one layer at a time,<br/>every layer's in and out, every block's numbers"]
  rp --> sv["steps.safetensors: input_ids and every number replay recorded"]
  sv --> wh["the whole model on the same ids, no cache"]
  wh --> ck{"the largest difference of the logits<br/>over 1e-5 of the largest whole logit?<br/>tiny.py:90"}
  ck -- yes --> stop["stops: replay logits differ from the whole model by X, the limit is Y<br/>no test: never seen to fire"]:::gap
  ck -- no --> ok["prints tiny key ok, exit 0<br/>no test: A1 at v4 close, the worst difference was 3.6e-7"]:::gap
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
```

## python answer-key/real.py (`main`, answer-key/real.py:64)

```mermaid
flowchart TD
  entry(["/home/user/venvs/answer-key/bin/python answer-key/real.py"]) --> tk["the tokenizer from qwen4-original/tokenizer-compat,<br/>3 prompts through the chat template:<br/>thinking on for the second only"]
  tk --> pf["prompts.json: the text, the thinking flag and the ids of each prompt"]
  pf --> rp["replay over the 40 real layers, the 3 prompts together:<br/>each layer is read once, run on all 3, dropped, its file pages forgotten<br/>run under no_grad"]
  rp --> sv["p1, p2 and p3 .safetensors: layer0 to layer39 and logits"]
  sv --> top["prints pN: n tokens, likeliest after the last: the 5 likeliest tokens"]
  top --> pa{"Paris among the 5 likeliest tokens after prompt 1?<br/>real.py:59"}
  pa -- no --> stop["stops: Paris is not among the 5 likeliest tokens of p1<br/>the key files are already written<br/>no test: never seen to fire"]:::gap
  pa -- yes --> ok["prints real key ok, exit 0<br/>no test: the v4 run, p1 35 tokens, p2 29, p3 29, peak buff/cache 10,621 MB"]:::gap
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
```

## bash scripts/watch-cache.sh LIMIT_MB LOG COMMAND (src: scripts/watch-cache.sh)

No test: tried by hand at the v4 close, `echo hello` under 45000 → exit 0 and `hello`; limit 1 with `sleep 30` → `STOPPED: buff/cache over 1 MB`, exit 2.

```mermaid
flowchart TD
  entry(["bash scripts/watch-cache.sh 45000 /home/user/speed /home/user/target/local-llm/release/generate QUESTION"]) --> st["COMMAND runs in the background:<br/>its output to LOG.out, its errors to LOG.err"]
  st --> al{"the command still running?"}
  al -- yes --> rd["buff/cache from free -m,<br/>a line HH:MM:SS buff/cache N MB added to LOG.watch"]
  rd --> ov{"N above LIMIT_MB?"}
  ov -- yes --> kl["kills the command, prints and adds STOPPED: buff/cache over LIMIT MB, exit 2<br/>no test: tried by hand"]:::gap
  ov -- no --> sl["sleeps 10 seconds"]
  sl --> al
  al -- no --> en["waits for it, prints LOG.out, then LOG.err on stderr,<br/>exits with the command's own status<br/>no test: tried by hand, and by A3 and A4"]:::gap
  ov -. "the cache grows past the limit between two looks" .-> late["x seen up to 10 seconds late,<br/>the file cache of the machine is not capped<br/>no test"]:::gap
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
```

Nothing checks that the arguments are given or that the limit is a number, `no test`.

## profile WORD... (`main`, src/bin/profile.rs:127)

The tests run `section_rows`, `section_table` and `ms_per_token` on made-up timings. No test runs `main`, `profile_on_gpu` or `Profiled`: `scripts/profile-check.sh` is their proof. Built with `cargo oxide build --arch sm_120a`. The timer marks it reads are drawn in `docs/agent/tree/gpu.md`.

```mermaid
flowchart TD
  entry(["profile WORD...<br/>behind scripts/watch-cache.sh"]) --> pw{"prompt_of: the words joined by one space, not blank?<br/>profile.rs:149"}
  pw -- "no word, or only blanks" --> us["stderr usage: profile #lt;question#gt;, exit 1<br/>profile.rs:157<br/>no test"]:::gap
  pw -- "a question" --> ids["load_tokenizers, chat_ids of one user message<br/>profile.rs:134-139"]
  ids --> tl{"too_long: 2,048 ids or more?<br/>profile.rs:140"}
  tl -- yes --> tlm["stderr the question is N tokens, the limit is 2048, exit 1<br/>test: a_question_or_conversation_of_2048_ids_or_more_is_too_long (the message)"]:::tested
  tl -- no --> op{"open_model: DFlash when the folder holds model.safetensors, else MTP<br/>profile.rs:163"}
  op -- Err --> s1["panics: open our model<br/>no test"]:::gap
  op -- Ok --> run["start_timer, then answer through Profiled:<br/>each engine call timed, rounds counted,<br/>the reading section closed at the first scores<br/>profile.rs:164-187"]
  run --> pieces["each piece to stdout, flushed;<br/>Token 10 and the last token remembered<br/>profile.rs:171-182"]
  pieces --> out["stderr: drafts: A of D accepted,<br/>the reading table and the answering table (section_table)<br/>profile.rs:189-195<br/>test: section_table_prints_the_rows_and_the_total"]:::tested
  out --> per{"ms_per_token: token 10 seen and a later one?<br/>profile.rs:196, :305"}
  per -- yes --> ms["ms per answer token: X.XX, exit 0<br/>test: ms_per_token_follows_speed_checks_rule"]:::tested
  per -- "no: an answer of 10 tokens or fewer" --> none["ms per answer token: none, exit 0<br/>test: ms_per_token_follows_speed_checks_rule (the rows with no later token)"]:::tested
  run -. "answer gives None" .-> d1["x unreachable: the closure always returns true"]:::dead
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef dead fill:#eee,stroke:#bbb,color:#888
```

`section_rows` (profile.rs:203) scales the card's spans down to the launch-and-wait wall time when they add up to more (`section_card_rows_follow_the_launch_wall_time`) and otherwise shows the difference as `card: launch and idle`; the rows add up to the section's wall time (`section_rows_add_up_to_the_wall_time`). `prompt_of` and `usage` are copies of `generate`'s (finding 7 of the v10 to v24 review, open).

## record_expert_use (`main`, src/bin/record_expert_use.rs:35)

No test runs this program; its proof is the real run that wrote `qwen4-ours/expert-use.txt`. Built with `cargo oxide build --arch sm_120a`. It takes no argument and reads none: any words are ignored.

```mermaid
flowchart TD
  entry(["record_expert_use"]) --> tok["load_tokenizers<br/>record_expert_use.rs:36"]
  tok --> op{"GpuModel::open(qwen4-ours) ok?<br/>(no DFlash folder: the MTP drafter answers)<br/>record_expert_use.rs:37"}
  op -- Err --> s1["panics: open our model<br/>no test"]:::gap
  op -- Ok --> rec["record_prompts: each of the 24 prompts answered,<br/>at most 256 tokens, its experts' picks added<br/>record_expert_use.rs:54"]
  rec -. "answer gives None" .-> d1["x unreachable: the closure always returns true"]:::dead
  rec --> wr{"write qwen4-ours/expert-use.txt ok?<br/>(an old file is written over)<br/>record_expert_use.rs:40"}
  wr -- no --> s2["panics: write the use file<br/>no test"]:::gap
  wr -- yes --> line["prints recorded 24 prompts, T tokens, wrote PATH<br/>(T = the picks of the first layer over 8)<br/>record_expert_use.rs:43<br/>no test"]:::gap
  line --> held["report_held_out: the 3 prompts of the key fed one token at a time,<br/>the share of their picks in VRAM, by the file and by layer,<br/>then one line per prompt<br/>record_expert_use.rs:88<br/>no test"]:::gap
  held -. "the file and the model differ in shape" .-> d2["x unreachable: the file was made from this model a moment before<br/>(placing_order's refusal: test in tree/gpu.md)"]:::dead
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef dead fill:#eee,stroke:#bbb,color:#888
```

The file it writes decides, at every later open, which experts go to VRAM first (`docs/agent/tree/gpu.md`, the placement). The placement this run opens with is the one of the file it is about to replace.

## bash scripts/download-dflash2.sh (src: scripts/download-dflash2.sh)

No test: the final acceptance ran it (`have model.safetensors`, `have config.json`, exit 0). `set -euo pipefail`: any command that fails stops it.

```mermaid
flowchart TD
  entry(["bash scripts/download-dflash2.sh"]) --> mk["mkdir -p /home/user/models/qwen4-dflash2<br/>download-dflash2.sh:35"]
  mk --> f1["fetch model.safetensors 790,326,328 bytes,<br/>then config.json 2,072 bytes<br/>download-dflash2.sh:36-37"]
  f1 --> have{"the local size equals the wanted size?<br/>download-dflash2.sh:26"}
  have -- yes --> h["have NAME, next file<br/>no test: the final acceptance run"]:::gap
  have -- no --> get{"curl -fL https only, -C - from revision c5a9152…, exit 0?<br/>download-dflash2.sh:31"}
  get -- no --> f["stderr download failed: NAME, exit 1<br/>no test"]:::gap
  get -- yes --> sz{"the size now equals the wanted size?<br/>download-dflash2.sh:32"}
  sz -- no --> w["stderr wrong size after the download: NAME, exit 1<br/>(a local file longer than the remote one ends here: curl -C - exits 0)<br/>no test"]:::gap
  sz -- yes --> h
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
```

## bash scripts/speed-check.sh (src: scripts/speed-check.sh)

No test: it is the speed gate, run at every close (final acceptance: 7.69 and 7.68 ms per answer token, 98% of the drafts accepted). It runs the release `generate` at `/home/user/target/local-llm/release/generate` twice, each behind `watch-cache.sh` at 45,000 MB. Every `fail` prints `speed FAILED: REASON` and exits 1.

```mermaid
flowchart TD
  entry(["bash scripts/speed-check.sh"]) --> run{"serve, generate or check_model running?<br/>pgrep -x, speed-check.sh:20"}
  run -- yes --> f1["speed FAILED: NAME is running<br/>no test"]:::gap
  run -- no --> c0{"buff/cache at 5,000 MB or more?<br/>speed-check.sh:27"}
  c0 -- yes --> f2["speed FAILED: buff/cache is N MB, drop it first<br/>no test"]:::gap
  c0 -- no --> g1{"generate on the France question exits 0?<br/>speed-check.sh:32"}
  g1 -- no --> f3["speed FAILED: generate exited S<br/>(2 when watch-cache stopped it)<br/>no test"]:::gap
  g1 -- yes --> paris{"stdout is exactly Paris?<br/>speed-check.sh:39"}
  paris -- no --> f4["answer FAILED: TEXT, exit 1<br/>no test"]:::gap
  paris -- yes --> q{"reading lines 8 and 32 of 35 tokens found?<br/>speed-check.sh:45"}
  q -- no --> f5["speed FAILED: no reading line for 8 or 32 of 35 tokens<br/>no test"]:::gap
  q -- yes --> qms["ms per question token: (s32 − s8) / 24 × 1000<br/>printed, never judged"]
  qms --> g2{"generate on the count question exits 0,<br/>and its answer starts 1, 2, 3?<br/>speed-check.sh:60, :65"}
  g2 -- no --> f6["speed FAILED: generate exited S on the count question,<br/>or answer 2 FAILED: TEXT<br/>no test"]:::gap
  g2 -- yes --> at{"an answer token line for token 10 and a later one?<br/>speed-check.sh:71"}
  at -- no --> f7["speed FAILED: no answer token line for 10<br/>no test"]:::gap
  at -- yes --> dr{"a drafts: line with D above 0?<br/>speed-check.sh:88"}
  dr -- no --> f8["speed FAILED: no drafts line<br/>(also when no draft was made: 0 of 0)<br/>no test"]:::gap
  dr -- yes --> acc{"accepted below 70%?<br/>speed-check.sh:93"}
  acc -- yes --> f9["speed FAILED: draft accepted N%, the minimum is 70<br/>no test"]:::gap
  acc -- no --> tg{"ms per answer token above TARGET_MS 11.94?<br/>speed-check.sh:100"}
  tg -- yes --> f10["speed FAILED: X ms per answer token, the target is 11.94<br/>no test"]:::gap
  tg -- no --> cl{"highest buff/cache of both runs at 20,000 MB or more?<br/>speed-check.sh:103"}
  cl -- yes --> f11["speed FAILED: buff/cache reached N MB, the limit is 20000<br/>no test"]:::gap
  cl -- no --> ok["speed ok, exit 0<br/>no test: the final acceptance, 7.69 and 7.68"]:::gap
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
```

The milliseconds per answer token are `(seconds of the last token − seconds of token 10) / (last − 10) × 1000`, from the `answer token N at S s` lines of `generate`; `profile`'s `ms_per_token` follows the same rule.

## bash scripts/profile-check.sh (src: scripts/profile-check.sh)

No test. It is red at the final acceptance (`profile FAILED: 9.61 ms per answer token is over 1.10 times speed-check's 8.36`): the marks of the profile build cost 1.0 to 1.4 ms a token, allowed by the v19 to v24 specs and open (finding 6). Every `fail` prints `profile FAILED: REASON` and exits 1.

```mermaid
flowchart TD
  entry(["bash scripts/profile-check.sh"]) --> sp{"speed-check.sh exits 0?<br/>profile-check.sh:14"}
  sp -- no --> f1["profile FAILED: speed-check did not pass<br/>no test"]:::gap
  sp -- yes --> spm{"its ms per answer token line found?<br/>profile-check.sh:20"}
  spm -- no --> f2["profile FAILED: no ms per answer token line from speed-check<br/>no test"]:::gap
  spm -- yes --> pr{"profile on the count question exits 0<br/>behind watch-cache.sh at 45,000 MB?<br/>profile-check.sh:26"}
  pr -- no --> f3["profile FAILED: profile exited S on the count question<br/>no test"]:::gap
  pr -- yes --> same{"its answer equals /home/user/v16-count-before.txt?<br/>profile-check.sh:31"}
  same -- no --> f4["profile FAILED: the answer is not /home/user/v16-count-before.txt<br/>no test"]:::gap
  same -- yes --> two{"exactly 2 tables end with total … 100.0?<br/>profile-check.sh:35"}
  two -- no --> f5["profile FAILED: N tables end with a total of 100.0, expected 2<br/>no test"]:::gap
  two -- yes --> pm{"a numeric ms per answer token line in its stderr?<br/>profile-check.sh:40"}
  pm -- no --> f6["profile FAILED: no ms per answer token line<br/>(also when profile printed none)<br/>no test"]:::gap
  pm -- yes --> lim{"profile's ms ≤ LIMIT_FACTOR 1.10 × speed-check's?<br/>profile-check.sh:44"}
  lim -- no --> f7["! profile FAILED: X ms per answer token is over 1.10 times speed-check's Y<br/>the final acceptance: 9.61 against 8.36 (finding 6, open)"]:::bug
  lim -- yes --> ok["ms per answer token: speed-check Y, profile X; profile ok, exit 0<br/>no test"]:::gap
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef bug fill:#fdecea,stroke:#c62828,color:#b71c1c
```

## bash scripts/serve-check.sh quick|full (src: scripts/serve-check.sh)

No test: it is `serve`'s real proof (final acceptance: `full ok`, exit 0). It runs the release `serve` at `/home/user/target/local-llm/release/serve`. Every `fail` prints `STEP FAILED: REASON` and exits 1; on any exit the `trap` kills what it started (the watcher, its `serve`, the python server, the two `curl`s).

```mermaid
flowchart TD
  entry(["bash scripts/serve-check.sh MODE"]) --> mode{"MODE is quick or full?<br/>serve-check.sh:3"}
  mode -- no --> u["usage: bash scripts/serve-check.sh quick|full, exit 2<br/>no test"]:::gap
  mode -- yes --> busy{"busy: with python holding port 8000,<br/>serve exits 101 and says Address already in use?<br/>serve-check.sh:40"}
  busy -- no --> fb["busy FAILED: python did not listen, exit S want 101,<br/>or no Address already in use on stderr<br/>no test"]:::gap
  busy -- yes --> start{"start: serve behind watch-cache.sh at 45,000 MB<br/>prints ready: http://127.0.0.1:8000/v1 within 300 s?<br/>serve-check.sh:57"}
  start -- "the watcher ended first" --> fs1["start FAILED: the server stopped before it was ready<br/>no test"]:::gap
  start -- "300 s, no line" --> fs2["start FAILED: no ready line after 300 s<br/>no test"]:::gap
  start -- yes --> local{"local: ss shows only 127.0.0.1:8000?<br/>serve-check.sh:74"}
  local -- no --> fl["local FAILED: listening on: ADDRESSES<br/>no test"]:::gap
  local -- yes --> models{"models: /v1/models names qwen4-35b-a3b-ours,<br/>from WSL and, when curl.exe is found, from Windows?<br/>serve-check.sh:80"}
  models -- no --> fm["models FAILED: … answered: BODY<br/>no test"]:::gap
  models -- yes --> refuse{"refuse: role tool gives 400 and role tool is not supported?<br/>serve-check.sh:92"}
  refuse -- no --> fr["refuse FAILED: status or reason<br/>no test"]:::gap
  refuse -- yes --> q["quick ok"]
  q --> full{"MODE is full?<br/>serve-check.sh:174"}
  full -- no --> e0["exit 0, the trap stops serve<br/>no test"]:::gap
  full -- yes --> paris{"paris: content Paris, finish_reason length,<br/>35 + 1 = 36 tokens?<br/>serve-check.sh:101"}
  paris -- no --> fp["paris FAILED: missing PART<br/>no test"]:::gap
  paris -- yes --> mem{"memory: a streamed 3-message conversation,<br/>the role chunk first, Ann in the pieces, data: [DONE] last?<br/>serve-check.sh:111"}
  mem -- no --> fmm["memory FAILED: REASON<br/>no test"]:::gap
  mem -- yes --> leave{"leave: a streamed count answer cut after its first data line,<br/>the log says the client left,<br/>and a new France request starts reading within 60 s?<br/>serve-check.sh:148"}
  leave -- no --> flv["leave FAILED: no piece of the answer within 60 s,<br/>no the client left line, or no new reading line within 60 s<br/>no test"]:::gap
  leave -- yes --> ok["full ok, exit 0<br/>no test: the final acceptance"]:::gap
  leave -. "the first data line is the role chunk" .-> lb["! leave FAILED: no piece of the answer within 60 s names a piece,<br/>but the line it waits for (^data: {) is the role chunk that serve sends at once<br/>(finding 5, open: the message only)"]:::bug
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef bug fill:#fdecea,stroke:#c62828,color:#b71c1c
```

## python3 scripts/nsys-table.py FILE TOKENS (`main`, scripts/nsys-table.py:86)

No test. It reads an exported `nsys` SQLite file read-only and prints three tables a token: the kernels by total time, the top 8 runtime API calls between the first `delta_net_step` and the last `attend`, and the GPU's busy and idle time with the gaps over 1 ms. No profiler is run in this project now (the NVIDIA profiler crashed Windows three times), so the script has no input to read today.

```mermaid
flowchart TD
  entry(["python3 scripts/nsys-table.py FILE TOKENS"]) --> args{"two arguments, TOKENS a whole number?<br/>nsys-table.py:87"}
  args -- no --> e1["Python's IndexError or ValueError, exit 1<br/>no test"]:::gap
  args -- yes --> con{"FILE opens as SQLite, read-only?<br/>nsys-table.py:88"}
  con -- no --> e2["sqlite3 error, exit 1<br/>no test"]:::gap
  con -- yes --> win{"the window: delta_net_step and attend kernels found?<br/>nsys-table.py:44"}
  win -- no --> e3["x a None first or last: the API table filters on None and is empty,<br/>gpu_time fails on None − None<br/>no test"]:::gap
  win -- yes --> tabs["kernel_table, api_table, gpu_time, exit 0<br/>no test"]:::gap
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
```

## Settings

No program reads an environment value or a settings file: `std::env::var` appears nowhere in `src`. The inputs of a run are the command-line words (`check_model`'s two words, the question of `generate` and `profile`), the files in the model folders, and the constants below, each written once at the top of the file that reads it. A wrong value is not caught when it is read: the graph shows what it does instead. The second word of `check_model` (`gpu`) is drawn in its own graph above.

```mermaid
flowchart LR
  subgraph answerfile["src/answer.rs"]
    ours{{"OURS_DIR /home/user/models/qwen4-ours<br/>read at open, no default<br/>answer.rs:10"}}
    dfl{{"DFLASH_DIR /home/user/models/qwen4-dflash2<br/>read at open; no model.safetensors there = the MTP drafter<br/>answer.rs:11"}}
  end
  subgraph gpufile["src/gpu"]
    gnum{{"GPU_NUMBER 0<br/>mod.rs:30"}}
    res{{"VRAM_RESERVE_BYTES 1 GiB,<br/>DFLASH_RESERVE_BYTES 512 MiB more with DFlash<br/>the VRAM left free when experts are placed<br/>mod.rs:52-53, reserve_bytes mod.rs:2692"}}
    width{{"ROUND_WIDTH 8 columns, CHOSEN_EXPERTS 8<br/>mod.rs:67-68"}}
    use{{"USE_FILE expert-use.txt in the model folder<br/>missing = placed by layer<br/>expert_use.rs:3, read_use expert_use.rs:76"}}
  end
  subgraph cpufile["src/cpu and src/chat.rs"]
    ctx{{"CONTEXT_LIMIT 2,048 tokens<br/>cpu/model.rs:11"}}
    tok{{"TOKENIZER_FILE<br/>qwen4-original/tokenizer-compat/tokenizer.json<br/>chat.rs:7"}}
    keys{{"TINY_KEY_DIR, REAL_KEY_DIR, CHAT_KEY_DIR under /home/user/golden<br/>cpu/check.rs:3-5"}}
  end
  subgraph binfiles["src/bin"]
    kdirs{{"ORIGINAL_DIR, OURS_DIR<br/>check_model.rs:7-8"}}
    from{{"FROM_TOKEN 10<br/>profile.rs:10"}}
    rec{{"MAX_TOKENS 256, the 24 PROMPTS<br/>record_expert_use.rs:7-8"}}
    srv{{"ADDRESS 127.0.0.1, PORT 8000, BODY_LIMIT_BYTES 1,048,576<br/>serve.rs:25-26, :29"}}
  end
  subgraph scriptfiles["scripts"]
    target{{"TARGET_MS 11.94, ACCEPT_MIN_PERCENT 70,<br/>CACHE_LIMIT_MB 20,000, START_LIMIT_MB 5,000,<br/>WATCH_LIMIT_MB 45,000<br/>speed-check.sh:2-6"}}
    factor{{"LIMIT_FACTOR 1.10, WATCH_LIMIT_MB 45,000,<br/>the answer file /home/user/v16-count-before.txt<br/>profile-check.sh:2-3, :31"}}
    watch{{"watch-cache.sh LIMIT_MB: the first word, no default<br/>45,000 in every caller"}}
    rev{{"the DFlash revision c5a9152… and the two sizes<br/>download-dflash2.sh:4, :36-37"}}
  end
  subgraph host["the WSL host, read by no code"]
    ra{{"read_ahead_kb of the disk (8,192 when measured)"}}
  end
  ours -- "wrong folder" --> e1["open_model fails: generate, profile, serve stop with open our model"]
  dfl -- "no model.safetensors there" --> e2["no error: the MTP drafter answers, one guess a round, slower"]
  dfl -- "a model.safetensors that does not fit" --> e2b["the open stops, no fall back to MTP: open our model"]
  res -- "too small" --> e3["the experts take the VRAM that what is made after them needs:<br/>a CUDA error stops the program"]
  res -- "too large" --> e4["more experts in pinned RAM, slower tokens"]
  width -- "changed" --> e5["kernels, plans and the drafters assume 8: the GPU tests fail"]
  use -- "missing" --> e6["placed by layer: fewer picks in VRAM, slower"]
  use -- "wrong shape" --> e7["the open stops: expert-use.txt has N lines or numbers"]
  ctx -- "changed" --> e8["the attention caches (gpu/model.rs:621) and the attention kernel's shared scores (gpu/mod.rs:1403) are sized by it;<br/>the tests that name 2,048 fail"]
  from -- "changed" --> e9["profile's ms per answer token no longer matches speed-check's rule"]
  target -- "too high" --> e10["a slower engine passes the gate"]
  factor -- "too low" --> e11["profile-check red, as it is at 1.10 today (finding 6)"]
  watch -- "too low" --> e12["the run is stopped, exit 2"]
  watch -- "not a number" --> e13["the test in the loop fails each round: the cache is never capped"]
  ra -- "small" --> e14["random_advice_stops_the_read_ahead_of_a_mapped_file fails<br/>(it needs 256 pages or more of read-ahead)"]
  ra -- "large, and advise_random not called" --> e15["each n-gram row read pulls MBs: about 2.5 times slower tokens (v10)"]
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
```

`bench`, `inventory`, `quantize`, `compare_radixark` and the download scripts read no setting either: their folders, revisions and sizes are constants at the top of each file, absolute, so the working folder does not matter, except `bench`'s `RESULTS_PATH` (`bench/results.csv`, relative). `WEIGHT_FILES` (33) is written in three programs and `BLOCK` (16) in two, which must agree because `compare_radixark` reads what `quantize` wrote (a v3 reviewer finding, left open). The model's own numbers come from the `config.json` inside the folder a program opens, and the drafter's from `qwen4-dflash2/config.json`.

## Functions

The functions of `src/gpu` are drawn in two files of their own: the card (`Gpu::open` and the placement of the weights, the kernel families, `pick_experts` and its plan, the graph capture, the timer marks, `expert_use.rs`, DFlash's token selector `selector.rs`) in `docs/agent/tree/gpu.md`, and the model (`GpuModel::open`, the round, `check` and `keep`, the MTP and DFlash drafters, `feed_fed`, the deciding layer blocks) in `docs/agent/tree/gpu-model.md`.

### check — src/bin/bench/cpu.rs:125

```mermaid
flowchart TD
  start(["check(name, want, got)"]) --> big["largest_want = the largest |want|"]
  big --> zero{"largest_want is 0?"}
  zero -- yes --> z["x unreachable: pattern() never gives all zeros"]:::dead
  zero -- no --> each{"for each i: error = |want − got| ÷ largest_want<br/>over 0.001 or NaN?"}
  each -- "over" --> err["Err: name: y[i] = got, want want<br/>test: check_refuses_more_than_a_thousandth_off"]:::tested
  each -- "NaN" --> errn["Err with NaN<br/>test: check_refuses_more_than_a_thousandth_off"]:::tested
  each -- "0.001 exactly" --> on["passes<br/>test: check_refuses_more_than_a_thousandth_off"]:::tested
  each -- "all within" --> ok["Ok(largest error)<br/>test: check_refuses_more_than_a_thousandth_off"]:::tested
  each -- "got shorter than want" --> short["x unreachable: every caller passes n × OUT values"]:::dead
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef dead fill:#eee,stroke:#bbb,color:#888
```

### median_of_runs — src/bin/bench/timing.rs:17

```mermaid
flowchart TD
  start(["median_of_runs(one_run_ms)"]) --> warm["one warm-up run"]
  warm --> long{"warm-up over 1,000 ms?<br/>timing.rs:20"}
  long -- yes --> three["3 timed runs, returns the 2nd sorted<br/>no test"]:::gap
  long -- no --> ten["10 timed runs, returns the 6th sorted<br/>no test"]:::gap
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
```

### largest_pinned_gib — src/bin/bench/memory.rs:96

```mermaid
flowchart TD
  start(["largest_pinned_gib(ctx)"]) --> each{"pin 1, 2, 4, 8, 16, 20 GiB in turn:<br/>does it fail?"}
  each -- "one fails" --> fail["prints the error, returns the last size that worked<br/>no test"]:::gap
  each -- "the first fails" --> none["returns 0<br/>no test"]:::gap
  each -- "none fails" --> all["returns 20: means at least 20<br/>no test"]:::gap
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
```

### run — src/bin/bench/gpu.rs:149

```mermaid
flowchart TD
  start(["run(stream, answers, launch)"]) --> alloc{"y allocated on the GPU?"}
  alloc -- no --> s["stops: allocate y on the GPU<br/>no test"]:::gap
  alloc -- yes --> wake{"less than 500 ms since the first launch?<br/>gpu.rs:152"}
  wake -- yes --> again["launch and wait, again"]
  again --> wake
  wake -- no --> time["median_ms_gpu of the launch,<br/>then y copied back<br/>no test"]:::gap
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
```

### to_bf16 — src/formats.rs:47, from_bf16 — :53

`to_bf16` moved here from `src/bin/bench/gpu.rs` in v2, with its test. `bench` calls both from `local_llm::formats`.

```mermaid
flowchart TD
  start(["to_bf16(value)"]) --> tie{"low 16 bits vs 0x8000<br/>formats.rs:49"}
  tie -- "below" --> down["rounds down<br/>test: to_bf16_rounds_to_the_nearest_even"]:::tested
  tie -- "above" --> up["rounds up<br/>test: to_bf16_rounds_to_the_nearest_even"]:::tested
  tie -- "exactly, top half even" --> even["stays<br/>test: to_bf16_rounds_to_the_nearest_even"]:::tested
  tie -- "exactly, top half odd" --> odd["rounds up to even<br/>test: to_bf16_rounds_to_the_nearest_even"]:::tested
  tie -- "a NaN with the top bit set" --> nan["x unreachable: bench's W holds values in −0.5 to 0.5"]:::dead
  fstart(["from_bf16(bits)"]) --> top["the 16 bits become the top half of an f32, no decision<br/>test: from_bf16_puts_the_bits_on_top"]:::tested
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef dead fill:#eee,stroke:#bbb,color:#888
```

### to_fp8 — src/formats.rs:66, to_fp4 — :99

```mermaid
flowchart TD
  start8(["to_fp8(value)"]) --> nan8{"NaN?<br/>formats.rs:67"}
  nan8 -- yes --> r8n["0x7F<br/>test: to_fp8_rounds_to_the_nearest_even_byte"]:::tested
  nan8 -- no --> cap8{"abs(value) above 448, or infinity?<br/>formats.rs:75"}
  cap8 -- yes --> r8big["0x7E, or 0xFE when negative, never NaN<br/>test: to_fp8_rounds_to_the_nearest_even_byte"]:::tested
  cap8 -- no --> search8["code_at_or_below: the highest byte 0 to 0x7D<br/>with from_fp8(byte) at most abs(value)<br/>formats.rs:76"]
  start4(["to_fp4(value)"]) --> cap4{"abs(value) above 6, or infinity?<br/>formats.rs:105"}
  cap4 -- yes --> r4big["code 7, or 15 when negative<br/>test: to_fp4_rounds_to_the_nearest_even_code"]:::tested
  cap4 -- no --> search4["code_at_or_below: the highest code 0 to 6<br/>with from_fp4(code) at most abs(value)<br/>formats.rs:106"]
  start4 -.-> nan4["a NaN: min(6) gives 6, so code 7 (15 when its sign bit is set), no word<br/>no test: the spec says it cannot happen"]:::gap
  search8 --> near{"nearer_code: the distance below,<br/>the distance above<br/>formats.rs:77, :107"}
  search4 --> near
  near -- "below is smaller" --> lo["the lower code<br/>test: to_fp8_rounds_to_the_nearest_even_byte<br/>test: to_fp4_rounds_to_the_nearest_even_code"]:::tested
  near -- "above is smaller" --> hi["the higher code<br/>test: to_fp8_rounds_to_the_nearest_even_byte<br/>test: to_fp4_rounds_to_the_nearest_even_code"]:::tested
  near -- "equal: a tie" --> even["the even code: 1.0625 → 0x38, 1.1875 → 0x3A, 2^-10 → 0x00,<br/>0.25 → 0, 1.25 → 2, 2.5 → 4, 5.0 → 6<br/>test: to_fp8_rounds_to_the_nearest_even_byte<br/>test: to_fp4_rounds_to_the_nearest_even_code"]:::tested
  near --> sign["a set sign bit adds 0x80 (FP4: 8), also for −0.0 and −0.1<br/>test: to_fp8_rounds_to_the_nearest_even_byte<br/>test: to_fp4_rounds_to_the_nearest_even_code"]:::tested
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
```

`.min(FP8_MAX)` (formats.rs:75) and `.min(FP4_MAX)` (:105) change no result: a value above the maximum reaches the top code through `nearer_code` without them (v2 reviewer). They stay, because the spec's rule is written in them.

### from_fp8 — src/formats.rs:80, from_fp4 — :110

```mermaid
flowchart TD
  start8(["from_fp8(byte)"]) --> nan{"the byte without its top bit is 0x7F?<br/>formats.rs:81"}
  nan -- yes --> n["NaN, for 0x7F and 0xFF<br/>test: from_fp8_gives_every_byte_its_value"]:::tested
  nan -- no --> e{"the 4 exponent bits are 0?<br/>formats.rs:87"}
  e -- yes --> sub["mantissa × 2^-9: 0x01 = 0.001953125<br/>test: from_fp8_gives_every_byte_its_value"]:::tested
  e -- no --> norm["2^(exponent − 7) × (1 + mantissa ÷ 8): 0x38 = 1.0, 0x7E = 448<br/>test: from_fp8_gives_every_byte_its_value"]:::tested
  sub --> sg{"top bit set?<br/>formats.rs:92"}
  norm --> sg
  sg -- yes --> neg["the negative: 0xB8 = −1.0, 0xFE = −448<br/>test: from_fp8_gives_every_byte_its_value"]:::tested
  sg -- no --> pos["the positive<br/>test: from_fp8_gives_every_byte_its_value"]:::tested
  start4(["from_fp4(code)"]) --> big{"code 16 or more?<br/>formats.rs:111"}
  big -- yes --> dead["x unreachable: to_fp4 and unpack give 0 to 15<br/>the index would panic"]:::dead
  big -- no --> sg4{"bit 3 set?<br/>formats.rs:112"}
  sg4 -- yes --> n4["the negative of the table value, code 8 is −0.0<br/>test: from_fp4_gives_every_code_its_value"]:::tested
  sg4 -- no --> p4["the table value: 0, 0.5, 1, 1.5, 2, 3, 4, 6<br/>test: from_fp4_gives_every_code_its_value"]:::tested
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef dead fill:#eee,stroke:#bbb,color:#888
```

### code_at_or_below — src/formats.rs:119, nearer_code — :133

```mermaid
flowchart TD
  start(["code_at_or_below(magnitude, largest_code, value_of)"]) --> init["low = 0, high = largest_code − 1<br/>formats.rs:120"]
  init --> more{"low below high?<br/>formats.rs:122"}
  more -- yes --> mid{"value_of(middle) at most magnitude?<br/>formats.rs:124"}
  mid -- yes --> up["low = middle"]
  mid -- no --> down["high = middle − 1"]
  up --> more
  down --> more
  more -- no --> out["returns low: the highest code at or below the magnitude,<br/>never the largest, so low + 1 exists<br/>test: to_fp8_rounds_to_the_nearest_even_byte<br/>test: to_fp4_rounds_to_the_nearest_even_code"]:::tested
  nstart(["nearer_code(magnitude, low, value_of)"]) --> b{"below = magnitude − value_of(low) is smaller<br/>than above = value_of(low + 1) − magnitude?<br/>formats.rs:137"}
  b -- yes --> l["low<br/>test: to_fp8_rounds_to_the_nearest_even_byte"]:::tested
  b -- no --> a{"above is smaller?<br/>formats.rs:140"}
  a -- yes --> h["low + 1<br/>test: to_fp8_rounds_to_the_nearest_even_byte"]:::tested
  a -- "no: a tie" --> t{"low is even?<br/>formats.rs:143"}
  t -- yes --> el["low<br/>test: to_fp4_rounds_to_the_nearest_even_code"]:::tested
  t -- no --> eh["low + 1<br/>test: to_fp8_rounds_to_the_nearest_even_byte"]:::tested
  classDef tested fill:#e6f4ea,stroke:#1e7e34
```

### quantize_nvfp4 — src/formats.rs:150, nvfp4_tensor_scale — :146

```mermaid
flowchart TD
  start(["quantize_nvfp4(values, block, tensor_scale)"]) --> mult{"count of numbers a multiple of block?<br/>formats.rs:151"}
  mult -- "no: 100 numbers, block 16" --> e1["Err: 100 numbers are not a multiple of the block size 16<br/>test: quantize_nvfp4_refuses_a_length_that_is_not_a_multiple_of_the_block"]:::tested
  mult -- "block 0 and no numbers" --> p1["! panics: chunk size must be non-zero, formats.rs:159<br/>no test: quantize passes 16"]:::bug
  mult -- yes --> each{"for each block of values<br/>formats.rs:159"}
  each --> sc["scale = to_fp8(block amax ÷ 6 ÷ tensor_scale)<br/>formats.rs:161"]
  sc -.-> ts0["tensor_scale 0, an all-zero tensor: 0 ÷ 6 ÷ 0 is NaN,<br/>scale byte 0x7F, NaN back<br/>no test: quantize_expert stops the run before it gets here"]:::gap
  sc --> zero{"scale byte is 0?<br/>formats.rs:163"}
  zero -- yes --> z["every code of the block is 0<br/>test: quantize_nvfp4_scales_each_block_and_packs_two_codes_a_byte (row 3)"]:::tested
  zero -- no --> codes["step = from_fp8(scale) × tensor_scale, each code = to_fp4(value ÷ step)<br/>test: quantize_nvfp4_scales_each_block_and_packs_two_codes_a_byte (rows 1 and 2:<br/>tensor scale 1.0 and 0.5, the rounded scale used)"]:::tested
  codes -.-> nanv["a NaN value: the code of +6, or of −6 with its sign bit, no word<br/>no test: quantize reaches it with a NaN weight, see quantize_expert"]:::gap
  z --> pk{"count of numbers even?<br/>pack, formats.rs:234"}
  codes --> pk
  pk -- yes --> ok["Ok(Nvfp4): two codes a byte, the first in the low 4 bits<br/>test: quantize_nvfp4_scales_each_block_and_packs_two_codes_a_byte"]:::tested
  pk -- "no: only with an odd block, such as 3" --> p2["! panics: index out of bounds at pair[1], formats.rs:237<br/>no test: quantize passes 16"]:::bug
  tstart(["nvfp4_tensor_scale(values)"]) --> t2["the largest abs(value) ÷ 2688: [−2688, 5] → 1.0, [1344] → 0.5<br/>test: nvfp4_tensor_scale_is_the_amax_over_2688"]:::tested
  t2 -.-> t0["all values 0: 0.0, which quantize_expert refuses (see its graph)<br/>test: an_expert_with_no_tensor_scale_stops_the_run"]:::gap
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef bug fill:#fdecea,stroke:#c62828,color:#b71c1c
```

The two bug leaves do not happen with the real caller: `quantize` passes block 16, and `values` there is never empty.

### dequantize_nvfp4 — src/formats.rs:180

```mermaid
flowchart TD
  start(["dequantize_nvfp4(packed)"]) --> un["unpack: two codes from each byte, the low 4 bits first<br/>formats.rs:181"]
  un --> blk{"for each block of codes (chunks of packed.block)<br/>formats.rs:183"}
  blk -- "block size 0" --> p0["x outside the contract: panics chunk size must be non-zero, for any codes, even none<br/>only quantize_nvfp4 builds an Nvfp4, never with 0<br/>no test"]:::gap
  blk -- yes --> sc{"its scale byte exists?<br/>formats.rs:184"}
  sc -- "too few scales" --> p1["x outside the contract: panics, index out of bounds<br/>quantize_nvfp4 never builds one; compare_radixark builds one from a file's scales<br/>no test"]:::gap
  sc -- yes --> v["from_fp4(code) × from_fp8(scale) × tensor_scale, one value for each code in the block<br/>test: dequantize_nvfp4_multiplies_code_scale_and_tensor_scale"]:::tested
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
```

### bf16_bytes_to_f32 — src/formats.rs:57, quantize_fp8_rows — :192

```mermaid
flowchart TD
  bstart(["bf16_bytes_to_f32(bytes)"]) --> odd{"an odd count of bytes?<br/>formats.rs:58"}
  odd -- yes --> od["the last byte is dropped, no word<br/>no test: WeightFile sizes are even, so no caller reaches it"]:::gap
  odd -- no --> pairs["each pair, little-endian, goes through from_bf16<br/>test: bf16_bytes_to_f32_reads_little_endian_pairs"]:::tested
  od --> pairs
  fstart(["quantize_fp8_rows(values, row_len)"]) --> rl{"row_len 0?<br/>formats.rs:195"}
  rl -- yes --> p0["x outside the contract: panics chunk size must be non-zero<br/>convert_ngram's par_chunks panics first, with the same message<br/>no test"]:::gap
  rl -- no --> rows["for each row: scale = row amax ÷ 448, kept as f32<br/>formats.rs:196"]
  rows --> z{"scale is 0?<br/>formats.rs:198"}
  z -- yes --> zr["every byte of the row is 0x00, scale 0.0<br/>test: quantize_fp8_rows_scales_each_row_by_its_largest_value (row 2)"]:::tested
  z -- no --> nz["each byte = to_fp8(value ÷ scale)<br/>test: quantize_fp8_rows_scales_each_row_by_its_largest_value (rows 1 and 3: scale 1.0 and 2 ÷ 448)"]:::tested
  nz -.-> nanv["a NaN value: to_fp8 gives 0x7F; a row of zeros and a NaN has scale 0 and all bytes 0x00<br/>no test"]:::gap
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
```

### quantize_int8_rows — src/formats.rs:209

The GPU card makes its int8 matrices with it when it uploads them (`src/gpu/mod.rs:1745`, `docs/agent/tree/gpu.md`). Each row gets its own scale, so a code times its row's scale gives back about the weight.

```mermaid
flowchart TD
  start(["quantize_int8_rows(values, row_len)"]) --> rl{"row_len 0?<br/>formats.rs:212"}
  rl -- yes --> p0["x outside the contract: panics chunk size must be non-zero<br/>the card passes the matrix's column count<br/>no test"]:::gap
  rl -- no --> rows["for each row: scale = row amax ÷ 127, kept as f32<br/>formats.rs:213"]
  rows --> z{"scale is 0?<br/>formats.rs:215"}
  z -- yes --> zr["every code of the row is 0, scale 0.0<br/>test: quantize_int8_rows_scales_each_row_by_its_largest_value (row 2)"]:::tested
  z -- no --> nz["each code = round(value ÷ scale), held to −127 to 127<br/>formats.rs:220<br/>test: quantize_int8_rows_scales_each_row_by_its_largest_value<br/>(row 1: scale 1.0, 0.4 → 0; row 3: scale 2 ÷ 127, 0.5 → 32, −2 → −127)"]:::tested
  nz -.-> nanv["a NaN value: its code is 0 and the row's scale comes from the others;<br/>an infinite value: the scale is infinite and every code 0 or NaN → 0, no word<br/>no test: a model file holds neither"]:::gap
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
```

### the kernels — src/bin/bench/gpu.rs:14

```mermaid
flowchart TD
  start(["a kernel thread"]) --> which{"which kernel?"}
  which -- "copy, try3_naive" --> b1{"its output index inside y?<br/>gpu.rs:24, :40"}
  b1 -- no --> r1["returns, writes nothing<br/>x unreachable: y has exactly n × OUT slots,<br/>a multiple of the 256-thread block"]:::dead
  b1 -- yes --> w1["writes one answer<br/>no test: checked at run time by verify"]:::gap
  which -- "try4_warp, try4_warp_bf16" --> b2{"warp index and slot exist?<br/>gpu.rs:59, :63"}
  b2 -- no --> r2["returns<br/>x unreachable for the same reason"]:::dead
  b2 -- yes --> w2["lane 0's sum of 32 lanes written<br/>no test: checked at run time by verify"]:::gap
  which -- "try5_tiles" --> tok{"token below n?<br/>gpu.rs:102"}
  tok -- no --> zero["reads 0.0 for x: 31 of 32 rows when n = 1"]
  tok -- yes --> real["reads x"]
  zero --> b3{"2-D index and slot exist?<br/>gpu.rs:122"}
  real --> b3
  b3 -- no --> r3["returns: the padding threads of n = 1"]:::gap
  b3 -- yes --> w3["writes one answer<br/>no test: checked at run time by verify"]:::gap
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef dead fill:#eee,stroke:#bbb,color:#888
```

### get_file — scripts/download.sh:54

```mermaid
flowchart TD
  start(["get_file(name)"]) --> size{"remote_size prints a number?<br/>download.sh:59"}
  size -- "no: curl fails, or no content-length" --> s1["stops: cannot read the size of NAME<br/>no test: tried by hand"]:::gap
  size -- yes --> same{"local size = remote size?<br/>download.sh:62"}
  same -- yes --> have["prints have NAME, skips<br/>no test: the second run at v2 close printed no get line"]:::gap
  same -- "no: missing, or part of it" --> get["prints get NAME: local of remote bytes"]
  get --> curl{"curl -C - succeeds?<br/>a part is resumed<br/>download.sh:67"}
  curl -- no --> s2["stops: download failed: NAME<br/>no test"]:::gap
  curl -- yes --> after{"local size = remote size now?<br/>download.sh:68"}
  after -- "no: also a local file longer than the remote one" --> s3["stops: wrong size after the download: NAME<br/>no test: tried by hand"]:::gap
  after -- yes --> kept["file kept, no check of its content<br/>no test"]:::gap
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
```

### get_header — scripts/download.sh:71

```mermaid
flowchart TD
  start(["get_header(name)"]) --> local{"a local file with bytes?<br/>download.sh:78"}
  local -- yes --> own{"its size = 8 + N from its own first 8 bytes?<br/>download.sh:80"}
  own -- yes --> have["prints have headers/NAME, skips<br/>the remote N is not asked<br/>no test"]:::gap
  own -- no --> n
  local -- no --> n["curl --range 0-7 gives N<br/>download.sh:85"]
  n --> nok{"curl succeeds?"}
  nok -- no --> s1["stops: download failed: headers/NAME<br/>no test: tried by hand"]:::gap
  nok -- yes --> head["curl --range 0-(8+N-1) into headers/NAME<br/>download.sh:86"]
  head --> hok{"curl succeeds?"}
  hok -- no --> s2["stops: download failed: headers/NAME<br/>no test"]:::gap
  hok -- yes --> size{"file size = 8 + N?<br/>download.sh:87"}
  size -- no --> s3["stops: wrong size after the download: headers/NAME<br/>no test"]:::gap
  size -- yes --> got["prints get headers/NAME: local of 8+N bytes<br/>no test"]:::gap
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
```

### WeightFile::open — src/weights.rs:75

```mermaid
flowchart TD
  start(["open(path)"]) --> mf{"map_file ok?<br/>weights.rs:76"}
  mf -- no --> e1["Err: path: reason<br/>the reasons are in map_file"]
  mf -- yes --> n["N = the first 8 bytes as a little-endian u64<br/>weights.rs:83"]
  n --> fit{"N above size − 8?<br/>weights.rs:85"}
  fit -- yes --> e2["Err: header length N does not fit in the file of size bytes<br/>test: open_refuses_a_bad_file"]:::tested
  fit -- "no, also N = size − 8" --> ho{"header_object of bytes 8 to 8+N ok?<br/>weights.rs:92"}
  ho -- no --> e3["Err: path: reason<br/>the reasons are in header_object"]
  ho -- yes --> each{"for each entry of the header<br/>weights.rs:97"}
  each -- "the key __metadata__" --> skip["skipped<br/>test: reads_what_the_safetensors_crate_writes"]:::tested
  each -- "the same key twice" --> dup["the last one is kept, no refusal<br/>no test"]:::gap
  each -- other --> rt{"read_tensor ok?<br/>weights.rs:101"}
  rt -- no --> e4["Err: path: tensor NAME: reason<br/>test: open_refuses_a_bad_file"]:::tested
  rt -- yes --> okf["Ok(WeightFile): the tensors, data_start = 8 + N<br/>test: reads_what_the_safetensors_crate_writes (all five dtypes)<br/>a file cut after 8+N bytes also opens<br/>test: bytes_refuses_what_it_cannot_read<br/>a file header_bytes made also opens<br/>test: header_bytes_makes_a_file_the_crate_reads"]:::tested
  mf -. "the file shrinks after the size check, before the map is read" .-> race["x outside the contract of Mmap::map: the slice at weights.rs:80<br/>or the subtraction at :84 can panic<br/>no test"]:::gap
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
```

### map_file — src/weights.rs:351

```mermaid
flowchart TD
  start(["map_file(path)"]) --> op{"File::open ok?<br/>weights.rs:352"}
  op -- no --> e1["Err: cannot open: OS error<br/>test: open_refuses_a_missing_file"]:::tested
  op -- yes --> md{"file.metadata ok?<br/>weights.rs:356"}
  md -- no --> e2["Err: cannot read the size: OS error<br/>no test"]:::gap
  md -- yes --> len{"size under 8?<br/>weights.rs:360"}
  len -- "3 or 5 bytes" --> e3["Err: size bytes, a safetensors file needs at least 8<br/>test: open_refuses_a_bad_file"]:::tested
  len -- "exactly 8 bytes" --> e8["maps; N = 0 is read, then header is not valid JSON<br/>no test: a limit mutant `len < 9` survives"]:::gap
  len -- "8 or more" --> mm{"Mmap::map ok?<br/>weights.rs:365"}
  mm -- no --> e4["Err: cannot map: OS error<br/>no test"]:::gap
  mm -- yes --> okm["Ok(map)<br/>test: reads_what_the_safetensors_crate_writes"]:::tested
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
```

### header_object — src/weights.rs:371

```mermaid
flowchart TD
  start(["header_object(bytes)"]) --> js{"valid JSON?<br/>trailing spaces are padding<br/>weights.rs:372"}
  js -- no --> e1["Err: header is not valid JSON: parser error<br/>test: open_refuses_a_bad_file"]:::tested
  js -- yes --> ob{"an object?<br/>weights.rs:376"}
  ob -- no --> e2["Err: header is not a JSON object<br/>test: open_refuses_a_bad_file"]:::tested
  ob -- yes --> ok["Ok(the entries)<br/>test: reads_what_the_safetensors_crate_writes"]:::tested
  classDef tested fill:#e6f4ea,stroke:#1e7e34
```

### read_tensor — src/weights.rs:382

```mermaid
flowchart TD
  start(["read_tensor(name, entry)"]) --> fields{"dtype a string, shape a list of whole numbers,<br/>data_offsets a list of exactly 2?<br/>weights.rs:383-396"}
  fields -- "shape missing" --> e1["Err: tensor NAME: needs a dtype string, a shape list and two data_offsets<br/>test: open_refuses_a_bad_file"]:::tested
  fields -- "an item 1.5 or -1, three offsets, dtype not a string" --> e1b["the same Err<br/>no test of its own"]:::gap
  fields -- yes --> dt{"dtype?<br/>weights.rs:397"}
  dt -- "BF16, I64, U8, F8_E4M3, F32" --> endchk{"end = start + numbers × size, no overflow?<br/>tensor_end, weights.rs:409"}
  dt -- "any other, such as F16" --> e2["Err: tensor NAME: dtype F16 is not BF16, I64, U8, F8_E4M3 or F32<br/>test: open_refuses_a_bad_file"]:::tested
  endchk -- "no: [2,3] with 0..10" --> e3["Err: tensor NAME: data_offsets 0..10 do not fit shape [2, 3] of BF16<br/>test: open_refuses_a_bad_file"]:::tested
  endchk -- "no: an overflow in the product, the size or start + bytes" --> e4["the same Err, never a wrapped number, never a panic<br/>test: open_refuses_a_bad_file"]:::tested
  endchk -- "an empty shape" --> one["one number: end = start + size<br/>no test"]:::gap
  endchk -- yes --> okt["Ok(Tensor)<br/>test: reads_what_the_safetensors_crate_writes (each of the five dtypes)"]:::tested
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
```

`number_list` (weights.rs:424) turns a list into whole numbers and gives nothing for a value that is not a list, an item that is not a non-negative whole number, or an item above `usize` (`whole_number`, weights.rs:439, which `src/gpu/dflash.rs` also uses for the drafter's config; the last cannot happen on a 64-bit machine). `byte_count` (weights.rs:451) multiplies the shape and the dtype size with `checked_mul` and gives nothing on overflow. `tensor_end` (weights.rs:462) adds `start` to that with `checked_add`, and is the one place `read_tensor` and `header_bytes` share. Their results are the leaves of `read_tensor` above and of `header_bytes` below.

### WeightFile::bytes — src/weights.rs:119

```mermaid
flowchart TD
  start(["bytes(name)"]) --> known{"a tensor of that name? (tensor_named: the first of that name)<br/>weights.rs:120"}
  known -- no --> e1["Err: path: no tensor named NAME<br/>test: bytes_refuses_what_it_cannot_read"]:::tested
  known -- yes --> past{"end above the file's data bytes?<br/>weights.rs:125"}
  past -- "yes: a file cut after 8+N bytes, or 1 data byte for 0..2" --> e2["Err: tensor NAME: data_offsets 20..32 are past the end of the file's 0 data bytes<br/>test: bytes_refuses_what_it_cannot_read"]:::tested
  past -- no --> sl["Ok: the slice of the map, no copy<br/>test: reads_what_the_safetensors_crate_writes"]:::tested
  classDef tested fill:#e6f4ea,stroke:#1e7e34
```

### header_bytes — src/weights.rs:319

```mermaid
flowchart TD
  start(["header_bytes(tensors)"]) --> each{"for each tensor, in the order given<br/>weights.rs:322"}
  each --> fit{"tensor_end: start + size fits in usize?<br/>weights.rs:323"}
  fit -- "no: one tensor's size, [4294967296 × 3] of BF16" --> e1["Err: tensor w: shape [4294967296, 4294967296, 4294967296] of BF16 does not fit in usize<br/>test: header_bytes_refuses_a_size_that_overflows (row 1)"]:::tested
  fit -- "no: each fits, the total crosses (a then b, 2^62 numbers each)" --> e2["Err: tensor b: shape [4611686018427387904] of BF16 does not fit in usize<br/>test: header_bytes_refuses_a_size_that_overflows (row 2)"]:::tested
  fit -- yes --> ent["an entry: dtype, shape, data_offsets [start, end]; start = end<br/>weights.rs:334<br/>test: header_bytes_makes_a_file_the_crate_reads"]:::tested
  ent --> dup{"a name already used?<br/>weights.rs:339"}
  dup -- yes --> d["the later entry replaces the earlier, whose offsets stay used<br/>no test: the spec says v3 names each tensor once"]:::gap
  dup -- no --> pad["JSON padded with spaces to a multiple of 8,<br/>N = the padded length, a little-endian u64, first<br/>weights.rs:344<br/>test: header_bytes_makes_a_file_the_crate_reads"]:::tested
  pad --> ok["Ok(8 + N bytes): w BF16 [2, 3] then ids I64 [2] gives 128 bytes, N = 120<br/>test: header_bytes_makes_a_file_the_crate_reads"]:::tested
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
```

### Inventory::add — src/bin/inventory.rs:82

```mermaid
flowchart TD
  start(["add(path, tensor)"]) --> g{"group_of ok?<br/>inventory.rs:83"}
  g -- "no group" --> p["panics: path: tensor NAME is in no group<br/>no test"]:::gap
  g -- yes --> sum["numbers and bytes added to the group and to the total<br/>no test: checked at v1 close"]:::gap
  sum --> row{"layer_of?<br/>inventory.rs:95"}
  row -- "None" --> out["row 40, outside<br/>no test of the row, test of layer_of"]:::gap
  row -- "0 to 39" --> r["row N"]:::gap
  row -- "40" --> bad40["! lands in the outside row without a word:<br/>the index check cannot see it<br/>no test"]:::bug
  row -- "41 or more" --> bad41["! panics: index out of bounds, the len is 41<br/>no test"]:::bug
  r --> part{"part_of?<br/>inventory.rs:99"}
  out --> part
  bad40 --> part
  part -- "Mixer, Experts, Other" --> add["bytes added to that column of the row<br/>no test: checked at v1 close"]:::gap
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef bug fill:#fdecea,stroke:#c62828,color:#b71c1c
```

The model has layers 0 to 39 (`num_hidden_layers` 40), so the two bug leaves do not happen with its files.

### group_of — src/bin/inventory.rs:233

```mermaid
flowchart TD
  start(["group_of(name)"]) --> r1{".ple. and ngram_embedding. ?"}
  r1 -- yes --> g1["n-gram table<br/>test: group_of_takes_the_first_rule_that_matches"]:::tested
  r1 -- no --> r2{".ple. ?"}
  r2 -- yes --> g2["n-gram parts<br/>test: group_of_takes_the_first_rule_that_matches"]:::tested
  r2 -- no --> r3{"mtp. ?"}
  r3 -- yes --> g3["MTP<br/>test: group_of_takes_the_first_rule_that_matches"]:::tested
  r3 -- no --> r4{"model.visual. ?"}
  r4 -- yes --> g4["vision<br/>test: group_of_takes_the_first_rule_that_matches"]:::tested
  r4 -- no --> r5{".mlp.experts. ?"}
  r5 -- yes --> g5["experts<br/>test: group_of_takes_the_first_rule_that_matches"]:::tested
  r5 -- no --> r6{".mlp.gate. or .mlp.shared_expert ?"}
  r6 -- yes --> g6["shared+router<br/>test: group_of_takes_the_first_rule_that_matches"]:::tested
  r6 -- no --> r7{".linear_attn. ?"}
  r7 -- yes --> g7["DeltaNet<br/>test: group_of_takes_the_first_rule_that_matches"]:::tested
  r7 -- no --> r8{".self_attn. ?"}
  r8 -- yes --> g8["attention<br/>test: group_of_takes_the_first_rule_that_matches"]:::tested
  r8 -- no --> r9{"hyper_connection ?"}
  r9 -- yes --> g9["hyper-conn<br/>test: group_of_takes_the_first_rule_that_matches"]:::tested
  r9 -- no --> r10{"embed_tokens or lm_head ?"}
  r10 -- yes --> g10["embeddings<br/>test: group_of_takes_the_first_rule_that_matches"]:::tested
  r10 -- no --> none["None, such as model.norm.weight<br/>test: group_of_takes_the_first_rule_that_matches"]:::tested
  classDef tested fill:#e6f4ea,stroke:#1e7e34
```

### layer_of — src/bin/inventory.rs:267, part_of — :283

```mermaid
flowchart TD
  start(["layer_of(name)"]) --> pre{"starts with model.language_model.layers. ?<br/>inventory.rs:268"}
  pre -- no --> n1["None: embed_tokens, mtp.layers.0<br/>test: layer_and_part_come_from_the_name"]:::tested
  pre -- yes --> dot{"a dot after the number?<br/>inventory.rs:272"}
  dot -- no --> n2["None<br/>no test"]:::gap
  dot -- yes --> num{"the text before it is a number?<br/>inventory.rs:276"}
  num -- no --> n3["None<br/>no test"]:::gap
  num -- yes --> some["Some(N): 1, 3, 7, 12, 39<br/>test: layer_and_part_come_from_the_name"]:::tested
  pstart(["part_of(name)"]) --> p1{".linear_attn. or .self_attn. ?"}
  p1 -- yes --> mixer["Mixer<br/>test: layer_and_part_come_from_the_name"]:::tested
  p1 -- no --> p2{".mlp.experts. ?"}
  p2 -- yes --> experts["Experts<br/>test: layer_and_part_come_from_the_name"]:::tested
  p2 -- no --> other["Other<br/>test: layer_and_part_come_from_the_name"]:::tested
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
```

### check_against_index — src/bin/inventory.rs:293

```mermaid
flowchart TD
  start(["check_against_index(found, index_tensors, index_bytes)"]) --> eq{"tensors equal and bytes equal?<br/>inventory.rs:298"}
  eq -- yes --> ok["Ok: matches the index: 1466 tensors, 113646523896 bytes<br/>test: check_against_index_refuses_other_totals"]:::tested
  eq -- "1465 tensors" --> e1["Err with both pairs<br/>test: check_against_index_refuses_other_totals"]:::tested
  eq -- "113646523895 bytes" --> e2["Err with both pairs<br/>test: check_against_index_refuses_other_totals"]:::tested
  classDef tested fill:#e6f4ea,stroke:#1e7e34
```

### read_index — src/bin/inventory.rs:139

```mermaid
flowchart TD
  start(["read_index()"]) --> rd{"the file reads?<br/>inventory.rs:141"}
  rd -- no --> p1["panics: path: OS error<br/>no test"]:::gap
  rd -- yes --> js{"valid JSON?<br/>inventory.rs:145"}
  js -- no --> p2["panics: path: parser error<br/>no test"]:::gap
  js -- yes --> wm{"weight_map an object?<br/>inventory.rs:149"}
  wm -- no --> p3["panics: weight_map is not an object<br/>no test"]:::gap
  wm -- yes --> ts{"metadata.total_size a number?<br/>the file writes it as a float, 113646523896.0<br/>inventory.rs:153"}
  ts -- no --> p4["panics: metadata.total_size is not a number<br/>no test"]:::gap
  ts -- yes --> ok["(count of weight_map, total_size as u64)<br/>no test: checked at v1 close by the verdict"]:::gap
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
```

### kind_of — src/bin/quantize.rs:63, planned — :74

```mermaid
flowchart TD
  kstart(["kind_of(name)"]) --> k1{"starts model.language_model.layers. or mtp.layers.,<br/>and holds .mlp.experts.?<br/>quantize.rs:64-65"}
  k1 -- yes --> kexp["Experts, the two of mtp.layers.0 too — v17<br/>test: kind_of_follows_the_tensor_name"]:::tested
  k1 -- no --> k2{"holds .ple. and ngram_embedding.?<br/>quantize.rs:68"}
  k2 -- yes --> kng["Ngram<br/>test: kind_of_follows_the_tensor_name"]:::tested
  k2 -- no --> kcopy["Copy: shared_expert, ple.key_proj, mlp.gate, the 3 I64, the other 29 mtp. tensors and the rest<br/>test: kind_of_follows_the_tensor_name"]:::tested
  pstart(["planned(tensor)"]) --> p1{"kind, dtype and shape<br/>quantize.rs:76"}
  p1 -- "Experts, BF16, [E, O, I]" --> pe["NAME U8 [E, O, I/2] · .block_scales F8_E4M3 [E, O, I/16] · .tensor_scales F32 [E]<br/>test: a_converted_file_reads_back_the_same"]:::tested
  pe -.-> pbad["! I not a multiple of 16: I ÷ 16 rounds down, converted writes a scale for each started block,<br/>the header and the data disagree, no word<br/>no test: this model's I is 2,048 or 512"]:::bug
  p1 -- "Ngram, BF16, [R, C]" --> pn["NAME F8_E4M3 [R, C] · .row_scales F32 [R]<br/>test: a_converted_file_reads_back_the_same"]:::tested
  p1 -- "Experts or Ngram, any other dtype or dims" --> pstop["panics: tensor NAME: needs BF16 with 3 dims (2 for n-gram)<br/>test: an_expert_that_is_not_bf16_with_3_dims_stops_the_run<br/>test: an_ngram_that_is_not_bf16_with_2_dims_stops_the_run<br/>both rows use F32 with the right dims; wrong dims take the same arm"]:::tested
  p1 -- "Copy, any dtype and shape" --> pc["one tensor: the same name, dtype and shape<br/>test: a_converted_file_reads_back_the_same"]:::tested
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef bug fill:#fdecea,stroke:#c62828,color:#b71c1c
```

### converted — src/bin/quantize.rs:100, convert_experts — :108, quantize_expert — :126, convert_ngram — :142

```mermaid
flowchart TD
  cstart(["converted(tensor, bytes)"]) --> c1{"kind_of(name)<br/>quantize.rs:101"}
  c1 -- Copy --> cc["one buffer: the bytes, copied once<br/>test: a_converted_file_reads_back_the_same (shared_expert byte for byte)"]:::tested
  c1 -- Experts --> ce{"E is 0?<br/>quantize.rs:109"}
  ce -- yes --> e0["panics: attempt to divide by zero<br/>no test: planned accepts [0, O, I]; this model has none"]:::gap
  ce -- no --> qe["quantize_expert for each expert: par_chunks of bytes ÷ E, on any core<br/>quantize.rs:111"]
  qe --> ts{"tensor scale = largest |value| ÷ 2688:<br/>above 0 and finite?<br/>quantize.rs:129"}
  ts -- "0: an all-zero expert" --> st1["panics: expert E of NAME has the tensor scale 0<br/>test: an_expert_with_no_tensor_scale_stops_the_run"]:::tested
  ts -- "inf: an infinite weight" --> st2["panics: expert E of NAME has the tensor scale inf<br/>test: an_expert_with_an_infinite_weight_stops_the_run"]:::tested
  ts -- "a NaN weight, the others finite" --> nan["f32::max ignores the NaN, the scale stays finite,<br/>the NaN is written as code 7 (+6), no word<br/>no test"]:::gap
  ts -- yes --> qn["quantize_nvfp4(values, 16, scale): codes and block scales<br/>quantize.rs:133<br/>test: experts_are_quantized_one_expert_at_a_time"]:::tested
  qn --> join["codes, block scales and tensor scales of all experts, joined in expert order<br/>test: experts_are_quantized_one_expert_at_a_time"]:::tested
  c1 -- Ngram --> cn{"C is 0?<br/>quantize.rs:145"}
  cn -- yes --> n0["panics: chunk size must be non-zero<br/>no test: this model has none"]:::gap
  cn -- no --> nq["jobs of 1,024 rows: bf16_bytes_to_f32, then quantize_fp8_rows<br/>quantize.rs:146<br/>test: ngram_rows_keep_their_order_across_jobs"]:::tested
  nq --> nj["bytes and row scales joined in job order: 2,049 rows, row 1,500 all zero:<br/>00 00 and scale 0.0 there, 7E F6 and 1.0 in the others<br/>test: ngram_rows_keep_their_order_across_jobs"]:::tested
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
```

### convert_file — src/bin/quantize.rs:159, totals_of — :203

```mermaid
flowchart TD
  start(["convert_file(name, source_dir, output_dir)"]) --> open{"WeightFile::open(the original) ok?<br/>quantize.rs:162"}
  open -- no --> s1["panics: open the original file, path and reason<br/>no test here: the refusals are WeightFile::open's own, tested in weights.rs"]:::gap
  open -- yes --> plan["planned for every tensor, in the reader's order, then header_bytes<br/>quantize.rs:164-167"]
  plan --> pstop["a planned stop (not BF16 with 3 or 2 dims) ends the run before anything is written<br/>test: an_expert_that_is_not_bf16_with_3_dims_stops_the_run"]:::tested
  plan --> size{"fs::metadata(output): its size<br/>quantize.rs:169"}
  size -- "cannot be read, not NotFound" --> s2["panics: path: cannot read the size<br/>no test"]:::gap
  size -- "exactly header + data" --> have["prints have NAME and returns: the file is not read<br/>test: an_output_of_the_planned_size_is_kept_and_any_other_is_written_over<br/>(one data byte changed, same size: kept)"]:::tested
  size -- "NotFound, shorter or longer" --> write["File::create (empties it), the header, then each tensor's buffers in order<br/>quantize.rs:178<br/>test: an_output_of_the_planned_size_is_kept_and_any_other_is_written_over (one byte short, one byte long: whole again)"]:::tested
  write --> io{"a read or a write fails?"}
  io -- yes --> s3["panics: write the header, write the tensor's data, or read the tensor's bytes<br/>no test: a disk that fails"]:::gap
  io -- no --> back["totals_of reads the file back; prints wrote NAME: T tensors, B bytes<br/>test: a_converted_file_reads_back_the_same"]:::tested
  tstart(["totals_of(output_path)"]) --> t1["WeightFile::open, then each tensor counted, its end − start added<br/>test: a_converted_file_reads_back_the_same (10 tensors, 144 bytes)"]:::tested
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
```

A killed run leaves a shorter file, which the next run takes through the last arm of the size check. A same-size file with other bytes is kept: that is the resume's only mark.

### run_layers — src/cpu/model.rs:78, run_layers_fed — :90, check_context_limit — :110

The CPU model is the answer key's mirror and runs only in `check_model` without `gpu` and in the tests: `generate`, `profile` and `serve` use the GPU model (`docs/agent/tree/gpu-model.md`). The GPU model shares `embedding_streams` (model.rs:122) with it.

```mermaid
flowchart TD
  a(["run_layers(model, state, token)"]) --> cl{"check_context_limit:<br/>state.position below 2048?<br/>model.rs:110"}
  b(["run_layers_fed(model, state, token, key_layers)"]) --> cl
  cl -- "2048 or more" --> stop["panics: the context holds 2048 tokens<br/>test: the_2049th_token_stops_the_model<br/>(position 2047 runs, the next token stops)"]:::tested
  cl -- "a stop one token early (at 2047)" --> early["x passes the same test: the panic comes from the first run instead of the second,<br/>the message is the same<br/>no test"]:::gap
  cl -- below --> emb["embedding_streams: the token's row of the table,<br/>repeated hc_count (4) times<br/>model.rs:122"]
  emb --> tid{"the token id inside the table?<br/>model.rs:125-126"}
  tid -- "at or above the vocabulary" --> oob["panics: a slice range message<br/>no test: ids come from the tokenizer"]:::gap
  tid -- yes --> each{"for each of the 40 layers<br/>model.rs:82, :99"}
  each -- "run_layers" --> own["the input is the last layer's output, layer 0 the embedding<br/>test: tiny_model_matches_the_answer_key_layer_by_layer"]:::tested
  each -- "run_layers_fed" --> fedin["layer 0 the embedding, layer n the key's layer n − 1<br/>model.rs:100-103<br/>test: a_layer_runs_on_the_input_it_is_fed<br/>(own outputs give the same; zeros change layer 1 and not layer 0)"]:::tested
  fedin -.-> short["key_layers shorter than the layers: an index out of range<br/>no test: check_model gives 40"]:::gap
  own --> rl["run_layer"]
  fedin --> rl
  rl --> done["position + 1, every layer's output returned<br/>model.rs:86, :106"]
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
```

### run_layer — src/cpu/model.rs:130, with_ple — :152

```mermaid
flowchart TD
  start(["run_layer(model, layer, streams, token)"]) --> ple{"with_ple: has this layer a PLE state?<br/>the real model: layer 1, the tiny one: layer 0<br/>model.rs:153"}
  ple -- no --> same["the input is the streams as they are<br/>model.rs:155<br/>test: tiny_model_matches_the_answer_key_layer_by_layer"]:::tested
  ple -- yes --> add["the input is the streams plus the ple block's numbers<br/>test: tiny_model_matches_the_answer_key_layer_by_layer, ple_matches_the_answer_key"]:::tested
  same --> h1["hyper_mix, attn_hyper_connection<br/>model.rs:135"]
  add --> h1
  h1 --> kind{"the layer's memory<br/>model.rs:136"}
  kind -- DeltaNet --> dn["delta_net on the mixed input<br/>test: delta_net_matches_the_answer_key"]:::tested
  kind -- Attention --> at["attention on the mixed input<br/>test: attention_matches_the_answer_key"]:::tested
  dn --> i1["hyper_inject: each stream plus its weight times the block<br/>model.rs:140"]
  at --> i1
  i1 --> h2["hyper_mix, mlp_hyper_connection<br/>model.rs:141"]
  h2 --> mo["moe on the mixed input<br/>model.rs:148<br/>test: moe_matches_the_answer_key"]:::tested
  mo --> i2["hyper_inject again: the layer's output<br/>model.rs:149<br/>test: tiny_model_matches_the_answer_key_layer_by_layer (2 layers, 12 tokens)<br/>real: check_model original, all 40 layers at 93 positions"]:::tested
  classDef tested fill:#e6f4ea,stroke:#1e7e34
```

### delta_net — src/cpu/deltanet.rs:34

```mermaid
flowchart TD
  start(["delta_net(config, weights, layer, state, x)"]) --> qkv["in_proj_qkv: the query, key and value rows for this token<br/>deltanet.rs:41"]
  qkv --> cv["causal_conv_silu: each channel's last 3 inputs and this one,<br/>times the channel's 4 taps, then silu; the history moves on by one<br/>deltanet.rs:68"]
  cv --> b["beta = sigmoid(in_proj_b)"]
  b --> a["decay_factors: exp(−exp(A_log) × softplus(in_proj_a + dt_bias))<br/>deltanet.rs:90"]
  a --> sp{"softplus: the value over 20?<br/>deltanet.rs:102"}
  sp -- yes --> spx["the value itself<br/>no test of its own (the GPU's twin has one)"]:::gap
  sp -- no --> spl["ln(1 + e^x)"]
  spx --> hs["head_steps: the query and key of each key head normalized,<br/>each value head paired with key head = head ÷ (value heads ÷ key heads)<br/>deltanet.rs:109"]
  spl --> hs
  hs --> st["step_head for each value head:<br/>the memory times the decay, what it remembers of the key,<br/>the difference to the value times beta added back,<br/>the output read with the query<br/>deltanet.rs:148"]
  st --> gn["gated_norm: each head's output rms-normed, times the norm weight,<br/>times sigmoid of in_proj_z<br/>deltanet.rs:173"]
  gn --> op["out_proj: the block's output"]
  op --> t["test: delta_net_matches_the_answer_key<br/>(layer 0 of the tiny key, 12 positions in a row, the state carried)"]:::tested
  qkv -.-> w["a weight that is missing or not BF16 stops in bf16_weight<br/>no test"]:::gap
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
```

### attention — src/cpu/attention.rs:11

```mermaid
flowchart TD
  start(["attention(config, weights, layer, state, x)"]) --> pos["position = the number of keys kept so far<br/>attention.rs:18"]
  pos --> q["q_proj: for each head the query and its gate, side by side;<br/>split_query_gate cuts them apart<br/>attention.rs:44"]
  q --> qn["q_norm: rms of each head with the one weight of the layer<br/>norm_heads, attention.rs:55"]
  qn --> rot["rotary: the sine and cosine of each pair for this position, once,<br/>rotate_head: the first rotary_dims numbers of each head turned with them<br/>attention.rs:61, :76"]
  rot --> k["k_proj, k_norm, rotary: this token's key; v_proj: its value"]
  k --> push["the key and the value are added to the cache"]
  push --> att["attend: for each query head, the scores against every cached key,<br/>the key head = head ÷ (heads ÷ key heads)<br/>attention.rs:88, attention_scores :106"]
  att --> sm["softmax with the largest score taken off<br/>attention.rs:121"]
  sm --> mix["mix_values: the values added up by their probabilities<br/>attention.rs:128"]
  mix --> g["times sigmoid of the gate"]
  g --> o["o_proj: the block's output"]
  o --> t["test: attention_matches_the_answer_key<br/>(layer 1 of the tiny key, 12 positions in a row, the cache grows to 12)"]:::tested
  push -.-> idx["indexed_attention runs as full attention: there is no indexer;<br/>the budget of the indexer equals the 2,048-token context<br/>no test: a decision of v4"]:::gap
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
```

### route — src/cpu/router.rs:5, pick_experts — :11

`pick_experts` is also the GPU model's pick when the experts are BF16 (the original files, `check_model original gpu`, `src/gpu/model.rs:1366`); with 4-bit experts the card picks with its own kernel (`docs/agent/tree/gpu.md`).

```mermaid
flowchart TD
  start(["route(config, weights, layer, x)"]) --> lg["gate: one score for each of the 256 experts<br/>router.rs:7"]
  lg --> pk(["pick_experts(config, logits)<br/>router.rs:8"])
  pk --> srt["sorted from the largest, total_cmp, a stable sort: equal scores keep the lower expert first;<br/>the first 8 kept<br/>router.rs:13-14"]
  srt --> sm["softmax over the 8 kept, the largest taken off first<br/>router.rs:15-28"]
  sm --> out["8 pairs: expert number, weight<br/>test: route_matches_the_answer_key<br/>(tiny: 2 of 8, both layers, 12 positions: the same numbers and weights within 0.1%)<br/>test: pick_experts_takes_the_largest_per_token_and_softmaxes_them<br/>(a tie of three 1.0 keeps experts 1 and 2, 0.5 each)"]:::tested
  srt -.-> tie["x two scores 4.3e-6 apart across the 8th place: our sum order and the key's differ,<br/>the other expert wins, and the layer's output is off by 2.5e-2<br/>(prompt 1, position 16, layer 25: experts 104 and 192)<br/>no test: a property of float sums, so check_model original feeds the key's layers"]:::gap
  srt -.-> nan["a NaN score: total_cmp puts a positive NaN first, so it is kept and the softmax gives NaN<br/>no test: the gate's output is finite"]:::gap
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
```

### moe — src/cpu/expert.rs:14, expert — :26, expert_matvec — :66, bf16_expert_matvec — :74, nvfp4_expert_matvec — :84

The CPU model's experts are read from the mapped files on every call; the GPU model places them once at open (`docs/agent/tree/gpu.md`).

```mermaid
flowchart TD
  start(["moe(config, weights, layer, x)"]) --> rt["route: 8 experts with their weights<br/>expert.rs:16"]
  rt --> each{"for each of the 8"}
  each --> ex["expert: gate_up_proj matvec, swiglu of the two halves, down_proj matvec<br/>expert.rs:26"]
  ex --> dt{"expert_matvec: the dtype of the experts tensor<br/>expert.rs:67"}
  dt -- BF16 --> bfc["bf16_expert_matvec: the expert's slice, number × rows × cols × 2 bytes in, matvec_bf16 on it<br/>expert.rs:74<br/>test: moe_matches_the_answer_key (tiny)<br/>real: check_model original"]:::tested
  dt -- U8 --> nvc["nvfp4_expert_matvec: one rayon job for each row of the expert, the sum over its blocks of 16 of<br/>from_fp4(code) × from_fp8(block scale) × the expert's tensor scale × x<br/>expert.rs:84<br/>test: nvfp4_matvec_equals_the_dequantized_dot_product<br/>real: check_model ours, last at v4 close"]:::tested
  dt -- other --> bad["panics: NAME is F32, want BF16 or U8<br/>expert.rs:70<br/>no test"]:::gap
  nvc -.-> nb["a scale tensor that is missing stops in tensor_bytes (expert.rs:128);<br/>an expert number past the tensor scales panics at expert.rs:92<br/>no test; the dtype of the scale tensors is not read"]:::gap
  nvc -.-> xl["x with other than cols numbers: a shorter x leaves the rest of each row out,<br/>a longer one stops with an index error<br/>no test: the callers' shapes agree"]:::gap
  bfc --> add["added to the output times its weight<br/>expert.rs:18"]
  nvc --> add
  add --> each
  each -- "after the 8th" --> sh["shared_expert: gate_proj, up_proj, swiglu, down_proj through weight_matvec<br/>times sigmoid of shared_expert_gate<br/>expert.rs:20-22"]
  sh --> done["the block's output<br/>test: moe_matches_the_answer_key"]:::tested
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
```

### hyper_mix — src/cpu/hyper.rs:13, hyper_inject — :36, final_mix — :46

`FINAL_MIXER` (hyper.rs:5), the final mixer's name, is also read by the GPU model.

```mermaid
flowchart TD
  hm(["hyper_mix(config, weights, layer, name, x)"]) --> nm["normed_streams: rms of each of the 4 streams, the hc_norm weight<br/>hyper.rs:51"]
  nm --> mi["mixed_input: input_mix_weight_down, silu of (value ÷ 4),<br/>input_mix_weight_up, sigmoid:<br/>a gate for each stream and number; mixed = Σ gate × stream ÷ 4<br/>hyper.rs:56"]
  nm --> ij["inject = 2 × sigmoid(block_inject_weight ÷ 4): one weight for each stream"]
  mi --> r1["mixed, inject<br/>test: hyper_connections_match_the_answer_key<br/>(both hyper-connections of both tiny layers, 12 positions)"]:::tested
  ij --> r1
  hi(["hyper_inject(config, x, block_out, inject)"]) --> hv["each stream plus its inject weight times the block<br/>test: hyper_connections_match_the_answer_key"]:::tested
  fm(["final_mix(config, weights, x)"]) --> nm2["normed_streams and mixed_input with the final mixer's tensors"]
  nm2 --> fv["one row of hidden numbers for lm_head<br/>test: hyper_connections_match_the_answer_key"]:::tested
  classDef tested fill:#e6f4ea,stroke:#1e7e34
```

### ple — src/cpu/ngram.rs:50, ple_embeddings — :31, ngram_embeddings — :91, shifted_token — :112, ngram_row — :170

`ple_embeddings` and `new_recent_ids` (ngram.rs:27) are also the GPU model's: the card gets the n-gram rows from the host (`docs/agent/tree/gpu-model.md`).

```mermaid
flowchart TD
  start(["ple(config, weights, layer, state, x, token)"]) --> hist["ple_embeddings: this token pushed onto the last 2 ids kept<br/>(eos ids at the start), the rows read, the oldest id dropped<br/>ngram.rs:31"]
  hist --> sh["shifted_token for shift 0, 1, 2 (the n-gram size is 3):<br/>shift 0 is the token; a shifted one is the id that far back,<br/>or eos when an eos sits between it and now<br/>ngram.rs:112"]
  sh --> ids["row_ids: for 2-grams and 3-grams a hash:<br/>the first id × its multiplier, xor the later ones;<br/>rem_euclid of the head's vocabulary size, plus the head's offset<br/>ngram.rs:149"]
  ids --> neg{"the row id fits a usize?<br/>ngram.rs:105"}
  neg -- "no: a negative offset in the key" --> np["panics: an n-gram row id is never negative<br/>no test: the offsets are positive"]:::gap
  neg -- yes --> row{"ngram_row: the shard of the row = row ÷ rows in shard 0<br/>ngram.rs:170"}
  row -- BF16 --> r1["the row as it is<br/>test: ple_matches_the_answer_key (the tiny table is BF16)"]:::tested
  row -- F8E4M3 --> r2["the byte times the row's scale<br/>test: fp8_ngram_rows_are_the_byte_times_the_row_scale"]:::tested
  row -- "a shard or its row scales missing" --> r4["panics: the key holds every n-gram shard,<br/>or an FP8 n-gram shard has its row scales<br/>no test"]:::gap
  row -- other --> r3["panics: NAME is F32, want BF16 or F8_E4M3<br/>ngram.rs:202<br/>no test"]:::gap
  r1 --> kv["key_proj and value_proj of the rows, the three rms norms,<br/>gated_value: sigmoid of signed root of (key · query ÷ √hidden) for each stream<br/>ngram.rs:216"]
  r2 --> kv
  kv --> sr{"signed_root: the gate is 0?<br/>sign, ngram.rs:240"}
  sr -- "above 0, below 0" --> s1["the sign times the root of |gate|, at least 1e-6 (GATE_FLOOR)<br/>ngram.rs:235<br/>test: ple_matches_the_answer_key"]:::tested
  sr -- "exactly 0" --> s2["0: the sign of 0 is 0<br/>no test: the tiny key never gives exactly 0"]:::gap
  s1 --> cv["dilated_conv_silu: the taps at distance 3 back, silu, added to the gated value<br/>ngram.rs:250"]
  s2 --> cv
  cv --> o["the PLE block's output, 4 streams<br/>test: ple_matches_the_answer_key (layer 0 of the tiny key, 12 positions)"]:::tested
  sh -.-> sf["x the early return for shift 0 is not needed: history[now − 0] is the same id<br/>no test of the line: a leftover the reviewer noticed"]:::gap
  ids -.-> big["a hash that wraps around 64 bits, a negative one: wrapping_mul and rem_euclid<br/>no test: tiny ids are small; the real runs use them"]:::gap
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
```

### matvec_bf16 — src/cpu/math.rs:7, weight_matvec — :37, bf16_weight — :22

The CPU model's every BF16 multiply. The GPU model multiplies on the card (`docs/agent/tree/gpu.md`) and never calls these.

```mermaid
flowchart TD
  wm(["weight_matvec(weights, name, x)"]) --> bw{"bf16_weight: the tensor is in the files and is BF16?<br/>math.rs:22"}
  bw -- "no tensor of that name" --> e1["panics: the model reads only weights that its files hold<br/>math.rs:25<br/>no test"]:::gap
  bw -- "another dtype" --> e2["panics: NAME is F32, want BF16<br/>math.rs:26-30<br/>no test"]:::gap
  bw -- yes --> mv["matvec_bf16(bytes, rows, cols, x)<br/>math.rs:39"]
  mv --> par["one rayon job for each row, 12 cores:<br/>the sum over x in column order, in f32<br/>math.rs:7-19<br/>test: matvec_bf16_adds_each_row_times_x (2 rows, 3 columns: 321 and 654)"]:::tested
  par -.-> cores["that the 12 cores run and that the order of a row's sum is kept:<br/>into_par_iter changed to into_iter passes every test<br/>no test: ps showed 271 and 334 percent in the v4 runs"]:::gap
  par -.-> shape["x with other than cols numbers: a shorter x leaves the rest out of the sum,<br/>a longer one reads into the next row, and the last row stops with an index error<br/>no test: the callers' shapes agree"]:::gap
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
```

### rms_norm — src/cpu/math.rs:47

```mermaid
flowchart TD
  start(["rms_norm(x, weight, group, eps)"]) --> g["for each group of x and the same group of the weight (zip)<br/>math.rs:49"]
  g --> v["each value × 1 ÷ √(mean square of the group + eps) × (1 + weight)<br/>test: rms_norm_scales_each_group_by_its_own_size_and_one_plus_weight<br/>(2 groups of 2: 1, 2, 3, 4)"]:::tested
  g -.-> sh["x a weight shorter than x: the rest of x is left out without a word<br/>no test: every caller gives weight ≥ x"]:::gap
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
```

### check — src/cpu/check.rs:11

```mermaid
flowchart TD
  start(["check(name, want, got)"]) --> len{"the same count?<br/>check.rs:12"}
  len -- no --> e1["Err: NAME: got N values, want M<br/>test: check_names_the_first_value_more_than_a_thousandth_off"]:::tested
  len -- yes --> big["allowed = 0.001 × the largest |want|, in f32<br/>check.rs:23"]
  big --> each{"the first i with |want − got| over allowed, or NaN<br/>check.rs:26"}
  each -- "found" --> e2["Err: NAME: y[i] = got, want want<br/>test: check_names_the_first_value_more_than_a_thousandth_off<br/>(1026 against 1024, 502 against 500, NaN)"]:::tested
  each -- "none" --> ok["Ok<br/>test: the same test (1000 / 500.5, 1025 against 1024, all zeros)"]:::tested
  each -. "a value exactly on the limit" .-> on["passes by the code; no row sits on it:<br/>f32 holds 0.001 and 10.01 inexactly<br/>no test"]:::gap
  each -. "NaN in want" .-> wn["largest ignores it, then the NaN error refuses it<br/>no test"]:::gap
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
```

The bench has its own `check` (above) that divides the error by the largest value: two homes for one 0.1% rule, left open.

### top_match_and_mean_kl — src/cpu/check.rs:59, top_index — :73

`top_index` is also the GPU model's and the answer loop's pick of the highest score (`argmax` in `src/answer.rs`).

```mermaid
flowchart TD
  start(["top_match_and_mean_kl(want, got)"]) --> n{"the same number of rows?<br/>check.rs:60"}
  n -- no --> e1["panics: one row of scores for each position<br/>no test"]:::gap
  n -- yes --> each["for each position: is the top index the same?<br/>the KL of the key's softmax over ours, in f64"]
  each --> out["(matches ÷ positions, mean KL)<br/>test: top_match_and_mean_kl_counts_agreeing_tops_and_averages_the_divergence<br/>(equal rows: 1 and 0; 3 scores 0, 0, 2 against 0, 0, 0: 0 and 0.4330; 2 rows: 0.5 and 0.2311)<br/>real: check_model ours gpu, 84.9% of 93 positions, 0.1772"]:::tested
  each -. "no rows" .-> z["0 ÷ 0 is NaN<br/>no test: check_model always has 93"]:::gap
  each -. "a tie for the top" .-> tie["the lowest index wins in both: top_index keeps the first (a strict #gt;)<br/>check.rs:76<br/>test: argmax_takes_the_first_highest_score (answer's argmax calls top_index)"]:::tested
  each -. "a NaN score" .-> tn["top_index never moves to or past a NaN unless it is first:<br/>a NaN at index 0 stays the top<br/>no test"]:::gap
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
```

### Config::from_json — src/cpu/config.rs:39

```mermaid
flowchart TD
  start(["from_json(text)"]) --> js{"the text is JSON?"}
  js -- no --> e1["Err: config.json is not JSON: reason<br/>no test"]:::gap
  js -- yes --> tc{"a text_config object, and a rope_parameters object in it?"}
  tc -- no --> e2["Err: config.json has no text_config object, or the missing-value message for rope_parameters<br/>no test"]:::gap
  tc -- yes --> each{"the 22 values: whole, decimal, layer_types, ple_layer_ids ...<br/>each present and of the right kind?"}
  each -- "one is not" --> e3["Err: config.json: text_config.KEY is missing or has a wrong value<br/>no test"]:::gap
  each -- yes --> ok["Ok(Config): linear_attention is DeltaNet, full_attention and indexed_attention are attention,<br/>ple_layer_ids minus 1, rotary_dims = head_dim × partial_rotary_factor<br/>test: config_reads_the_real_and_the_tiny_numbers<br/>(real: 2,048, 40 layers, layer 3 attention, 30 DeltaNet, 64, 10,000,000, [1]; tiny: 64, 2 layers, [0])"]:::tested
  each -. "a ple_layer_id of 0" .-> z["Err: the missing-value message for ple_layer_ids<br/>no test"]:::gap
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
```

### WeightSet::open_dir — src/weights.rs:206, tensor — :235, bytes — :242, tensors — :249, forget — :273, WeightFile::forget — :181

```mermaid
flowchart TD
  start(["open_dir(dir)"]) --> cj{"dir/config.json can be read?<br/>weights.rs:208"}
  cj -- no --> e1["Err: DIR/config.json: reason<br/>no test: probed by the reviewer on a missing folder"]:::gap
  cj -- yes --> ls{"the folder can be listed?<br/>safetensors_paths, weights.rs:284"}
  ls -- no --> e2["Err: DIR: cannot list: reason<br/>no test"]:::gap
  ls -- yes --> each{"WeightFile::open of each .safetensors file, in name order<br/>weights.rs:218"}
  each -- "one is refused" --> e3["Err: DIR: PATH: reason<br/>no test: the refusals are WeightFile::open's own"]:::gap
  each -- "ok" --> mp["location_of: every tensor name to (the file's number, the tensor's number in it)<br/>the same name in two files: the later file wins, no word<br/>weights.rs:223-224<br/>no test"]:::gap
  mp --> ok["Ok(WeightSet)<br/>test: weight_set_finds_each_tensor_in_its_file_and_refuses_an_unknown_name<br/>(2 files; tensor and bytes of each; an unknown name: no tensor named nope)"]:::tested
  tb(["tensor(name), bytes(name)"]) --> kn{"the name is in location_of?<br/>weights.rs:236, :243"}
  kn -- no --> e4["Err: no tensor named NAME<br/>test: weight_set_finds_each_tensor_in_its_file_and_refuses_an_unknown_name"]:::tested
  kn -- yes --> found["the tensor, or its bytes from its file: one lookup in the map<br/>test: the same test"]:::tested
  ts(["tensors()"]) --> all["every tensor of every file, in file order<br/>weights.rs:249<br/>no test of its own: the GPU card and model list their weights with it"]:::gap
  fo(["WeightSet::forget"]) --> ff{"WeightFile::forget of each file<br/>weights.rs:274, :181"}
  ff --> ad{"madvise DontNeed on the map ok?<br/>weights.rs:182"}
  ad -- no --> f1["Err: PATH: cannot unmap the pages: reason<br/>no test"]:::gap
  ad -- yes --> op{"the file opens again?<br/>weights.rs:186"}
  op -- no --> f2["Err: PATH: cannot open: reason<br/>no test"]:::gap
  op -- yes --> fa{"posix_fadvise DONTNEED returns 0?<br/>weights.rs:190-195"}
  fa -- no --> f3["Err: PATH: posix_fadvise returned N<br/>no test"]:::gap
  fa -- yes --> fok["Ok: the file's pages leave buff/cache<br/>both calls are needed: the map's pages, then the file's cache<br/>test: forget_frees_the_page_cache_of_a_mapped_file<br/>(a 256 MiB sparse file: after one byte in every 4,096, its resident pages by mincore rise by 200 MB or more; after forget they fall by 200 MB or more)"]:::tested
  ff -- "the first Err ends the loop" --> stop["the later files are not forgotten<br/>weights.rs:275-277<br/>no test"]:::gap
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
```

The `forget` test counts the mapped file's own resident pages with `mincore` (`resident_megabytes`, `src/weights.rs:794`), not the machine's `Cached:` line, so another job's cache use does not move it; with `posix_fadvise` set to 0, or the `madvise` call removed, it fails at `src/weights.rs:902`.

Callers of `forget`: `check_model` after each position (`Model::forget`, `GpuModel::forget`) and the GPU card after each expert group it places (`src/gpu/mod.rs:2006`). `generate`, `profile` and `serve` do not call it after a token, so the pages of the embedding and the n-gram tables stay in `buff/cache` (`memory/decisions/no-forget-after-a-token.md`).

### WeightFile::advise_random — src/weights.rs:136, read_through — :152, WeightSet::advise_random — :259, WeightSet::read_through — :266

The GPU model calls both at open: `advise_random` on the embedding table, every n-gram shard and its row scales (`advise_random_reads`, `src/gpu/model.rs:2592`) and on the drafter's two codebooks (`src/gpu/dflash.rs:212`), then `read_through` on the same tables (`read_warm_tables`, `src/gpu/model.rs:2609`), so they start in the page cache without the read-ahead of a random read pulling megabytes around each row. — v10, v24

```mermaid
flowchart TD
  ar(["advise_random(name)"]) --> ak{"a tensor of that name?<br/>weights.rs:137"}
  ak -- no --> ae["Err: PATH: no tensor named NAME<br/>test: random_advice_stops_the_read_ahead_of_a_mapped_file (nope)"]:::tested
  ak -- yes --> am{"advise_range(Random) on the tensor's bytes ok?<br/>weights.rs:143-149"}
  am -- no --> ame["Err: PATH: cannot advise NAME: reason<br/>no test"]:::gap
  am -- yes --> aok["Ok: a read of one byte pulls 16 pages or fewer instead of the read-ahead<br/>test: random_advice_stops_the_read_ahead_of_a_mapped_file<br/>(32 MiB sparse: one byte pulls 256 pages or more before, 16 or fewer after)"]:::tested
  aok -.-> host["the test needs the host's read_ahead_kb at 1,024 or more to see 256 pages<br/>no test of the host"]:::gap
  rt(["read_through(name)"]) --> rk{"a tensor of that name?<br/>weights.rs:153"}
  rk -- no --> re["Err: PATH: no tensor named NAME<br/>test: reading_a_tensor_through_fills_its_cache_although_the_map_is_random (nope)"]:::tested
  rk -- yes --> rb{"bytes(name) ok: inside the file?<br/>weights.rs:158"}
  rb -- no --> rbe["Err: bytes's own reason<br/>no test of this arm"]:::gap
  rb -- yes --> ro{"the file opens and seeks to the tensor?<br/>weights.rs:162-169"}
  ro -- no --> roe["Err: PATH: cannot open, or cannot seek to NAME<br/>no test"]:::gap
  ro -- yes --> rl{"read_exact of each 8 MiB chunk ok?<br/>weights.rs:171-176"}
  rl -- no --> rle["Err: PATH: cannot read NAME: reason<br/>no test"]:::gap
  rl -- yes --> rok["Ok: every page of the tensor is in the cache, the map stays random<br/>test: reading_a_tensor_through_fills_its_cache_although_the_map_is_random<br/>(32 MiB sparse, after forget and advise_random: all its pages resident)"]:::tested
  ws(["WeightSet::advise_random, read_through"]) --> wk{"the name is in location_of?<br/>weights.rs:260, :267"}
  wk -- no --> wke["Err: no tensor named NAME<br/>no test of the WeightSet arm"]:::gap
  wk -- yes --> wf["the file's own call above"]
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
```

### chat_ids — src/chat.rs:68, turn — :96, assistant_turn — :105, outer_blanks_cut — :121, is_blank — :138, too_long — :31

```mermaid
flowchart TD
  start(["chat_ids(plain, messages)"]) --> sys["always first: im_start, system and a line break, Reasoning effort is set to off., im_end, a line break<br/>chat.rs:69-71<br/>test: a_conversation_gets_the_ids_of_the_models_own_encoder (every row)"]:::tested
  sys --> each{"each message, in order: its role?<br/>chat.rs:72-77"}
  each -- "System (system, developer)" --> ts["turn: im_start, system and a line break, each part encoded alone, im_end, a line break<br/>test: the rows system and user, system after user, control text"]:::tested
  each -- User --> tu["turn with user: the same shape<br/>test: the rows question, thai question, two turns, user parts, empty user, emoji and nul"]:::tested
  each -- Assistant --> ta["assistant_turn: im_start, assistant and a line break, think open, think close,<br/>the parts after outer_blanks_cut, im_end, a line break<br/>tests: the rows two turns, assistant blanks, assistant python blanks, assistant parts, assistant empty, control text"]:::tested
  ts --> enc
  tu --> enc
  ta --> enc{"encode: the plain tokenizer gives the ids of one part?<br/>chat.rs:142"}
  enc -- "no" --> pe["panics: the tokenizer cannot encode the text: reason<br/>no test: never seen"]:::gap
  enc -- yes --> plain["text such as im_start or im_end inside a part is plain characters, never a control id<br/>tests: text_that_looks_like_a_control_token_stays_plain, the row control text"]:::tested
  each -- "all messages done" --> last["the assistant opening: im_start, assistant and a line break, think open, think close<br/>chat.rs:80<br/>test: every row ends with it"]:::tested
  ta --> cut{"outer_blanks_cut: which blanks go?<br/>chat.rs:121"}
  cut -- "the first non-empty part" --> lead["loses its leading blanks; parts of blanks only before it become empty<br/>test: the row assistant parts ( Hel, lo )"]:::tested
  cut -- "the last non-empty part" --> trail["loses its trailing blanks<br/>test: the rows assistant blanks, assistant parts"]:::tested
  cut -- "no part, or every part blank" --> none["no text between the think tags<br/>test: the row assistant empty (no part); the reviewer's 24 more rows (blank first, last and all parts) equal the encoder, none kept as a test"]:::tested
  cut --> bl{"is_blank: Rust whitespace, or U+001C to U+001F?<br/>chat.rs:138"}
  bl -- "the four control characters" --> py["blank, as Python's str.strip has it<br/>test: the row assistant python blanks"]:::tested
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
```

```mermaid
flowchart TD
  start(["too_long(what, count)"]) --> c{"count under 2,048 (CONTEXT_LIMIT)?<br/>chat.rs:32"}
  c -- yes --> none["None<br/>test: a_question_or_conversation_of_2048_ids_or_more_is_too_long (2047)"]:::tested
  c -- no --> msg["Some: the WHAT is COUNT tokens, the limit is 2048<br/>test: the same test (the question at 2048, the conversation at 3000)"]:::tested
  classDef tested fill:#e6f4ea,stroke:#1e7e34
```

`real_prompt_ids` (chat.rs:149) reads the 3 prompts of the answer key from `/home/user/golden/real/prompts.json` for `check_model` and `record_expert_use`; its `expect`s are leaves of `check_model`'s graph. `load_tokenizers` (chat.rs:40) panics with the tokenizer file's path and the reason when the file cannot be read or parsed (leaves of `generate`'s graph).

### answer — src/answer.rs:220, Run::choose — :171, Run::choose_drafts — :202, leading_matches — :294, send_piece — :290, printable_text — :309, argmax — :305

`generate`, `profile`, `record_expert_use` and `serve` all answer through this one loop. The tests run it on `Replies`, an in-memory engine whose scores and guesses are given (in `src/answer.rs`'s tests), never on the GPU; the real model's proof is `scripts/speed-check.sh` (98% of the drafts accepted, the count answer equal to `/home/user/v16-count-before.txt`). The engine's calls go to the GPU model: `feed_round`, `feed`, `scores`, `draft_width`, `draft`, `check` and `keep` are drawn in `docs/agent/tree/gpu-model.md`.

```mermaid
flowchart TD
  start(["answer(full, ids, max_tokens, engine, on)"]) --> read["the question in rounds of up to 8 ids: feed_round, then on(Read{done, total})<br/>answer.rs:228-237<br/>test: read_reports_each_round_fed_out_of_the_total (0 ids: no round; 9: 8, 1; 35: 8, 8, 8, 8, 3)"]:::tested
  read --> rf{"on(Read) returned false?<br/>answer.rs:231"}
  rf -- yes --> n1["None at once, no more round is fed<br/>test: a_false_from_on_stops_the_run_at_once_with_no_answer"]:::tested
  rf -- no --> sc["scores = engine.scores() after the last round; fed = the number of ids<br/>answer.rs:238-239"]
  sc --> pick["token = argmax(scores): u32 of top_index, the lowest index on a tie<br/>answer.rs:249<br/>test: argmax_takes_the_first_highest_score"]:::tested
  pick --> ch(["Run::choose(token, fed): the graph below<br/>answer.rs:250"])
  ch -- Done --> fin
  ch -- Refused --> n2["None<br/>test: a_false_from_a_token_stops_the_run"]:::tested
  ch -- Go --> room{"width = draft_width(): 0, or fed + 1 + width above 2,048?<br/>answer.rs:255-256"}
  room -- "yes: no drafter (width 0)" --> one["feed(token), scores, fed += 1: one token a round<br/>answer.rs:257-260<br/>test: no_drafter_feeds_one_token_at_a_time"]:::tested
  room -- "yes: no room for the token and its block" --> one2["the same one-token step<br/>tests: no_guess_is_made_without_room_for_two (2,047 ids, width 1),<br/>no_draft_is_made_without_room_for_the_block (2,041 ids, width 7)"]:::tested
  one --> pick
  one2 --> pick
  room -- no --> dr["drafts = engine.draft(token): DFlash's block of 7, or MTP's 1 guess<br/>check([token] + drafts): one row of scores for each, in one round<br/>drafted += width<br/>answer.rs:262-266"]
  dr --> lm["kept = leading_matches: the drafts whose row before them picks them, up to the first miss<br/>answer.rs:267, :294<br/>tests: leading_matches_are_kept_and_the_rest_dropped, a_rejected_first_draft_keeps_one_token,<br/>a_rejected_guess_keeps_one_token, all_drafts_accepted_keep_the_whole_block, an_accepted_guess_is_chosen_and_keeps_two"]:::tested
  lm --> kp["keep(kept + 1): the token and the kept drafts stay in the caches; accepted += kept<br/>answer.rs:268-269"]
  kp --> cd(["choose_drafts: Run::choose for each kept draft with fed + 1 + index<br/>answer.rs:270, :202-217"])
  cd -- Done --> fin
  cd -- Refused --> n3["None<br/>tests: a_false_from_the_guess_events_stops_the_run,<br/>a_false_from_the_events_of_an_accepted_draft_stops_the_run"]:::tested
  cd -- Go --> nx["fed += kept + 1; scores = the row after the last kept one<br/>answer.rs:275-276"]
  nx --> pick
  nx -.-> rm["x rows.remove(kept) past the end: check gives one row more than the drafts, and kept is at most the drafts"]:::dead
  fin["decode the held ids once more; send_piece(the rest): what was held back<br/>answer.rs:278-279"] --> fr{"on(Piece) returned false?<br/>answer.rs:279"}
  fr -- yes --> n4["None<br/>no test: replacing the return None with a plain call passes every test (v7 review, low)"]:::gap
  fr -- no --> some["Some(Answer{finish, new_tokens, drafted, accepted})<br/>answer.rs:282<br/>tests: the stop and length rows below; drafts: speed-check prints 98% accepted"]:::tested
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef dead fill:#eee,stroke:#bbb,color:#888
```

```mermaid
flowchart TD
  start(["Run::choose(full, on, token, fed)<br/>answer.rs:171"]) --> stop{"token is 248046 or 248044 (STOP_IDS)?<br/>answer.rs:178"}
  stop -- yes --> ds["Done(Stop): the token is not counted, not sent<br/>tests: a_chosen_token_is_fed_back_and_an_end_token_stops_the_run,<br/>an_accepted_stop_guess_stops_the_run, an_accepted_stop_draft_stops_the_run_and_drops_the_rest"]:::tested
  stop -- no --> tk{"chosen += 1, the token held; on(Token{count}) returned false?<br/>answer.rs:181-185"}
  tk -- yes --> rf1["Refused<br/>test: a_false_from_a_token_stops_the_run"]:::tested
  tk -- no --> dec["decoded = decode(the held ids); piece = printable_text: the new text,<br/>a trailing run of U+FFFD (half a character) held back<br/>answer.rs:186-187<br/>tests: printable_text_holds_back_half_a_character, a_token_is_reported_before_its_piece"]:::tested
  dec --> sp{"send_piece: the piece is empty, or on(Piece) returned true?<br/>answer.rs:188, :290"}
  sp -- "empty" --> skip["nothing is sent<br/>test: an_empty_piece_is_not_sent"]:::tested
  sp -- "on returned false" --> rf2["Refused<br/>test: a_false_from_on_stops_the_run_at_once_with_no_answer"]:::tested
  sp -- "sent" --> held
  skip --> held{"the decoded text ends in U+FFFD?<br/>answer.rs:192"}
  held -- no --> clr["the held ids and printed are cleared: the next token is decoded alone<br/>answer.rs:193-194<br/>test: a_character_split_over_three_tokens_is_sent_once_whole (3 tokens give ฿ once)"]:::tested
  held -- yes --> keep["the ids stay held until the character is whole"]
  clr -.-> spd["only the speed depends on the clear: without it the whole answer is decoded for every token,<br/>and every answer test still passes<br/>no test"]:::gap
  clr --> lim
  keep --> lim{"max_tokens == Some(chosen), or fed == 2,048?<br/>answer.rs:196"}
  lim -- yes --> dl["Done(Length): the token is sent and not fed<br/>tests: max_tokens_ends_the_run_with_length_and_the_last_token_is_not_fed,<br/>max_tokens_by_the_token_makes_no_guess, max_tokens_by_the_accepted_guess_ends_after_it,<br/>max_tokens_inside_the_accepted_drafts_ends_after_it,<br/>a_run_stops_at_the_context_limit_after_printing_the_token_chosen_there,<br/>a_draft_that_fills_the_context_ends_after_it (2,040 ids, 7 accepted: 9 tokens)"]:::tested
  lim -- no --> go["Go"]
  dec -. "decode fails" .-> d1["panics: the tokenizer cannot decode the answer: reason<br/>answer.rs:317<br/>no test: never seen"]:::gap
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
```

The context edge of a kept draft is `fed + 1 + index` (answer.rs:210): the token chosen from `scores` sits at `fed`, so draft `index` is at `fed + 1 + index`; `fed + 2 + index` fails `a_draft_that_fills_the_context_ends_after_it` and `no_guess_is_made_without_room_for_two`. A control token adds no text: `decode(…, skip_special_tokens = true)` drops `<think>`, `</think>`, `<|im_start|>` and the reserved ids.

### open_model — src/answer.rs:13, GpuEngine::draft — :119

```mermaid
flowchart TD
  om(["open_model()"]) --> ex{"/home/user/models/qwen4-dflash2/model.safetensors exists?<br/>answer.rs:14"}
  ex -- yes --> wd["GpuModel::open_with_dflash(qwen4-ours, no budget, the DFlash folder)<br/>answer.rs:18<br/>its refusals: tree/gpu-model.md"]
  ex -- "no, or the folder is missing" --> nd["the same open with no DFlash folder: the MTP drafter<br/>no test: open_model is not run by a test; every speed run had the folder"]:::gap
  ex -. "a model.safetensors that is not the drafter's" .-> bad["the open fails with the DFlash refusal, and the program stops: open our model<br/>no test"]:::gap
  ge(["GpuEngine::draft(token)"]) --> hd{"the model has the DFlash drafter?<br/>answer.rs:120"}
  hd -- yes --> blk["draft_block: 7 guesses from one 8-column block<br/>tree/gpu-model.md"]
  hd -- no --> mtp["vec![draft]: the MTP layer's one guess<br/>tree/gpu-model.md"]
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
```

### parse_request — src/bin/serve.rs:103, parsed_of — :110, messages_of — :127, message_of — :145, parts_of — :158, texts_of — :166, text_of — :184, limit_of — :194, whole_limit — :205

```mermaid
flowchart TD
  start(["parse_request(body)"]) --> sd{"serde: the body is an object with messages: a list of<br/>{role: text, content: null, text or a list of {type, text}},<br/>stream: a boolean or null, max_tokens and max_completion_tokens: numbers or null?<br/>unknown fields (model, temperature, stop, n, tools ...) are ignored<br/>serve.rs:104"}
  sd -- no --> e1["Err: serde's reason, such as missing field messages or invalid type<br/>test: a_request_is_parsed_or_refused_with_its_reason (a list, no messages, messages a text, stream a text, max_tokens a text)"]:::tested
  sd -- yes --> em{"messages is empty?<br/>serve.rs:111"}
  em -- yes --> e2["Err: messages is empty<br/>test: the same test"]:::tested
  em -- no --> mo{"each message, in order: its role?<br/>messages_of, serve.rs:127: the first refusal ends the loop"}
  mo -- "system, developer" --> rs["Role::System<br/>test: the same test (the developer row also checks the role)"]:::tested
  mo -- user --> ru["Role::User<br/>test: the same test"]:::tested
  mo -- assistant --> ra["Role::Assistant<br/>test: the same test"]:::tested
  mo -- "tool, critic, any other" --> e3["Err: role X is not supported<br/>test: the same test (tool, critic)"]:::tested
  rs --> ct
  ru --> ct
  ra --> ct{"content?<br/>parts_of, serve.rs:158"}
  ct -- "missing or null" --> p0["no parts: an empty turn<br/>test: the same test (two rows)"]:::tested
  ct -- "a text" --> p1["one part<br/>test: the same test"]:::tested
  ct -- "a list" --> pl{"each part: type text?<br/>text_of, serve.rs:184"}
  pl -- "another type, such as image_url" --> e4["Err: TYPE is not supported<br/>test: the same test (image_url)"]:::tested
  pl -- "text, with no text field" --> e5["Err: a text part has no text<br/>test: the same test<br/>(the spec has no message for it; the model's own encoder reads a missing text as an empty one: v7 review, low)"]:::tested
  pl -- "text with a text" --> pt["one part each, in order<br/>test: the same test (Hel, lo are two parts)"]:::tested
  ct -. "content is not a text, a list or null (a number)" .-> e6["Err: data did not match any variant of untagged enum Content<br/>it does not name the field<br/>no test"]:::gap
  mo --> lim{"limit_of: max_completion_tokens present and not null?<br/>serve.rs:194"}
  lim -- yes --> wl1{"whole_limit: a whole number of 1 or more?<br/>serve.rs:205"}
  lim -- "no: max_tokens present and not null" --> wl1
  lim -- "neither" --> nolim["None: no limit<br/>test: the same test (a missing and a null max_tokens)"]:::tested
  wl1 -- "0, negative, 1.5, 1000.0, over u64" --> e7["Err: NAME must be a whole number of 1 or more, got V<br/>test: the same test (0, -1, 1.5); 1000.0 and over u64 probed by the reviewer and the fix engineer<br/>1e400 never gets here: the JSON reader refuses it, number out of range"]:::tested
  wl1 -- "1 or more" --> okl["Some(n)<br/>max_completion_tokens wins over max_tokens: 3 and 7 give 3; null and 4 give 4<br/>test: the same test"]:::tested
  okl --> sm["Parsed{messages, stream: stream == Some(true), max_tokens}<br/>serve.rs:118"]
  nolim --> sm
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
```

### run_job — src/bin/serve.rs:416, answer_job — :436, on_progress — :405, finish_job — :442

```mermaid
flowchart TD
  start(["run_job(job, respond)"]) --> cl{"job.events.is_closed(): the client already left?<br/>serve.rs:418"}
  cl -- yes --> skip["nothing runs, no reading line<br/>stderr request N: the client left<br/>test: a_job_whose_client_left_is_not_run (respond is never called)"]:::tested
  cl -- no --> ans["respond(job) = answer_job: a new GpuEngine on the model, answer(full, ids, max_tokens, engine, show)<br/>serve.rs:436<br/>no test: the GPU; serve-check.sh full runs it (paris, memory, leave)"]:::gap
  ans --> op{"on_progress for each Progress<br/>serve.rs:405"}
  op -- "Read" --> rd["stderr request N: reading the question: i of t tokens<br/>then true while the channel is open, false once the client left<br/>test: a_dropped_reply_stops_the_run (false after the receiver drops)<br/>the stderr text: no test"]:::tested
  op -- "Token" --> tk["true while the channel is open, false once the client left; no line<br/>serve.rs:411<br/>test: a_dropped_reply_stops_the_run"]:::tested
  op -- "Piece" --> pc["send Event::Piece; true when it was received<br/>test: a_dropped_reply_stops_the_run (a piece arrives, then a dropped receiver gives false)"]:::tested
  ans --> res{"answer returned?"}
  res -- "None: on said false" --> left["stderr request N: the client left<br/>test: a_job_whose_client_left_is_not_run covers a client that left before the run; the stop inside a run: serve-check.sh leave"]:::tested
  res -- "Some(answer)" --> fj["finish_job: send Event::Done(answer)<br/>serve.rs:442"]
  fj --> sent{"the Done was received?"}
  sent -- yes --> dn["stderr request N: done, K new tokens, stop or length, S s<br/>no test: serve-check.sh full sees it"]:::gap
  sent -- no --> left2["stderr request N: the client left<br/>no test"]:::gap
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
```
