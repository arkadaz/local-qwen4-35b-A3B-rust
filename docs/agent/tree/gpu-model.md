# Tree: the GPU model

The function graphs of the GPU model: `GpuModel` in `src/gpu/model.rs` (lines 1 to 2639; its tests start at 2641) and the DFlash folder in `src/gpu/dflash.rs`, drawn from the code as `docs/agent/tree.md` draws its own. Each outcome names the test that runs it, `no test`, the bug (`!`), or why it cannot be reached (`x unreachable`). Every test named here is a function in the tests of `src/gpu/model.rs`.

Every `expect` and `panic!` in this project stops the program with its message, on purpose (`memory/conventions/simple-code.md`). Each one is a leaf below.

A call into the card is one node here: `Gpu::multiply`, `Gpu::choose_experts`, `Gpu::multiply_experts`, `Gpu::combine_experts`, `Gpu::begin_capture`, `Gpu::end_capture`, `Gpu::launch_graph`, `Gpu::mark`, `Gpu::host_time`, `Gpu::view_of`, `Gpu::read_counts`, `Gpu::read_pick_homes`, `Gpu::expert_work`, `Gpu::multiply_bf16_expert`, `Gpu::timer_on`. Their graphs, with the placement of the weights, the kernels, the graph capture and the timer, are in `docs/agent/tree/gpu.md`. `selector::select` (`src/gpu/selector.rs`) is the DFlash drafter's token selector, called by `pick_block`; the experts are picked on the card by the `pick_experts` kernel of `src/gpu/mod.rs`.

### Who calls the GPU model — src/answer.rs:13, src/bin/check_model.rs:87, src/bin/profile.rs:163, src/bin/record_expert_use.rs:37

```mermaid
flowchart TD
  gen(["generate main<br/>src/bin/generate.rs:48"]) --> om
  srv(["serve main<br/>src/bin/serve.rs:489"]) --> om
  prof(["profile main<br/>src/bin/profile.rs:163"]) --> om
  om["open_model<br/>answer.rs:13"] --> dfx{"DFLASH_DIR/model.safetensors exists?<br/>DFLASH_DIR = /home/user/models/qwen4-dflash2<br/>answer.rs:11, :14"}
  dfx -- yes --> owd1["GpuModel::open_with_dflash(OURS_DIR, None, Some(DFLASH_DIR)): a folder there that does not fit stops the open, with no fall back to MTP<br/>answer.rs:18<br/>no test: needs the real files"]:::gap
  dfx -- no --> owd2["GpuModel::open_with_dflash(OURS_DIR, None, None): the MTP drafter when the files hold one<br/>answer.rs:18<br/>no test: needs the real files"]:::gap
  owd1 --> eng
  owd2 --> eng["GpuEngine::new(model): model.new_state<br/>answer.rs:78"]
  eng --> calls["feed :101, feed_round :105, scores :109, check :129, keep :133, expert_use :91, pick_homes :95"]
  eng --> dw1["draft_width = model.draft_width(): DFlash 7, MTP 1, no drafter 0<br/>answer.rs:112<br/>its graph below (test: dflash_draft_width_follows_the_model)"]
  eng --> hd{"model.has_dflash()?<br/>answer.rs:120"}
  hd -- yes --> db["model.draft_block: the block's 7 guesses<br/>answer.rs:121<br/>no test of GpuEngine::draft itself: the speed runs (98% accepted)"]:::gap
  hd -- no --> dm["vec![model.draft]: the MTP layer's one guess<br/>answer.rs:122<br/>no test of GpuEngine::draft itself"]:::gap
  prof --> tm["model.start_timer :164, model.take_timings :69 and :84"]
  ru(["record_expert_use main"]) --> ro["GpuModel::open(OURS_DIR): no DFlash, the MTP drafter when the files hold one<br/>record_expert_use.rs:37"]
  ro --> ru2["GpuEngine feeds, expert_use :51, :71, :83, model.placement() :90"]
  cm(["check_model main"]) --> co["GpuModel::open for original or ours with gpu<br/>check_model.rs:87, :89"]
  co --> co2["new_state :55, feed and scores :59, :60, feed_fed and scores :69, :70, forget :47, :75"]
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef bug fill:#fdecea,stroke:#c62828,color:#b71c1c
  classDef dead fill:#eee,stroke:#bbb,color:#888
```

### GpuModel::open — src/gpu/model.rs:221, open_with_budget — :225, open_with_dflash — :229

```mermaid
flowchart TD
  op(["GpuModel::open(dir)<br/>model.rs:221"]) --> ob["open_with_budget(dir, None)<br/>model.rs:222, :225"]
  ob --> od["open_with_dflash(dir, budget, None)<br/>model.rs:226"]
  od2(["GpuModel::open_with_dflash(dir, budget, dflash_dir)<br/>model.rs:229"]) --> ws
  od --> ws{"WeightSet::open_dir(dir) ok?<br/>model.rs:234"}
  ws -- no --> e1["Err: dir: the reason<br/>no test"]:::gap
  ws -- yes --> cf{"Config::from_json ok?<br/>model.rs:238"}
  cf -- no --> e2["Err: dir: the reason<br/>no test"]:::gap
  cf -- yes --> kl{"check_kernel_limits ok? (graph below)<br/>model.rs:242"}
  kl -- no --> e3["Err: dir: head_dim H and linear_value_head_dim V do not fit the kernels ...<br/>test: only_the_sizes_the_kernels_hold_pass_the_limits (the check alone, not through the open)"]:::tested
  kl -- yes --> fb["four_bit_experts: the first U8 tensor whose name ends .experts.gate_up_proj<br/>model.rs:246"]
  fb --> el{"check_expert_limits ok? (graph below)<br/>model.rs:249"}
  el -- no --> e4["Err: dir: E experts and K per token do not fit the 4-bit kernels ...<br/>test: only_the_expert_counts_the_card_holds_pass_the_limits (the check alone)"]:::tested
  el -- yes --> dd{"dflash_dir given?<br/>model.rs:253"}
  dd -- yes --> dfo{"DflashFiles::open(dflash_dir, config) ok?<br/>model.rs:254, dflash.rs:219"}
  dfo -- no --> e5["Err: dflash_dir: the reason<br/>test: dflash_open_refuses_a_folder_that_does_not_fit"]:::tested
  dfo -- yes --> cap
  dd -- no --> cap["captures = a 4-bit experts tensor was found<br/>model.rs:260"]
  cap --> dr{"no DFlash folder, captures, and a U8 tensor named DRAFTER_EXPERTS (mtp.layers.0.mlp.experts.gate_up_proj)?<br/>model.rs:261"}
  dr -- yes --> dr1["drafter = true: the MTP drafter<br/>test: only_a_four_bit_model_with_mtp_experts_has_a_drafter"]:::tested
  dr -- no --> dr0["drafter = false: a DFlash folder turns MTP off<br/>test: dflash_open_loads_no_mtp"]:::tested
  dr1 --> ar
  dr0 --> ar{"advise_random_reads ok?<br/>model.rs:267"}
  ar -- no --> e6["Err: dir: the reason<br/>no test"]:::gap
  ar -- yes --> fu{"4-bit experts?<br/>model.rs:271"}
  fu -- yes --> ru{"read_use(dir): expert-use.txt beside the model, missing or well formed?<br/>model.rs:272"}
  ru -- no --> e7["Err: dir: the reason<br/>test: a_bad_use_file_stops_the_open"]:::tested
  ru -- yes --> go
  fu -- no --> go{"Gpu::open_with_dflash(weights, budget, uses, the DFlash weights) ok?<br/>model.rs:279"}
  go -- no --> e8["Err: dir: the reason<br/>no test"]:::gap
  go -- yes --> rp["report_placement (graph below)<br/>model.rs:283"]
  rp --> sw{"small_weights ok? (graph below)<br/>model.rs:284"}
  sw -- no --> e9["Err: dir: upload NAME: the error<br/>no test"]:::gap
  sw -- yes --> rt{"upload the rotary table, inverse_frequencies of rotary_dims, ok?<br/>model.rs:288"}
  rt -- no --> e10["Err: dir: upload the rotary table: the error<br/>no test"]:::gap
  rt -- yes --> du{"DFlash files: Dflash::upload ok?<br/>model.rs:293"}
  du -- "the upload fails" --> e11["Err: dir: the reason, named by the model folder, not the DFlash folder<br/>no test"]:::gap
  du -- "no files, or uploaded" --> wt{"read_warm_tables ok? (graph below)<br/>model.rs:300"}
  wt -- no --> e12["Err: dir: the reason<br/>no test"]:::gap
  wt -- yes --> okm["Ok(GpuModel)<br/>test: tiny_model_on_the_gpu_gives_the_key_scores, a_use_file_beside_a_model_places_by_use, dflash_open_puts_the_weights_on_the_card"]:::tested
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef bug fill:#fdecea,stroke:#c62828,color:#b71c1c
  classDef dead fill:#eee,stroke:#bbb,color:#888
```

### check_kernel_limits — src/gpu/model.rs:2512, check_expert_limits — :2526, report_placement — :2465

```mermaid
flowchart TD
  kl(["check_kernel_limits(config)<br/>model.rs:2512"]) --> hf{"head_dim in 1 to MAX_HEAD_DIM (256)?<br/>model.rs:2513"}
  hf -- no --> ke["Err: head_dim H and linear_value_head_dim V do not fit the kernels: ...<br/>test: only_the_sizes_the_kernels_hold_pass_the_limits"]:::tested
  hf -- yes --> vs{"linear_value_head_dim a multiple of DELTA_SLICES (4), and BLOCK_THREADS (256) a multiple of its width V / 4?<br/>model.rs:2516"}
  vs -- no --> ke
  vs -- yes --> kok["Ok<br/>test: only_the_sizes_the_kernels_hold_pass_the_limits"]:::tested
  el(["check_expert_limits(config, four_bit_experts)<br/>model.rs:2526"]) --> fn{"a 4-bit experts tensor?<br/>model.rs:2527"}
  fn -- no --> eok0["Ok: a BF16 model has no limit here<br/>test: tiny_model_on_the_gpu_gives_the_key_scores (the BF16 tiny model opens)"]:::tested
  fn -- yes --> ec{"shape[0] (experts) at most BLOCK_THREADS (256) and num_experts_per_tok = CHOSEN_EXPERTS (8)?<br/>model.rs:2532"}
  ec -- yes --> eok["Ok<br/>test: only_the_expert_counts_the_card_holds_pass_the_limits"]:::tested
  ec -- no --> eer["Err: E experts and K per token do not fit the 4-bit kernels: at most 256 experts, 8 per token<br/>test: only_the_expert_counts_the_card_holds_pass_the_limits"]:::tested
  rp(["report_placement(placement, uses)<br/>model.rs:2465"]) --> le{"placement.layers empty (no 4-bit experts)?<br/>model.rs:2466"}
  le -- yes --> rq["no line<br/>no test"]:::gap
  le -- no --> ub{"a use file was read?<br/>model.rs:2469"}
  ub -- yes --> rl1["stderr: experts: K in VRAM (M MiB), R in pinned RAM (P MiB), by the use file<br/>model.rs:2473<br/>no test of the text"]:::gap
  ub -- no --> rl2["the same line, ending by layer<br/>no test of the text"]:::gap
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef bug fill:#fdecea,stroke:#c62828,color:#b71c1c
  classDef dead fill:#eee,stroke:#bbb,color:#888
```

### small_weights — src/gpu/model.rs:2563, is_small_weight — :2585, advise_random_reads — :2592, is_random_read — :2605, read_warm_tables — :2609, read_codebooks — :2625, is_warm_table — :2635

```mermaid
flowchart TD
  sw(["small_weights(stream, weights)<br/>model.rs:2563"]) --> is{"for each tensor, is_small_weight: BF16, 1 or 3 dims, no .experts. in the name, not model.visual.?<br/>model.rs:2585"}
  is -- no --> sk["left out: matrices go to the card by Gpu, experts by the placement"]
  is -- yes --> sb{"weights.bytes(name) there?<br/>model.rs:2572"}
  sb -- no --> sbp["panic: the set holds the bytes of each of its tensors<br/>x unreachable: the name comes from the same set"]:::dead
  sb -- yes --> su{"upload ok?<br/>model.rs:2576"}
  su -- no --> sue["Err: upload NAME: the error, the loop stops<br/>no test"]:::gap
  su -- yes --> sok["kept by name as f32: the norms, conv taps, A_log, dt_bias<br/>test: hyper_connections_on_the_gpu_match_the_key, the_drafter_weights_are_on_the_card"]:::tested
  ar(["advise_random_reads(weights)<br/>model.rs:2592"]) --> rr{"is_random_read: the embedding, or a name holding ple_embedding.ngram_embedding.shard_?<br/>model.rs:2605"}
  rr -- no --> rrn["no advice<br/>test: random_reads_are_the_embedding_and_the_ngram_shards"]:::tested
  rr -- yes --> ra{"weights.advise_random ok?<br/>model.rs:2597"}
  ra -- no --> rae["Err: the reason, the loop stops<br/>no test"]:::gap
  ra -- yes --> rao["advised random<br/>test: random_reads_are_the_embedding_and_the_ngram_shards (the filter)"]:::tested
  wt(["read_warm_tables(weights, dflash)<br/>model.rs:2609"]) --> iw{"is_warm_table: the embedding, or an n-gram shard name ending .row_scales?<br/>model.rs:2635"}
  iw -- no --> iwn["not read ahead<br/>test: warm_tables_are_the_embedding_and_the_row_scales"]:::tested
  iw -- yes --> rt{"weights.read_through ok?<br/>model.rs:2614"}
  rt -- no --> rte["Err: the reason, the loop stops<br/>no test"]:::gap
  rt -- yes --> dq{"after the loop: a DFlash drafter?<br/>model.rs:2619"}
  dq -- no --> wok["Ok<br/>test: tiny_model_on_the_gpu_gives_the_key_scores"]:::tested
  dq -- yes --> rc{"read_codebooks: read_through the predecessor, then the successor codebook, ok?<br/>model.rs:2625"}
  rc -- no --> rce["Err: the reason<br/>no test"]:::gap
  rc -- yes --> rco["Ok: both codebooks in the cache<br/>test: dflash_open_puts_the_weights_on_the_card"]:::tested
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef bug fill:#fdecea,stroke:#c62828,color:#b71c1c
  classDef dead fill:#eee,stroke:#bbb,color:#888
```

### DflashFiles::open — src/gpu/dflash.rs:219, read_config — :226, check_and_keep — :233, advise_codebooks — :211, Dflash::upload — :276, dflash_small — :248, place — :283

```mermaid
flowchart TD
  fo(["DflashFiles::open(dir, main config)<br/>dflash.rs:219"]) --> fw{"WeightSet::open_dir(dir) ok?<br/>dflash.rs:220"}
  fw -- no --> fe1["Err: the reason (open_with_dflash adds dflash_dir)<br/>no test: a missing folder"]:::gap
  fw -- yes --> rc{"read_config: DflashConfig::from_json ok? (graph below)<br/>dflash.rs:226"}
  rc -- no --> fe2["Err: the reason<br/>test: dflash_open_refuses_a_folder_that_does_not_fit (no fc.weight, block_size 4)"]:::tested
  rc -- yes --> cf{"check_and_keep: check_fits ok? (graph below)<br/>dflash.rs:233, :238"}
  cf -- no --> fe3["Err: the reason<br/>test: dflash_open_refuses_a_folder_that_does_not_fit"]:::tested
  cf -- yes --> ac{"advise_codebooks: advise_random of the predecessor, then the successor codebook, ok?<br/>dflash.rs:211"}
  ac -- no --> fe4["Err: the reason<br/>no test"]:::gap
  ac -- yes --> fok["Ok(DflashFiles: config and weights)<br/>test: dflash_open_puts_the_weights_on_the_card"]:::tested
  up(["Dflash::upload(files, stream)<br/>dflash.rs:276"]) --> ds{"dflash_small: for each tensor, is_small_weight?<br/>dflash.rs:248, :254"}
  ds -- no --> dsn["left out: the matrices go to the card with the main weights"]
  ds -- yes --> by{"weights.bytes(name) there?<br/>dflash.rs:257"}
  by -- no --> byp["panic: the set holds the bytes of each of its tensors<br/>x unreachable: the name comes from the same set"]:::dead
  by -- yes --> d1{"1 dim?<br/>dflash.rs:261"}
  d1 -- yes --> m1["each value minus 1.0: the DFlash norms scale by w, the shared norm kernel by 1 + w<br/>test: dflash_open_puts_the_weights_on_the_card (norm w - 1)"]:::tested
  d1 -- "no, 3 dims" --> m3["the values as read: the conv base kernels<br/>test: dflash_open_puts_the_weights_on_the_card (base kernel)"]:::tested
  m1 --> dup
  m3 --> dup{"upload ok?<br/>dflash.rs:266"}
  dup -- no --> de1["Err: upload NAME: the error<br/>no test"]:::gap
  dup -- yes --> dk["kept as dflash.NAME<br/>dflash.rs:270"]
  dk --> pl{"place: upload the DFlash rotary table, inverse_frequencies of head_dim and rope_theta, ok?<br/>dflash.rs:283, :289"}
  pl -- no --> de2["Err: upload the DFlash rotary table: the error<br/>no test"]:::gap
  pl -- yes --> dok["Ok(Dflash)<br/>test: dflash_open_puts_the_weights_on_the_card"]:::tested
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef bug fill:#fdecea,stroke:#c62828,color:#b71c1c
  classDef dead fill:#eee,stroke:#bbb,color:#888
```

### DflashConfig::from_json — src/gpu/dflash.rs:74, shape_of — :46, tap_layers_of — :53, token_of — :69

`shape_of` gives a shape only when the tensor is there with exactly N dims. Each read below that fails returns `missing(name)` (dflash.rs:42), `the DFlash folder has no NAME`.

```mermaid
flowchart TD
  fj(["DflashConfig::from_json(json, weights)<br/>dflash.rs:74"]) --> js{"config.json is JSON?<br/>dflash.rs:75"}
  js -- no --> j0["Err: config.json is not JSON: the error<br/>no test"]:::gap
  js -- yes --> rt{"rope_theta a number?<br/>dflash.rs:80"}
  rt -- no --> miss["Err: the DFlash folder has no NAME<br/>no test for rope_theta, target_layer_ids, mask_token_id, block_size, conv_group_size, selector_top_k, or the q_norm, q_proj, k_proj, gate_proj, hidden_projection and base_kernel shapes"]:::gap
  rt -- yes --> tl{"tap_layers_of: dflash_config.target_layer_ids an array of whole numbers?<br/>dflash.rs:53, :84"}
  tl -- no --> miss
  tl -- yes --> tp["tap_layers: each id + 1 (saturating): the layer whose input is that layer's output<br/>dflash.rs:64<br/>test: dflash_open_puts_the_weights_on_the_card (taps 1, 1)"]:::tested
  tp --> mt{"token_of: mask_token_id a whole number that fits u32?<br/>dflash.rs:69, :88"}
  mt -- no --> miss
  mt -- yes --> bs{"block_size a whole number?<br/>dflash.rs:92"}
  bs -- no --> miss
  bs -- yes --> bw{"block_size = ROUND_WIDTH (8)?<br/>dflash.rs:96"}
  bw -- no --> b8["Err: dflash_config.block_size is N, the round is 8 tokens<br/>test: dflash_open_refuses_a_folder_that_does_not_fit (block_size 4)"]:::tested
  bw -- yes --> gs{"conv_group_size a whole number?<br/>dflash.rs:101"}
  gs -- no --> miss
  gs -- yes --> gz["any whole number, 0 too: never checked against hidden or the kernel projections<br/>! 0 opens, then new_block divides hidden by 0 at the first draft_block (model.rs:2090)"]:::bug
  gz --> tk{"selector_top_k a whole number?<br/>dflash.rs:105"}
  tk -- no --> miss
  tk -- yes --> fc{"fc.weight there with 2 dims?<br/>dflash.rs:109"}
  fc -- no --> f0["Err: the DFlash folder has no fc.weight<br/>test: dflash_open_refuses_a_folder_that_does_not_fit"]:::tested
  fc -- yes --> fcc{"its columns = taps x its rows (hidden)?<br/>dflash.rs:113"}
  fcc -- no --> f1["Err: fc.weight has C columns, not T taps of H<br/>no test"]:::gap
  fcc -- yes --> hd{"layers.0.self_attn.q_norm.weight 1 dim, over 0?<br/>dflash.rs:119"}
  hd -- no --> miss
  hd -- yes --> hm["head_dim: never checked against MAX_HEAD_DIM (256), as check_kernel_limits does for the model<br/>! over 256 opens, then attend writes QUERY_HEAD past its 256 floats (gpu/mod.rs:1402) at the first fill"]:::bug
  hm --> sh{"q_proj, k_proj, gate_proj, hidden_projection with 2 dims, base_kernel with 3?<br/>dflash.rs:123 to :143"}
  sh -- no --> miss
  sh -- yes --> ly["layers = the names ending .input_layernorm.weight, heads = q_rows / head_dim, kv_heads = kv_rows / head_dim, a remainder dropped<br/>dflash.rs:145, :153<br/>no test of a remainder or of 0 layers"]:::gap
  ly --> cok["Ok(DflashConfig)<br/>test: dflash_open_puts_the_weights_on_the_card (layers 2, head_dim 32)"]:::tested
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef bug fill:#fdecea,stroke:#c62828,color:#b71c1c
  classDef dead fill:#eee,stroke:#bbb,color:#888
```

### check_fits — src/gpu/dflash.rs:169

```mermaid
flowchart TD
  cf(["check_fits(config, weights, main)<br/>dflash.rs:169"]) --> hh{"the DFlash hidden = the model's hidden_size?<br/>dflash.rs:170"}
  hh -- no --> c1["Err: hidden H is not the model's hidden size M<br/>test: dflash_open_refuses_a_folder_that_does_not_fit (fc.weight 32 x 64)"]:::tested
  hh -- yes --> tt{"every tap layer under the model's layer count?<br/>dflash.rs:177"}
  tt -- no --> c2["Err: tap layer T is not one of the model's L layers: a target id of the last layer gives T = L, whose output is no layer's input<br/>test: dflash_open_refuses_a_folder_that_does_not_fit (target_layer_ids 1, 1)"]:::tested
  tt -- yes --> mk{"mask_token_id under vocab_size?<br/>dflash.rs:185"}
  mk -- no --> c3["Err: mask_token_id N is not in the vocabulary of V<br/>test: dflash_open_refuses_a_folder_that_does_not_fit (300)"]:::tested
  mk -- yes --> tk{"selector_top_k at most vocab_size?<br/>dflash.rs:191"}
  tk -- no --> c4["Err: selector_top_k K is over the vocabulary of V<br/>test: dflash_open_refuses_a_folder_that_does_not_fit (301)"]:::tested
  tk -- yes --> cb{"for the predecessor, then the successor codebook: there with 2 dims?<br/>dflash.rs:197"}
  cb -- no --> c5["Err: the DFlash folder has no NAME<br/>no test"]:::gap
  cb -- yes --> cr{"its rows = vocab_size?<br/>dflash.rs:202"}
  cr -- no --> c6["Err: codebook NAME has R rows, not the vocabulary's V<br/>test: dflash_open_refuses_a_folder_that_does_not_fit (predecessor of 299 rows)"]:::tested
  cr -- yes --> cok["Ok<br/>test: dflash_open_puts_the_weights_on_the_card"]:::tested
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef bug fill:#fdecea,stroke:#c62828,color:#b71c1c
  classDef dead fill:#eee,stroke:#bbb,color:#888
```

### has_drafter — src/gpu/model.rs:349, has_dflash — :353, draft_width — :357

```mermaid
flowchart TD
  hdr(["has_drafter()<br/>model.rs:349"]) --> hdr1["the drafter flag of the open<br/>test: only_a_four_bit_model_with_mtp_experts_has_a_drafter"]:::tested
  hdf(["has_dflash()<br/>model.rs:353"]) --> hdf1["a DFlash folder was opened<br/>test: dflash_open_loads_no_mtp"]:::tested
  dw(["draft_width()<br/>model.rs:357"]) --> dc{"captures (4-bit experts)?<br/>model.rs:358"}
  dc -- no --> w0["0: a BF16 model cannot check, even with a DFlash folder, whose fill still runs on every feed<br/>model.rs:359<br/>test: dflash_draft_width_follows_the_model"]:::tested
  dc -- yes --> dd{"a DFlash drafter?"}
  dd -- yes --> w7["block_size - 1 = 7<br/>model.rs:360<br/>test: dflash_draft_width_follows_the_model"]:::tested
  dd -- no --> dm{"the MTP drafter?"}
  dm -- yes --> w1["1<br/>model.rs:361<br/>test: dflash_draft_width_follows_the_model"]:::tested
  dm -- no --> w00["0<br/>model.rs:362<br/>test: dflash_draft_width_follows_the_model"]:::tested
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef bug fill:#fdecea,stroke:#c62828,color:#b71c1c
  classDef dead fill:#eee,stroke:#bbb,color:#888
```

### new_state — src/gpu/model.rs:316, kept — :378, attention_layers — :583, dflash_layers — :600, new_round — :423, ensure_saved — :407

```mermaid
flowchart TD
  ns(["new_state()<br/>model.rs:316"]) --> kp["kept: position 0, per PLE layer its history and recent ids, the DeltaNet states<br/>model.rs:378"]
  kp --> rh{"pin the router's scores, Gpu::expert_work, every zeroed buffer ok?<br/>model.rs:394, :396, :674"}
  rh -- no --> p1["panic: pin the router's scores, allocate the expert buffers, or allocate a buffer on the GPU<br/>no test"]:::gap
  rh -- yes --> al["attention_layers: one cache of CONTEXT_LIMIT (2048) x the kv width per attention layer<br/>model.rs:583, :620"]
  al --> am{"the MTP drafter?<br/>model.rs:594"}
  am -- yes --> amc["one more cache under MTP_LAYER (usize::MAX)<br/>test: the_drafter_cache_is_the_same_after_a_round_and_after_feeds"]:::tested
  am -- no --> dl
  amc --> dl{"a DFlash drafter?<br/>model.rs:601"}
  dl -- yes --> dlc["one cache per DFlash layer<br/>test: dflash_fill_cache_matches_the_host"]:::tested
  dl -- no --> dln["no DFlash caches<br/>test: tiny_model_on_the_gpu_gives_the_key_scores"]:::tested
  dlc --> nr
  dln --> nr["the 1-column round new_round(1, false), no rounds, no checks, no pending, no block<br/>model.rs:320 to :325<br/>test: a_new_state_starts_the_answer_again"]:::tested
  nr2(["new_round(columns, check)<br/>model.rs:423"]) --> pp{"pin the inputs ok?<br/>model.rs:434 to :448"}
  pp -- no --> p3["panic: pin a PLE layer's rows, pin the embedding, pin the position, or pin the MTP position<br/>no test"]:::gap
  pp -- yes --> fz{"the MTP drafter?<br/>model.rs:450"}
  fz -- yes --> fzs["a Fuse for the MTP layer<br/>test: the_drafter_input_matches_the_host"]:::tested
  fz -- no --> fzn["no Fuse"]
  fzs --> ck
  fzn --> ck{"a check round?<br/>model.rs:455"}
  ck -- yes --> cks["a Check (finals, logits), and PLE and DeltaNet scratch that save each column but the last<br/>test: a_check_then_keep_gives_the_bits_of_feeding_the_kept_tokens"]:::tested
  ck -- no --> ckn["no Check, no saves"]
  cks --> dfr
  ckn --> dfr{"a DFlash drafter?<br/>model.rs:474"}
  dfr -- yes --> dfrs["a DflashRound: taps, context, the K and V of the fill<br/>test: dflash_fill_taps_match_the_key"]:::tested
  dfr -- no --> dfrn["no DflashRound<br/>test: a_round_gives_the_bits_of_feeding_one_by_one"]:::tested
  es(["ensure_saved(kept, count)<br/>model.rs:407"]) --> esl["each DeltaNet and PLE layer: zeroed saved buffers up to count, never fewer<br/>model.rs:408 to :420<br/>test: a_check_after_a_check_keeps_the_state_right"]:::tested
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef bug fill:#fdecea,stroke:#c62828,color:#b71c1c
  classDef dead fill:#eee,stroke:#bbb,color:#888
```

### feed — src/gpu/model.rs:1875, feed_round — :1879, feed_round_with — :1858, feed_in_round — :1832, check_round_limit — :2505

```mermaid
flowchart TD
  fe(["feed(state, token)<br/>model.rs:1875"]) --> fr
  fr(["feed_round(state, tokens)<br/>model.rs:1879"]) --> fw["feed_round_with(state, tokens, capture = captures)<br/>model.rs:1880, :1858"]
  fw --> w{"1 to ROUND_WIDTH (8) tokens?<br/>model.rs:1859"}
  w -- no --> wp["panic: a round holds 1 to 8 tokens, got N, before any change<br/>test: a_round_past_the_context_is_refused_before_the_capture (0 and 9)"]:::tested
  w -- yes --> cl{"check_round_limit: position + columns at most CONTEXT_LIMIT (2048)?<br/>model.rs:1864, :2505"}
  cl -- no --> cp["panic: the context holds 2048 tokens, before any change<br/>test: the_2049th_token_stops_the_model_on_the_gpu, a_token_past_the_context_is_refused_before_the_capture, a_round_past_the_context_is_refused_before_the_capture"]:::tested
  cl -- yes --> pn["pending = None: a later keep is refused<br/>model.rs:1865<br/>test: a_check_keep_is_refused_without_a_matching_check"]:::tested
  pn --> cs{"captures (4-bit experts)?<br/>model.rs:1866"}
  cs -- yes --> fi["feed_in_round(state, tokens, capture)<br/>model.rs:1867"]
  cs -- no --> fo["each token alone: feed_in_round(state, token, false), launch by launch<br/>model.rs:1869<br/>test: a_round_on_a_bf16_model_is_k_feeds"]:::tested
  fi --> one{"one token?<br/>model.rs:1833"}
  fo --> one
  one -- yes --> l1["feed_lane on state.round, 1 column (graph below)<br/>model.rs:1834<br/>test: the_graph_gives_the_bits_of_the_launches_one_by_one"]:::tested
  one -- no --> rw{"a round of this width kept in state.rounds?<br/>model.rs:1844"}
  rw -- yes --> rk["take it out, with its graph<br/>test: a_round_after_a_round_gives_the_bits_of_feeding_one_by_one"]:::tested
  rw -- no --> rn["new_round(columns, false)<br/>model.rs:1847<br/>test: a_round_gives_the_bits_of_feeding_one_by_one"]:::tested
  rk --> ln["feed_lane, then the round back under its width<br/>model.rs:1848, :1855"]
  rn --> ln
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef bug fill:#fdecea,stroke:#c62828,color:#b71c1c
  classDef dead fill:#eee,stroke:#bbb,color:#888
```

### feed_lane — src/gpu/model.rs:1801, stage_round — :1561, capture_round — :1787, finish_round — :1827, upload_inputs — :1587, upload — :1625

```mermaid
flowchart TD
  fl(["feed_lane(kept, round, out, tokens, capture)<br/>model.rs:1801"]) --> st["Gpu::host_time(Stage): stage_round<br/>model.rs:1809, :1561"]
  st --> sr["for each token: embedding_streams into inputs.embedding, ple_embeddings per PLE layer (pushes the token into recent_ids), position p + i, mtp_position p + i - 1 (0 at p = 0)<br/>model.rs:1564 to :1583<br/>test: ple_on_the_gpu_matches_the_key, the_drafter_writes_slot_p_minus_one_and_not_slot_p"]:::tested
  sr --> pr{"pinned rows for each PLE layer?<br/>model.rs:1579"}
  pr -- no --> prx["panic: a PLE layer has pinned rows<br/>x unreachable: new_round pins rows for every PLE layer"]:::dead
  pr -- yes --> cap{"capture?<br/>model.rs:1811"}
  cap -- yes --> hg{"round.graph already captured?<br/>model.rs:1812"}
  hg -- no --> cr["Gpu::host_time(Capture): capture_round: begin_capture, upload_inputs, run_round, end_capture<br/>model.rs:1815, :1787"]
  cr --> cpn{"a panic inside run_round?"}
  cpn -- yes --> cpy["the capture ends with the panic, and a later feed works<br/>test: a_panic_inside_the_capture_ends_it"]:::tested
  cpn -- no --> ce{"end_capture ok?<br/>model.rs:1796"}
  ce -- no --> cep["panic: capture the round's graph<br/>no test"]:::gap
  ce -- yes --> lg
  hg -- yes --> lg["Gpu::launch_graph: the inputs are copied from the pinned buffers inside the graph<br/>model.rs:1819<br/>test: a_round_graph_gives_the_bits_of_the_launches_one_by_one"]:::tested
  cap -- no --> ea["upload_inputs, then run_round launch by launch<br/>model.rs:1821, :1822<br/>test: a_round_graph_gives_the_bits_of_the_launches_one_by_one (the eager side)"]:::tested
  lg --> fin{"finish_round: wait for the GPU ok?<br/>model.rs:1828"}
  ea --> fin
  fin -- no --> fwp["panic: wait for the GPU<br/>no test"]:::gap
  fin -- yes --> fok["position += columns<br/>model.rs:1829<br/>test: a_round_past_the_context_is_refused_before_the_capture (a round of 3 at 2045 reaches 2048)"]:::tested
  ui(["upload_inputs(round)<br/>model.rs:1587"]) --> u1["the embedding into streams, upload_fuse_embedding (only with a Fuse), each PLE layer's rows, the positions<br/>model.rs:1588 to :1597"]
  u1 --> us{"PLE scratch for the layer?<br/>model.rs:1594"}
  us -- no --> usp["panic: a PLE layer has PLE scratch<br/>x unreachable: new_round builds it with the rows"]:::dead
  us -- yes --> ul{"upload: the pinned input and its device buffer the same length?<br/>model.rs:1626"}
  ul -- no --> ulp["panic: a pinned input and its device buffer differ in length<br/>x unreachable: both are sized from the round's columns"]:::dead
  ul -- yes --> uc{"memcpy_htod_async ok?<br/>model.rs:1632"}
  uc -- no --> ucp["panic: upload an input to the GPU<br/>no test"]:::gap
  uc -- yes --> uok["the inputs are on the card<br/>test: ple_on_the_gpu_matches_the_key"]:::tested
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef bug fill:#fdecea,stroke:#c62828,color:#b71c1c
  classDef dead fill:#eee,stroke:#bbb,color:#888
```

### run_round — src/gpu/model.rs:1642, run_dflash_fill — :1668, fill_context — :1654, run_check — :1717, gather_hidden — :1729, run_mtp — :1778, fuse — :1747

```mermaid
flowchart TD
  rr(["run_round(kept, round, out)<br/>model.rs:1642"]) --> ly["run_layer for each layer 0 to L - 1 (graph below)<br/>model.rs:1643"]
  ly --> dq{"run_dflash_fill: a DFlash drafter?<br/>model.rs:1646, :1669"}
  dq -- no --> dn["no fill<br/>test: tiny_model_on_the_gpu_gives_the_key_scores"]:::tested
  dq -- yes --> dr{"round.dflash there?<br/>model.rs:1674"}
  dr -- no --> drx["return<br/>x unreachable: new_round builds a DflashRound whenever the model has DFlash"]:::dead
  dr -- yes --> fc["fill_context: fc.weight over the taps, hidden_norm<br/>model.rs:1680, :1654"]
  fc --> fl["each DFlash layer: k_proj, k_norm, v_proj, then per column rotary at its position and kv_append K and V at slot p + i, mark TapsAndFill<br/>model.rs:1681 to :1714<br/>test: dflash_fill_cache_matches_the_host, dflash_fill_rounds_give_the_bits_of_feeding_one_by_one"]:::tested
  dn --> rc
  fl --> rc{"run_check: a Check in the round?<br/>model.rs:1718"}
  rc -- no --> rcn["no scores here"]
  rc -- yes --> rcy["every column's streams into finals, FINAL_MIXER mix, LM_HEAD into the check logits, mark Head<br/>model.rs:1722 to :1726<br/>test: a_check_gives_the_scores_of_feeding_one_by_one"]:::tested
  rcn --> gh
  rcy --> gh{"gather_hidden: a Fuse (the MTP drafter)?<br/>model.rs:1730"}
  gh -- no --> lc
  gh -- yes --> g0["hidden column 0 = out, the streams before the round<br/>model.rs:1736, :1737"]
  g0 --> gm{"more than one column?<br/>model.rs:1738"}
  gm -- yes --> gmy["hidden columns 1 to c - 1 = the round's streams 0 to c - 2<br/>test: the_drafter_cache_is_the_same_after_a_round_and_after_feeds"]:::tested
  gm -- no --> gmn["column 0 only<br/>test: the_drafter_input_matches_the_host"]:::tested
  gmy --> lc
  gmn --> lc["the last column's streams into out (state.streams)<br/>model.rs:1649, :1650<br/>test: a_round_gives_the_bits_of_feeding_one_by_one"]:::tested
  lc --> rm{"run_mtp: a Fuse?<br/>model.rs:1779"}
  rm -- no --> rmn["done<br/>test: a_round_gives_the_bits_of_feeding_one_by_one"]:::tested
  rm -- yes --> rmy["mtp_position into the positions, fuse (pre_fc norms, fc_embedding and fc_hidden per column, added into streams), run_layer(MTP_LAYER): K and V at slot p + i - 1<br/>model.rs:1782 to :1784, :1747<br/>test: the_drafter_writes_slot_p_minus_one_and_not_slot_p, a_drafter_changes_no_bit_of_the_scores"]:::tested
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef bug fill:#fdecea,stroke:#c62828,color:#b71c1c
  classDef dead fill:#eee,stroke:#bbb,color:#888
```

### check — src/gpu/model.rs:1888, check_with — :1897, check_rows — :1933

```mermaid
flowchart TD
  ck(["check(state, tokens)<br/>model.rs:1888"]) --> cw["check_with(state, tokens, capture = true)<br/>model.rs:1889, :1897"]
  cw --> c4{"captures (4-bit experts)?<br/>model.rs:1898"}
  c4 -- no --> c4p["panic: a check needs 4-bit experts<br/>test: a_check_is_refused_before_any_change"]:::tested
  c4 -- yes --> cn{"2 to 8 tokens?<br/>model.rs:1899"}
  cn -- no --> cnp["panic: a check holds 2 to 8 tokens, got N<br/>test: a_check_is_refused_before_any_change (0, 1, 9)"]:::tested
  cn -- yes --> cl{"check_round_limit: position + columns at most 2048?<br/>model.rs:1904"}
  cl -- no --> clp["panic: the context holds 2048 tokens<br/>test: a_check_is_refused_before_any_change (at 2047)"]:::tested
  cl -- yes --> kr{"a check round of this width in state.checks?<br/>model.rs:1906"}
  kr -- yes --> kt["take it out, with its graph<br/>test: a_check_after_a_check_keeps_the_state_right"]:::tested
  kr -- no --> kn["new_round(columns, true)<br/>model.rs:1909<br/>test: a_check_gives_the_scores_of_feeding_one_by_one"]:::tested
  kt --> es
  kn --> es["ensure_saved(kept, columns - 1), a copy of each PLE layer's recent_ids<br/>model.rs:1910, :1911"]
  es --> fl["feed_lane(..., capture): the round's graph, position += columns<br/>model.rs:1917<br/>test: a_check_graph_gives_the_bits_of_the_launches_one_by_one"]:::tested
  fl --> cr["Gpu::host_time(Copy): check_rows<br/>model.rs:1924, :1933"]
  cr --> hl{"the round holds a Check?<br/>model.rs:1937"}
  hl -- no --> hlp["panic: a check round holds its logits<br/>x unreachable: built with check = true"]:::dead
  hl -- yes --> cc{"copy the checked scores back ok?<br/>model.rs:1941"}
  cc -- no --> ccp["panic: copy the checked scores back from the GPU<br/>no test"]:::gap
  cc -- yes --> rows["the round back under its width, pending = the tokens and the saved recent_ids, one row of vocab scores per token<br/>model.rs:1925 to :1930<br/>test: a_check_gives_the_scores_of_feeding_one_by_one"]:::tested
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef bug fill:#fdecea,stroke:#c62828,color:#b71c1c
  classDef dead fill:#eee,stroke:#bbb,color:#888
```

### keep — src/gpu/model.rs:1948, roll_back — :1967

```mermaid
flowchart TD
  kp(["keep(state, count)<br/>model.rs:1948"]) --> pd{"a pending check?<br/>model.rs:1949"}
  pd -- no --> pdp["panic: keep needs a check, with no feed since it<br/>test: a_check_keep_is_refused_without_a_matching_check (no check, keep after a feed)"]:::tested
  pd -- yes --> ct{"count in 1 to the checked tokens?<br/>model.rs:1953"}
  ct -- no --> ctp["panic: keep takes 1 to C of the checked tokens, got N<br/>test: a_check_keep_is_refused_without_a_matching_check (0 and 3 of 2)"]:::tested
  ct -- yes --> tk["take pending<br/>model.rs:1957"]
  tk --> lt{"count under the checked tokens?<br/>model.rs:1961"}
  lt -- no --> all["nothing to undo: the state holds every checked token<br/>test: a_check_then_keep_gives_the_bits_of_feeding_the_kept_tokens"]:::tested
  lt -- yes --> rb["Gpu::host_time(RollBack): roll_back<br/>model.rs:1963, :1967"]
  rb --> d["each DeltaNet layer: memory and history from saved[count - 1]<br/>model.rs:1974 to :1977"]
  d --> p["each PLE layer: history from saved[count - 1], recent_ids = the ids before the check, pushed with the kept tokens<br/>model.rs:1979 to :1986"]
  p --> f{"the check round of this width holds its Check?<br/>model.rs:1989, :1993"}
  f -- no --> fp["panic: a check round holds its logits<br/>x unreachable: check_with put it back under its width"]:::dead
  f -- yes --> s["streams = finals column count - 1, position -= checked - count, the attention, MTP and DFlash caches keep the dropped slots until the next feed writes over them<br/>model.rs:1994 to :1996<br/>test: a_check_then_keep_gives_the_bits_of_feeding_the_kept_tokens, dflash_fill_after_a_check_keeps_the_slots_of_the_kept_tokens"]:::tested
  s --> tm{"Gpu::timer_on?<br/>model.rs:1997"}
  tm -- yes --> ts["wait for the roll back, so its time is its own<br/>test: timer_marks_time_the_host_parts"]:::tested
  tm -- no --> tn["no wait<br/>test: a_check_then_keep_gives_the_bits_of_feeding_the_kept_tokens"]:::tested
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef bug fill:#fdecea,stroke:#c62828,color:#b71c1c
  classDef dead fill:#eee,stroke:#bbb,color:#888
```

### draft — src/gpu/model.rs:2074, draft_with — :2043, stage_draft — :2005, run_draft — :2015, capture_draft — :2029

```mermaid
flowchart TD
  dr(["draft(state, token)<br/>model.rs:2074"]) --> dw["draft_with(state, token, capture = true)<br/>model.rs:2075, :2043"]
  dw --> hd{"has_drafter?<br/>model.rs:2044"}
  hd -- no --> hdp["panic: the model has no drafter, no graph made<br/>test: a_draft_needs_a_drafter"]:::tested
  hd -- yes --> sd["stage_draft: the token's embedding into the 1-column round, mtp_position = p - 1 (0 at p = 0)<br/>model.rs:2052, :2005"]
  sd --> cp{"capture?<br/>model.rs:2053"}
  cp -- yes --> dg{"round.draft_graph already captured?<br/>model.rs:2054"}
  dg -- no --> cd["Gpu::host_time(Capture): capture_draft: begin_capture, run_draft, end_capture<br/>model.rs:2055, :2029"]
  cd --> ce{"end_capture ok?<br/>model.rs:2038"}
  ce -- no --> cep["panic: capture the draft's graph<br/>no test"]:::gap
  ce -- yes --> lg
  dg -- yes --> lg["Gpu::launch_graph<br/>model.rs:2063<br/>test: the_drafter_graphs_give_the_bits_of_the_launches_one_by_one"]:::tested
  cp -- no --> rd["run_draft launch by launch (draft_eager, tests only)<br/>model.rs:2065"]
  run(["run_draft(kept, round, previous, logits)<br/>model.rs:2015"]) --> run1["upload_fuse_embedding, gather_hidden (column 0 = state.streams), run_mtp (K and V at slot p - 1), MTP_MIXER mix, LM_HEAD into state.logits<br/>model.rs:2022 to :2026<br/>test: the_drafter_input_matches_the_host"]:::tested
  lg --> w
  rd --> w{"wait for the GPU and copy the guess's scores back ok?<br/>model.rs:2067, :2068"}
  w -- no --> wp["panic: wait for the GPU, or copy the guess's scores back from the GPU<br/>no test"]:::gap
  w -- yes --> top["top_index of the scores: the one guessed token, the main state keeps its bits<br/>model.rs:2071<br/>test: a_draft_changes_no_score, a_check_then_keep_drafts_as_feeding_does"]:::tested
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef bug fill:#fdecea,stroke:#c62828,color:#b71c1c
  classDef dead fill:#eee,stroke:#bbb,color:#888
```

### draft_block — src/gpu/model.rs:2419, draft_block_with — :2393, new_block — :2083, stage_block — :2120, capture_block — :2351, pick_block — :2359

```mermaid
flowchart TD
  db(["draft_block(state, token)<br/>model.rs:2419"]) --> dbw["draft_block_with(state, token, capture = true)<br/>model.rs:2420, :2393"]
  dbw --> hf{"a DFlash drafter?<br/>model.rs:2394"}
  hf -- no --> hfp["panic: the model has no DFlash drafter<br/>test: dflash_block_needs_dflash"]:::tested
  hf -- yes --> bk{"state.block made?<br/>model.rs:2399"}
  bk -- no --> nb["new_block: 8 rows of each buffer, groups = hidden / conv_group_size<br/>model.rs:2083, :2090"]
  nb --> gz{"conv_group_size 0?"}
  gz -- yes --> gzp["! panic: attempt to divide by zero, at the first draft_block of a folder the open took<br/>model.rs:2090, dflash.rs:101<br/>no test"]:::bug
  gz -- no --> pin{"pin and allocate the block's buffers ok?<br/>model.rs:2092 to :2115"}
  pin -- no --> pinp["panic: pin the block's embedding, pin the block's positions, allocate the block's positions, or allocate a buffer on the GPU<br/>no test"]:::gap
  pin -- yes --> sb
  bk -- yes --> sb["Gpu::host_time(Stage): stage_block<br/>model.rs:2400, :2120"]
  sb --> ctx{"position + 8 at most CONTEXT_LIMIT (2048)?<br/>model.rs:2121"}
  ctx -- no --> ctxp["panic: a draft block passes the context<br/>test: dflash_block_refuses_a_block_past_the_context"]:::tested
  ctx -- yes --> rows["row 0 = token, rows 1 to 7 = mask_token_id, each the first hidden values of its embedding row, positions p to p + 7<br/>model.rs:2126 to :2134<br/>test: dflash_block_matches_the_host"]:::tested
  rows --> cp{"capture?<br/>model.rs:2403"}
  cp -- yes --> bg{"block.graph captured?<br/>model.rs:2404"}
  bg -- no --> cb["Gpu::host_time(Capture): capture_block: begin_capture, run_block, end_capture<br/>model.rs:2407, :2351"]
  cb --> cbe{"end_capture ok?<br/>model.rs:2356"}
  cbe -- no --> cbp["panic: capture the block's graph<br/>no test"]:::gap
  cbe -- yes --> lg
  bg -- yes --> lg["Gpu::launch_graph<br/>model.rs:2411<br/>test: dflash_block_graph_gives_the_bits_of_the_launches_one_by_one"]:::tested
  cp -- no --> rb["run_block launch by launch (draft_block_eager, tests only)<br/>model.rs:2413"]
  lg --> sy
  rb --> sy{"wait for the GPU ok?<br/>model.rs:2415"}
  sy -- no --> syp["panic: wait for the GPU<br/>no test"]:::gap
  sy -- yes --> cpy{"pick_block, Gpu::host_time(Copy): the 7 rows of scores and of projections copied back ok?<br/>model.rs:2416, :2359, :2360"}
  cpy -- no --> cpyp["panic: copy the block's scores back from the GPU, or its projections<br/>no test"]:::gap
  cpy -- yes --> cbk{"the predecessor and successor codebooks in the drafter's files?<br/>model.rs:2373 to :2380"}
  cbk -- no --> cbkp["panic: the drafter holds its predecessor codebook, or its successor codebook<br/>x unreachable: check_fits refused a folder without them"]:::dead
  cbk -- yes --> sel["Gpu::host_time(Select): selector::select(token, scores, ranks, top_k, predecessor, successor), src/gpu/selector.rs: 7 tokens<br/>model.rs:2381<br/>test: dflash_block_matches_the_host, dflash_block_changes_no_score_and_no_slot_below_p"]:::tested
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef bug fill:#fdecea,stroke:#c62828,color:#b71c1c
  classDef dead fill:#eee,stroke:#bbb,color:#888
```

### run_block — src/gpu/model.rs:2334, block_attention — :2208, block_column — :2167, grouped_conv — :2138, block_mlp — :2277, block_scores — :2315

```mermaid
flowchart TD
  rb(["run_block(drafter, kept, block)<br/>model.rs:2334"]) --> up["upload the 8 rows into h, the positions<br/>model.rs:2335, :2336"]
  up --> lyr["for each DFlash layer, with its cache<br/>model.rs:2337"]
  lyr --> ba["block_attention: input_layernorm, attention_conv.kernel_projection into dynamic, grouped_conv stage 0, q_proj, q_norm, k_proj, k_norm, v_proj<br/>model.rs:2208 to :2261"]
  ba --> gc{"grouped_conv: the model has DFlash?<br/>model.rs:2149"}
  gc -- no --> gcp["panic: the model has no DFlash drafter<br/>x unreachable: run_block runs only with a drafter"]:::dead
  gc -- yes --> bc["block_column for rows t = 0 to 7 in order: rotary at p + t, kv_append K and V at slot p + t, attend over slots 0 to p + t<br/>model.rs:2262, :2167<br/>test: dflash_block_matches_the_host"]:::tested
  bc --> bo["o_proj, grouped_conv stage 1, added into h<br/>model.rs:2265 to :2274"]
  bo --> bm["block_mlp: post_attention_layernorm, mlp_conv.kernel_projection, grouped_conv stage 0, gate_proj, up_proj, swiglu, down_proj, grouped_conv stage 1, added into h<br/>model.rs:2277 to :2312<br/>test: dflash_block_matches_the_host"]:::tested
  bm --> more{"another DFlash layer?"}
  more -- yes --> lyr
  more -- no --> mk["mark DraftLayers, the final norm into norm_out<br/>model.rs:2341, :2342"]
  mk --> bs["block_scores: rows 1 to 7 of norm_out through LM_HEAD (mark DraftHead) and candidate_selector.hidden_projection (mark DraftProjection)<br/>model.rs:2315 to :2331<br/>test: dflash_block_matches_the_host, timer_marks_follow_the_layers"]:::tested
  bs --> sl["slots p to p + 7 hold the block's K and V until the next fill or block writes over them, slots below p are untouched<br/>test: dflash_block_changes_no_score_and_no_slot_below_p"]:::tested
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef bug fill:#fdecea,stroke:#c62828,color:#b71c1c
  classDef dead fill:#eee,stroke:#bbb,color:#888
```

### scores — src/gpu/model.rs:858, final_mix — :854, feed_fed — :2428, forget — :2460

```mermaid
flowchart TD
  sc(["scores(state)<br/>model.rs:858"]) --> sh["Gpu::host_time(Scores): final_mix, the FINAL_MIXER mix of state.streams in the 1-column round, then LM_HEAD into state.logits<br/>model.rs:859 to :862, :854"]
  sh --> sc2{"copy the scores back ok?<br/>model.rs:866"}
  sc2 -- no --> scp["panic: copy the scores back from the GPU<br/>no test"]:::gap
  sc2 -- yes --> sco["the vocab scores after the last fed or kept token<br/>test: the_scores_on_the_gpu_match_the_key"]:::tested
  ff(["feed_fed(state, token, key_layers)<br/>model.rs:2428"]) --> fl{"check_round_limit: position + 1 at most 2048?<br/>model.rs:2434"}
  fl -- no --> flp["panic: the context holds 2048 tokens<br/>no test through feed_fed"]:::gap
  fl -- yes --> fs["stage_round and upload_inputs on the 1-column round<br/>model.rs:2435, :2436"]
  fs --> fly{"for each layer: over 0?<br/>model.rs:2439"}
  fly -- yes --> fk{"key_layers holds layer - 1, of the streams' length?<br/>model.rs:2443"}
  fk -- no --> fkp["panic: an index out of bounds, or upload the fed input<br/>no test: check_model hands every key layer"]:::gap
  fk -- yes --> fu["the key's input replaces the streams<br/>model.rs:2440 to :2444"]
  fly -- no --> fr
  fu --> fr{"run_layer, then copy the layer's output back ok?<br/>model.rs:2446, :2452"}
  fr -- no --> frp["panic: copy the layer's output back<br/>no test"]:::gap
  fr -- yes --> fd["after the last layer: the round's streams into state.streams, position += 1, each layer's output returned<br/>model.rs:2455 to :2457<br/>test: tiny_model_on_the_gpu_matches_the_key_layer_by_layer, scores_after_feeding_the_key_layers_match_the_key"]:::tested
  fd --> fn["no DFlash fill, no check, no MTP layer, and state.pending left as it was<br/>no test: check_model neither drafts nor checks"]:::gap
  fo(["forget()<br/>model.rs:2460"]) --> fo1["weights.forget(): the model files' pages leave the cache (src/weights.rs)<br/>no test here, check_model calls it after the key runs"]:::gap
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef bug fill:#fdecea,stroke:#c62828,color:#b71c1c
  classDef dead fill:#eee,stroke:#bbb,color:#888
```

### run_layer — src/gpu/model.rs:936, save_tap — :971, block_output — :1003, layer_kind — :613, layer_prefix — :2482

```mermaid
flowchart TD
  rl(["run_layer(kept, round, layer)<br/>model.rs:936"]) --> pl{"a PLE layer (config.ple_layers)?<br/>model.rs:949"}
  pl -- yes --> ps{"kept.ple holds the layer?<br/>model.rs:953"}
  ps -- no --> psp["panic: a PLE layer has a PLE state<br/>test: a_panic_inside_the_capture_ends_it (a state with its PLE cleared)"]:::tested
  ps -- yes --> pss{"round.ple holds the layer?<br/>model.rs:954"}
  pss -- no --> pssp["panic: a PLE layer has PLE scratch<br/>x unreachable: new_round builds it for every PLE layer"]:::dead
  pss -- yes --> ple["ple into spare (graph below), copied back to streams, mark Ple<br/>model.rs:955 to :957<br/>test: ple_on_the_gpu_matches_the_key"]:::tested
  pl -- no --> hm
  ple --> hm["hyper_mix attn_hyper_connection, mark Mixes<br/>model.rs:959, :960"]
  hm --> st{"save_tap: round.dflash there?<br/>model.rs:978"}
  st -- no --> stn["no taps"]
  st -- yes --> sd{"the model has DFlash?<br/>model.rs:985"}
  sd -- no --> sdp["panic: a round with DFlash taps has a DFlash drafter<br/>x unreachable: a DflashRound is built only with a drafter"]:::dead
  sd -- yes --> stl{"for each tap slot: tap = layer?<br/>model.rs:990"}
  stl -- no --> stn
  stl -- yes --> stc["each column's mixed input into its tap row, mark TapsAndFill<br/>model.rs:993 to :999<br/>test: dflash_fill_taps_match_the_key"]:::tested
  stn --> bo
  stc --> bo{"block_output: layer_kind(layer)?<br/>model.rs:1012, :613"}
  bo -- DeltaNet --> dn{"kept.delta holds the layer?<br/>model.rs:1017"}
  dn -- no --> dnp["panic: the model has a DeltaNet state for this layer<br/>x unreachable: kept built one per DeltaNet layer"]:::dead
  dn -- yes --> dnr["delta_net (graph below)<br/>test: delta_net_on_the_gpu_matches_the_key"]:::tested
  bo -- Attention --> at{"kept.attention holds the layer?<br/>model.rs:1025"}
  at -- no --> atp["panic: the model has an attention cache for this layer<br/>x unreachable: kept built one per attention layer, and one under MTP_LAYER with a drafter"]:::dead
  at -- yes --> atr["attention (graph below)<br/>test: attention_on_the_gpu_matches_the_key"]:::tested
  dnr --> ij
  atr --> ij["inject into spare, hyper_mix mlp_hyper_connection, mark Mixes, moe (graph below), inject back into streams, mark Mixes<br/>model.rs:963 to :968<br/>test: hyper_connections_on_the_gpu_match_the_key, tiny_model_on_the_gpu_matches_the_key_layer_by_layer"]:::tested
  lk(["layer_kind(layer), layer_prefix(layer)<br/>model.rs:613, :2482"]) --> lkq{"layer = MTP_LAYER (usize::MAX)?<br/>model.rs:615, :2484"}
  lkq -- yes --> lky["Attention, prefix mtp.layers.0<br/>test: the_drafter_names_are_built_from_the_layer_prefix, the_drafter_writes_slot_p_minus_one_and_not_slot_p"]:::tested
  lkq -- no --> lkn{"layer inside config.layer_kinds?<br/>model.rs:616"}
  lkn -- no --> lknp["panic: an index out of bounds<br/>x unreachable: the callers loop over layer_kinds"]:::dead
  lkn -- yes --> lkk["its kind, prefix model.language_model.layers.N<br/>test: the_drafter_names_are_built_from_the_layer_prefix"]:::tested
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef bug fill:#fdecea,stroke:#c62828,color:#b71c1c
  classDef dead fill:#eee,stroke:#bbb,color:#888
```

### ple — src/gpu/model.rs:688, ple_gated — :703, ple_conv — :746, hyper_mix — :837, mix — :870, inject — :913, rms_norm — :793

```mermaid
flowchart TD
  p(["ple(layer, state, scratch, columns, x, out)<br/>model.rs:688"]) --> pg["ple_gated: key_proj and value_proj of the n-gram rows, norm_key, norm_query of x, ple_gated_value<br/>model.rs:697, :703"]
  pg --> pc["ple_conv: norm_conv, then per column conv_silu over the history, shift_history, the new history copied back<br/>model.rs:746 to :786"]
  pc --> sv{"a check round (saves) and not the last column?<br/>model.rs:787"}
  sv -- yes --> svy["the history into saved[column], made by ensure_saved before the check<br/>test: a_check_then_keep_gives_the_bits_of_feeding_the_kept_tokens"]:::tested
  sv -- no --> svn["no copy<br/>test: ple_on_the_gpu_matches_the_key"]:::tested
  svy --> sum
  svn --> sum["out = x + gated + conv<br/>model.rs:699, :700<br/>test: ple_on_the_gpu_matches_the_key"]:::tested
  hx(["hyper_mix(mix, columns, layer, name, x)<br/>model.rs:837"]) --> mx["mix: hc_norm, input_mix_weight_down, scaled_silu, input_mix_weight_up, hyper_mix_sum into mixed, then block_inject_weight into inject_logits<br/>model.rs:846 to :851, :870<br/>test: hyper_connections_on_the_gpu_match_the_key"]:::tested
  mx --> rn{"rms_norm: the weight's name among the small weights?<br/>model.rs:800"}
  rn -- no --> rnp["panic: the HashMap index, with no message, at the first feed and not at the open<br/>no test: a folder missing a norm"]:::gap
  rn -- yes --> rk{"each launch ok?"}
  rk -- no --> rkp["panic: launch rms_norm_groups, scaled_silu, hyper_mix_sum, hyper_inject, ple_gated_value, conv_silu, shift_history<br/>no test"]:::gap
  rk -- yes --> ijx["inject: hyper_inject of x, the block and the inject logits into out<br/>model.rs:913<br/>test: hyper_connections_on_the_gpu_match_the_key"]:::tested
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef bug fill:#fdecea,stroke:#c62828,color:#b71c1c
  classDef dead fill:#eee,stroke:#bbb,color:#888
```

### delta_net — src/gpu/model.rs:1032, delta_conv — :1069, delta_step — :1114, delta_gated_norm — :1151

```mermaid
flowchart TD
  dn(["delta_net(layer, state, delta, columns, x)<br/>model.rs:1032"]) --> qkv["in_proj_qkv, mark DeltaProjection<br/>model.rs:1040 to :1042"]
  qkv --> dc["delta_conv: per column conv_silu (NO_DILATION 1) over the history, shift_history, the history copied back<br/>model.rs:1043, :1069 to :1104"]
  dc --> s1{"saves and not the last column?<br/>model.rs:1105"}
  s1 -- yes --> s1y["the history into saved[column].1, marks DeltaConvStep and DeltaKeep<br/>test: a_check_then_keep_gives_the_bits_of_feeding_the_kept_tokens"]:::tested
  s1 -- no --> s1n["no copy, mark DeltaConvStep<br/>test: delta_net_on_the_gpu_matches_the_key"]:::tested
  s1y --> ba
  s1n --> ba["in_proj_b, in_proj_a, mark DeltaProjection<br/>model.rs:1044 to :1054"]
  ba --> ds["delta_step: per column delta_net_step on the memory with A_log and dt_bias<br/>model.rs:1055, :1114 to :1141"]
  ds --> s2{"saves and not the last column?<br/>model.rs:1142"}
  s2 -- yes --> s2y["the memory into saved[column].0, marks DeltaConvStep and DeltaKeep<br/>test: a_check_then_keep_gives_the_bits_of_feeding_the_kept_tokens"]:::tested
  s2 -- no --> s2n["no copy<br/>test: delta_net_on_the_gpu_matches_the_key"]:::tested
  s2y --> z
  s2n --> z["in_proj_z, delta_gated_norm (gated_rms_norm), mark DeltaConvStep, out_proj into the block, mark DeltaProjection<br/>model.rs:1056 to :1066, :1151<br/>test: delta_net_on_the_gpu_matches_the_key, timer_marks_follow_the_layers"]:::tested
  z --> lp{"each launch ok?"}
  lp -- no --> lpp["panic: launch conv_silu, launch shift_history, launch delta_net_step, or launch gated_rms_norm<br/>no test"]:::gap
  lp -- yes --> lok["the block of the DeltaNet layer"]
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef bug fill:#fdecea,stroke:#c62828,color:#b71c1c
  classDef dead fill:#eee,stroke:#bbb,color:#888
```

### attention — src/gpu/model.rs:1167, attention_column — :1217, rotary_with — :1261, kv_append — :1283, attend_with — :1318

```mermaid
flowchart TD
  a(["attention(layer, cache, scratch, columns, x)<br/>model.rs:1167"]) --> pj["q_proj (query and gate), split_query_gate, q_norm, k_proj, k_norm, v_proj, mark AttentionProjection<br/>model.rs:1175 to :1203"]
  pj --> col["attention_column for each column in order<br/>model.rs:1204, :1217"]
  col --> ro["rotary of the query and the key at the column's position, inv_freq of rotary_dims<br/>model.rs:1227, :1230, :1261"]
  ro --> kv["kv_append K and V at slot = position<br/>model.rs:1232, :1233, :1283"]
  kv --> at["attend over slots 0 to position: a later column sees the earlier columns of its round<br/>model.rs:1235, :1318<br/>test: a_round_attention_gives_the_bits_of_each_column_one_by_one"]:::tested
  at --> lst{"position = 2047, the last slot?"}
  lst -- yes --> lsy["in range: the kernel's scores hold CONTEXT_LIMIT<br/>test: attention_at_the_last_position_of_the_cache_is_in_range"]:::tested
  lst -- no --> lsn{"position over 2047?"}
  lsn -- yes --> lsx["x unreachable: check_round_limit and stage_block refuse it first"]:::dead
  lsn -- no --> lso["test: attention_on_the_gpu_matches_the_key"]:::tested
  lsy --> gt
  lso --> gt["mul_sigmoid with the gate, mark AttentionAttend, o_proj into the block, mark AttentionProjection<br/>model.rs:1207 to :1214<br/>test: attention_on_the_gpu_matches_the_key"]:::tested
  gt --> lk{"each launch ok?"}
  lk -- no --> lkp["panic: launch split_query_gate, rotary, kv_append, attend, or mul_sigmoid<br/>no test"]:::gap
  lk -- yes --> lok["the block of the attention layer"]
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef bug fill:#fdecea,stroke:#c62828,color:#b71c1c
  classDef dead fill:#eee,stroke:#bbb,color:#888
```

### moe — src/gpu/model.rs:1356, read_router — :1373, moe_batched — :1389, moe_one_by_one — :1410, routed_expert — :1433, shared_expert — :1456, expert_multiply — :1485

```mermaid
flowchart TD
  m(["moe(kept, scratch, layer, x)<br/>model.rs:1356"]) --> rt["the router: gate.weight into scratch.router<br/>model.rs:1357"]
  rt --> tn{"tensor(experts.gate_up_proj) in the files?<br/>model.rs:1359, :668"}
  tn -- no --> tnp["panic: the model reads only weights that its files hold<br/>no test"]:::gap
  tn -- yes --> dt{"its dtype?<br/>model.rs:1359"}
  dt -- "U8 (4-bit)" --> b["mark Router, moe_batched<br/>model.rs:1361, :1362, :1389"]
  b --> bs["shared_expert, mark SharedExpert, Gpu::choose_experts, Gpu::multiply_experts, Gpu::combine_experts with the shared gate into the block, mark Experts<br/>model.rs:1397 to :1407<br/>test: a_round_reads_each_expert_once, a_state_reports_the_experts_it_picked"]:::tested
  dt -- BF16 --> rr{"read_router: copy the scores into the pinned host buffer and wait, ok?<br/>model.rs:1365, :1373"}
  rr -- no --> rrp["panic: copy the router's scores back, or wait for the router's scores<br/>no test"]:::gap
  rr -- yes --> pk["pick_experts on the CPU (src/cpu/router.rs), one column: a BF16 round holds one token<br/>model.rs:1366"]
  pk --> ob["moe_one_by_one: zero the block, each chosen expert's routed_expert then add_scaled by its weight, then shared_expert and add_sigmoid_scaled<br/>model.rs:1367, :1410 to :1430"]
  ob --> em{"expert_multiply: the expert tensor BF16?<br/>model.rs:1493"}
  em -- yes --> emy["slice expert N's bytes, Gpu::multiply_bf16_expert<br/>model.rs:1494 to :1504<br/>test: moe_on_the_gpu_matches_the_key"]:::tested
  em -- no --> emp["panic: NAME is DTYPE, want BF16 (gate_up_proj BF16 but down_proj not)<br/>model.rs:1506<br/>no test"]:::gap
  dt -- "any other" --> op["panic: experts are DTYPE, want BF16 or U8, at the first feed and not at the open<br/>model.rs:1369<br/>no test"]:::gap
  ob --> zb{"zero the MoE block, and each launch, ok?<br/>model.rs:1420"}
  zb -- no --> zbp["panic: zero the MoE block, launch swiglu, launch add_scaled, or launch add_sigmoid_scaled<br/>no test"]:::gap
  zb -- yes --> zok["the block of the MoE<br/>test: moe_on_the_gpu_matches_the_key"]:::tested
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef bug fill:#fdecea,stroke:#c62828,color:#b71c1c
  classDef dead fill:#eee,stroke:#bbb,color:#888
```

## Settings in the code

| Constant | Value | Where | What a wrong value does |
|---|---|---|---|
| `DFLASH_DIR` | `/home/user/models/qwen4-dflash2` | `src/answer.rs:11` | with `model.safetensors` there, every open of `open_model` takes the DFlash drafter and turns MTP off; a folder that does not fit stops `generate`, `serve` and `profile` |
| `OURS_DIR` | `/home/user/models/qwen4-ours` | `src/answer.rs:10` | the model every binary opens |
| `USE_FILE` | `expert-use.txt` beside the model | `src/gpu/expert_use.rs:3` | missing: the experts are placed by layer; malformed: the open is refused |
| `ROUND_WIDTH` | 8 | `src/gpu/mod.rs:68` | the widest round and check; the DFlash `block_size` must equal it |
| `CONTEXT_LIMIT` | 2048 | `src/cpu/model.rs:11` | the cache length and the shared scores of `attend`; past it a feed, a check or a block panics |
| `MAX_HEAD_DIM` | 256 | `src/gpu/mod.rs:65` | `attend`'s shared query head; checked for the model, not for DFlash |
| `DELTA_SLICES`, `BLOCK_THREADS` | 4, 256 | `src/gpu/mod.rs:66`, `:58` | the DeltaNet kernel's split; a value head the open refuses |
| `CHOSEN_EXPERTS` | 8 | `src/gpu/mod.rs:67` | a 4-bit model with another `num_experts_per_tok` is refused |
| `DRAFTER_EXPERTS` | `mtp.layers.0.mlp.experts.gate_up_proj` | `src/gpu/model.rs:25` | the one name that turns the MTP drafter on |
| `MTP_LAYER` | `usize::MAX` | `src/gpu/model.rs:24` | the key of the MTP layer's cache and its name prefix `mtp.layers.0` |
