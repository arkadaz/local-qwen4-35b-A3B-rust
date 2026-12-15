# Tree: the GPU card

The function graphs of the GPU card: `src/gpu/mod.rs` up to its tests (lines 1 to 2925: the kernels, opening the card, placing the 4-bit experts, multiplying, graph capture, the timer marks), the DFlash token selector `src/gpu/selector.rs`, the expert use file `src/gpu/expert_use.rs` and `src/gpu/timer.rs`. They are drawn from the code as built now, in the form of `docs/agent/tree.md`: one graph a section, and every leaf names the test that runs it (`test:`), `no test`, a bug (`!`) or a path that cannot be reached (`x unreachable:`). A line number without a file is in the file of the section's first function. A test named without a file is in `src/gpu/mod.rs` (or in the section's own file); one in `src/gpu/model.rs` says so. Every `expect` and `panic!` stops the program on purpose (memory note simple-code), so a failed launch, upload or copy is drawn only where it is a case of its own. The rules these graphs carry are in `docs/agent/behavior/gpu.md`; the model's graphs (`src/gpu/model.rs`) are in `docs/agent/tree/gpu-model.md`.

Other code calls in through `Gpu::open_with_dflash` (gpu/model.rs:279), `multiply`, `multiply_bf16_expert`, `expert_work`, `choose_experts`, `multiply_experts`, `combine_experts`, `read_counts`, `read_pick_homes`, `placement`, `begin_capture`, `end_capture`, `launch_graph`, `start_timer`, `take_timings`, `mark`, `host_time`, the kernels through `gpu.module`, `PickHomes::since` (src/bin/profile.rs:85), `selector::select` (gpu/model.rs:2382), `read_use` (gpu/model.rs:272), and `placing_order` and `share_in_vram` (src/bin/record_expert_use.rs).

### Gpu::start — src/gpu/mod.rs:1757, open — :1785, open_with_use — :1789, open_with_dflash — :1797, load_weights — :1812, load_groups — :1825

```mermaid
flowchart TD
  gopen(["Gpu::open(weights)"]) --> withuse["open_with_use(weights, None, None)<br/>:1786"]
  withuse --> withdf(["open_with_dflash(weights, budget, uses, dflash)<br/>caller: gpu/model.rs:279"])
  withdf --> ctx{"start: CudaContext::new(GPU 0)?<br/>:1758"}
  ctx -- Err --> ctxe["Err: open GPU 0: error<br/>no test"]:::gap
  ctx -- Ok --> kern{"kernels::load?<br/>:1762"}
  kern -- Err --> kerne["Err: load the kernels: error<br/>no test"]:::gap
  kern -- Ok --> strm{"ctx.new_stream()?<br/>:1766"}
  strm -- Err --> strme["Err: make the stream: error<br/>no test"]:::gap
  strm -- Ok --> stand{"the stand-in: one zeroed 4-word vector<br/>:1770"}
  stand -- Err --> stande["Err: allocate the stand-in records: error<br/>no test"]:::gap
  stand -- Ok --> card["a Gpu with no matrices, no experts, the timer off<br/>test: bf16_matvec_on_the_gpu_matches_the_cpu"]:::tested
  card --> groups{"load_weights: expert_groups(weights)<br/>:1819"}
  groups -- Err --> groupse["Err passed on, see expert_groups<br/>test: a_group_without_its_down_tensor_is_refused"]:::tested
  groups -- "Ok(groups)" --> bits{"load_groups: any 4-bit expert group?<br/>:1833"}
  bits -- yes --> eight["eight_bit: every dense matrix in int8<br/>test: a_four_bit_model_holds_int8_matrices_and_a_bf16_model_holds_bf16 (gpu/model.rs)"]:::tested
  bits -- no --> sixteen["every dense matrix in BF16<br/>test: a_four_bit_model_holds_int8_matrices_and_a_bf16_model_holds_bf16 (gpu/model.rs)"]:::tested
  eight --> parts["groups under mtp. are the drafter's, the rest the layers'<br/>:1834"]
  sixteen --> parts
  parts --> dflash{"a DFlash folder given?<br/>:1837"}
  dflash -- yes --> drop["the drafter's groups dropped, reserve 1.5 GiB<br/>test: dflash_open_loads_no_mtp (gpu/model.rs)"]:::tested
  dflash -- no --> keep["the drafter's groups kept, reserve 1 GiB<br/>test: dflash_open_keeps_the_reserve"]:::tested
  drop --> porder{"placing_order(uses, experts in each layer)<br/>:1842"}
  keep --> porder
  porder -- Err --> pordere["Err: the use file does not fit the model, before any upload<br/>test: a_bad_use_file_stops_the_open (gpu/model.rs)"]:::tested
  porder -- Ok --> upw{"upload_weights<br/>:1843"}
  upw -- Err --> upwe["Err passed on, see upload_matrices<br/>test: a_matrix_whose_cols_are_not_a_multiple_of_16_is_refused_in_8_bits"]:::tested
  upw -- Ok --> drafter{"place_drafter: every drafter expert in VRAM<br/>:1844"}
  drafter -- Err --> drafte["Err: an upload or a pin failed<br/>no test"]:::gap
  drafter -- Ok --> place["place_groups(layers, budget, order, reserve)<br/>:1846, see place_groups<br/>test: a_use_file_beside_a_model_places_by_use (gpu/model.rs)"]:::tested
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef bug fill:#fdecea,stroke:#c62828,color:#b71c1c
  classDef dead fill:#eee,stroke:#bbb,color:#888
```

### upload_weights — src/gpu/mod.rs:1856, upload_matrices — :1868, upload_dflash — :1903, is_matrix_in_vram — :1676, is_dflash_matrix — :1684, bf16_matrix_on_card — :1691, int8_matrix_on_card — :1707, int8_matrix — :1741

```mermaid
flowchart TD
  upw(["upload_weights(weights, eight_bit, dflash)"]) --> mats["upload_matrices(weights, eight_bit, with_mtp = no DFlash folder)<br/>:1862"]
  mats --> each{"for each tensor: is_matrix_in_vram, and mtp. allowed?<br/>:1876"}
  each -- "not BF16 with 2 dims" --> skipkind["skipped: the experts, norms, vectors<br/>test: a_four_bit_model_holds_int8_matrices_and_a_bf16_model_holds_bf16 (gpu/model.rs)"]:::tested
  each -- "embed in the name, not under mtp." --> skipembed["skipped: the embeddings stay in the files<br/>test: a_drafter_matrix_is_in_vram_and_an_embedding_or_indexer_is_not"]:::tested
  each -- ".indexer. in the name" --> skipidx["skipped<br/>test: an_indexer_matrix_is_not_uploaded"]:::tested
  each -- "starts model.visual." --> skipvis["skipped: the vision tower<br/>no test"]:::gap
  each -- "under mtp. with a DFlash folder" --> skipmtp["skipped: the MTP drafter is not loaded<br/>test: dflash_open_loads_no_mtp (gpu/model.rs)"]:::tested
  each -- "a matrix to upload" --> kind{"eight_bit?<br/>:1882"}
  kind -- no --> bfup{"bf16_matrix_on_card: upload the bytes<br/>:1692"}
  bfup -- Err --> bfupe["Err: upload NAME: error; the first failure ends the loop<br/>no test"]:::gap
  bfup -- Ok --> bfcast{"view as u16 words<br/>:1696"}
  bfcast -- Err --> bfcaste["Err: NAME is not whole bf16 values<br/>x unreachable: a 2-dim BF16 tensor has an even byte count"]:::dead
  bfcast -- Ok --> bfok["a BF16 Matrix of rows x cols<br/>test: a_matrix_in_vram_matches_the_cpu_for_every_shape"]:::tested
  kind -- yes --> cols{"int8_matrix_on_card: cols a multiple of 16?<br/>:1710"}
  cols -- no --> colse["Err: NAME: the 8-bit kernels need cols to be a multiple of 16, got R x C<br/>test: a_matrix_whose_cols_are_not_a_multiple_of_16_is_refused_in_8_bits"]:::tested
  cols -- yes --> quant["int8_matrix: rayon jobs of 256 rows, quantize_int8_rows:<br/>scale = largest abs value ÷ 127, a zero row has scale 0<br/>:1741"]
  quant --> up8{"upload the codes, view as u32 words, upload the row scales<br/>:1717, :1721, :1725"}
  up8 -- "an upload fails" --> up8e["Err: upload NAME, or upload the row scales of NAME<br/>no test"]:::gap
  up8 -- "the view fails" --> up8v["Err: NAME is not whole 32-bit words<br/>x unreachable: cols is a multiple of 16"]:::dead
  up8 -- Ok --> ok8["an int8 Matrix with one f32 scale a row<br/>test: the_int8_kernels_match_the_cpu_for_the_model_shapes"]:::tested
  mats -- "all Ok" --> dfl{"upload_dflash: a DFlash folder given?<br/>:1904"}
  dfl -- no --> dflno["Ok<br/>test: a_four_bit_model_holds_int8_matrices_and_a_bf16_model_holds_bf16 (gpu/model.rs)"]:::tested
  dfl -- yes --> dfm{"is_dflash_matrix: BF16, 2 dims, not one of the two codebooks?<br/>:1684"}
  dfm -- "a codebook" --> dfcb["skipped: the selector reads it from the mapped file<br/>test: dflash_open_puts_the_weights_on_the_card (gpu/model.rs)"]:::tested
  dfm -- "a matrix" --> df8["int8_matrix_on_card, held as dflash.NAME, 8 bits even for a BF16 model<br/>test: dflash_open_puts_the_weights_on_the_card (gpu/model.rs)"]:::tested
  dfm -- "an upload fails" --> dfe["the first failure ends the loop, Err passed on<br/>no test"]:::gap
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef bug fill:#fdecea,stroke:#c62828,color:#b71c1c
  classDef dead fill:#eee,stroke:#bbb,color:#888
```

### expert_groups — src/gpu/mod.rs:2717, expert_source — :2739, group_by_layer — :2767, expert_group — :2793, fits_together — :2831, group_name — :2911, layer_number — :2918, ExpertGroup::experts — :1660, record_bytes — :1671

```mermaid
flowchart TD
  start(["expert_groups(weights)"]) --> pick["the tensors of dtype U8 with 3 dims<br/>:2721"]
  pick --> any{"any?"}
  any -- no --> none["Ok(no groups): a BF16 model<br/>test: a_four_bit_model_holds_int8_matrices_and_a_bf16_model_holds_bf16 (gpu/model.rs)"]:::tested
  any -- yes --> bscale{"expert_source: NAME.block_scales in the set?<br/>:2744"}
  bscale -- no --> bscalee["Err: experts NAME: reason; the first failure ends the loop<br/>no test"]:::gap
  bscale -- yes --> tscale{"NAME.tensor_scales in the set?<br/>:2749"}
  tscale -- no --> tscalee["Err: experts NAME: reason<br/>no test"]:::gap
  tscale -- yes --> chunks["tensor scales read 4 bytes at a time, rows = shape[1], cols = shape[2] × 2<br/>:2753"]
  chunks -.-> tail["a tail of 1 to 3 bytes in the scales file is dropped with no word<br/>no test"]:::gap
  chunks --> key["group_by_layer: key (layer_number, group_name), BTreeMap order<br/>:2772"]
  key --> gname{"group_name: a dot in the name?<br/>:2912"}
  gname -- yes --> gdot["the name up to the last dot<br/>test: experts_go_to_vram_in_order_while_the_budget_lasts"]:::tested
  gname -- no --> gall["the whole name; the member then fits neither suffix below<br/>no test"]:::gap
  key --> lnum{"layer_number: a part after layers that parses?<br/>:2920"}
  lnum -- yes --> lyes["that number: layer 2 sorts before layer 10<br/>test: experts_go_to_vram_in_order_while_the_budget_lasts"]:::tested
  lnum -- no --> lno["0 with no word, so the group sorts with layer 0<br/>no test"]:::gap
  key --> member{"expert_group, each group in key order:<br/>each member ends .gate_up_proj or .down_proj?<br/>:2800"}
  member -- "neither" --> neither["Err: experts GROUP: NAME is neither gate_up_proj nor down_proj<br/>no test"]:::gap
  member -- "a second gate_up_proj" --> twice["x unreachable: a member is GROUP.gate_up_proj, and a set holds each name once"]:::dead
  member -- "one of the two missing" --> missing["Err: experts GROUP: needs one gate_up_proj and one down_proj<br/>test: a_group_without_its_down_tensor_is_refused"]:::tested
  member -- "both" --> fits{"fits_together: down rows = gate_up cols, gate_up rows = 2 × down cols,<br/>the same count of tensor scales?<br/>:2832"}
  fits -- no --> fitse["Err: experts GROUP: gate_up_proj and down_proj have different shapes<br/>no test"]:::gap
  fits -- yes --> grp["an ExpertGroup; experts() is the count of gate_up tensor scales, not shape[0];<br/>record_bytes = the four byte runs ÷ experts()<br/>:1661, :1672"]
  grp --> count{"tensor scales against shape[0]"}
  count -- "equal" --> right["one record an expert<br/>test: experts_go_to_vram_in_order_while_the_budget_lasts"]:::tested
  count -- "0 scales" --> zero["record_bytes divides by 0 in insert_layer (:2058): a panic with no word on the file<br/>no test"]:::gap
  count -- "another count" --> other["records cut at the wrong size, no check against shape[0]<br/>no test: quantize writes one scale an expert"]:::gap
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef bug fill:#fdecea,stroke:#c62828,color:#b71c1c
  classDef dead fill:#eee,stroke:#bbb,color:#888
```

### place_groups — src/gpu/mod.rs:1933, reserve_bytes — :2692, expert_budget — :2700, free_vram_bytes — :2707, place_by_budget — :1962, in_vram_by_group — :2837, place_drafter — :1950, place_each — :1973, placing_order — src/gpu/expert_use.rs:63

```mermaid
flowchart TD
  start(["place_groups(weights, layers, budget, order, reserve)"]) --> empty{"any layer group?<br/>:1941"}
  empty -- no --> none["Ok: nothing to place<br/>test: a_four_bit_model_holds_int8_matrices_and_a_bf16_model_holds_bf16 (gpu/model.rs)"]:::tested
  empty -- yes --> given{"expert_budget: a budget given?<br/>:2701"}
  given -- "Some(bytes)" --> bytes["the budget is bytes; the reserve is not taken<br/>test: experts_go_to_vram_in_order_while_the_budget_lasts"]:::tested
  given -- None --> free{"free_vram_bytes: cuMemGetInfo_v2<br/>:2710"}
  free -- Err --> freee["Err: read the free VRAM: error<br/>no test"]:::gap
  free -- Ok --> sub{"free VRAM, read after the matrices and the drafter are up,<br/>at least the reserve (1 GiB, 1.5 GiB with DFlash)?<br/>:2703"}
  sub -- yes --> subyes["the budget is free VRAM less the reserve<br/>no test: generate and serve open this way, every test gives a budget"]:::gap
  sub -- no --> subno["saturating_sub gives 0: every expert pinned, no word<br/>no test"]:::gap
  bytes --> walk
  subyes --> walk
  subno --> walk["place_by_budget: in_vram_by_group over the placing order<br/>:1969"]
  walk --> porder{"placing_order: a use file?<br/>expert_use.rs:67"}
  porder -- no --> bylayer["layer by layer, expert 0 up<br/>test: experts_go_to_vram_in_order_while_the_budget_lasts"]:::tested
  porder -- yes --> byuse["most picked first, a tie by layer, then number<br/>test: a_use_file_beside_a_model_places_by_use (gpu/model.rs)"]:::tested
  bylayer --> fit{"for each (layer, number): VRAM not yet full and the record fits what is left?<br/>:2850"}
  byuse --> fit
  fit -- yes --> invram["in VRAM, its bytes taken from what is left<br/>test: experts_go_to_vram_in_order_while_the_budget_lasts"]:::tested
  fit -- no --> full["pinned, and VRAM counts as full for every later record, even a smaller one<br/>test: a_group_after_one_that_does_not_fit_goes_to_pinned_ram"]:::tested
  invram --> each
  full --> each["place_each: groups zipped with their flags, in layer order<br/>:1980"]
  each --> pg{"place_group for each group, see place_group"}
  pg -- Err --> pge["the first failure ends the loop, Err passed on<br/>no test"]:::gap
  pg -- Ok --> pgok["Ok<br/>test: experts_go_to_vram_in_order_while_the_budget_lasts"]:::tested
  drafter(["place_drafter(weights, drafter groups)"]) --> whole["every drafter expert in VRAM, no budget, before the layers' budget is read<br/>:1955<br/>test: the_drafter_experts_are_whole_in_vram_and_outside_the_placement (gpu/model.rs)"]:::tested
  whole --> each
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef bug fill:#fdecea,stroke:#c62828,color:#b71c1c
  classDef dead fill:#eee,stroke:#bbb,color:#888
```

### place_group — src/gpu/mod.rs:1995, split_numbers — :2861, upload_vram — :2014, pin_records — :2034, write_records — :2890, copy_expert — :2906, insert_layer — :2051, homes_of — :2874, placement — :2089

```mermaid
flowchart TD
  start(["place_group(weights, group, in_vram flags)"]) --> split["split_numbers: the numbers in VRAM, the numbers pinned<br/>:2861"]
  split --> anyv{"upload_vram: any number in VRAM?<br/>:2019"}
  anyv -- no --> novram["no VRAM records; the kernels get the stand-in<br/>test: a_group_after_one_that_does_not_fit_goes_to_pinned_ram"]:::tested
  anyv -- yes --> wrv["write_records into one host vector, then upload it<br/>:2023, :2024"]
  wrv --> upv{"upload"}
  upv -- Err --> upve["Err: upload GROUP: error<br/>no test"]:::gap
  upv -- Ok --> castv{"view as u32 words<br/>:2028"}
  castv -- Err --> castve["Err: view the records of GROUP as words<br/>no test: only a record that is not whole words reaches it"]:::gap
  castv -- Ok --> anyp
  novram --> anyp{"pin_records: any number pinned?<br/>:2039"}
  anyp -- no --> nopin["no pinned records<br/>test: experts_go_to_vram_in_order_while_the_budget_lasts"]:::tested
  anyp -- yes --> pin{"PinnedHostBuffer::zeroed of numbers × record bytes<br/>:2043"}
  pin -- Err --> pine["Err: pin BYTES bytes of GROUP: error<br/>no test"]:::gap
  pin -- Ok --> wrp["write_records straight into the pinned buffer<br/>test: a_layer_split_between_vram_and_pinned_ram_gives_the_bits_of_a_layer_in_vram"]:::tested
  nopin --> ins
  wrp --> ins["insert_layer<br/>:2051"]
  ins --> mtp{"group under mtp.?<br/>:2061"}
  mtp -- yes --> mtpyes["left out of the Placement report<br/>test: the_drafter_experts_are_whole_in_vram_and_outside_the_placement (gpu/model.rs)"]:::tested
  mtp -- no --> mtpno["Placement: counts and bytes in VRAM and pinned added<br/>test: experts_go_to_vram_in_order_while_the_budget_lasts"]:::tested
  mtpyes --> homes
  mtpno --> homes["homes_of: a VRAM expert gets its VRAM slot, a pinned one 2^31 OR its pinned slot;<br/>homes and both tensor-scale vectors uploaded<br/>:2874, :2070-:2077"]
  homes --> forget{"weights.forget(): drop the file pages read so far<br/>:2006"}
  forget -- Err --> forgete["Err passed on<br/>no test"]:::gap
  forget -- Ok --> held["Ok: the layer held by its group name<br/>test: a_layer_split_between_vram_and_pinned_ram_gives_the_bits_of_a_layer_in_vram"]:::tested
  wr(["write_records(target, group, numbers)"]) --> rec["one record a number: gate_up codes, gate_up block scales,<br/>down codes, down block scales, each run cut as its tensor's bytes ÷ experts<br/>:2895"]
  rec --> slice{"copy_expert: the run inside its tensor?<br/>:2908"}
  slice -- yes --> copied["copied<br/>test: the_expert_kernels_match_the_dequantized_experts_at_the_real_widths"]:::tested
  slice -- no --> sliceno["x unreachable: number is below experts and each run is bytes ÷ experts"]:::dead
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef bug fill:#fdecea,stroke:#c62828,color:#b71c1c
  classDef dead fill:#eee,stroke:#bbb,color:#888
```

### matrix — src/gpu/mod.rs:2136, multiply — :2143, checked_columns — :1587, bf16_kernel_for — :1553, int8_kernel_for — :1569, launch_bf16 — :2155, launch_int8 — :2192, launch_int8_matmul — :2240, multiply_bf16_expert — :2301

```mermaid
flowchart TD
  mul(["multiply(name, x, y)<br/>caller: gpu/model.rs, every dense matrix"]) --> held{"matrix: name in VRAM?<br/>:2137"}
  held -- no --> heldno["panics: no matrix named NAME in VRAM<br/>no test"]:::gap
  held -- yes --> fits{"checked_columns: columns = x ÷ cols; x whole columns, y = columns × rows,<br/>1 to 8 columns, BF16 only 1?<br/>:1593"}
  fits -- "x not whole, y wrong, or 9 and up" --> shape["panics: multiply NAME (R x C): x has X values and y Y, a launch takes 1 to 8 columns, BF16 only 1<br/>test: a_multiply_of_the_wrong_shape_is_refused"]:::tested
  fits -- "BF16 with 2 to 8 columns" --> bfmany["panics, the same words<br/>test: a_bf16_matrix_takes_one_column"]:::tested
  fits -- "0 columns: x shorter than cols" --> zero["panics, the same words<br/>no test"]:::gap
  fits -- yes --> kind{"the weights' kind and columns<br/>:2146"}
  kind -- "BF16" --> bk{"bf16_kernel_for: cols a multiple of 8 and at least 256?<br/>:1554"}
  bk -- no --> warp["bf16_matvec_warp: a warp a row<br/>test: a_matrix_in_vram_matches_the_cpu_for_every_shape"]:::tested
  bk -- yes --> brows{"rows at most 512?<br/>:1557"}
  brows -- yes --> block["bf16_matvec_block: 256 threads a row<br/>test: the_wide_bf16_kernels_match_the_cpu_for_the_model_shapes"]:::tested
  brows -- no --> wide["bf16_matvec_wide: a warp a row, 8 values a load<br/>test: the_wide_bf16_kernels_match_the_cpu_for_the_model_shapes"]:::tested
  kind -- "int8, 1 column" --> ik{"int8_kernel_for: rows at most 512?<br/>:1570"}
  ik -- yes --> iblock["int8_matvec_block<br/>test: the_int8_kernels_match_the_cpu_for_the_model_shapes"]:::tested
  ik -- no --> iwide["int8_matvec_wide<br/>test: the_int8_kernels_match_the_cpu_for_the_model_shapes"]:::tested
  kind -- "int8, 2 to 8 columns" --> mk{"int8_kernel_for: rows at most 512?"}
  mk -- yes --> mblock["int8_matmul_block<br/>test: the_int8_matmul_gives_the_bits_of_the_matvec"]:::tested
  mk -- no --> mwide["int8_matmul_wide: 2 rows a warp, rows.div_ceil(2) warps<br/>test: the_int8_matmul_gives_the_bits_of_the_matvec"]:::tested
  kind -.-> wrongkind["launch_bf16 given int8 weights, or launch_int8 and launch_int8_matmul given BF16: a panic<br/>x unreachable: multiply picks the launch by the weights' kind (:2165, :2202, :2250)"]:::dead
  expert(["multiply_bf16_expert(bytes, rows, cols, x, y)<br/>caller: gpu/model.rs:1504, a BF16 model's expert"]) --> once["W uploaded for this one call, bf16_matvec a thread a row,<br/>then the stream waited on<br/>:2309, :2321<br/>test: a_bf16_expert_on_the_gpu_is_multiplied_by_the_gpu"]:::tested
  expert -.-> incap["inside a graph capture the wait would fail<br/>x unreachable: only a model with 4-bit experts captures (gpu/model.rs:260)"]:::dead
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef bug fill:#fdecea,stroke:#c62828,color:#b71c1c
  classDef dead fill:#eee,stroke:#bbb,color:#888
```

### bf16_matvec — src/gpu/mod.rs:121, bf16_matvec_warp — :139, bf16_matvec_wide — :157, bf16_matvec_block — :176, stride_sum — :201, store_warp_total — :216

```mermaid
flowchart TD
  one(["bf16_matvec: a thread a row, test and BF16 experts only"]) --> onein{"y.get_mut(row): row inside y?<br/>:124"}
  onein -- no --> oneout["returns: threads of the last block past the rows<br/>test: bf16_matvec_on_the_gpu_matches_the_cpu"]:::tested
  onein -- yes --> onesum["cols added in order, w read as little-endian byte pairs<br/>test: a_bf16_expert_on_the_gpu_is_multiplied_by_the_gpu"]:::tested
  warp(["bf16_matvec_warp: a warp a row"]) --> wrow{"row inside y?<br/>:145"}
  wrow -- yes --> wsum["lane l adds cols l, l + 32, ...; reduce_sum_f32 adds the lanes<br/>test: a_matrix_in_vram_is_added_by_lane_and_then_by_warp"]:::tested
  wrow -- no --> wzero["sum 0"]
  wide(["bf16_matvec_wide: a warp a row, 8-value loads"]) --> wv{"w seen as 8-value vectors?<br/>:162"}
  wv -- no --> wvno["returns, y keeps its old values with no word<br/>x unreachable: chosen only for cols a multiple of 8, and device buffers start aligned"]:::dead
  wv -- yes --> widerow{"row inside y?<br/>:167"}
  widerow -- yes --> widesum["stride_sum: lane l takes loads l, l + 32, ...<br/>test: the_wide_bf16_kernels_match_the_cpu_for_the_model_shapes"]:::tested
  widerow -- no --> wzero
  wsum --> store{"store_warp_total: a warp index, and a slot in y?<br/>:217, :221"}
  widesum --> store
  wzero --> store
  store -- "both" --> stored["y[row] = the warp total<br/>test: a_matrix_in_vram_matches_the_cpu_for_every_shape"]:::tested
  store -- "no slot" --> past["returns: warps past the last row (700 rows)<br/>test: the_wide_bf16_kernels_match_the_cpu_for_the_model_shapes"]:::tested
  store -- "no warp index" --> nowarp["x unreachable: the launch is whole warps"]:::dead
  block(["bf16_matvec_block: 256 threads a row"]) --> bv{"w seen as 8-value vectors?<br/>:180"}
  bv -- no --> bvno["returns, y untouched<br/>x unreachable: as for the wide kernel"]:::dead
  bv -- yes --> bsum["stride_sum with step 256, warp totals in shared memory, sync<br/>:186-:191"]
  bsum --> bt{"thread 0 and row inside y?<br/>:192"}
  bt -- yes --> bdone["the 8 warp totals added in warp order: the same bits every run<br/>test: the_block_kernel_adds_the_warp_sums_in_warp_order<br/>test: the_block_kernel_gives_the_same_bits_twice"]:::tested
  bt -- "row past y" --> bpast["x unreachable: the launch has one block a row"]:::dead
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef bug fill:#fdecea,stroke:#c62828,color:#b71c1c
  classDef dead fill:#eee,stroke:#bbb,color:#888
```

### int8_matvec_wide — src/gpu/mod.rs:229, int8_matvec_block — :260, int8_stride_sum — :295, int8_matmul_wide — :313, int8_warp_sums — :356, add_group_to_rows — :384, int8_matmul_block — :417, int8_stride_sums — :463, add_word — :495, reduce_columns — :505

```mermaid
flowchart TD
  vw(["int8_matvec_wide: a warp a row"]) --> vwv{"w as 16-byte vectors, x as 4-float quads?<br/>:240, :245"}
  vwv -- no --> vwno["returns, y untouched<br/>x unreachable: cols is a multiple of 16 (:1710) and device buffers start aligned"]:::dead
  vwv -- yes --> vwr{"row inside the matrix?<br/>:250"}
  vwr -- yes --> vws["int8_stride_sum: lane l takes vectors l, l + 32, ...; a byte is a signed code × x;<br/>the warp total × the row scale<br/>test: the_int8_kernels_match_the_cpu_for_the_model_shapes"]:::tested
  vwr -- no --> vwz["sum 0, scale 0; store_warp_total finds no slot<br/>test: the_int8_kernels_match_the_cpu_for_the_model_shapes"]:::tested
  vb(["int8_matvec_block: 256 threads a row"]) --> vbv{"vectors and quads?<br/>:270, :276"}
  vbv -- no --> vbno["returns<br/>x unreachable: as above"]:::dead
  vbv -- yes --> vbt{"after the sync: thread 0 and row inside y?<br/>:286"}
  vbt -- yes --> vby["8 warp totals in warp order × the row scale: the same bits every run<br/>test: the_int8_kernels_give_the_same_bits_twice"]:::tested
  vbt -- "row past y" --> vbx["x unreachable: one block a row"]:::dead
  mw(["int8_matmul_wide: a warp, 2 rows, 1 to 8 columns"]) --> mwv{"vectors and quads?<br/>:326, :330"}
  mwv -- no --> mwno["returns<br/>x unreachable: as above"]:::dead
  mwv -- yes --> mwr{"int8_warp_sums: each of the warp's 2 rows inside the matrix?<br/>:372, :339"}
  mwr -- "both" --> mwb["one code load serves every column below columns (add_group_to_rows :399)<br/>test: the_int8_matmul_gives_the_bits_of_the_matvec"]:::tested
  mwr -- "the second past the end" --> mwo["its words stay 0 and its row is not written (601 rows)<br/>test: the_int8_matmul_gives_the_bits_of_the_matvec"]:::tested
  mwr -- "neither: a warp past the rows" --> mwz["no load, no write<br/>test: the_int8_matmul_gives_the_bits_of_the_matvec"]:::tested
  mwb --> mwred["reduce_columns: a warp sum for each column below columns;<br/>lane 0 writes y[column × rows + row] × the row scale<br/>test: the_int8_matmul_gives_the_bits_of_the_matvec"]:::tested
  mb(["int8_matmul_block: 256 threads a row, 1 to 8 columns"]) --> mbv{"vectors and quads?<br/>:432, :437"}
  mbv -- no --> mbno["returns<br/>x unreachable: as above"]:::dead
  mbv -- yes --> mbs["int8_stride_sums for each column, reduce_columns, 8 × 8 warp totals in shared memory, sync<br/>:441-:449"]
  mbs --> mbt{"thread 0 and row inside the matrix?<br/>:450"}
  mbt -- yes --> mby["each column: warp totals in warp order × the row scale<br/>test: the_int8_matmul_gives_the_bits_of_the_matvec"]:::tested
  mbt -- no --> mbx["x unreachable: one block a row"]:::dead
  mb -.-> guard["a column at or past columns is never added and never written; y is exactly columns × rows<br/>test: the_int8_matmul_writes_only_its_output"]:::tested
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef bug fill:#fdecea,stroke:#c62828,color:#b71c1c
  classDef dead fill:#eee,stroke:#bbb,color:#888
```

### pick_experts — src/gpu/mod.rs:874, rank_in_column — :825, ranks_of — :845, count_picks — :855, flags_below — :865

```mermaid
flowchart TD
  start(["pick_experts(router scores, scales, homes, plan, factors, counts)<br/>one block of 256 threads, thread t is expert t"]) --> sizes["experts = the count of gate_up scales, columns = scores ÷ experts<br/>:886"]
  sizes --> mine{"t below experts?<br/>:888"}
  mine -- no --> past["every rank NO_RANK: a thread past the experts picks nothing<br/>test: the_card_picks_the_experts_the_cpu_picks"]:::tested
  mine -- yes --> col{"ranks_of: the column below columns?<br/>:848"}
  col -- no --> colno["NO_RANK for that column<br/>test: the_card_picks_the_experts_the_cpu_picks"]:::tested
  col -- yes --> rank["rank_in_column: count the scores that are larger,<br/>or equal with a lower number<br/>:834"]
  rank -.-> tie["a tie: the lower number ranks first, as the CPU's stable sort<br/>test: the_card_picks_the_experts_the_cpu_picks"]:::tested
  rank -.-> signedzero["-0.0 against +0.0: equal on the card, so the lower number first;<br/>the CPU's total_cmp puts +0.0 first<br/>no test"]:::gap
  rank -.-> nan["a NaN score ranks 0 beside the true top: 9 picks in the column, two on one slot;<br/>the weights are NaN either way<br/>no test"]:::gap
  rank --> cut{"rank below 8?<br/>:838"}
  cut -- yes --> picked["that rank<br/>test: the_card_picks_the_experts_the_cpu_picks"]:::tested
  cut -- no --> notpicked["NO_RANK<br/>test: the_card_picks_the_experts_the_cpu_picks"]:::tested
  picked --> flags["PICKED[t] = 1 if any column picked t; RANKED[column × 8 + rank] = the score; sync<br/>:894-:901"]
  notpicked --> flags
  past --> flags
  colno --> flags
  flags --> first{"thread 0?<br/>:903"}
  first -- yes --> head["plan[0] = the distinct experts picked, plan[1] = columns<br/>test: a_round_reads_each_expert_once (gpu/model.rs)"]:::tested
  flags --> soft{"t below columns?<br/>:911"}
  soft -- yes --> weights["softmax over the column's 8 ranked scores, rank 0 the largest taken out first;<br/>factors[128 + t × 8 + rank]<br/>test: the_card_picks_the_experts_the_cpu_picks"]:::tested
  soft -.-> fewer["! fewer than 8 experts: every expert is picked, RANKED slots past the last are never written<br/>and the softmax reads them; check_expert_limits (gpu/model.rs:2526) lets 1 to 7 experts through"]:::bug
  flags --> any{"t picked by any column?<br/>:928"}
  any -- no --> nothing["nothing written for t<br/>test: the_card_picks_the_experts_the_cpu_picks"]:::tested
  any -- yes --> slot["position = the picked experts below t: home, both tensor scales,<br/>and t's rank in each of the 8 columns at that position<br/>test: the_card_picks_the_experts_the_cpu_picks"]:::tested
  slot --> counts["counts[t] += the columns that picked t, counts[experts + t] += 1 read<br/>test: the_card_counts_picks_and_reads"]:::tested
  counts -.-> onestream["the counts are a plain read, add, write: safe because one block holds every expert<br/>and one stream orders the layers<br/>no test"]:::gap
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef bug fill:#fdecea,stroke:#c62828,color:#b71c1c
  classDef dead fill:#eee,stroke:#bbb,color:#888
```

### experts_gate_up — src/gpu/mod.rs:653, experts_down — :744, moe_combine — :955, expert_records — :628, expert_slot — :640, picked_ranks — :644, fill_tables — :572, vector_dot — :613, nvfp4_matvec — :538

```mermaid
flowchart TD
  gu(["experts_gate_up: 560 blocks of 256, a warp for each (picked expert, inner row)"]) --> tables["fill_tables: the 16 FP4 and 256 FP8 values in shared memory, sync<br/>:668"]
  tables --> quads{"x seen as 4-float quads?<br/>:670"}
  quads -- no --> quadsno["returns, act untouched<br/>x unreachable: x is whole columns of hidden, a multiple of 32"]:::dead
  quads -- yes --> loop{"warp number below the picked experts × inner?<br/>:680"}
  loop -- no --> loopdone["the warp ends; each pass strides by 560 × 8 warps<br/>test: the_expert_kernels_match_the_dequantized_experts_at_the_real_widths"]:::tested
  loop -- yes --> home{"expert_records: the home has the 2^31 bit?<br/>:633"}
  home -- no --> vram["the VRAM records at slot = home<br/>test: experts_picked_by_several_columns_give_each_column_its_own_bits"]:::tested
  home -- yes --> pinned["the pinned records read in place over PCIe, slot = home without the bit<br/>test: a_layer_split_between_vram_and_pinned_ram_gives_the_bits_of_a_layer_in_vram"]:::tested
  vram --> vec{"records seen as 16-byte vectors?<br/>:685"}
  pinned --> vec
  vec -- no --> vecno["returns<br/>x unreachable: a record is whole vectors and both buffers start aligned"]:::dead
  vec -- yes --> ranks{"picked_ranks: the column picked the expert?<br/>:707"}
  ranks -- no --> skipcol["the column is skipped<br/>test: experts_picked_by_several_columns_give_each_column_its_own_bits"]:::tested
  ranks -- yes --> dot["vector_dot of the gate and up rows with the column's x,<br/>lane l takes vectors l, l + 32, ...; block scales from the FP8 table"]
  dot --> write{"lane 0 and the column picked it?<br/>:731"}
  write -- yes --> act["act[(column × 8 + rank) × inner + row] = silu(gate × scale) × up × scale<br/>test: the_expert_kernels_match_the_dequantized_experts_at_the_real_widths<br/>test: every_positive_fp8_code_reaches_the_expert_kernels"]:::tested
  dn(["experts_down: the same walk, half a warp a down row"]) --> dnv{"act as quads, records as vectors?<br/>:762, :777"}
  dnv -- no --> dnno["returns<br/>x unreachable: as in experts_gate_up"]:::dead
  dnv -- yes --> dnsum["for each column that picked the expert: the row dotted with that slot's act,<br/>half_warp_sum, × the down tensor scale<br/>:798-:813"]
  dnsum --> dnw["lane 0 of each half writes out[(column × 8 + rank) × hidden + row]<br/>test: experts_picked_by_several_columns_give_each_column_its_own_bits"]:::tested
  mc(["moe_combine: a thread a value of the round"]) --> mcin{"inside block?<br/>:965"}
  mcin -- no --> mcno["returns<br/>no test aims at it"]:::gap
  mcin -- yes --> mcsum["weight × out over ranks 0 to 7 in rank order,<br/>then + sigmoid(the shared gate logit) × the shared expert<br/>test: moe_combine_adds_the_experts_in_order_then_the_shared"]:::tested
  nv(["nvfp4_matvec: a thread a row"]) --> nvin{"inside y?<br/>:549"}
  nvin -- no --> nvno["returns<br/>no test aims at it"]:::gap
  nvin -- yes --> nvsum["an even position is the low nibble, an odd one the high<br/>test: the_one_thread_4_bit_kernel_gives_the_dequantized_row_dots"]:::tested
  nv -.-> nvdead["x unreachable from the program: only tests launch it"]:::dead
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef bug fill:#fdecea,stroke:#c62828,color:#b71c1c
  classDef dead fill:#eee,stroke:#bbb,color:#888
```

### expert_work — src/gpu/mod.rs:2324, expert_layer — :2359, choose_experts — :2366, round_columns — :1576, multiply_experts — :2482, pinned_view — :2446, view_of — :2459, combine_experts — :2528

```mermaid
flowchart TD
  ew(["expert_work(inner, hidden)<br/>caller: gpu/model.rs:398, one a state"]) --> ewa{"plan, factors, act of 64 × inner, out of 64 × hidden allocated?<br/>:2325-:2340"}
  ewa -- "one fails" --> ewae["Err: allocate the expert plan, factors, activations or outputs<br/>no test"]:::gap
  ewa -- yes --> ewc{"a picks table of 2 × experts for every group on the card, the drafter's too?<br/>:2342"}
  ewc -- "one fails" --> ewce["Err: allocate the picks of GROUP<br/>no test"]:::gap
  ewc -- yes --> ewok["ExpertWork, every count 0<br/>test: a_state_reports_the_experts_it_picked (gpu/model.rs)"]:::tested
  ce(["choose_experts(group, router scores, work)<br/>caller: gpu/model.rs:1399"]) --> layer{"expert_layer: the group on the card?<br/>:2360"}
  layer -- no --> layerno["panics: no experts named GROUP on the GPU<br/>test: an_unknown_expert_name_panics"]:::tested
  layer -- yes --> round{"round_columns: the scores 1 to 8 whole columns of the group's experts?<br/>:1578"}
  round -- no --> roundno["panics: the router scores has N values, a round takes 1 to 8 whole columns of E<br/>no test"]:::gap
  round -- yes --> table{"the work holds a picks table for the group?<br/>:2376"}
  table -- no --> tableno["panics: the work counts every expert group<br/>x unreachable: expert_work made one for every group, and the groups are fixed at the open"]:::dead
  table -- yes --> launch["pick_experts, 1 block of 256, see its section<br/>test: the_card_picks_the_experts_the_cpu_picks"]:::tested
  me(["multiply_experts(group, x, work)<br/>caller: gpu/model.rs:1400"]) --> mult{"expert_layer as above, then inner and hidden multiples of 32?<br/>:2486"}
  mult -- no --> multno["panics: the expert kernels need inner and hidden to be multiples of 32<br/>no test"]:::gap
  mult -- yes --> mround{"round_columns: x 1 to 8 whole columns of hidden?<br/>:2491"}
  mround -- no --> mroundno["panics: the experts' input has N values, a round takes 1 to 8 whole columns of H<br/>no test"]:::gap
  mround -- yes --> mp{"the layer has pinned records?<br/>:2492"}
  mp -- yes --> view["pinned_view: the pinned host pointer used as a device pointer, no copy;<br/>needs unified addressing<br/>test: a_layer_split_between_vram_and_pinned_ram_gives_the_bits_of_a_layer_in_vram"]:::tested
  mp -- no --> standp["the stand-in in its place<br/>test: experts_picked_by_several_columns_give_each_column_its_own_bits"]:::tested
  view --> mv{"the layer has VRAM records?<br/>:2497"}
  standp --> mv
  mv -- yes --> vrec["the VRAM records<br/>test: experts_picked_by_several_columns_give_each_column_its_own_bits"]:::tested
  mv -- no --> standv["the stand-in; no home points into it<br/>test: experts_picked_by_several_columns_give_each_column_its_own_bits"]:::tested
  vrec --> both["experts_gate_up, then experts_down, 560 blocks of 256 each<br/>:2499, :2513"]
  standv --> both
  both -.-> shared["one stream only: plan, factors, act and out are shared by every layer of the state<br/>no test"]:::gap
  cb(["combine_experts(work, shared, gate logit, block)<br/>caller: gpu/model.rs:1401"]) --> cbm["moe_combine, a thread a value<br/>test: moe_combine_adds_the_experts_in_order_then_the_shared"]:::tested
  vo(["view_of(buffer, first, len): a window that owns nothing"]) --> vin{"first + len inside the buffer?<br/>:2466"}
  vin -- no --> vno["panics: the view F+L passes the buffer of N<br/>test: a_view_past_its_buffer_panics"]:::tested
  vin -- yes --> vyes["a borrowed buffer on the same memory; writes reach the buffer<br/>test: a_view_is_a_window_on_its_buffer"]:::tested
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef bug fill:#fdecea,stroke:#c62828,color:#b71c1c
  classDef dead fill:#eee,stroke:#bbb,color:#888
```

There is no device slot for an expert: a pinned expert is read in place by the expert kernels through `pinned_view` (:2446), and the round's buffers belong to each state's `ExpertWork` (:1615). The one-stream rule still holds: every launch goes on the one `Arc<Stream>`, and `Gpu.timer` is a `RefCell`, so a `Gpu` is used from one thread.

### read_counts — src/gpu/mod.rs:2403, count_tables — :2393, read_pick_homes — :2418, PickHomes::since — :1633

```mermaid
flowchart TD
  rc(["read_counts(work)<br/>caller: gpu/model.rs:330, expert_use"]) --> tables["count_tables: the groups not under mtp., sorted by layer number, then name<br/>:2393"]
  tables --> half["each table copied back, the first half kept: picks, not reads<br/>test: a_state_reports_the_experts_it_picked (gpu/model.rs)"]:::tested
  tables -.-> nomtp["the drafter's picks stay out of the use<br/>test: the_use_of_a_drafter_model_has_the_main_layers_only (gpu/model.rs)"]:::tested
  rp(["read_pick_homes(work)<br/>caller: gpu/model.rs:334, pick_homes"]) --> copies["count_tables, then each table and the layer's homes copied back<br/>:2422-:2429"]
  copies --> home{"the home has the 2^31 bit?<br/>:2433"}
  home -- no --> invram["picks and reads counted in VRAM<br/>test: timer_picks_are_counted_by_home (gpu/model.rs)"]:::tested
  home -- yes --> inpin["picks and reads counted pinned; pinned bytes += reads × record bytes<br/>test: a_round_reads_each_expert_once (gpu/model.rs)"]:::tested
  copies -.-> wait["the copies wait for the stream: called between tokens, never inside a capture<br/>no test"]:::gap
  since(["PickHomes::since(before)<br/>caller: src/bin/profile.rs:85"]) --> grow{"each count now at least the one before?<br/>:1635"}
  grow -- yes --> diff["the counts since before<br/>test: timer_picks_are_counted_by_home (gpu/model.rs)"]:::tested
  grow -- no --> under["plain u64 subtraction: a panic in a debug build, a wrap in release<br/>no test: profile.rs takes before from the same state, whose counts only grow"]:::gap
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef bug fill:#fdecea,stroke:#c62828,color:#b71c1c
  classDef dead fill:#eee,stroke:#bbb,color:#888
```

### scaled_silu — src/gpu/mod.rs:999, rms_norm_groups — :1010, hyper_mix_sum — :1050, hyper_inject — :1077, add — :1099, ple_gated_value — :1110, signed_root — :987, conv_silu — :1138, shift_history — :1163, grouped_conv — :1473

```mermaid
flowchart TD
  each(["the thread-a-value kernels: scaled_silu, hyper_mix_sum, hyper_inject, add,<br/>ple_gated_value, conv_silu, shift_history, grouped_conv"]) --> inside{"get_mut: the thread inside the output?<br/>:1002, :1062, :1087, :1102, :1120, :1148, :1166, :1484"}
  inside -- no --> outside["returns: threads of the last block past the output<br/>no test aims at it"]:::gap
  inside -- yes --> value["the kernel's value"]
  value --> silu["scaled_silu: silu(x ÷ divisor)<br/>test: scaled_silu_matches_the_cpu_silu"]:::tested
  value --> mix["hyper_mix_sum: the streams added in stream order<br/>test: hyper_mix_sum_adds_the_streams_in_order"]:::tested
  value --> inject["hyper_inject: x + 2 × sigmoid(logit ÷ hc) × block<br/>test: the_column_kernels_give_the_bits_of_one_launch_a_column"]:::tested
  value --> addk["add: a + b<br/>test: a_view_is_a_window_on_its_buffer"]:::tested
  value --> gate{"ple_gated_value: signed_root of the gate, its sign?<br/>:989"}
  gate -- "above 0" --> gpos["root of max(gate, 1e-6)<br/>test: a_tiny_gate_is_floored_before_its_root"]:::tested
  gate -- "below 0" --> gneg["minus the root of max(abs gate, 1e-6)<br/>test: tiny_model_on_the_gpu_matches_the_key_layer_by_layer (gpu/model.rs)"]:::tested
  gate -- "exactly 0" --> gzero["0, so the weight is sigmoid(0) = 0.5<br/>no test"]:::gap
  value --> conv["conv_silu: size - 1 taps from the dilated history, the last tap on x<br/>test: conv_silu_reads_the_dilated_history_as_the_cpu_does"]:::tested
  value --> shift{"shift_history: the last slot of the channel?<br/>:1173"}
  shift -- no --> shiftno["the next history value<br/>test: conv_silu_reads_the_dilated_history_as_the_cpu_does"]:::tested
  shift -- yes --> shiftyes["x of the channel<br/>test: conv_silu_reads_the_dilated_history_as_the_cpu_does"]:::tested
  value --> grouped["grouped_conv: taps up to min(kernel, column + 1), so the first columns see no past<br/>test: dflash_grouped_conv_matches_the_host"]:::tested
  norm(["rms_norm_groups: one block of 256 a group"]) --> normv["square sum by stride 256, warps added in warp order, 1 ÷ sqrt(mean + eps),<br/>x × scale × (1 + weight[at mod weight length])<br/>test: rms_norm_groups_matches_the_cpu_for_groups_of_8192_and_2048"]:::tested
  norm -.-> normg["no guard on the group: the launch must give exactly x ÷ group blocks<br/>no test"]:::gap
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef bug fill:#fdecea,stroke:#c62828,color:#b71c1c
  classDef dead fill:#eee,stroke:#bbb,color:#888
```

### delta_net_step — src/gpu/mod.rs:1189, softplus — :1180, gated_rms_norm — :1298, split_query_gate — :1323, rotary — :1347, kv_append — :1380, attend — :1393, mul_sigmoid — :1440, swiglu — :1451, add_scaled — :1462, add_sigmoid_scaled — :1509

```mermaid
flowchart TD
  delta(["delta_net_step: 4 blocks a value head, 256 threads"]) --> dhead{"head below the value heads?<br/>:1209"}
  dhead -- no --> dheadno["the block returns<br/>x unreachable: the launch is value heads × 4 blocks (gpu/model.rs delta_step)"]:::dead
  dhead -- yes --> dnorm["L2 norms: threads 0 to 127 sum the key, 128 to 255 the query; 1 ÷ sqrt(sum + 1e-6)<br/>test: delta_net_step_floors_a_tiny_key_before_its_root"]:::tested
  dnorm --> soft{"softplus(a + dt_bias): above 20?<br/>:1181"}
  soft -- yes --> softbig["the input itself<br/>test: delta_net_step_takes_the_large_branch_of_softplus"]:::tested
  soft -- no --> softln["ln(1 + e^x)<br/>test: delta_net_step_with_the_real_head_size_matches_the_cpu"]:::tested
  softbig --> step
  softln --> step["memory decayed; delta = (value - remembered) × beta; memory += key × delta;<br/>out = query · memory; the parts added in part order<br/>test: delta_net_step_with_the_real_head_size_matches_the_cpu"]:::tested
  rot(["rotary"]) --> rotw{"the value's place in its head<br/>:1364"}
  rotw -- "past 2 × the rotary half" --> rotcopy["copied unrotated: partial rotary, 64 of 256 on the real model<br/>no test names it"]:::gap
  rotw -- "the first half" --> rotlow["low × cos - high × sin<br/>test: tiny_model_on_the_gpu_matches_the_key_layer_by_layer (gpu/model.rs)"]:::tested
  rotw -- "the second half" --> rothigh["high × cos + low × sin<br/>test: tiny_model_on_the_gpu_matches_the_key_layer_by_layer (gpu/model.rs)"]:::tested
  kv(["kv_append: the row at its position"]) --> kvi{"i inside the row?<br/>:1382"}
  kvi -- no --> kvino["returns<br/>test: kv_append_writes_its_row_at_the_position_and_nothing_past_the_cache"]:::tested
  kvi -- yes --> kvc{"position × row + i inside the cache?<br/>:1386"}
  kvc -- no --> kvcno["returns: the row dropped with no word<br/>test: kv_append_writes_its_row_at_the_position_and_nothing_past_the_cache"]:::tested
  kvc -- yes --> kvcyes["written<br/>test: kv_append_writes_its_row_at_the_position_and_nothing_past_the_cache"]:::tested
  att(["attend: one block a query head, head_dim threads"]) --> attp{"positions = position + 1: at most 2048?<br/>:1410"}
  attp -- yes --> attyes["scores in shared memory, the largest taken out first, summed in position order<br/>test: attention_takes_the_largest_score_out_before_the_exponent<br/>test: attend_over_700_positions_matches_the_cpu"]:::tested
  attp -- "the last slot, position 2047" --> attlast["in range<br/>test: attention_at_the_last_position_of_the_cache_is_in_range (gpu/model.rs)"]:::tested
  attp -- no --> attno["no guard in the kernel, it would write past the shared scores;<br/>check_round_limit (gpu/model.rs:2505) refuses the round before the capture<br/>test: a_token_past_the_context_is_refused_before_the_capture (gpu/model.rs)"]:::tested
  att -.-> atthd["head_dim above 256 would pass the shared query<br/>x unreachable: check_kernel_limits (gpu/model.rs:2512) refuses it at the open"]:::dead
  rest(["gated_rms_norm, split_query_gate, mul_sigmoid, swiglu, add_scaled, add_sigmoid_scaled"]) --> restin{"inside the output (split_query_gate: inside query, then inside gate)?<br/>:1307, :1331, :1335, :1443, :1454, :1465, :1512"}
  restin -- no --> restno["returns<br/>no test aims at it"]:::gap
  restin -- yes --> restyes["the value; add_scaled and add_sigmoid_scaled add into out<br/>test: tiny_model_on_the_gpu_matches_the_key_layer_by_layer (gpu/model.rs)"]:::tested
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef bug fill:#fdecea,stroke:#c62828,color:#b71c1c
  classDef dead fill:#eee,stroke:#bbb,color:#888
```

### begin_capture — src/gpu/mod.rs:2549, end_capture — :2563, launch_graph — :2583, launch — :2597, is_capturing — :2635, TokenGraph::drop — :2667, Capture::drop — :2679

```mermaid
flowchart TD
  begin(["begin_capture()<br/>caller: gpu/model.rs:1793 and the DFlash graphs"]) --> bcap{"stream.begin_capture, RELAXED mode<br/>:2552"}
  bcap -- Err --> bcape["panics: begin the token's capture<br/>no test"]:::gap
  bcap -- Ok --> bmark["the timer plan cleared, mark Start (only with the timer on)<br/>:2555-:2556"]
  bmark --> active["a Capture, active: every launch on the stream joins the graph<br/>test: the_graph_gives_the_bits_of_the_launches_one_by_one (gpu/model.rs)"]:::tested
  active -.-> onestream["one stream only: work on any other stream is not in the graph<br/>no test"]:::gap
  active --> dropped{"the Capture dropped while still active?<br/>:2680"}
  dropped -- "no: end_capture took it" --> dno["nothing<br/>test: the_graph_gives_the_bits_of_the_launches_one_by_one (gpu/model.rs)"]:::tested
  dropped -- "yes: a panic between begin and end" --> dend{"end the capture on the stream<br/>:2684"}
  dend -- Err --> dende["returns, nothing to destroy<br/>no test"]:::gap
  dend -- Ok --> dendok["the half graph destroyed, the stream free for the next token<br/>test: a_panic_inside_the_capture_ends_it (gpu/model.rs)"]:::tested
  fin(["end_capture(capture)"]) --> inactive["active = false first<br/>:2564"]
  inactive --> fend{"stream.end_capture<br/>:2565"}
  fend -- Err --> fende["Err: end the token's capture; the timer plan waits for the next begin<br/>no test"]:::gap
  fend -- Ok --> inst{"cuGraphInstantiateWithFlags, then the graph itself destroyed<br/>:2571-:2572"}
  inst -- Err --> inste["Err: instantiate the token's graph<br/>no test"]:::gap
  inst -- Ok --> graph["a TokenGraph with the marks taken from the timer, none when it is off<br/>test: timer_marks_outside_a_capture_record_nothing"]:::tested
  lg(["launch_graph(graph)"]) --> lmarks{"the graph has marks?<br/>:2584"}
  lmarks -- no --> lnow["cuGraphLaunch, no wait<br/>test: timer_off_leaves_a_graph_without_marks"]:::tested
  lmarks -- yes --> lwait["launch, wait for the stream, Timer::collect<br/>test: timer_marks_in_a_capture_time_the_work_between_them"]:::tested
  td(["TokenGraph dropped"]) --> tdx["binds the context to this thread, cuGraphExecDestroy<br/>:2668<br/>test: the_graph_gives_the_bits_of_the_launches_one_by_one (gpu/model.rs)"]:::tested
  cap(["is_capturing()"]) --> capq["cuStreamIsCapturing reports ACTIVE?<br/>:2640<br/>test: timer_marks_outside_a_capture_record_nothing"]:::tested
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef bug fill:#fdecea,stroke:#c62828,color:#b71c1c
  classDef dead fill:#eee,stroke:#bbb,color:#888
```

### start_timer — src/gpu/mod.rs:2603, take_timings — :2611, mark — :2618, host_time — :2624, with_timer — :2643, take_marks — :2652, Timer::mark — src/gpu/timer.rs:145, collect — :166, clear_plan — :137, take_plan — :141, add_host — :182, take — :186

```mermaid
flowchart TD
  st(["start_timer()<br/>caller: src/bin/profile.rs:164 through GpuModel::start_timer"]) --> fresh["a fresh Timer: no events, no plan, every part 0<br/>test: timer_marks_in_a_capture_time_the_work_between_them"]:::tested
  st -.-> again["started again after a graph with marks was kept: the old events are destroyed<br/>while the graph still records them, and collect slices past the new events<br/>x unreachable: profile.rs:164 starts it right after the open, before any state"]:::dead
  mk(["mark(part)"]) --> mon{"the timer on and the stream capturing?<br/>:2619"}
  mon -- "timer off" --> moff["nothing<br/>test: timer_off_leaves_a_graph_without_marks"]:::tested
  mon -- "not capturing" --> mout["nothing<br/>test: timer_marks_outside_a_capture_record_nothing"]:::tested
  mon -- "both" --> ev{"Timer::mark: an event at this index yet?<br/>timer.rs:147"}
  ev -- no --> evnew["a new event, kept for every later capture<br/>test: timer_marks_in_a_capture_time_the_work_between_them"]:::tested
  ev -- yes --> evold["the event of the same index reused, so the token graph and a draft graph share it<br/>no test reads two graphs"]:::gap
  evnew --> rec["cuEventRecordWithFlags EXTERNAL: the record is a node of the graph; the part joins the plan<br/>timer.rs:155"]
  evold --> rec
  rec -.-> safe["safe only because launch_graph waits and reads the events before the next launch:<br/>one stream, one thread<br/>no test"]:::gap
  co(["Timer::collect(marks, waited)"]) --> pairs{"how many marks?<br/>timer.rs:168"}
  pairs -- "1" --> pairone["no pair, marks += 0; only the wait and the reading added<br/>no test"]:::gap
  pairs -- "2 or more" --> pairmany["each pair's ms added to the later mark's part, marks += count - 1,<br/>LaunchAndWait += the wait, Reading += the read<br/>test: timer_marks_in_a_capture_time_the_work_between_them"]:::tested
  ht(["host_time(part, work)"]) --> hon{"the timer on?<br/>:2625"}
  hon -- no --> hoff["just the work<br/>test: timer_host_time_adds_the_wall_time_of_its_work"]:::tested
  hon -- yes --> hyes["the work timed, add_host to the part<br/>test: timer_host_time_adds_the_wall_time_of_its_work"]:::tested
  tt(["take_timings()"]) --> ton{"the timer on?<br/>:2612"}
  ton -- no --> toff["Timings::default, every part 0<br/>test: timer_off_leaves_a_graph_without_marks"]:::tested
  ton -- yes --> tyes["the timings so far, then zero<br/>test: timer_host_time_adds_the_wall_time_of_its_work"]:::tested
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef bug fill:#fdecea,stroke:#c62828,color:#b71c1c
  classDef dead fill:#eee,stroke:#bbb,color:#888
```

### select — src/gpu/selector.rs:6, top_candidates — :29, ranking — :44, best_candidate — :48, path_score — :70, codebook_row — :78

The DFlash drafter's token selector (v18): it picks one token for each column of a drafted block from the block's scores and the two codebooks. It is not the experts' pick; that is `pick_experts` above.

```mermaid
flowchart TD
  sel(["select(anchor, scores per column, projections, top_k, predecessor, successor)<br/>caller: gpu/model.rs:2382, pick_block"]) --> top["top_candidates for each column, in parallel on rayon<br/>:14"]
  top --> cut{"top_k below the vocabulary?<br/>:36"}
  cut -- yes --> nth["select_nth_unstable_by ranking, then the first top_k kept<br/>test: top_candidates_keep_the_largest_and_a_tie_goes_to_the_lower_id"]:::tested
  cut -- "no: top_k is the vocabulary" --> all["every id kept<br/>no test"]:::gap
  nth --> sort["sorted by ranking: the higher score first by total_cmp, a tie to the lower id<br/>:44"]
  all --> sort
  sort --> walk["each column in order: before = the predecessor row of the previous token,<br/>the anchor for the first column<br/>:21"]
  walk --> best{"best_candidate: logit + sum of before × projection × successor row;<br/>a candidate replaces the best only if it ranks strictly first<br/>:60"}
  best -- "one best" --> chosen["chosen, and it becomes the previous token<br/>test: select_follows_the_path"]:::tested
  best -- "a tie in the summed score" --> tie["the lower id wins, by ranking<br/>no test"]:::gap
  best -- "no candidate: top_k 0" --> empty["panics: the selector has a candidate for every column;<br/>dflash.rs:191 refuses only a top_k above the vocabulary, not 0<br/>no test"]:::gap
  walk -.-> row["codebook_row: an id past the codebook would panic on the slice<br/>x unreachable: the codebooks have the vocabulary's rows (dflash.rs:197) and ids come from the scores"]:::dead
  walk -.-> zip["scores and projections zipped: a shorter list would drop columns<br/>x unreachable: pick_block cuts both from one block"]:::dead
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef bug fill:#fdecea,stroke:#c62828,color:#b71c1c
  classDef dead fill:#eee,stroke:#bbb,color:#888
```

### read_use — src/gpu/expert_use.rs:76, ExpertUse::parse — :11, line_counts — :48, text — :29, add — :39

```mermaid
flowchart TD
  ru(["read_use(model folder)<br/>caller: gpu/model.rs:272, a model with 4-bit experts only"]) --> file{"read FOLDER/expert-use.txt<br/>:78"}
  file -- "not found" --> nofile["Ok(None): placed by layer<br/>test: a_four_bit_model_holds_int8_matrices_and_a_bf16_model_holds_bf16 (gpu/model.rs)"]:::tested
  file -- "another error" --> fileerr["Err: expert-use.txt: error; the open stops<br/>no test"]:::gap
  file -- "read" --> words{"parse: every word of every line a whole u32?<br/>:51"}
  words -- "a word is not" --> bad["Err: expert-use.txt line N: #quot;WORD#quot; is not a whole number; the first bad line ends the read<br/>test: a_bad_use_file_is_refused_with_its_line"]:::tested
  words -- "all are" --> good["one counts vector a line; an empty line is an empty layer, refused by its shape later<br/>test: the_use_file_reads_what_it_writes"]:::tested
  tx(["text()"]) --> txline["one line a layer, the counts joined by spaces, a newline after each<br/>test: the_use_file_reads_what_it_writes"]:::tested
  ad(["add(other)"]) --> adsum["the counts added pair by pair, layer by layer<br/>test: adding_a_use_adds_each_count"]:::tested
  ad -.-> adzip["a longer other: its extra layers and counts dropped by zip with no word<br/>x unreachable: record_expert_use.rs adds uses of one model"]:::dead
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef bug fill:#fdecea,stroke:#c62828,color:#b71c1c
  classDef dead fill:#eee,stroke:#bbb,color:#888
```

### placing_order — src/gpu/expert_use.rs:63, no_picks — :85, shape_refusal — :94, by_use — :114, share_in_vram — :128

```mermaid
flowchart TD
  po(["placing_order(uses, experts in each layer)<br/>callers: load_groups mod.rs:1842, record_expert_use.rs:91, :93, :106"]) --> given{"a use given?<br/>:67"}
  given -- None --> zeros["no_picks: every count 0, so by_use gives layer, then number<br/>test: experts_go_to_vram_in_order_while_the_budget_lasts"]:::tested
  given -- Some --> lines{"shape_refusal: as many lines as layers with experts?<br/>:95"}
  lines -- no --> linesno["Err: expert-use.txt has N lines, the model has M layers with experts<br/>test: a_use_table_of_the_wrong_shape_is_refused"]:::tested
  lines -- yes --> counts{"each line as many counts as its layer's experts?<br/>:103"}
  counts -- no --> countsno["Err: expert-use.txt line N: K numbers, the layer has E experts<br/>test: a_use_table_of_the_wrong_shape_is_refused"]:::tested
  counts -- yes --> byuse["by_use: count high first, then layer, then number<br/>test: experts_are_ordered_by_use_then_layer_then_number"]:::tested
  sv(["share_in_vram(order, vram experts, held-out use)<br/>caller: record_expert_use.rs:102-:112"]) --> share["the held-out picks of the first vram_experts in the order, over all picks<br/>:131"]
  share --> sall{"all picks 0?<br/>:138"}
  sall -- yes --> szero["0.0<br/>test: the_share_in_vram_follows_the_order"]:::tested
  sall -- no --> sshare["the share<br/>test: the_share_in_vram_follows_the_order"]:::tested
  share -.-> sidx["a held-out table smaller than the order would panic on the index<br/>x unreachable: every table comes from the same model"]:::dead
  classDef tested fill:#e6f4ea,stroke:#1e7e34
  classDef gap fill:#fff,stroke:#999,stroke-dasharray:5 5
  classDef bug fill:#fdecea,stroke:#c62828,color:#b71c1c
  classDef dead fill:#eee,stroke:#bbb,color:#888
```
