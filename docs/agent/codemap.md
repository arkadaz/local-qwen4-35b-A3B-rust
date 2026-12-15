# Code map

Generated from the code. Do not edit.
Each block starts at a route or at a function that nothing else calls, and follows every call until it ends. Under a route is the function that answers it.
A line indented under another is called by it, in the order the calls are written. Each line: function  [file]. A trailing ... means its calls are shown earlier in the same block.
The inputs and output of every function are under ## Functions at the end, one line each, file by file.
Lines marked (impl) under a trait's or an interface's method are its implementations: only one of them runs, the one of the value it is called on.
A line marked (new thread) is called inside a closure handed to a spawn, such as thread::spawn: it runs on another thread, and the caller does not wait for it.
Generated and vendored code is not followed: a call into it is one line marked (generated) or (vendored).
A line marked (guess) is a call matched by its name alone, such as x.insert() on a value whose type the map cannot see. It is not followed: read the code before you rely on it.
It shows that a call exists. It does not show when the call happens or which value is passed: read the function for that.
It misses a call it cannot trace to one function, such as a method called on a local variable: search for a name before you trust that nothing calls it.

main  [answer-key/chat.py]
  conversation_row  [answer-key/chat.py]
    message_content  [answer-key/chat.py]
  check_prompts  [answer-key/chat.py]

main  [answer-key/real.py]
  make_prompt  [answer-key/real.py]
  write_prompts  [answer-key/real.py]
  replay  [answer-key/layerwise.py]
    tensor_files  [answer-key/layerwise.py]
    read_tensor  [answer-key/layerwise.py]
    as_rows  [answer-key/layerwise.py]
    make_inputs  [answer-key/layerwise.py]
    build_layer  [answer-key/layerwise.py]
      read_state  [answer-key/layerwise.py]
        read_tensor  [answer-key/layerwise.py]
    run_layer  [answer-key/layerwise.py]
      as_rows  [answer-key/layerwise.py]
      tap_layer  [answer-key/layerwise.py]
        tap_input  [answer-key/layerwise.py]
        tap_part  [answer-key/layerwise.py]
        tap_output  [answer-key/layerwise.py]
        block_projection  [answer-key/layerwise.py]
    forget  [answer-key/layerwise.py]
    build_mixer  [answer-key/layerwise.py]
      read_state  [answer-key/layerwise.py]  ...
  key_tensors  [answer-key/real.py]
  likeliest_words  [answer-key/real.py]
  check_expected_word  [answer-key/real.py]

main  [answer-key/tiny.py]
  tiny_text_config  [answer-key/tiny.py]
  randomize  [answer-key/tiny.py]
  write_model  [answer-key/tiny.py]
    checkpoint_tensors  [answer-key/tiny.py]
  replay  [answer-key/layerwise.py]
    tensor_files  [answer-key/layerwise.py]
    read_tensor  [answer-key/layerwise.py]
    as_rows  [answer-key/layerwise.py]
    make_inputs  [answer-key/layerwise.py]
    build_layer  [answer-key/layerwise.py]
      read_state  [answer-key/layerwise.py]
        read_tensor  [answer-key/layerwise.py]
    run_layer  [answer-key/layerwise.py]
      as_rows  [answer-key/layerwise.py]
      tap_layer  [answer-key/layerwise.py]
        tap_input  [answer-key/layerwise.py]
        tap_part  [answer-key/layerwise.py]
        tap_output  [answer-key/layerwise.py]
        block_projection  [answer-key/layerwise.py]
    forget  [answer-key/layerwise.py]
    build_mixer  [answer-key/layerwise.py]
      read_state  [answer-key/layerwise.py]  ...
  check_logits  [answer-key/tiny.py]

main  [scripts/nsys-table.py]
  window  [scripts/nsys-table.py]
  kernel_table  [scripts/nsys-table.py]
  api_table  [scripts/nsys-table.py]
  gpu_time  [scripts/nsys-table.py]
    clipped  [scripts/nsys-table.py]
    merged  [scripts/nsys-table.py]

main  [src/bin/bench/main.rs]
  launch_cost  [src/bin/bench/memory.rs]
    median_ms  [src/bin/bench/timing.rs]
      median_of_runs  [src/bin/bench/timing.rs]
      run_ms  [src/bin/bench/timing.rs]
  append_csv  [src/bin/bench/timing.rs]
    Model.open  [src/cpu/model.rs]  (guess)
    gb_per_s  [src/bin/bench/timing.rs]
    gflop_per_s  [src/bin/bench/timing.rs]
  vram_copy  [src/bin/bench/memory.rs]
    median_ms_gpu  [src/bin/bench/timing.rs]
      median_of_runs  [src/bin/bench/timing.rs]
      run_ms_gpu  [src/bin/bench/timing.rs]
  ram_read  [src/bin/bench/memory.rs]
    median_ms  [src/bin/bench/timing.rs]  ...
  gb_per_s  [src/bin/bench/timing.rs]
  upload_normal  [src/bin/bench/memory.rs]
    median_ms_gpu  [src/bin/bench/timing.rs]  ...
  upload_pinned  [src/bin/bench/memory.rs]
    median_ms_gpu  [src/bin/bench/timing.rs]  ...
  print_bars  [src/bin/bench/timing.rs]
  largest_pinned_gib  [src/bin/bench/memory.rs]
  Problem.new  [src/bin/bench/cpu.rs]
    pattern  [src/bin/bench/cpu.rs]
  try1_one_core  [src/bin/bench/cpu.rs]
    dot  [src/bin/bench/cpu.rs]
  measure  [src/bin/bench/cpu.rs]
    median_ms  [src/bin/bench/timing.rs]  ...
    verify  [src/bin/bench/cpu.rs]
      check  [src/bin/bench/cpu.rs]
    row  [src/bin/bench/cpu.rs]
  ceiling  [src/bin/bench/cpu.rs]
    row  [src/bin/bench/cpu.rs]
  ladder  [src/bin/bench/gpu.rs]
    to_bf16  [src/formats.rs]
    bf16_answer_key  [src/bin/bench/gpu.rs]
      from_bf16  [src/formats.rs]
      try1_one_core  [src/bin/bench/cpu.rs]  ...
    largest_difference  [src/bin/bench/cpu.rs]
    run  [src/bin/bench/gpu.rs]
      median_ms_gpu  [src/bin/bench/timing.rs]  ...
    verify  [src/bin/bench/cpu.rs]  ...
    row  [src/bin/bench/cpu.rs]

main  [src/bin/check_model.rs]
  usage  [src/bin/check_model.rs]
  check_original  [src/bin/check_model.rs]
    real_prompt_ids  [src/chat.rs]
      ids_of  [src/chat.rs]
    key_file  [src/bin/check_model.rs]
      WeightFile.open  [src/weights.rs]
        map_file  [src/weights.rs]
        header_object  [src/weights.rs]
        read_tensor  [src/weights.rs]
          number_list  [src/weights.rs]
            whole_number  [src/weights.rs]
          tensor_end  [src/weights.rs]
            byte_count  [src/weights.rs]
              Dtype.size  [src/weights.rs]
    key_layers  [src/bin/check_model.rs]
      golden  [src/cpu/check.rs]
        WeightFile.bytes  [src/weights.rs]
          WeightFile.tensor_named  [src/weights.rs]
    golden  [src/cpu/check.rs]  ...
    Model.start  [src/bin/check_model.rs]  (guess)
    key_row_per_layer  [src/bin/check_model.rs]
      row_at  [src/bin/check_model.rs]
    Model.step_fed  [src/bin/check_model.rs]  (guess)
    check_layers  [src/bin/check_model.rs]
      row_at  [src/bin/check_model.rs]
      check  [src/bin/bench/cpu.rs]
    row_at  [src/bin/check_model.rs]
    check  [src/bin/bench/cpu.rs]
    Model.drop_pages  [src/bin/check_model.rs]  (guess)
  check_ours  [src/bin/check_model.rs]
    real_prompt_ids  [src/chat.rs]  ...
    key_file  [src/bin/check_model.rs]  ...
    golden  [src/cpu/check.rs]  ...
    Model.start  [src/bin/check_model.rs]  (guess)
    Model.step  [src/bin/check_model.rs]  (guess)
    row_at  [src/bin/check_model.rs]
    Model.drop_pages  [src/bin/check_model.rs]  (guess)
    top_match_and_mean_kl  [src/cpu/check.rs]
      top_index  [src/cpu/check.rs]
      kl_divergence  [src/cpu/check.rs]
        log_softmax  [src/cpu/check.rs]

main  [src/bin/compare_radixark.rs]
  original_values  [src/bin/compare_radixark.rs]
    tensor_name  [src/bin/compare_radixark.rs]
    open_with  [src/bin/compare_radixark.rs]
      WeightFile.open  [src/weights.rs]
        map_file  [src/weights.rs]
        header_object  [src/weights.rs]
        read_tensor  [src/weights.rs]
          number_list  [src/weights.rs]
            whole_number  [src/weights.rs]
          tensor_end  [src/weights.rs]
            byte_count  [src/weights.rs]
              Dtype.size  [src/weights.rs]
    WeightFile.bytes  [src/weights.rs]
      WeightFile.tensor_named  [src/weights.rs]
    bf16_bytes_to_f32  [src/formats.rs]
      from_bf16  [src/formats.rs]
    expert_of  [src/bin/compare_radixark.rs]
  ours_values  [src/bin/compare_radixark.rs]
    tensor_name  [src/bin/compare_radixark.rs]
    open_with  [src/bin/compare_radixark.rs]  ...
    WeightFile.bytes  [src/weights.rs]  ...
    expert_of  [src/bin/compare_radixark.rs]
    dequantized  [src/bin/compare_radixark.rs]
      dequantize_nvfp4  [src/formats.rs]
        unpack  [src/formats.rs]
        from_fp8  [src/formats.rs]
        from_fp4  [src/formats.rs]
  print_comparison  [src/bin/compare_radixark.rs]
    relative_error  [src/bin/compare_radixark.rs]
  radixark_values  [src/bin/compare_radixark.rs]
    WeightFile.open  [src/weights.rs]  ...
    WeightFile.bytes  [src/weights.rs]  ...
    dequantized  [src/bin/compare_radixark.rs]  ...

main  [src/bin/generate.rs]
  command_of  [src/answer.rs]
    drafts_of  [src/answer.rs]
  stop  [src/bin/generate.rs]
  prompt_of  [src/bin/generate.rs]
  load_tokenizers  [src/chat.rs]
    tokenizer_of  [src/chat.rs]
  chat_ids  [src/chat.rs]
    turn_start  [src/chat.rs]
      encode  [src/chat.rs]
    encode  [src/chat.rs]
    turn_end  [src/chat.rs]
      encode  [src/chat.rs]
    turn  [src/chat.rs]
      turn_start  [src/chat.rs]  ...
      encode  [src/chat.rs]
      turn_end  [src/chat.rs]  ...
    assistant_turn  [src/chat.rs]
      assistant_start  [src/chat.rs]
        turn_start  [src/chat.rs]  ...
      outer_blanks_cut  [src/chat.rs]
        is_blank  [src/chat.rs]
      encode  [src/chat.rs]
      turn_end  [src/chat.rs]  ...
    assistant_start  [src/chat.rs]  ...
  too_long  [src/chat.rs]
  answer_on_gpu  [src/bin/generate.rs]
    open_model  [src/answer.rs]
      GpuModel.open_with_dflash  [src/gpu/model.rs]
        Steps.from_environment  [src/gpu/model.rs]
          Steps.from_names  [src/gpu/model.rs]
            Steps.from_list  [src/gpu/model.rs]
              unknown_step  [src/gpu/model.rs]
          unknown_step  [src/gpu/model.rs]
        WeightSet.open_dir  [src/weights.rs]
          safetensors_paths  [src/weights.rs]
          WeightFile.open  [src/weights.rs]
            map_file  [src/weights.rs]
            header_object  [src/weights.rs]
            read_tensor  [src/weights.rs]
              number_list  [src/weights.rs]
                whole_number  [src/weights.rs]
              tensor_end  [src/weights.rs]
                byte_count  [src/weights.rs]
                  Dtype.size  [src/weights.rs]
        Config.from_json  [src/cpu/config.rs]
          missing  [src/cpu/config.rs]
          whole  [src/cpu/config.rs]
            whole_number  [src/weights.rs]
          layer_kinds_of  [src/cpu/config.rs]
          decimal  [src/cpu/config.rs]
          token_id  [src/cpu/config.rs]
            whole  [src/cpu/config.rs]  ...
          ple_layers_of  [src/cpu/config.rs]
            whole_number  [src/weights.rs]
        check_kernel_limits  [src/gpu/model.rs]
        WeightSet.tensors  [src/weights.rs]  (guess)
        check_expert_limits  [src/gpu/model.rs]
        DflashFiles.open  [src/gpu/dflash.rs]
          WeightSet.open_dir  [src/weights.rs]  ...
          DflashFiles.read_config  [src/gpu/dflash.rs]
            DflashConfig.from_json  [src/gpu/dflash.rs]
              missing  [src/gpu/dflash.rs]
              tap_layers_of  [src/gpu/dflash.rs]
                whole_number  [src/weights.rs]
              token_of  [src/gpu/dflash.rs]
              whole_number  [src/weights.rs]
              WeightSet.tensors  [src/weights.rs]
            DflashFiles.check_and_keep  [src/gpu/dflash.rs]
              check_fits  [src/gpu/dflash.rs]
                missing  [src/gpu/dflash.rs]
              advise_codebooks  [src/gpu/dflash.rs]
                WeightSet.advise_random  [src/weights.rs]
        advise_random_reads  [src/gpu/model.rs]
          WeightSet.tensors  [src/weights.rs]
          is_random_read  [src/gpu/model.rs]
          WeightSet.advise_random  [src/weights.rs]
        read_use  [src/gpu/expert_use.rs]
          ExpertUse.parse  [src/gpu/expert_use.rs]
            line_counts  [src/gpu/expert_use.rs]
        Steps.swaps_on  [src/gpu/model.rs]  (guess)
        Gpu.open_with_options  [src/gpu/mod.rs]
          Gpu.start  [src/gpu/mod.rs]
            Swaps.new  [src/gpu/swaps.rs]
              Usage.new  [src/gpu/swaps.rs]
          Gpu.load_weights  [src/gpu/mod.rs]  (guess)
        report_placement  [src/gpu/model.rs]
          Placement.vram_experts  [src/gpu/mod.rs]
          Placement.pinned_experts  [src/gpu/mod.rs]
        Gpu.placement  [src/gpu/mod.rs]  (guess)
        small_weights  [src/gpu/model.rs]
          WeightSet.tensors  [src/weights.rs]
          is_small_weight  [src/gpu/model.rs]
          WeightSet.bytes  [src/weights.rs]
          bf16_bytes_to_f32  [src/formats.rs]
            from_bf16  [src/formats.rs]
        inverse_frequencies  [src/gpu/model.rs]
        Dflash.upload  [src/gpu/dflash.rs]
          dflash_small  [src/gpu/dflash.rs]
            WeightSet.tensors  [src/weights.rs]
            is_small_weight  [src/gpu/model.rs]
            WeightSet.bytes  [src/weights.rs]
            bf16_bytes_to_f32  [src/formats.rs]  ...
          Dflash.place  [src/gpu/dflash.rs]
            inverse_frequencies  [src/gpu/model.rs]
        read_warm_tables  [src/gpu/model.rs]
          WeightSet.tensors  [src/weights.rs]
          is_warm_table  [src/gpu/model.rs]
          WeightSet.read_through  [src/weights.rs]
          read_codebooks  [src/gpu/model.rs]
            WeightSet.read_through  [src/weights.rs]
    GpuEngine.with_drafts  [src/answer.rs]
      GpuModel.new_state  [src/gpu/model.rs]
        GpuModel.kept  [src/gpu/model.rs]
          GpuModel.zeroed  [src/gpu/model.rs]
          GpuModel.streams_len  [src/gpu/model.rs]
          GpuModel.ple_history_len  [src/gpu/model.rs]
          new_recent_ids  [src/cpu/ngram.rs]
          GpuModel.delta_pool  [src/gpu/model.rs]
            GpuModel.delta_layer_indices  [src/gpu/model.rs]
              GpuModel.layer_kind  [src/gpu/model.rs]
            GpuModel.delta_heads_len  [src/gpu/model.rs]
            GpuModel.zeroed  [src/gpu/model.rs]
            Gpu.view_of  [src/gpu/mod.rs]
            GpuModel.copy_back  [src/gpu/model.rs]
            delta_name  [src/gpu/model.rs]
              layer_prefix  [src/gpu/model.rs]
            GpuModel.delta_channels  [src/gpu/model.rs]
            GpuModel.delta_memory_len  [src/gpu/model.rs]
            GpuModel.delta_history_len  [src/gpu/model.rs]
              GpuModel.delta_channels  [src/gpu/model.rs]
          GpuModel.experts_count  [src/gpu/model.rs]
            GpuModel.tensor  [src/gpu/model.rs]
              WeightSet.tensor  [src/weights.rs]
            mlp_name  [src/gpu/model.rs]
              layer_prefix  [src/gpu/model.rs]
          Gpu.expert_work  [src/gpu/mod.rs]
            Swaps.restart_counts  [src/gpu/swaps.rs]  (guess)
          GpuModel.delta_layers  [src/gpu/model.rs]
            GpuModel.delta_memory_len  [src/gpu/model.rs]
            GpuModel.delta_history_len  [src/gpu/model.rs]  ...
            GpuModel.delta_layer_indices  [src/gpu/model.rs]  ...
            Gpu.view_of  [src/gpu/mod.rs]
          GpuModel.attention_layers  [src/gpu/model.rs]
            key_value_width  [src/gpu/model.rs]
            GpuModel.attention_layer  [src/gpu/model.rs]
              GpuModel.zeroed  [src/gpu/model.rs]
          GpuModel.dflash_layers  [src/gpu/model.rs]
            dflash_key_value_width  [src/gpu/model.rs]
            GpuModel.attention_layer  [src/gpu/model.rs]  ...
        GpuModel.zeroed  [src/gpu/model.rs]
        GpuModel.streams_len  [src/gpu/model.rs]
        GpuModel.new_round  [src/gpu/model.rs]
          GpuModel.streams_len  [src/gpu/model.rs]
          GpuModel.tensor  [src/gpu/model.rs]  ...
          GpuModel.ple_scratch  [src/gpu/model.rs]
            GpuModel.tensor  [src/gpu/model.rs]  ...
            ple_name  [src/cpu/ngram.rs]
            GpuModel.streams_len  [src/gpu/model.rs]
            GpuModel.zeroed  [src/gpu/model.rs]
            GpuModel.ple_history_len  [src/gpu/model.rs]
          GpuModel.new_fuse  [src/gpu/model.rs]
            GpuModel.streams_len  [src/gpu/model.rs]
            GpuModel.zeroed  [src/gpu/model.rs]
            Gpu.quantized  [src/gpu/dense.rs]
              quantized_words  [src/gpu/dense.rs]
          GpuModel.new_check  [src/gpu/model.rs]
            GpuModel.zeroed  [src/gpu/model.rs]
            GpuModel.streams_len  [src/gpu/model.rs]
          GpuModel.zeroed  [src/gpu/model.rs]
          Gpu.quantized  [src/gpu/dense.rs]  ...
          GpuModel.delta_scratch  [src/gpu/model.rs]
            GpuModel.delta_channels  [src/gpu/model.rs]
            GpuModel.zeroed  [src/gpu/model.rs]
            Gpu.quantized  [src/gpu/dense.rs]  ...
          GpuModel.attention_scratch  [src/gpu/model.rs]
            query_width  [src/gpu/model.rs]
            key_value_width  [src/gpu/model.rs]
            GpuModel.zeroed  [src/gpu/model.rs]
            Gpu.quantized  [src/gpu/dense.rs]  ...
          GpuModel.moe_scratch  [src/gpu/model.rs]
            GpuModel.experts_count  [src/gpu/model.rs]  ...
            GpuModel.tensor  [src/gpu/model.rs]  ...
            mlp_name  [src/gpu/model.rs]  ...
            GpuModel.zeroed  [src/gpu/model.rs]
            Gpu.quantized  [src/gpu/dense.rs]  ...
          GpuModel.new_dflash_round  [src/gpu/model.rs]
            dflash_key_value_width  [src/gpu/model.rs]
            GpuModel.zeroed  [src/gpu/model.rs]
            Gpu.quantized  [src/gpu/dense.rs]  ...

main  [src/bin/inventory.rs]
  read_headers  [src/bin/inventory.rs]
    WeightFile.open  [src/weights.rs]
      map_file  [src/weights.rs]
      header_object  [src/weights.rs]
      read_tensor  [src/weights.rs]
        number_list  [src/weights.rs]
          whole_number  [src/weights.rs]
        tensor_end  [src/weights.rs]
          byte_count  [src/weights.rs]
            Dtype.size  [src/weights.rs]
    Inventory.add  [src/bin/inventory.rs]
      group_of  [src/bin/inventory.rs]
      Tensor.numbers  [src/weights.rs]
      Totals.add_tensor  [src/bin/inventory.rs]
      layer_of  [src/bin/inventory.rs]
        ExpertUse.parse  [src/gpu/expert_use.rs]  (guess)
      part_of  [src/bin/inventory.rs]
  print_groups  [src/bin/inventory.rs]
    print_group  [src/bin/inventory.rs]
      gigabytes  [src/bin/inventory.rs]
      nvfp4_gigabytes  [src/bin/inventory.rs]
    label  [src/bin/inventory.rs]
  print_layers  [src/bin/inventory.rs]
    print_layer  [src/bin/inventory.rs]
      gigabytes  [src/bin/inventory.rs]
      LayerBytes.total  [src/bin/inventory.rs]
  read_index  [src/bin/inventory.rs]
  check_against_index  [src/bin/inventory.rs]

main  [src/bin/profile.rs]
  prompt_of  [src/bin/profile.rs]
  usage  [src/bin/profile.rs]
  load_tokenizers  [src/chat.rs]
    tokenizer_of  [src/chat.rs]
  chat_ids  [src/chat.rs]
    turn_start  [src/chat.rs]
      encode  [src/chat.rs]
    encode  [src/chat.rs]
    turn_end  [src/chat.rs]
      encode  [src/chat.rs]
    turn  [src/chat.rs]
      turn_start  [src/chat.rs]  ...
      encode  [src/chat.rs]
      turn_end  [src/chat.rs]  ...
    assistant_turn  [src/chat.rs]
      assistant_start  [src/chat.rs]
        turn_start  [src/chat.rs]  ...
      outer_blanks_cut  [src/chat.rs]
        is_blank  [src/chat.rs]
      encode  [src/chat.rs]
      turn_end  [src/chat.rs]  ...
    assistant_start  [src/chat.rs]  ...
  too_long  [src/chat.rs]
  profile_on_gpu  [src/bin/profile.rs]
    open_model  [src/answer.rs]
      GpuModel.open_with_dflash  [src/gpu/model.rs]
        Steps.from_environment  [src/gpu/model.rs]
          Steps.from_names  [src/gpu/model.rs]
            Steps.from_list  [src/gpu/model.rs]
              unknown_step  [src/gpu/model.rs]
          unknown_step  [src/gpu/model.rs]
        WeightSet.open_dir  [src/weights.rs]
          safetensors_paths  [src/weights.rs]
          WeightFile.open  [src/weights.rs]
            map_file  [src/weights.rs]
            header_object  [src/weights.rs]
            read_tensor  [src/weights.rs]
              number_list  [src/weights.rs]
                whole_number  [src/weights.rs]
              tensor_end  [src/weights.rs]
                byte_count  [src/weights.rs]
                  Dtype.size  [src/weights.rs]
        Config.from_json  [src/cpu/config.rs]
          missing  [src/cpu/config.rs]
          whole  [src/cpu/config.rs]
            whole_number  [src/weights.rs]
          layer_kinds_of  [src/cpu/config.rs]
          decimal  [src/cpu/config.rs]
          token_id  [src/cpu/config.rs]
            whole  [src/cpu/config.rs]  ...
          ple_layers_of  [src/cpu/config.rs]
            whole_number  [src/weights.rs]
        check_kernel_limits  [src/gpu/model.rs]
        WeightSet.tensors  [src/weights.rs]  (guess)
        check_expert_limits  [src/gpu/model.rs]
        DflashFiles.open  [src/gpu/dflash.rs]
          WeightSet.open_dir  [src/weights.rs]  ...
          DflashFiles.read_config  [src/gpu/dflash.rs]
            DflashConfig.from_json  [src/gpu/dflash.rs]
              missing  [src/gpu/dflash.rs]
              tap_layers_of  [src/gpu/dflash.rs]
                whole_number  [src/weights.rs]
              token_of  [src/gpu/dflash.rs]
              whole_number  [src/weights.rs]
              WeightSet.tensors  [src/weights.rs]
            DflashFiles.check_and_keep  [src/gpu/dflash.rs]
              check_fits  [src/gpu/dflash.rs]
                missing  [src/gpu/dflash.rs]
              advise_codebooks  [src/gpu/dflash.rs]
                WeightSet.advise_random  [src/weights.rs]
        advise_random_reads  [src/gpu/model.rs]
          WeightSet.tensors  [src/weights.rs]
          is_random_read  [src/gpu/model.rs]
          WeightSet.advise_random  [src/weights.rs]
        read_use  [src/gpu/expert_use.rs]
          ExpertUse.parse  [src/gpu/expert_use.rs]
            line_counts  [src/gpu/expert_use.rs]
        Steps.swaps_on  [src/gpu/model.rs]  (guess)
        Gpu.open_with_options  [src/gpu/mod.rs]
          Gpu.start  [src/gpu/mod.rs]
            Swaps.new  [src/gpu/swaps.rs]
              Usage.new  [src/gpu/swaps.rs]
          Gpu.load_weights  [src/gpu/mod.rs]  (guess)
        report_placement  [src/gpu/model.rs]
          Placement.vram_experts  [src/gpu/mod.rs]
          Placement.pinned_experts  [src/gpu/mod.rs]
        Gpu.placement  [src/gpu/mod.rs]  (guess)
        small_weights  [src/gpu/model.rs]
          WeightSet.tensors  [src/weights.rs]
          is_small_weight  [src/gpu/model.rs]
          WeightSet.bytes  [src/weights.rs]
          bf16_bytes_to_f32  [src/formats.rs]
            from_bf16  [src/formats.rs]
        inverse_frequencies  [src/gpu/model.rs]
        Dflash.upload  [src/gpu/dflash.rs]
          dflash_small  [src/gpu/dflash.rs]
            WeightSet.tensors  [src/weights.rs]
            is_small_weight  [src/gpu/model.rs]
            WeightSet.bytes  [src/weights.rs]
            bf16_bytes_to_f32  [src/formats.rs]  ...
          Dflash.place  [src/gpu/dflash.rs]
            inverse_frequencies  [src/gpu/model.rs]
        read_warm_tables  [src/gpu/model.rs]
          WeightSet.tensors  [src/weights.rs]
          is_warm_table  [src/gpu/model.rs]
          WeightSet.read_through  [src/weights.rs]
          read_codebooks  [src/gpu/model.rs]
            WeightSet.read_through  [src/weights.rs]
    GpuModel.start_timer  [src/gpu/model.rs]
      Gpu.start_timer  [src/gpu/mod.rs]
    Profiled.new  [src/bin/profile.rs]
      GpuEngine.new  [src/answer.rs]
        GpuEngine.with_drafts  [src/answer.rs]
          GpuModel.new_state  [src/gpu/model.rs]
            GpuModel.kept  [src/gpu/model.rs]
              GpuModel.zeroed  [src/gpu/model.rs]
              GpuModel.streams_len  [src/gpu/model.rs]
              GpuModel.ple_history_len  [src/gpu/model.rs]
              new_recent_ids  [src/cpu/ngram.rs]
              GpuModel.delta_pool  [src/gpu/model.rs]
                GpuModel.delta_layer_indices  [src/gpu/model.rs]
                  GpuModel.layer_kind  [src/gpu/model.rs]
                GpuModel.delta_heads_len  [src/gpu/model.rs]
                GpuModel.zeroed  [src/gpu/model.rs]
                Gpu.view_of  [src/gpu/mod.rs]
                GpuModel.copy_back  [src/gpu/model.rs]
                delta_name  [src/gpu/model.rs]
                  layer_prefix  [src/gpu/model.rs]
                GpuModel.delta_channels  [src/gpu/model.rs]
                GpuModel.delta_memory_len  [src/gpu/model.rs]
                GpuModel.delta_history_len  [src/gpu/model.rs]
                  GpuModel.delta_channels  [src/gpu/model.rs]
              GpuModel.experts_count  [src/gpu/model.rs]
                GpuModel.tensor  [src/gpu/model.rs]
                  WeightSet.tensor  [src/weights.rs]
                mlp_name  [src/gpu/model.rs]
                  layer_prefix  [src/gpu/model.rs]
              Gpu.expert_work  [src/gpu/mod.rs]
                Swaps.restart_counts  [src/gpu/swaps.rs]  (guess)
              GpuModel.delta_layers  [src/gpu/model.rs]
                GpuModel.delta_memory_len  [src/gpu/model.rs]
                GpuModel.delta_history_len  [src/gpu/model.rs]  ...
                GpuModel.delta_layer_indices  [src/gpu/model.rs]  ...
                Gpu.view_of  [src/gpu/mod.rs]
              GpuModel.attention_layers  [src/gpu/model.rs]
                key_value_width  [src/gpu/model.rs]
                GpuModel.attention_layer  [src/gpu/model.rs]
                  GpuModel.zeroed  [src/gpu/model.rs]
              GpuModel.dflash_layers  [src/gpu/model.rs]
                dflash_key_value_width  [src/gpu/model.rs]
                GpuModel.attention_layer  [src/gpu/model.rs]  ...
            GpuModel.zeroed  [src/gpu/model.rs]
            GpuModel.streams_len  [src/gpu/model.rs]
            GpuModel.new_round  [src/gpu/model.rs]
              GpuModel.streams_len  [src/gpu/model.rs]
              GpuModel.tensor  [src/gpu/model.rs]  ...
              GpuModel.ple_scratch  [src/gpu/model.rs]
                GpuModel.tensor  [src/gpu/model.rs]  ...
                ple_name  [src/cpu/ngram.rs]
                GpuModel.streams_len  [src/gpu/model.rs]
                GpuModel.zeroed  [src/gpu/model.rs]
                GpuModel.ple_history_len  [src/gpu/model.rs]
              GpuModel.new_fuse  [src/gpu/model.rs]
                GpuModel.streams_len  [src/gpu/model.rs]
                GpuModel.zeroed  [src/gpu/model.rs]
                Gpu.quantized  [src/gpu/dense.rs]
                  quantized_words  [src/gpu/dense.rs]
              GpuModel.new_check  [src/gpu/model.rs]
                GpuModel.zeroed  [src/gpu/model.rs]
                GpuModel.streams_len  [src/gpu/model.rs]
              GpuModel.zeroed  [src/gpu/model.rs]
              Gpu.quantized  [src/gpu/dense.rs]  ...
              GpuModel.delta_scratch  [src/gpu/model.rs]
                GpuModel.delta_channels  [src/gpu/model.rs]
                GpuModel.zeroed  [src/gpu/model.rs]
                Gpu.quantized  [src/gpu/dense.rs]  ...
              GpuModel.attention_scratch  [src/gpu/model.rs]
                query_width  [src/gpu/model.rs]
                key_value_width  [src/gpu/model.rs]
                GpuModel.zeroed  [src/gpu/model.rs]
                Gpu.quantized  [src/gpu/dense.rs]  ...
              GpuModel.moe_scratch  [src/gpu/model.rs]
                GpuModel.experts_count  [src/gpu/model.rs]  ...
                GpuModel.tensor  [src/gpu/model.rs]  ...
                mlp_name  [src/gpu/model.rs]  ...
                GpuModel.zeroed  [src/gpu/model.rs]
                Gpu.quantized  [src/gpu/dense.rs]  ...
              GpuModel.new_dflash_round  [src/gpu/model.rs]
                dflash_key_value_width  [src/gpu/model.rs]
                GpuModel.zeroed  [src/gpu/model.rs]
                Gpu.quantized  [src/gpu/dense.rs]  ...
    Profiled.into_sections  [src/bin/profile.rs]
      milliseconds  [src/bin/profile.rs]
      GpuModel.take_timings  [src/gpu/model.rs]
        Gpu.take_timings  [src/gpu/mod.rs]
          Timer.take  [src/gpu/timer.rs]  (guess)
      GpuEngine.pick_homes  [src/answer.rs]
        GpuModel.pick_homes  [src/gpu/model.rs]
          Gpu.read_pick_homes  [src/gpu/mod.rs]
            Gpu.count_tables  [src/gpu/mod.rs]
              layer_number  [src/gpu/mod.rs]
                ExpertUse.parse  [src/gpu/expert_use.rs]  (guess)
            Gpu.expert_layer  [src/gpu/mod.rs]
      PickHomes.since  [src/gpu/mod.rs]  (guess)
    section_table  [src/bin/profile.rs]
      section_rows  [src/bin/profile.rs]
        Timings.ms  [src/gpu/timer.rs]
        card_spans_ms  [src/bin/profile.rs]
          Part.is_card  [src/gpu/timer.rs]  (guess)
          Timings.ms  [src/gpu/timer.rs]
        Part.is_card  [src/gpu/timer.rs]  (guess)
        Part.name  [src/gpu/timer.rs]  (guess)
        traffic_of  [src/bin/profile.rs]
          experts_traffic  [src/bin/profile.rs]
            traffic_at  [src/bin/profile.rs]
          traffic_at  [src/bin/profile.rs]
          Timings.bytes  [src/gpu/timer.rs]
      a_round  [src/bin/profile.rs]
      traffic_cells  [src/bin/profile.rs]
        a_round  [src/bin/profile.rs]
      card_timer_ratio  [src/bin/profile.rs]
        Timings.ms  [src/gpu/timer.rs]
        card_spans_ms  [src/bin/profile.rs]  ...
    ms_per_token  [src/bin/profile.rs]

main  [src/bin/quantize.rs]
  convert_file  [src/bin/quantize.rs]
    WeightFile.open  [src/weights.rs]
      map_file  [src/weights.rs]
      header_object  [src/weights.rs]
      read_tensor  [src/weights.rs]
        number_list  [src/weights.rs]
          whole_number  [src/weights.rs]
        tensor_end  [src/weights.rs]
          byte_count  [src/weights.rs]
            Dtype.size  [src/weights.rs]
    planned  [src/bin/quantize.rs]
      kind_of  [src/bin/quantize.rs]
    header_bytes  [src/weights.rs]
      tensor_end  [src/weights.rs]  ...
    data_bytes  [src/bin/quantize.rs]
      Dtype.size  [src/weights.rs]  (guess)
    totals_of  [src/bin/quantize.rs]
      WeightFile.open  [src/weights.rs]  ...
    converted  [src/bin/quantize.rs]
      kind_of  [src/bin/quantize.rs]
      convert_experts  [src/bin/quantize.rs]
        quantize_expert  [src/bin/quantize.rs]
          bf16_bytes_to_f32  [src/formats.rs]
            from_bf16  [src/formats.rs]
          nvfp4_tensor_scale  [src/formats.rs]
            largest_magnitude  [src/formats.rs]
          quantize_nvfp4  [src/formats.rs]
            largest_magnitude  [src/formats.rs]
            to_fp8  [src/formats.rs]
              code_at_or_below  [src/formats.rs]
              nearer_code  [src/formats.rs]
            from_fp8  [src/formats.rs]
            to_fp4  [src/formats.rs]
              code_at_or_below  [src/formats.rs]
              nearer_code  [src/formats.rs]
            pack  [src/formats.rs]
      convert_ngram  [src/bin/quantize.rs]
        Dtype.size  [src/weights.rs]  (guess)
        quantize_fp8_rows  [src/formats.rs]
          largest_magnitude  [src/formats.rs]
          to_fp8  [src/formats.rs]  ...
        bf16_bytes_to_f32  [src/formats.rs]  ...

main  [src/bin/record_expert_use.rs]
  load_tokenizers  [src/chat.rs]
    tokenizer_of  [src/chat.rs]
  GpuModel.open  [src/gpu/model.rs]
    GpuModel.open_with_budget  [src/gpu/model.rs]
      GpuModel.open_with_dflash  [src/gpu/model.rs]
        Steps.from_environment  [src/gpu/model.rs]
          Steps.from_names  [src/gpu/model.rs]
            Steps.from_list  [src/gpu/model.rs]
              unknown_step  [src/gpu/model.rs]
          unknown_step  [src/gpu/model.rs]
        WeightSet.open_dir  [src/weights.rs]
          safetensors_paths  [src/weights.rs]
          WeightFile.open  [src/weights.rs]
            map_file  [src/weights.rs]
            header_object  [src/weights.rs]
            read_tensor  [src/weights.rs]
              number_list  [src/weights.rs]
                whole_number  [src/weights.rs]
              tensor_end  [src/weights.rs]
                byte_count  [src/weights.rs]
                  Dtype.size  [src/weights.rs]
        Config.from_json  [src/cpu/config.rs]
          missing  [src/cpu/config.rs]
          whole  [src/cpu/config.rs]
            whole_number  [src/weights.rs]
          layer_kinds_of  [src/cpu/config.rs]
          decimal  [src/cpu/config.rs]
          token_id  [src/cpu/config.rs]
            whole  [src/cpu/config.rs]  ...
          ple_layers_of  [src/cpu/config.rs]
            whole_number  [src/weights.rs]
        check_kernel_limits  [src/gpu/model.rs]
        WeightSet.tensors  [src/weights.rs]  (guess)
        check_expert_limits  [src/gpu/model.rs]
        DflashFiles.open  [src/gpu/dflash.rs]
          WeightSet.open_dir  [src/weights.rs]  ...
          DflashFiles.read_config  [src/gpu/dflash.rs]
            DflashConfig.from_json  [src/gpu/dflash.rs]
              missing  [src/gpu/dflash.rs]
              tap_layers_of  [src/gpu/dflash.rs]
                whole_number  [src/weights.rs]
              token_of  [src/gpu/dflash.rs]
              whole_number  [src/weights.rs]
              WeightSet.tensors  [src/weights.rs]
            DflashFiles.check_and_keep  [src/gpu/dflash.rs]
              check_fits  [src/gpu/dflash.rs]
                missing  [src/gpu/dflash.rs]
              advise_codebooks  [src/gpu/dflash.rs]
                WeightSet.advise_random  [src/weights.rs]
        advise_random_reads  [src/gpu/model.rs]
          WeightSet.tensors  [src/weights.rs]
          is_random_read  [src/gpu/model.rs]
          WeightSet.advise_random  [src/weights.rs]
        read_use  [src/gpu/expert_use.rs]
          ExpertUse.parse  [src/gpu/expert_use.rs]
            line_counts  [src/gpu/expert_use.rs]
        Steps.swaps_on  [src/gpu/model.rs]  (guess)
        Gpu.open_with_options  [src/gpu/mod.rs]
          Gpu.start  [src/gpu/mod.rs]
            Swaps.new  [src/gpu/swaps.rs]
              Usage.new  [src/gpu/swaps.rs]
          Gpu.load_weights  [src/gpu/mod.rs]  (guess)
        report_placement  [src/gpu/model.rs]
          Placement.vram_experts  [src/gpu/mod.rs]
          Placement.pinned_experts  [src/gpu/mod.rs]
        Gpu.placement  [src/gpu/mod.rs]  (guess)
        small_weights  [src/gpu/model.rs]
          WeightSet.tensors  [src/weights.rs]
          is_small_weight  [src/gpu/model.rs]
          WeightSet.bytes  [src/weights.rs]
          bf16_bytes_to_f32  [src/formats.rs]
            from_bf16  [src/formats.rs]
        inverse_frequencies  [src/gpu/model.rs]
        Dflash.upload  [src/gpu/dflash.rs]
          dflash_small  [src/gpu/dflash.rs]
            WeightSet.tensors  [src/weights.rs]
            is_small_weight  [src/gpu/model.rs]
            WeightSet.bytes  [src/weights.rs]
            bf16_bytes_to_f32  [src/formats.rs]  ...
          Dflash.place  [src/gpu/dflash.rs]
            inverse_frequencies  [src/gpu/model.rs]
        read_warm_tables  [src/gpu/model.rs]
          WeightSet.tensors  [src/weights.rs]
          is_warm_table  [src/gpu/model.rs]
          WeightSet.read_through  [src/weights.rs]
          read_codebooks  [src/gpu/model.rs]
            WeightSet.read_through  [src/weights.rs]
  record_prompts  [src/bin/record_expert_use.rs]
    empty_use  [src/bin/record_expert_use.rs]
      GpuEngine.expert_use  [src/answer.rs]
        GpuModel.expert_use  [src/gpu/model.rs]
          Gpu.read_counts  [src/gpu/mod.rs]
            Timer.collect  [src/gpu/timer.rs]  (guess)
            Gpu.count_tables  [src/gpu/mod.rs]
              layer_number  [src/gpu/mod.rs]
                ExpertUse.parse  [src/gpu/expert_use.rs]  (guess)
      GpuEngine.new  [src/answer.rs]
        GpuEngine.with_drafts  [src/answer.rs]
          GpuModel.new_state  [src/gpu/model.rs]
            GpuModel.kept  [src/gpu/model.rs]
              GpuModel.zeroed  [src/gpu/model.rs]
              GpuModel.streams_len  [src/gpu/model.rs]
              GpuModel.ple_history_len  [src/gpu/model.rs]
              new_recent_ids  [src/cpu/ngram.rs]
              GpuModel.delta_pool  [src/gpu/model.rs]
                GpuModel.delta_layer_indices  [src/gpu/model.rs]
                  GpuModel.layer_kind  [src/gpu/model.rs]
                GpuModel.delta_heads_len  [src/gpu/model.rs]
                GpuModel.zeroed  [src/gpu/model.rs]
                Gpu.view_of  [src/gpu/mod.rs]
                GpuModel.copy_back  [src/gpu/model.rs]
                delta_name  [src/gpu/model.rs]
                  layer_prefix  [src/gpu/model.rs]
                GpuModel.delta_channels  [src/gpu/model.rs]
                GpuModel.delta_memory_len  [src/gpu/model.rs]
                GpuModel.delta_history_len  [src/gpu/model.rs]
                  GpuModel.delta_channels  [src/gpu/model.rs]
              GpuModel.experts_count  [src/gpu/model.rs]
                GpuModel.tensor  [src/gpu/model.rs]
                  WeightSet.tensor  [src/weights.rs]
                mlp_name  [src/gpu/model.rs]
                  layer_prefix  [src/gpu/model.rs]
              Gpu.expert_work  [src/gpu/mod.rs]
                Swaps.restart_counts  [src/gpu/swaps.rs]  (guess)
              GpuModel.delta_layers  [src/gpu/model.rs]
                GpuModel.delta_memory_len  [src/gpu/model.rs]
                GpuModel.delta_history_len  [src/gpu/model.rs]  ...
                GpuModel.delta_layer_indices  [src/gpu/model.rs]  ...
                Gpu.view_of  [src/gpu/mod.rs]
              GpuModel.attention_layers  [src/gpu/model.rs]
                key_value_width  [src/gpu/model.rs]
                GpuModel.attention_layer  [src/gpu/model.rs]
                  GpuModel.zeroed  [src/gpu/model.rs]
              GpuModel.dflash_layers  [src/gpu/model.rs]
                dflash_key_value_width  [src/gpu/model.rs]
                GpuModel.attention_layer  [src/gpu/model.rs]  ...
            GpuModel.zeroed  [src/gpu/model.rs]
            GpuModel.streams_len  [src/gpu/model.rs]
            GpuModel.new_round  [src/gpu/model.rs]
              GpuModel.streams_len  [src/gpu/model.rs]
              GpuModel.tensor  [src/gpu/model.rs]  ...
              GpuModel.ple_scratch  [src/gpu/model.rs]
                GpuModel.tensor  [src/gpu/model.rs]  ...
                ple_name  [src/cpu/ngram.rs]
                GpuModel.streams_len  [src/gpu/model.rs]
                GpuModel.zeroed  [src/gpu/model.rs]
                GpuModel.ple_history_len  [src/gpu/model.rs]
              GpuModel.new_fuse  [src/gpu/model.rs]
                GpuModel.streams_len  [src/gpu/model.rs]
                GpuModel.zeroed  [src/gpu/model.rs]
                Gpu.quantized  [src/gpu/dense.rs]
                  quantized_words  [src/gpu/dense.rs]
              GpuModel.new_check  [src/gpu/model.rs]
                GpuModel.zeroed  [src/gpu/model.rs]
                GpuModel.streams_len  [src/gpu/model.rs]
              GpuModel.zeroed  [src/gpu/model.rs]
              Gpu.quantized  [src/gpu/dense.rs]  ...
              GpuModel.delta_scratch  [src/gpu/model.rs]
                GpuModel.delta_channels  [src/gpu/model.rs]
                GpuModel.zeroed  [src/gpu/model.rs]
                Gpu.quantized  [src/gpu/dense.rs]  ...
              GpuModel.attention_scratch  [src/gpu/model.rs]
                query_width  [src/gpu/model.rs]
                key_value_width  [src/gpu/model.rs]
                GpuModel.zeroed  [src/gpu/model.rs]
                Gpu.quantized  [src/gpu/dense.rs]  ...
              GpuModel.moe_scratch  [src/gpu/model.rs]
                GpuModel.experts_count  [src/gpu/model.rs]  ...
                GpuModel.tensor  [src/gpu/model.rs]  ...
                mlp_name  [src/gpu/model.rs]  ...
                GpuModel.zeroed  [src/gpu/model.rs]
                Gpu.quantized  [src/gpu/dense.rs]  ...
              GpuModel.new_dflash_round  [src/gpu/model.rs]
                dflash_key_value_width  [src/gpu/model.rs]
                GpuModel.zeroed  [src/gpu/model.rs]
                Gpu.quantized  [src/gpu/dense.rs]  ...
    chat_ids  [src/chat.rs]
      turn_start  [src/chat.rs]
        encode  [src/chat.rs]
      encode  [src/chat.rs]
      turn_end  [src/chat.rs]
        encode  [src/chat.rs]
      turn  [src/chat.rs]
        turn_start  [src/chat.rs]  ...
        encode  [src/chat.rs]
        turn_end  [src/chat.rs]  ...
      assistant_turn  [src/chat.rs]
        assistant_start  [src/chat.rs]
          turn_start  [src/chat.rs]  ...
        outer_blanks_cut  [src/chat.rs]
          is_blank  [src/chat.rs]
        encode  [src/chat.rs]
        turn_end  [src/chat.rs]  ...
      assistant_start  [src/chat.rs]  ...
    GpuEngine.new  [src/answer.rs]  ...
    GpuEngine.expert_use  [src/answer.rs]  ...
  ExpertUse.text  [src/gpu/expert_use.rs]
  report_held_out  [src/bin/record_expert_use.rs]
    Placement.vram_experts  [src/gpu/mod.rs]  (guess)
    GpuModel.placement  [src/gpu/model.rs]
      Gpu.placement  [src/gpu/mod.rs]
    placing_order  [src/gpu/expert_use.rs]
      by_use  [src/gpu/expert_use.rs]
      no_picks  [src/gpu/expert_use.rs]
      shape_refusal  [src/gpu/expert_use.rs]
    held_out_uses  [src/bin/record_expert_use.rs]
      real_prompt_ids  [src/chat.rs]
        ids_of  [src/chat.rs]
      GpuEngine.new  [src/answer.rs]  ...
      GpuEngine.expert_use  [src/answer.rs]  ...
    empty_use  [src/bin/record_expert_use.rs]  ...
    share_in_vram  [src/gpu/expert_use.rs]

GET /v1/models  [src/bin/serve.rs]
  models  [src/bin/serve.rs]
    now_seconds  [src/bin/serve.rs]

POST /v1/chat/completions  [src/bin/serve.rs]
  completions  [src/bin/serve.rs]
    parse_request  [src/bin/serve.rs]
      parsed_of  [src/bin/serve.rs]
        messages_of  [src/bin/serve.rs]
          message_of  [src/bin/serve.rs]
            parts_of  [src/bin/serve.rs]
              texts_of  [src/bin/serve.rs]
                text_of  [src/bin/serve.rs]
        limit_of  [src/bin/serve.rs]
          whole_limit  [src/bin/serve.rs]
    refuse  [src/bin/serve.rs]
      error_response  [src/bin/serve.rs]
    chat_ids  [src/chat.rs]
      turn_start  [src/chat.rs]
        encode  [src/chat.rs]
      encode  [src/chat.rs]
      turn_end  [src/chat.rs]
        encode  [src/chat.rs]
      turn  [src/chat.rs]
        turn_start  [src/chat.rs]  ...
        encode  [src/chat.rs]
        turn_end  [src/chat.rs]  ...
      assistant_turn  [src/chat.rs]
        assistant_start  [src/chat.rs]
          turn_start  [src/chat.rs]  ...
        outer_blanks_cut  [src/chat.rs]
          is_blank  [src/chat.rs]
        encode  [src/chat.rs]
        turn_end  [src/chat.rs]  ...
      assistant_start  [src/chat.rs]  ...
    too_long  [src/chat.rs]
    queue_and_answer  [src/bin/serve.rs]
      now_seconds  [src/bin/serve.rs]
      model_stopped  [src/bin/serve.rs]
        error_response  [src/bin/serve.rs]
      streamed_answer  [src/bin/serve.rs]
        sse_data  [src/bin/serve.rs]
        chunk_json  [src/bin/serve.rs]
          Reply.chat_id  [src/bin/serve.rs]
        chunk_event  [src/bin/serve.rs]
          sse_data  [src/bin/serve.rs]
          chunk_json  [src/bin/serve.rs]  ...
          finish_name  [src/bin/serve.rs]
      whole_answer  [src/bin/serve.rs]
        completion_json  [src/bin/serve.rs]
          Reply.chat_id  [src/bin/serve.rs]
          finish_name  [src/bin/serve.rs]
        model_stopped  [src/bin/serve.rs]  ...

main  [src/bin/serve.rs]
  drafts_to_check  [src/bin/serve.rs]
    command_of  [src/answer.rs]
      drafts_of  [src/answer.rs]
  load_tokenizers  [src/chat.rs]
    tokenizer_of  [src/chat.rs]
  open_model  [src/answer.rs]
    GpuModel.open_with_dflash  [src/gpu/model.rs]
      Steps.from_environment  [src/gpu/model.rs]
        Steps.from_names  [src/gpu/model.rs]
          Steps.from_list  [src/gpu/model.rs]
            unknown_step  [src/gpu/model.rs]
        unknown_step  [src/gpu/model.rs]
      WeightSet.open_dir  [src/weights.rs]
        safetensors_paths  [src/weights.rs]
        WeightFile.open  [src/weights.rs]
          map_file  [src/weights.rs]
          header_object  [src/weights.rs]
          read_tensor  [src/weights.rs]
            number_list  [src/weights.rs]
              whole_number  [src/weights.rs]
            tensor_end  [src/weights.rs]
              byte_count  [src/weights.rs]
                Dtype.size  [src/weights.rs]
      Config.from_json  [src/cpu/config.rs]
        missing  [src/cpu/config.rs]
        whole  [src/cpu/config.rs]
          whole_number  [src/weights.rs]
        layer_kinds_of  [src/cpu/config.rs]
        decimal  [src/cpu/config.rs]
        token_id  [src/cpu/config.rs]
          whole  [src/cpu/config.rs]  ...
        ple_layers_of  [src/cpu/config.rs]
          whole_number  [src/weights.rs]
      check_kernel_limits  [src/gpu/model.rs]
      WeightSet.tensors  [src/weights.rs]  (guess)
      check_expert_limits  [src/gpu/model.rs]
      DflashFiles.open  [src/gpu/dflash.rs]
        WeightSet.open_dir  [src/weights.rs]  ...
        DflashFiles.read_config  [src/gpu/dflash.rs]
          DflashConfig.from_json  [src/gpu/dflash.rs]
            missing  [src/gpu/dflash.rs]
            tap_layers_of  [src/gpu/dflash.rs]
              whole_number  [src/weights.rs]
            token_of  [src/gpu/dflash.rs]
            whole_number  [src/weights.rs]
            WeightSet.tensors  [src/weights.rs]
          DflashFiles.check_and_keep  [src/gpu/dflash.rs]
            check_fits  [src/gpu/dflash.rs]
              missing  [src/gpu/dflash.rs]
            advise_codebooks  [src/gpu/dflash.rs]
              WeightSet.advise_random  [src/weights.rs]
      advise_random_reads  [src/gpu/model.rs]
        WeightSet.tensors  [src/weights.rs]
        is_random_read  [src/gpu/model.rs]
        WeightSet.advise_random  [src/weights.rs]
      read_use  [src/gpu/expert_use.rs]
        ExpertUse.parse  [src/gpu/expert_use.rs]
          line_counts  [src/gpu/expert_use.rs]
      Steps.swaps_on  [src/gpu/model.rs]  (guess)
      Gpu.open_with_options  [src/gpu/mod.rs]
        Gpu.start  [src/gpu/mod.rs]
          Swaps.new  [src/gpu/swaps.rs]
            Usage.new  [src/gpu/swaps.rs]
        Gpu.load_weights  [src/gpu/mod.rs]  (guess)
      report_placement  [src/gpu/model.rs]
        Placement.vram_experts  [src/gpu/mod.rs]
        Placement.pinned_experts  [src/gpu/mod.rs]
      Gpu.placement  [src/gpu/mod.rs]  (guess)
      small_weights  [src/gpu/model.rs]
        WeightSet.tensors  [src/weights.rs]
        is_small_weight  [src/gpu/model.rs]
        WeightSet.bytes  [src/weights.rs]
        bf16_bytes_to_f32  [src/formats.rs]
          from_bf16  [src/formats.rs]
      inverse_frequencies  [src/gpu/model.rs]
      Dflash.upload  [src/gpu/dflash.rs]
        dflash_small  [src/gpu/dflash.rs]
          WeightSet.tensors  [src/weights.rs]
          is_small_weight  [src/gpu/model.rs]
          WeightSet.bytes  [src/weights.rs]
          bf16_bytes_to_f32  [src/formats.rs]  ...
        Dflash.place  [src/gpu/dflash.rs]
          inverse_frequencies  [src/gpu/model.rs]
      read_warm_tables  [src/gpu/model.rs]
        WeightSet.tensors  [src/weights.rs]
        is_warm_table  [src/gpu/model.rs]
        WeightSet.read_through  [src/weights.rs]
        read_codebooks  [src/gpu/model.rs]
          WeightSet.read_through  [src/weights.rs]
  serve  [src/bin/serve.rs]  (new thread)
    router  [src/bin/serve.rs]
  run_job  [src/bin/serve.rs]
    finish_job  [src/bin/serve.rs]
      finish_name  [src/bin/serve.rs]
  answer_job  [src/bin/serve.rs]
    GpuEngine.with_drafts  [src/answer.rs]
      GpuModel.new_state  [src/gpu/model.rs]
        GpuModel.kept  [src/gpu/model.rs]
          GpuModel.zeroed  [src/gpu/model.rs]
          GpuModel.streams_len  [src/gpu/model.rs]
          GpuModel.ple_history_len  [src/gpu/model.rs]
          new_recent_ids  [src/cpu/ngram.rs]
          GpuModel.delta_pool  [src/gpu/model.rs]
            GpuModel.delta_layer_indices  [src/gpu/model.rs]
              GpuModel.layer_kind  [src/gpu/model.rs]
            GpuModel.delta_heads_len  [src/gpu/model.rs]
            GpuModel.zeroed  [src/gpu/model.rs]
            Gpu.view_of  [src/gpu/mod.rs]
            GpuModel.copy_back  [src/gpu/model.rs]
            delta_name  [src/gpu/model.rs]
              layer_prefix  [src/gpu/model.rs]
            GpuModel.delta_channels  [src/gpu/model.rs]
            GpuModel.delta_memory_len  [src/gpu/model.rs]
            GpuModel.delta_history_len  [src/gpu/model.rs]
              GpuModel.delta_channels  [src/gpu/model.rs]
          GpuModel.experts_count  [src/gpu/model.rs]
            GpuModel.tensor  [src/gpu/model.rs]
              WeightSet.tensor  [src/weights.rs]
            mlp_name  [src/gpu/model.rs]
              layer_prefix  [src/gpu/model.rs]
          Gpu.expert_work  [src/gpu/mod.rs]
            Swaps.restart_counts  [src/gpu/swaps.rs]  (guess)
          GpuModel.delta_layers  [src/gpu/model.rs]
            GpuModel.delta_memory_len  [src/gpu/model.rs]
            GpuModel.delta_history_len  [src/gpu/model.rs]  ...
            GpuModel.delta_layer_indices  [src/gpu/model.rs]  ...
            Gpu.view_of  [src/gpu/mod.rs]
          GpuModel.attention_layers  [src/gpu/model.rs]
            key_value_width  [src/gpu/model.rs]
            GpuModel.attention_layer  [src/gpu/model.rs]
              GpuModel.zeroed  [src/gpu/model.rs]
          GpuModel.dflash_layers  [src/gpu/model.rs]
            dflash_key_value_width  [src/gpu/model.rs]
            GpuModel.attention_layer  [src/gpu/model.rs]  ...
        GpuModel.zeroed  [src/gpu/model.rs]
        GpuModel.streams_len  [src/gpu/model.rs]
        GpuModel.new_round  [src/gpu/model.rs]
          GpuModel.streams_len  [src/gpu/model.rs]
          GpuModel.tensor  [src/gpu/model.rs]  ...
          GpuModel.ple_scratch  [src/gpu/model.rs]
            GpuModel.tensor  [src/gpu/model.rs]  ...
            ple_name  [src/cpu/ngram.rs]
            GpuModel.streams_len  [src/gpu/model.rs]
            GpuModel.zeroed  [src/gpu/model.rs]
            GpuModel.ple_history_len  [src/gpu/model.rs]
          GpuModel.new_fuse  [src/gpu/model.rs]
            GpuModel.streams_len  [src/gpu/model.rs]
            GpuModel.zeroed  [src/gpu/model.rs]
            Gpu.quantized  [src/gpu/dense.rs]
              quantized_words  [src/gpu/dense.rs]
          GpuModel.new_check  [src/gpu/model.rs]
            GpuModel.zeroed  [src/gpu/model.rs]
            GpuModel.streams_len  [src/gpu/model.rs]
          GpuModel.zeroed  [src/gpu/model.rs]
          Gpu.quantized  [src/gpu/dense.rs]  ...
          GpuModel.delta_scratch  [src/gpu/model.rs]
            GpuModel.delta_channels  [src/gpu/model.rs]
            GpuModel.zeroed  [src/gpu/model.rs]
            Gpu.quantized  [src/gpu/dense.rs]  ...
          GpuModel.attention_scratch  [src/gpu/model.rs]
            query_width  [src/gpu/model.rs]
            key_value_width  [src/gpu/model.rs]
            GpuModel.zeroed  [src/gpu/model.rs]
            Gpu.quantized  [src/gpu/dense.rs]  ...
          GpuModel.moe_scratch  [src/gpu/model.rs]
            GpuModel.experts_count  [src/gpu/model.rs]  ...
            GpuModel.tensor  [src/gpu/model.rs]  ...
            mlp_name  [src/gpu/model.rs]  ...
            GpuModel.zeroed  [src/gpu/model.rs]
            Gpu.quantized  [src/gpu/dense.rs]  ...
          GpuModel.new_dflash_round  [src/gpu/model.rs]
            dflash_key_value_width  [src/gpu/model.rs]
            GpuModel.zeroed  [src/gpu/model.rs]
            Gpu.quantized  [src/gpu/dense.rs]  ...
    on_progress  [src/bin/serve.rs]

ChatTokenizer.__init__  [answer-key/chat.py]

ChatTokenizer.tokenize_segment  [answer-key/chat.py]

ShardedRows.__init__  [answer-key/layerwise.py]

ShardedRows.weight  [answer-key/layerwise.py]

ShardedRows.forward  [answer-key/layerwise.py]
  ShardedRows.row  [answer-key/layerwise.py]

hook  [answer-key/layerwise.py]
  as_rows  [answer-key/layerwise.py]

hook  [answer-key/layerwise.py]
  as_rows  [answer-key/layerwise.py]

hook  [answer-key/layerwise.py]
  as_rows  [answer-key/layerwise.py]

answer  [src/answer.rs]
  Engine.feed_round  [src/answer.rs]
    GpuEngine.feed_round  [src/answer.rs]  (impl)
      GpuModel.feed_round  [src/gpu/model.rs]
        GpuModel.feed_round_with  [src/gpu/model.rs]
          check_round_limit  [src/gpu/model.rs]
          GpuModel.settle  [src/gpu/model.rs]
            GpuModel.commit_delta  [src/gpu/model.rs]
              GpuModel.delta_channels  [src/gpu/model.rs]
              launch_blocks  [src/gpu/mod.rs]
              Gpu.timer_on  [src/gpu/mod.rs]
          GpuModel.feed_in_round  [src/gpu/model.rs]
            GpuModel.feed_lane  [src/gpu/model.rs]
              Gpu.host_time  [src/gpu/mod.rs]
                Gpu.timer_on  [src/gpu/mod.rs]
                Gpu.with_timer  [src/gpu/mod.rs]
                Timer.add_host  [src/gpu/timer.rs]  (guess)
              GpuModel.stage_head  [src/gpu/model.rs]
                GpuModel.streams_len  [src/gpu/model.rs]
                embedding_streams  [src/cpu/model.rs]
                  bf16_weight  [src/cpu/math.rs]
                    WeightSet.tensor  [src/weights.rs]
                    Dtype.name  [src/weights.rs]
                    WeightSet.bytes  [src/weights.rs]
                  bf16_bytes_to_f32  [src/formats.rs]
                    from_bf16  [src/formats.rs]
              GpuModel.feed_overlapped  [src/gpu/model.rs]
                Gpu.host_time  [src/gpu/mod.rs]  ...
                GpuModel.capture_head  [src/gpu/model.rs]
                  Gpu.begin_capture  [src/gpu/mod.rs]
                    Timer.clear_plan  [src/gpu/timer.rs]
                    Gpu.with_timer  [src/gpu/mod.rs]
                    Gpu.mark  [src/gpu/mod.rs]
                      Gpu.timer_on  [src/gpu/mod.rs]
                      Gpu.is_capturing  [src/gpu/mod.rs]
                      Gpu.with_timer  [src/gpu/mod.rs]
                      Timer.mark  [src/gpu/timer.rs]  (guess)
                  GpuModel.upload_head  [src/gpu/model.rs]
                    GpuModel.upload  [src/gpu/model.rs]
                    GpuModel.upload_fuse_embedding  [src/gpu/model.rs]
                      GpuModel.upload  [src/gpu/model.rs]
                  GpuModel.run_layers  [src/gpu/model.rs]
                    GpuModel.run_layer  [src/gpu/model.rs]
                      GpuModel.next_read_norm  [src/gpu/model.rs]
                        layer_prefix  [src/gpu/model.rs]
                      GpuModel.ple  [src/gpu/model.rs]
                        GpuModel.ple_gated  [src/gpu/model.rs]
                          Gpu.multiply  [src/gpu/mod.rs]
                            Gpu.matrix  [src/gpu/mod.rs]
                            Gpu.count_reads  [src/gpu/mod.rs]
                              Gpu.timer_on  [src/gpu/mod.rs]
                              Gpu.is_capturing  [src/gpu/mod.rs]
                              Gpu.with_timer  [src/gpu/mod.rs]
                              Timer.count_reads  [src/gpu/timer.rs]  (guess)
                            matrix_bytes  [src/gpu/mod.rs]
                            checked_columns  [src/gpu/mod.rs]
                            Gpu.launch_bf16  [src/gpu/mod.rs]
                              launch_blocks  [src/gpu/mod.rs]
                            bf16_kernel_for  [src/gpu/mod.rs]
                            Gpu.launch_int8  [src/gpu/mod.rs]
                              launch_blocks  [src/gpu/mod.rs]
                            int8_kernel_for  [src/gpu/mod.rs]
                            Gpu.launch_int8_matmul  [src/gpu/mod.rs]
                              launch_blocks  [src/gpu/mod.rs]
                          ple_name  [src/cpu/ngram.rs]
                          GpuModel.rms_norm  [src/gpu/model.rs]
                            GpuModel.rms_norm_with  [src/gpu/model.rs]
                              launch_blocks  [src/gpu/mod.rs]
                        GpuModel.ple_conv  [src/gpu/model.rs]
                          GpuModel.rms_norm  [src/gpu/model.rs]  ...
                          ple_name  [src/cpu/ngram.rs]
                          GpuModel.column  [src/gpu/model.rs]
                            Gpu.view_of  [src/gpu/mod.rs]
                          GpuModel.copy_back  [src/gpu/model.rs]
                        GpuModel.add  [src/gpu/model.rs]
                      GpuModel.copy_back  [src/gpu/model.rs]
                      Gpu.mark  [src/gpu/mod.rs]  ...
                      GpuModel.hyper_mix  [src/gpu/model.rs]
                        layer_prefix  [src/gpu/model.rs]
                        GpuModel.read_normed  [src/gpu/model.rs]
                          GpuModel.rms_norm  [src/gpu/model.rs]  ...
                        GpuModel.quantized_input  [src/gpu/model.rs]
                          Gpu.quantize  [src/gpu/dense.rs]
                            checked_quantized  [src/gpu/dense.rs]
                              quantized_words  [src/gpu/dense.rs]
                            launch_blocks  [src/gpu/mod.rs]
                        Gpu.is_dense  [src/gpu/dense.rs]
                          is_dense_matrix  [src/gpu/dense.rs]
                          Gpu.matrix  [src/gpu/mod.rs]
                        Gpu.multiply_dense_pair  [src/gpu/dense.rs]
                          Gpu.matrix  [src/gpu/mod.rs]
                          checked_dense  [src/gpu/dense.rs]
                            is_dense_matrix  [src/gpu/dense.rs]
                          checked_columns  [src/gpu/mod.rs]
                          checked_quantized  [src/gpu/dense.rs]  ...
                          Gpu.count_reads  [src/gpu/mod.rs]  ...
                          matrix_bytes  [src/gpu/mod.rs]
                          int8_parts  [src/gpu/dense.rs]
                          launch_blocks  [src/gpu/mod.rs]
                        Gpu.multiply_pair  [src/gpu/mod.rs]
                          Gpu.matrix  [src/gpu/mod.rs]
                          pairs_in_one_launch  [src/gpu/mod.rs]
                            is_block_int8  [src/gpu/mod.rs]
                              int8_kernel_for  [src/gpu/mod.rs]
                          Gpu.multiply  [src/gpu/mod.rs]  ...
                          Gpu.count_reads  [src/gpu/mod.rs]  ...
                          matrix_bytes  [src/gpu/mod.rs]
                          checked_columns  [src/gpu/mod.rs]
                          Gpu.launch_int8_pair  [src/gpu/mod.rs]
                            launch_blocks  [src/gpu/mod.rs]
                        Gpu.multiply  [src/gpu/mod.rs]  ...
                        GpuModel.finish_mix  [src/gpu/model.rs]
                          Gpu.multiply  [src/gpu/mod.rs]  ...
                      GpuModel.save_tap  [src/gpu/model.rs]
                        GpuModel.column  [src/gpu/model.rs]  ...
                        Gpu.view_of  [src/gpu/mod.rs]
                        GpuModel.copy_back  [src/gpu/model.rs]
                        Gpu.mark  [src/gpu/mod.rs]  ...
                      GpuModel.block_output  [src/gpu/model.rs]
                        GpuModel.layer_kind  [src/gpu/model.rs]
                        GpuModel.delta_net_pooled  [src/gpu/model.rs]
                          GpuModel.delta_logs  [src/gpu/model.rs]
                            GpuModel.delta_channels  [src/gpu/model.rs]
                            GpuModel.delta_heads_len  [src/gpu/model.rs]
                            Gpu.view_of  [src/gpu/mod.rs]
                          GpuModel.quantized_input  [src/gpu/model.rs]  ...
                          Gpu.multiply_read  [src/gpu/dense.rs]
                            Gpu.is_dense  [src/gpu/dense.rs]  ...
                            Gpu.multiply_dense  [src/gpu/dense.rs]
                              Gpu.matrix  [src/gpu/mod.rs]
                              checked_dense  [src/gpu/dense.rs]  ...
                              checked_columns  [src/gpu/mod.rs]
                              checked_quantized  [src/gpu/dense.rs]  ...
                              Gpu.count_reads  [src/gpu/mod.rs]  ...
                              matrix_bytes  [src/gpu/mod.rs]
                              int8_parts  [src/gpu/dense.rs]
                              launch_blocks  [src/gpu/mod.rs]
                            Gpu.multiply  [src/gpu/mod.rs]  ...
                          delta_name  [src/gpu/model.rs]
                            layer_prefix  [src/gpu/model.rs]
                          Gpu.mark  [src/gpu/mod.rs]  ...
                          GpuModel.delta_conv_pooled  [src/gpu/model.rs]
                            delta_name  [src/gpu/model.rs]  ...
                            GpuModel.delta_channels  [src/gpu/model.rs]
                            Gpu.mark  [src/gpu/mod.rs]  ...
                          Gpu.view_of  [src/gpu/mod.rs]
                          Gpu.multiply_read_pair  [src/gpu/dense.rs]
                            Gpu.is_dense  [src/gpu/dense.rs]  ...
                            Gpu.multiply_dense_pair  [src/gpu/dense.rs]  ...
                            Gpu.multiply_read  [src/gpu/dense.rs]  ...
                          GpuModel.delta_step_pooled  [src/gpu/model.rs]
                            Gpu.count_reads  [src/gpu/mod.rs]  ...
                            launch_blocks  [src/gpu/mod.rs]
                            Gpu.mark  [src/gpu/mod.rs]  ...
                          GpuModel.delta_gated_norm  [src/gpu/model.rs]
                            delta_name  [src/gpu/model.rs]  ...
                        GpuModel.delta_net  [src/gpu/model.rs]
                          GpuModel.quantized_input  [src/gpu/model.rs]  ...
                          Gpu.multiply_read  [src/gpu/dense.rs]  ...
                          delta_name  [src/gpu/model.rs]  ...
                          Gpu.mark  [src/gpu/mod.rs]  ...
                          GpuModel.delta_conv  [src/gpu/model.rs]
                            delta_name  [src/gpu/model.rs]  ...
                            GpuModel.column  [src/gpu/model.rs]  ...
                            GpuModel.copy_back  [src/gpu/model.rs]
                            Gpu.mark  [src/gpu/mod.rs]  ...
                          Gpu.multiply_read_pair  [src/gpu/dense.rs]  ...
                          GpuModel.delta_step  [src/gpu/model.rs]
                            delta_name  [src/gpu/model.rs]  ...
                            Gpu.count_reads  [src/gpu/mod.rs]  ...
                            GpuModel.column  [src/gpu/model.rs]  ...
                            launch_blocks  [src/gpu/mod.rs]
                            Gpu.mark  [src/gpu/mod.rs]  ...
                            GpuModel.copy_back  [src/gpu/model.rs]
                          GpuModel.delta_gated_norm  [src/gpu/model.rs]  ...
                        GpuModel.attention  [src/gpu/model.rs]
                          GpuModel.quantized_input  [src/gpu/model.rs]  ...
                          Gpu.multiply_read  [src/gpu/dense.rs]  ...
                          attention_name  [src/gpu/model.rs]
                            layer_prefix  [src/gpu/model.rs]
                          GpuModel.split_query_gate  [src/gpu/model.rs]
                          GpuModel.rms_norm  [src/gpu/model.rs]  ...
                          Gpu.multiply_read_pair  [src/gpu/dense.rs]  ...
                          Gpu.mark  [src/gpu/mod.rs]  ...
                          GpuModel.attention_columns  [src/gpu/model.rs]
                            GpuModel.rotary_columns  [src/gpu/model.rs]
                            GpuModel.kv_append_columns  [src/gpu/model.rs]
                            GpuModel.attend_columns  [src/gpu/model.rs]
                              launch_blocks  [src/gpu/mod.rs]
                              key_value_width  [src/gpu/model.rs]
                          GpuModel.attention_column  [src/gpu/model.rs]
                            GpuModel.column  [src/gpu/model.rs]  ...
                            GpuModel.rotary  [src/gpu/model.rs]
                              GpuModel.rotary_with  [src/gpu/model.rs]
                                GpuModel.rotary  [src/gpu/model.rs]  ...
                            GpuModel.kv_append  [src/gpu/model.rs]
                            GpuModel.attend  [src/gpu/model.rs]
                              GpuModel.attend_with  [src/gpu/model.rs]
                                GpuModel.attend  [src/gpu/model.rs]  ...
                                launch_blocks  [src/gpu/mod.rs]
                              key_value_width  [src/gpu/model.rs]
                          GpuModel.mul_sigmoid  [src/gpu/model.rs]
                      layer_prefix  [src/gpu/model.rs]
                      GpuModel.inject_norm  [src/gpu/model.rs]
                        launch_blocks  [src/gpu/mod.rs]
                      GpuModel.inject  [src/gpu/model.rs]
                      GpuModel.moe  [src/gpu/model.rs]
                        GpuModel.quantized_input  [src/gpu/model.rs]  ...
                        Gpu.multiply_read  [src/gpu/dense.rs]  ...
                        mlp_name  [src/gpu/model.rs]
                          layer_prefix  [src/gpu/model.rs]
                        GpuModel.tensor  [src/gpu/model.rs]
                          WeightSet.tensor  [src/weights.rs]
                        Gpu.mark  [src/gpu/mod.rs]  ...
                        GpuModel.moe_batched  [src/gpu/model.rs]
                          mlp_name  [src/gpu/model.rs]  ...
                          GpuModel.shared_expert  [src/gpu/model.rs]
                            GpuModel.quantized_input  [src/gpu/model.rs]  ...
                            Gpu.multiply_read_pair  [src/gpu/dense.rs]  ...
                            mlp_name  [src/gpu/model.rs]  ...
                            GpuModel.swiglu  [src/gpu/model.rs]
                            Gpu.multiply_read  [src/gpu/dense.rs]  ...
                          Gpu.mark  [src/gpu/mod.rs]  ...
                          Gpu.host_fits  [src/gpu/mod.rs]
                          Gpu.choose_experts_split  [src/gpu/mod.rs]
                            Gpu.expert_layer  [src/gpu/mod.rs]
                            box_words  [src/gpu/mod.rs]
                              box_output  [src/gpu/mod.rs]
                            HostExperts.start  [src/gpu/host_experts.rs]
                              vnni_available  [src/cpu/expert_int8.rs]
                              serve  [src/gpu/host_experts.rs]  (new thread)
                                host_threads  [src/gpu/host_experts.rs]
                                flag  [src/gpu/host_experts.rs]
                                  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
                                answer  [src/gpu/host_experts.rs]
                                  pinned_jobs  [src/gpu/host_experts.rs]
                                    read_word  [src/gpu/host_experts.rs]
                                      ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
                                  read_word  [src/gpu/host_experts.rs]  ...
                                  run_job  [src/gpu/host_experts.rs]
                                    read_word  [src/gpu/host_experts.rs]  ...
                                    expert_forward  [src/cpu/expert_int8.rs]
                                      vnni_available  [src/cpu/expert_int8.rs]
                                      from_fp4  [src/formats.rs]
                                      from_fp8  [src/formats.rs]
                                      dot_row  [src/cpu/expert_int8.rs]
                                      silu  [src/cpu/math.rs]
                                        sigmoid  [src/cpu/math.rs]
                                      quantize  [src/cpu/expert_int8.rs]
                                        quantize_value  [src/cpu/expert_int8.rs]
                                    quantize  [src/cpu/expert_int8.rs]  ...
                                  write_word  [src/gpu/host_experts.rs]
                                    ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
                                  box_output  [src/gpu/mod.rs]
                            HostExperts.register  [src/gpu/host_experts.rs]  (guess)
                            layer_number  [src/gpu/mod.rs]
                              ExpertUse.parse  [src/gpu/expert_use.rs]  (guess)
                            Gpu.pick  [src/gpu/mod.rs]
                              Gpu.expert_layer  [src/gpu/mod.rs]
                              round_columns  [src/gpu/mod.rs]
                              launch_blocks  [src/gpu/mod.rs]
                            Gpu.pinned_view  [src/gpu/mod.rs]
                            HostExperts.mailbox  [src/gpu/host_experts.rs]  (guess)
                            launch_blocks  [src/gpu/mod.rs]
                          Gpu.choose_experts  [src/gpu/mod.rs]
                            Gpu.pick  [src/gpu/mod.rs]  ...
                          tiles_fit  [src/gpu/tiles.rs]
                          Gpu.multiply_expert_tiles  [src/gpu/tiles.rs]
                            tiles_fit  [src/gpu/tiles.rs]
                            round_columns  [src/gpu/mod.rs]
                            Gpu.gate_up_tiles  [src/gpu/tiles.rs]
                              Gpu.expert_layer  [src/gpu/mod.rs]
                              Gpu.pinned_view  [src/gpu/mod.rs]
                              launch_blocks  [src/gpu/mod.rs]
                            Gpu.down_tiles  [src/gpu/tiles.rs]
                              Gpu.expert_layer  [src/gpu/mod.rs]
                              Gpu.pinned_view  [src/gpu/mod.rs]
                              launch_blocks  [src/gpu/mod.rs]
                          Gpu.multiply_experts  [src/gpu/mod.rs]
                            Gpu.expert_layer  [src/gpu/mod.rs]
                            round_columns  [src/gpu/mod.rs]
                            Gpu.pinned_view  [src/gpu/mod.rs]
                            launch_blocks  [src/gpu/mod.rs]
                          Gpu.merge_host_experts  [src/gpu/mod.rs]
                            Gpu.pinned_view  [src/gpu/mod.rs]
                            HostExperts.mailbox  [src/gpu/host_experts.rs]  (guess)
                            launch_blocks  [src/gpu/mod.rs]
                            box_output  [src/gpu/mod.rs]
                          Gpu.combine_experts  [src/gpu/mod.rs]
                        GpuModel.read_router  [src/gpu/model.rs]
                        pick_experts  [src/gpu/mod.rs]
                          ranks_of  [src/gpu/mod.rs]
                            rank_in_column  [src/gpu/mod.rs]
                              Timer.take  [src/gpu/timer.rs]  (guess)
                          count_picks  [src/gpu/mod.rs]
                          ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
                          flags_below  [src/gpu/mod.rs]
                        GpuModel.moe_one_by_one  [src/gpu/model.rs]
                          GpuModel.routed_expert  [src/gpu/model.rs]
                            GpuModel.expert_multiply  [src/gpu/model.rs]
                              GpuModel.tensor  [src/gpu/model.rs]  ...
                              WeightSet.bytes  [src/weights.rs]
                              Gpu.multiply_bf16_expert  [src/gpu/mod.rs]
                            mlp_name  [src/gpu/model.rs]  ...
                            GpuModel.swiglu  [src/gpu/model.rs]
                          GpuModel.add_scaled  [src/gpu/model.rs]
                          GpuModel.shared_expert  [src/gpu/model.rs]  ...
                          GpuModel.add_sigmoid_scaled  [src/gpu/model.rs]
                  Gpu.end_capture  [src/gpu/mod.rs]
                    Gpu.take_marks  [src/gpu/mod.rs]
                      Timer.take_plan  [src/gpu/timer.rs]  (guess)
                GpuModel.capture_tail  [src/gpu/model.rs]
                  Gpu.begin_capture  [src/gpu/mod.rs]  ...
                  GpuModel.upload_ple_rows  [src/gpu/model.rs]
                    GpuModel.upload  [src/gpu/model.rs]
                  GpuModel.run_layers  [src/gpu/model.rs]  ...
                  GpuModel.run_after_layers  [src/gpu/model.rs]
                    GpuModel.run_dflash_fill  [src/gpu/model.rs]
                      GpuModel.fill_context  [src/gpu/model.rs]
                        GpuModel.quantized_input  [src/gpu/model.rs]  ...
                        Gpu.multiply_read  [src/gpu/dense.rs]  ...
                        GpuModel.rms_norm_with  [src/gpu/model.rs]  ...
                      GpuModel.quantized_input  [src/gpu/model.rs]  ...
                      Gpu.multiply_read  [src/gpu/dense.rs]  ...
                      dflash_layer_name  [src/gpu/model.rs]
                      GpuModel.rms_norm_with  [src/gpu/model.rs]  ...
                      GpuModel.rotary_columns  [src/gpu/model.rs]
                      GpuModel.kv_append_columns  [src/gpu/model.rs]
                      GpuModel.column  [src/gpu/model.rs]  ...
                      GpuModel.rotary_with  [src/gpu/model.rs]  ...
                      GpuModel.kv_append  [src/gpu/model.rs]
                      Gpu.mark  [src/gpu/mod.rs]  ...
                    GpuModel.run_check  [src/gpu/model.rs]
                      GpuModel.copy_back  [src/gpu/model.rs]
                      GpuModel.mix  [src/gpu/model.rs]
                        GpuModel.read_normed  [src/gpu/model.rs]  ...
                        GpuModel.quantized_input  [src/gpu/model.rs]  ...
                        Gpu.multiply_read  [src/gpu/dense.rs]  ...
                        GpuModel.finish_mix  [src/gpu/model.rs]  ...
                      GpuModel.lm_head  [src/gpu/model.rs]
                        GpuModel.quantized_input  [src/gpu/model.rs]  ...
                        Gpu.multiply_read  [src/gpu/dense.rs]  ...
                      Gpu.mark  [src/gpu/mod.rs]  ...
                    GpuModel.gather_hidden  [src/gpu/model.rs]
                      GpuModel.streams_len  [src/gpu/model.rs]
                      GpuModel.column  [src/gpu/model.rs]  ...
                      GpuModel.copy_back  [src/gpu/model.rs]
                      Gpu.view_of  [src/gpu/mod.rs]
                    GpuModel.column  [src/gpu/model.rs]  ...
                    GpuModel.copy_back  [src/gpu/model.rs]
                    GpuModel.run_mtp  [src/gpu/model.rs]
                      GpuModel.upload  [src/gpu/model.rs]
                      GpuModel.fuse  [src/gpu/model.rs]
                        GpuModel.rms_norm  [src/gpu/model.rs]  ...
                        GpuModel.streams_len  [src/gpu/model.rs]
                        GpuModel.column  [src/gpu/model.rs]  ...
                        GpuModel.quantized_input  [src/gpu/model.rs]  ...
                        Gpu.multiply_read  [src/gpu/dense.rs]  ...
                        GpuModel.add  [src/gpu/model.rs]
                      GpuModel.run_layer  [src/gpu/model.rs]  ...
                  Gpu.end_capture  [src/gpu/mod.rs]  ...
                Gpu.launch_graph  [src/gpu/mod.rs]
                  Gpu.launch  [src/gpu/mod.rs]
                  Gpu.with_timer  [src/gpu/mod.rs]
                  Timer.collect  [src/gpu/timer.rs]  (guess)
                GpuModel.stage_ple_rows  [src/gpu/model.rs]
                  Gpu.host_time  [src/gpu/mod.rs]  ...
                  GpuModel.stage_rows_at_once  [src/gpu/model.rs]
                    ple_rows_of_round  [src/cpu/ngram.rs]
                      read_hashing  [src/cpu/ngram.rs]
                        i64_values  [src/cpu/ngram.rs]
                          WeightSet.bytes  [src/weights.rs]
                        ple_name  [src/cpu/ngram.rs]
                      row_ids  [src/cpu/ngram.rs]
                        mixed_hash  [src/cpu/ngram.rs]
                      shifted_ids  [src/cpu/ngram.rs]
                        shifted_token  [src/cpu/ngram.rs]
                      io_pool  [src/cpu/ngram.rs]
                      ngram_row  [src/cpu/ngram.rs]
                        WeightSet.tensor  [src/weights.rs]
                        shard_name  [src/cpu/ngram.rs]
                          ple_name  [src/cpu/ngram.rs]
                        WeightSet.bytes  [src/weights.rs]
                        Dtype.size  [src/weights.rs]  (guess)
                        bf16_bytes_to_f32  [src/formats.rs]  ...
                        f32_at  [src/cpu/ngram.rs]
                          Dtype.size  [src/weights.rs]  (guess)
                        from_fp8  [src/formats.rs]
                      row_index  [src/cpu/ngram.rs]
                  GpuModel.stage_rows_per_token  [src/gpu/model.rs]
                    ple_embeddings  [src/cpu/ngram.rs]
                      ngram_embeddings  [src/cpu/ngram.rs]
                        read_hashing  [src/cpu/ngram.rs]  ...
                        row_ids  [src/cpu/ngram.rs]  ...
                        shifted_ids  [src/cpu/ngram.rs]  ...
                        ngram_row  [src/cpu/ngram.rs]  ...
                        row_index  [src/cpu/ngram.rs]
              GpuModel.feed_whole  [src/gpu/model.rs]
                GpuModel.stage_ple_rows  [src/gpu/model.rs]  ...
                Gpu.host_time  [src/gpu/mod.rs]  ...
                GpuModel.capture_round  [src/gpu/model.rs]
                  Gpu.begin_capture  [src/gpu/mod.rs]  ...
                  GpuModel.upload_inputs  [src/gpu/model.rs]
                    GpuModel.upload_head  [src/gpu/model.rs]  ...
                    GpuModel.upload_ple_rows  [src/gpu/model.rs]  ...
                  GpuModel.run_round  [src/gpu/model.rs]
                    GpuModel.run_layers  [src/gpu/model.rs]  ...
                    GpuModel.run_after_layers  [src/gpu/model.rs]  ...
                  Gpu.end_capture  [src/gpu/mod.rs]  ...
                Gpu.launch_graph  [src/gpu/mod.rs]  ...
                GpuModel.upload_inputs  [src/gpu/model.rs]  ...
                GpuModel.run_round  [src/gpu/model.rs]  ...
              GpuModel.finish_round  [src/gpu/model.rs]
                Gpu.check_host_experts  [src/gpu/mod.rs]
                  HostExperts.check  [src/gpu/host_experts.rs]  (guess)
                Steps.swaps_on  [src/gpu/model.rs]
                Gpu.swap_round  [src/gpu/swaps.rs]
                  land  [src/gpu/swaps.rs]
                  Gpu.read_counts  [src/gpu/mod.rs]
                    Timer.collect  [src/gpu/timer.rs]  (guess)
                    Gpu.count_tables  [src/gpu/mod.rs]
                      layer_number  [src/gpu/mod.rs]  ...
                  Swaps.take_picks  [src/gpu/swaps.rs]
                  Usage.add_round  [src/gpu/swaps.rs]
                  Gpu.start_swaps  [src/gpu/swaps.rs]
                    Usage.choose  [src/gpu/swaps.rs]
                      layer_swaps  [src/gpu/swaps.rs]
                        Timer.take  [src/gpu/timer.rs]  (guess)
                      Timer.take  [src/gpu/timer.rs]  (guess)
                    Gpu.start_move  [src/gpu/swaps.rs]
                      Gpu.expert_layer  [src/gpu/mod.rs]
                      slot_of  [src/gpu/swaps.rs]
                      copy_out_of_vram  [src/gpu/swaps.rs]
                        ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
                      copy_into_vram  [src/gpu/swaps.rs]
                        ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
                  Gpu.write_homes  [src/gpu/swaps.rs]
                    Gpu.expert_layer  [src/gpu/mod.rs]
            GpuModel.new_round  [src/gpu/model.rs]
              GpuModel.streams_len  [src/gpu/model.rs]
              GpuModel.tensor  [src/gpu/model.rs]  ...
              GpuModel.ple_scratch  [src/gpu/model.rs]
                GpuModel.tensor  [src/gpu/model.rs]  ...
                ple_name  [src/cpu/ngram.rs]
                GpuModel.streams_len  [src/gpu/model.rs]
                GpuModel.zeroed  [src/gpu/model.rs]
                GpuModel.ple_history_len  [src/gpu/model.rs]
              GpuModel.new_fuse  [src/gpu/model.rs]
                GpuModel.streams_len  [src/gpu/model.rs]
                GpuModel.zeroed  [src/gpu/model.rs]
                Gpu.quantized  [src/gpu/dense.rs]
                  quantized_words  [src/gpu/dense.rs]
              GpuModel.new_check  [src/gpu/model.rs]
                GpuModel.zeroed  [src/gpu/model.rs]
                GpuModel.streams_len  [src/gpu/model.rs]
              GpuModel.zeroed  [src/gpu/model.rs]
              Gpu.quantized  [src/gpu/dense.rs]  ...
              GpuModel.delta_scratch  [src/gpu/model.rs]
                GpuModel.delta_channels  [src/gpu/model.rs]
                GpuModel.zeroed  [src/gpu/model.rs]
                Gpu.quantized  [src/gpu/dense.rs]  ...
              GpuModel.attention_scratch  [src/gpu/model.rs]
                query_width  [src/gpu/model.rs]
                key_value_width  [src/gpu/model.rs]
                GpuModel.zeroed  [src/gpu/model.rs]
                Gpu.quantized  [src/gpu/dense.rs]  ...
              GpuModel.moe_scratch  [src/gpu/model.rs]
                GpuModel.experts_count  [src/gpu/model.rs]
                  GpuModel.tensor  [src/gpu/model.rs]  ...
                  mlp_name  [src/gpu/model.rs]  ...
                GpuModel.tensor  [src/gpu/model.rs]  ...
                mlp_name  [src/gpu/model.rs]  ...
                GpuModel.zeroed  [src/gpu/model.rs]
                Gpu.quantized  [src/gpu/dense.rs]  ...
              GpuModel.new_dflash_round  [src/gpu/model.rs]
                dflash_key_value_width  [src/gpu/model.rs]
                GpuModel.zeroed  [src/gpu/model.rs]
                Gpu.quantized  [src/gpu/dense.rs]  ...
    Profiled.feed_round  [src/bin/profile.rs]  (impl)
      Profiled.timed  [src/bin/profile.rs]
        milliseconds  [src/bin/profile.rs]
      GpuEngine.attention_read_bytes  [src/answer.rs]
        GpuModel.attention_read_bytes  [src/gpu/model.rs]
          key_value_width  [src/gpu/model.rs]
  Engine.scores  [src/answer.rs]
    GpuEngine.scores  [src/answer.rs]  (impl)
      GpuModel.scores  [src/gpu/model.rs]
        Gpu.host_time  [src/gpu/mod.rs]  ...
        GpuModel.final_mix  [src/gpu/model.rs]
          GpuModel.mix  [src/gpu/model.rs]  ...
        GpuModel.lm_head  [src/gpu/model.rs]  ...
    Profiled.scores  [src/bin/profile.rs]  (impl)
      Profiled.reading_section  [src/bin/profile.rs]
        milliseconds  [src/bin/profile.rs]
        GpuModel.take_timings  [src/gpu/model.rs]
          Gpu.take_timings  [src/gpu/mod.rs]
            Timer.take  [src/gpu/timer.rs]  (guess)
        GpuEngine.pick_homes  [src/answer.rs]
          GpuModel.pick_homes  [src/gpu/model.rs]
            Gpu.read_pick_homes  [src/gpu/mod.rs]
              Gpu.count_tables  [src/gpu/mod.rs]  ...
              Gpu.expert_layer  [src/gpu/mod.rs]
      Profiled.timed  [src/bin/profile.rs]  ...
  argmax  [src/answer.rs]
    top_index  [src/cpu/check.rs]
  Run.choose  [src/answer.rs]
    decode  [src/answer.rs]
    printable_text  [src/answer.rs]
    send_piece  [src/answer.rs]
  Engine.draft_width  [src/answer.rs]
    GpuEngine.draft_width  [src/answer.rs]  (impl)
      GpuModel.draft_width  [src/gpu/model.rs]
    Profiled.draft_width  [src/bin/profile.rs]  (impl)
      GpuEngine.draft_width  [src/answer.rs]  ...
  Engine.feed  [src/answer.rs]
    GpuEngine.feed  [src/answer.rs]  (impl)
      GpuModel.feed  [src/gpu/model.rs]
        GpuModel.feed_round  [src/gpu/model.rs]  ...
    Profiled.feed  [src/bin/profile.rs]  (impl)
      Profiled.timed  [src/bin/profile.rs]  ...
      GpuEngine.attention_read_bytes  [src/answer.rs]  ...
  Engine.draft  [src/answer.rs]
    GpuEngine.draft  [src/answer.rs]  (impl)
      GpuModel.has_dflash  [src/gpu/model.rs]
      GpuModel.draft_block  [src/gpu/model.rs]
        GpuModel.draft_block_with  [src/gpu/model.rs]
          GpuModel.new_block  [src/gpu/model.rs]
            dflash_key_value_width  [src/gpu/model.rs]
            GpuModel.zeroed  [src/gpu/model.rs]
            Gpu.quantized  [src/gpu/dense.rs]  ...
          Gpu.host_time  [src/gpu/mod.rs]  ...
          GpuModel.stage_block  [src/gpu/model.rs]
            embedding_streams  [src/cpu/model.rs]  ...
          GpuModel.capture_block  [src/gpu/model.rs]
            Gpu.begin_capture  [src/gpu/mod.rs]  ...
            GpuModel.run_block  [src/gpu/model.rs]
              GpuModel.upload  [src/gpu/model.rs]
              GpuModel.block_attention  [src/gpu/model.rs]
                dflash_layer_name  [src/gpu/model.rs]
                GpuModel.rms_norm_with  [src/gpu/model.rs]  ...
                GpuModel.quantized_input  [src/gpu/model.rs]  ...
                Gpu.multiply_read  [src/gpu/dense.rs]  ...
                GpuModel.grouped_conv  [src/gpu/model.rs]
                GpuModel.block_column  [src/gpu/model.rs]
                  GpuModel.column  [src/gpu/model.rs]  ...
                  GpuModel.rotary_with  [src/gpu/model.rs]  ...
                  GpuModel.kv_append  [src/gpu/model.rs]
                  GpuModel.attend_with  [src/gpu/model.rs]  ...
                  dflash_key_value_width  [src/gpu/model.rs]
                GpuModel.add_scaled  [src/gpu/model.rs]
              GpuModel.block_mlp  [src/gpu/model.rs]
                dflash_layer_name  [src/gpu/model.rs]
                GpuModel.rms_norm_with  [src/gpu/model.rs]  ...
                GpuModel.quantized_input  [src/gpu/model.rs]  ...
                Gpu.multiply_read  [src/gpu/dense.rs]  ...
                GpuModel.grouped_conv  [src/gpu/model.rs]
                GpuModel.swiglu  [src/gpu/model.rs]
                GpuModel.add_scaled  [src/gpu/model.rs]
              Gpu.mark  [src/gpu/mod.rs]  ...
              GpuModel.rms_norm_with  [src/gpu/model.rs]  ...
              GpuModel.block_scores  [src/gpu/model.rs]
                Gpu.view_of  [src/gpu/mod.rs]
                GpuModel.quantized_input  [src/gpu/model.rs]  ...
                Gpu.multiply_read  [src/gpu/dense.rs]  ...
                Gpu.mark  [src/gpu/mod.rs]  ...
            Gpu.end_capture  [src/gpu/mod.rs]  ...
          Gpu.launch_graph  [src/gpu/mod.rs]  ...
          GpuModel.run_block  [src/gpu/model.rs]  ...
          GpuModel.pick_block  [src/gpu/model.rs]
            Gpu.host_time  [src/gpu/mod.rs]  ...
            WeightSet.bytes  [src/weights.rs]
            select  [src/gpu/selector.rs]
              top_candidates  [src/gpu/selector.rs]
                ranking  [src/gpu/selector.rs]
              codebook_row  [src/gpu/selector.rs]
                bf16_bytes_to_f32  [src/formats.rs]  ...
              best_candidate  [src/gpu/selector.rs]
                codebook_row  [src/gpu/selector.rs]  ...
                path_score  [src/gpu/selector.rs]
                ranking  [src/gpu/selector.rs]
      GpuModel.draft  [src/gpu/model.rs]
        GpuModel.draft_with  [src/gpu/model.rs]
          GpuModel.has_drafter  [src/gpu/model.rs]
          GpuModel.stage_draft  [src/gpu/model.rs]
            GpuModel.streams_len  [src/gpu/model.rs]
            embedding_streams  [src/cpu/model.rs]  ...
          Gpu.host_time  [src/gpu/mod.rs]  ...
          GpuModel.capture_draft  [src/gpu/model.rs]
            Gpu.begin_capture  [src/gpu/mod.rs]  ...
            GpuModel.run_draft  [src/gpu/model.rs]
              GpuModel.upload_fuse_embedding  [src/gpu/model.rs]  ...
              GpuModel.gather_hidden  [src/gpu/model.rs]  ...
              GpuModel.run_mtp  [src/gpu/model.rs]  ...
              GpuModel.mix  [src/gpu/model.rs]  ...
              GpuModel.lm_head  [src/gpu/model.rs]  ...
            Gpu.end_capture  [src/gpu/mod.rs]  ...
          Gpu.launch_graph  [src/gpu/mod.rs]  ...
          GpuModel.run_draft  [src/gpu/model.rs]  ...
          top_index  [src/cpu/check.rs]
    Profiled.draft  [src/bin/profile.rs]  (impl)
      Profiled.timed  [src/bin/profile.rs]  ...
  Engine.check  [src/answer.rs]
    GpuEngine.check  [src/answer.rs]  (impl)
      GpuModel.check  [src/gpu/model.rs]
        GpuModel.check_with  [src/gpu/model.rs]
          check_round_limit  [src/gpu/model.rs]
          GpuModel.settle  [src/gpu/model.rs]  ...
          GpuModel.new_round  [src/gpu/model.rs]  ...
          GpuModel.ensure_saved  [src/gpu/model.rs]
            GpuModel.zeroed  [src/gpu/model.rs]
          GpuModel.feed_lane  [src/gpu/model.rs]  ...
          Gpu.host_time  [src/gpu/mod.rs]  ...
          GpuModel.check_rows  [src/gpu/model.rs]
    Profiled.check  [src/bin/profile.rs]  (impl)
      Profiled.timed  [src/bin/profile.rs]  ...
      GpuEngine.attention_read_bytes  [src/answer.rs]  ...
  leading_matches  [src/answer.rs]
    argmax  [src/answer.rs]  ...
  Engine.keep  [src/answer.rs]
    GpuEngine.keep  [src/answer.rs]  (impl)
      GpuModel.keep  [src/gpu/model.rs]
        Gpu.host_time  [src/gpu/mod.rs]  ...
        GpuModel.commit_delta  [src/gpu/model.rs]  ...
        GpuModel.roll_back  [src/gpu/model.rs]
          GpuModel.copy_back  [src/gpu/model.rs]
          GpuModel.column  [src/gpu/model.rs]  ...
          Gpu.timer_on  [src/gpu/mod.rs]
    Profiled.keep  [src/bin/profile.rs]  (impl)
      Profiled.timed  [src/bin/profile.rs]  ...
  Run.choose_drafts  [src/answer.rs]
    Run.choose  [src/answer.rs]  ...
  decode  [src/answer.rs]
  send_piece  [src/answer.rs]

try2_all_cores  [src/bin/bench/cpu.rs]
  dot  [src/bin/bench/cpu.rs]

try2_blocks  [src/bin/bench/cpu.rs]
  blocked  [src/bin/bench/cpu.rs]
    block_answers  [src/bin/bench/cpu.rs]

try2_sums16  [src/bin/bench/cpu.rs]
  blocked  [src/bin/bench/cpu.rs]
    block_answers  [src/bin/bench/cpu.rs]

try2_sums16_avx512  [src/bin/bench/cpu.rs]
  blocked  [src/bin/bench/cpu.rs]
    block_answers  [src/bin/bench/cpu.rs]

dot16_avx512  [src/bin/bench/cpu.rs]
  dot16_compiled_for_avx512  [src/bin/bench/cpu.rs]
    dot16  [src/bin/bench/cpu.rs]

empty  [src/bin/bench/gpu.rs]

copy  [src/bin/bench/gpu.rs]

try3_naive  [src/bin/bench/gpu.rs]

try4_warp  [src/bin/bench/gpu.rs]

try4_warp_bf16  [src/bin/bench/gpu.rs]

try5_tiles  [src/bin/bench/gpu.rs]

Checkable.start  [src/bin/check_model.rs]

Checkable.step  [src/bin/check_model.rs]

Checkable.step_fed  [src/bin/check_model.rs]

Checkable.drop_pages  [src/bin/check_model.rs]

Model.start  [src/bin/check_model.rs]
  State.new  [src/cpu/model.rs]
    DeltaNetState.new  [src/cpu/deltanet.rs]
    PleState.new  [src/cpu/ngram.rs]
      new_recent_ids  [src/cpu/ngram.rs]

Model.step  [src/bin/check_model.rs]
  run_layers  [src/cpu/model.rs]
    check_context_limit  [src/cpu/model.rs]
    embedding_streams  [src/cpu/model.rs]
      bf16_weight  [src/cpu/math.rs]
        WeightSet.tensor  [src/weights.rs]
        Dtype.name  [src/weights.rs]
        WeightSet.bytes  [src/weights.rs]
      bf16_bytes_to_f32  [src/formats.rs]
        from_bf16  [src/formats.rs]
    run_layer  [src/cpu/model.rs]
      with_ple  [src/cpu/model.rs]
        ple  [src/cpu/ngram.rs]
          ple_embeddings  [src/cpu/ngram.rs]
            ngram_embeddings  [src/cpu/ngram.rs]
              read_hashing  [src/cpu/ngram.rs]
                i64_values  [src/cpu/ngram.rs]
                  WeightSet.bytes  [src/weights.rs]
                ple_name  [src/cpu/ngram.rs]
              row_ids  [src/cpu/ngram.rs]
                mixed_hash  [src/cpu/ngram.rs]
              shifted_ids  [src/cpu/ngram.rs]
                shifted_token  [src/cpu/ngram.rs]
              ngram_row  [src/cpu/ngram.rs]
                WeightSet.tensor  [src/weights.rs]
                shard_name  [src/cpu/ngram.rs]
                  ple_name  [src/cpu/ngram.rs]
                WeightSet.bytes  [src/weights.rs]
                Dtype.size  [src/weights.rs]  (guess)
                bf16_bytes_to_f32  [src/formats.rs]  ...
                f32_at  [src/cpu/ngram.rs]
                  Dtype.size  [src/weights.rs]  (guess)
                from_fp8  [src/formats.rs]
              row_index  [src/cpu/ngram.rs]
          weight_matvec  [src/cpu/math.rs]
            bf16_weight  [src/cpu/math.rs]  ...
            matvec_bf16  [src/cpu/math.rs]
              from_bf16  [src/formats.rs]
          ple_name  [src/cpu/ngram.rs]
          ple_norm  [src/cpu/ngram.rs]
            weight_vector  [src/cpu/math.rs]
              bf16_weight  [src/cpu/math.rs]  ...
              bf16_bytes_to_f32  [src/formats.rs]  ...
            rms_norm  [src/cpu/math.rs]
          gated_value  [src/cpu/ngram.rs]
            sigmoid  [src/cpu/math.rs]
            signed_root  [src/cpu/ngram.rs]
              sign  [src/cpu/ngram.rs]
          weight_vector  [src/cpu/math.rs]  ...
          dilated_conv_silu  [src/cpu/ngram.rs]
            silu  [src/cpu/math.rs]
              sigmoid  [src/cpu/math.rs]
      hyper_mix  [src/cpu/hyper.rs]
        normed_streams  [src/cpu/hyper.rs]
          weight_vector  [src/cpu/math.rs]  ...
          rms_norm  [src/cpu/math.rs]
        mixed_input  [src/cpu/hyper.rs]
          weight_matvec  [src/cpu/math.rs]  ...
          silu  [src/cpu/math.rs]  ...
        weight_matvec  [src/cpu/math.rs]  ...
        sigmoid  [src/cpu/math.rs]
      delta_net  [src/cpu/deltanet.rs]
        weight_matvec  [src/cpu/math.rs]  ...
        tensor_name  [src/cpu/deltanet.rs]
        weight_vector  [src/cpu/math.rs]  ...
        causal_conv_silu  [src/cpu/deltanet.rs]
          silu  [src/cpu/math.rs]  ...
        decay_factors  [src/cpu/deltanet.rs]
          weight_vector  [src/cpu/math.rs]  ...
          tensor_name  [src/cpu/deltanet.rs]
          softplus  [src/cpu/deltanet.rs]
        head_steps  [src/cpu/deltanet.rs]
          normalized_query  [src/cpu/deltanet.rs]
            l2_normalize  [src/cpu/deltanet.rs]
          l2_normalize  [src/cpu/deltanet.rs]
        step_head  [src/cpu/deltanet.rs]
          add_scaled  [src/cpu/math.rs]
        gated_norm  [src/cpu/deltanet.rs]
          gate_head  [src/cpu/deltanet.rs]
            sigmoid  [src/cpu/math.rs]
      attention  [src/cpu/attention.rs]
        weight_matvec  [src/cpu/math.rs]  ...
        tensor_name  [src/cpu/attention.rs]
        split_query_gate  [src/cpu/attention.rs]
        weight_vector  [src/cpu/math.rs]  ...
        norm_heads  [src/cpu/attention.rs]
          rms_norm  [src/cpu/math.rs]
        rotary  [src/cpu/attention.rs]
          rotate_head  [src/cpu/attention.rs]
        attend  [src/cpu/attention.rs]
          attention_scores  [src/cpu/attention.rs]
          softmax  [src/cpu/attention.rs]
          mix_values  [src/cpu/attention.rs]
            add_scaled  [src/cpu/math.rs]
        sigmoid  [src/cpu/math.rs]
      hyper_inject  [src/cpu/hyper.rs]
      moe  [src/cpu/expert.rs]
        route  [src/cpu/router.rs]
          weight_matvec  [src/cpu/math.rs]  ...
          pick_experts  [src/cpu/router.rs]
        expert  [src/cpu/expert.rs]
          expert_matvec  [src/cpu/expert.rs]
            tensor_info  [src/cpu/expert.rs]
              WeightSet.tensor  [src/weights.rs]
            bf16_expert_matvec  [src/cpu/expert.rs]
              tensor_info  [src/cpu/expert.rs]  ...
              tensor_bytes  [src/cpu/expert.rs]
                WeightSet.bytes  [src/weights.rs]
              Dtype.size  [src/weights.rs]  (guess)
              matvec_bf16  [src/cpu/math.rs]  ...
            nvfp4_expert_matvec  [src/cpu/expert.rs]
              tensor_info  [src/cpu/expert.rs]  ...
              tensor_bytes  [src/cpu/expert.rs]  ...
              from_fp8  [src/formats.rs]
              from_fp4  [src/formats.rs]
              code_at  [src/cpu/expert.rs]
          mlp_name  [src/cpu/expert.rs]
          swiglu  [src/cpu/expert.rs]
            silu  [src/cpu/math.rs]  ...
        add_scaled  [src/cpu/math.rs]
        shared_expert  [src/cpu/expert.rs]
          weight_matvec  [src/cpu/math.rs]  ...
          mlp_name  [src/cpu/expert.rs]
          swiglu  [src/cpu/expert.rs]  ...
        weight_matvec  [src/cpu/math.rs]  ...
        mlp_name  [src/cpu/expert.rs]
        sigmoid  [src/cpu/math.rs]
  logits  [src/cpu/model.rs]
    final_mix  [src/cpu/hyper.rs]
      normed_streams  [src/cpu/hyper.rs]  ...
      mixed_input  [src/cpu/hyper.rs]  ...
    weight_matvec  [src/cpu/math.rs]  ...

Model.step_fed  [src/bin/check_model.rs]
  run_layers_fed  [src/cpu/model.rs]
    check_context_limit  [src/cpu/model.rs]
    embedding_streams  [src/cpu/model.rs]
      bf16_weight  [src/cpu/math.rs]
        WeightSet.tensor  [src/weights.rs]
        Dtype.name  [src/weights.rs]
        WeightSet.bytes  [src/weights.rs]
      bf16_bytes_to_f32  [src/formats.rs]
        from_bf16  [src/formats.rs]
    run_layer  [src/cpu/model.rs]
      with_ple  [src/cpu/model.rs]
        ple  [src/cpu/ngram.rs]
          ple_embeddings  [src/cpu/ngram.rs]
            ngram_embeddings  [src/cpu/ngram.rs]
              read_hashing  [src/cpu/ngram.rs]
                i64_values  [src/cpu/ngram.rs]
                  WeightSet.bytes  [src/weights.rs]
                ple_name  [src/cpu/ngram.rs]
              row_ids  [src/cpu/ngram.rs]
                mixed_hash  [src/cpu/ngram.rs]
              shifted_ids  [src/cpu/ngram.rs]
                shifted_token  [src/cpu/ngram.rs]
              ngram_row  [src/cpu/ngram.rs]
                WeightSet.tensor  [src/weights.rs]
                shard_name  [src/cpu/ngram.rs]
                  ple_name  [src/cpu/ngram.rs]
                WeightSet.bytes  [src/weights.rs]
                Dtype.size  [src/weights.rs]  (guess)
                bf16_bytes_to_f32  [src/formats.rs]  ...
                f32_at  [src/cpu/ngram.rs]
                  Dtype.size  [src/weights.rs]  (guess)
                from_fp8  [src/formats.rs]
              row_index  [src/cpu/ngram.rs]
          weight_matvec  [src/cpu/math.rs]
            bf16_weight  [src/cpu/math.rs]  ...
            matvec_bf16  [src/cpu/math.rs]
              from_bf16  [src/formats.rs]
          ple_name  [src/cpu/ngram.rs]
          ple_norm  [src/cpu/ngram.rs]
            weight_vector  [src/cpu/math.rs]
              bf16_weight  [src/cpu/math.rs]  ...
              bf16_bytes_to_f32  [src/formats.rs]  ...
            rms_norm  [src/cpu/math.rs]
          gated_value  [src/cpu/ngram.rs]
            sigmoid  [src/cpu/math.rs]
            signed_root  [src/cpu/ngram.rs]
              sign  [src/cpu/ngram.rs]
          weight_vector  [src/cpu/math.rs]  ...
          dilated_conv_silu  [src/cpu/ngram.rs]
            silu  [src/cpu/math.rs]
              sigmoid  [src/cpu/math.rs]
      hyper_mix  [src/cpu/hyper.rs]
        normed_streams  [src/cpu/hyper.rs]
          weight_vector  [src/cpu/math.rs]  ...
          rms_norm  [src/cpu/math.rs]
        mixed_input  [src/cpu/hyper.rs]
          weight_matvec  [src/cpu/math.rs]  ...
          silu  [src/cpu/math.rs]  ...
        weight_matvec  [src/cpu/math.rs]  ...
        sigmoid  [src/cpu/math.rs]
      delta_net  [src/cpu/deltanet.rs]
        weight_matvec  [src/cpu/math.rs]  ...
        tensor_name  [src/cpu/deltanet.rs]
        weight_vector  [src/cpu/math.rs]  ...
        causal_conv_silu  [src/cpu/deltanet.rs]
          silu  [src/cpu/math.rs]  ...
        decay_factors  [src/cpu/deltanet.rs]
          weight_vector  [src/cpu/math.rs]  ...
          tensor_name  [src/cpu/deltanet.rs]
          softplus  [src/cpu/deltanet.rs]
        head_steps  [src/cpu/deltanet.rs]
          normalized_query  [src/cpu/deltanet.rs]
            l2_normalize  [src/cpu/deltanet.rs]
          l2_normalize  [src/cpu/deltanet.rs]
        step_head  [src/cpu/deltanet.rs]
          add_scaled  [src/cpu/math.rs]
        gated_norm  [src/cpu/deltanet.rs]
          gate_head  [src/cpu/deltanet.rs]
            sigmoid  [src/cpu/math.rs]
      attention  [src/cpu/attention.rs]
        weight_matvec  [src/cpu/math.rs]  ...
        tensor_name  [src/cpu/attention.rs]
        split_query_gate  [src/cpu/attention.rs]
        weight_vector  [src/cpu/math.rs]  ...
        norm_heads  [src/cpu/attention.rs]
          rms_norm  [src/cpu/math.rs]
        rotary  [src/cpu/attention.rs]
          rotate_head  [src/cpu/attention.rs]
        attend  [src/cpu/attention.rs]
          attention_scores  [src/cpu/attention.rs]
          softmax  [src/cpu/attention.rs]
          mix_values  [src/cpu/attention.rs]
            add_scaled  [src/cpu/math.rs]
        sigmoid  [src/cpu/math.rs]
      hyper_inject  [src/cpu/hyper.rs]
      moe  [src/cpu/expert.rs]
        route  [src/cpu/router.rs]
          weight_matvec  [src/cpu/math.rs]  ...
          pick_experts  [src/cpu/router.rs]
        expert  [src/cpu/expert.rs]
          expert_matvec  [src/cpu/expert.rs]
            tensor_info  [src/cpu/expert.rs]
              WeightSet.tensor  [src/weights.rs]
            bf16_expert_matvec  [src/cpu/expert.rs]
              tensor_info  [src/cpu/expert.rs]  ...
              tensor_bytes  [src/cpu/expert.rs]
                WeightSet.bytes  [src/weights.rs]
              Dtype.size  [src/weights.rs]  (guess)
              matvec_bf16  [src/cpu/math.rs]  ...
            nvfp4_expert_matvec  [src/cpu/expert.rs]
              tensor_info  [src/cpu/expert.rs]  ...
              tensor_bytes  [src/cpu/expert.rs]  ...
              from_fp8  [src/formats.rs]
              from_fp4  [src/formats.rs]
              code_at  [src/cpu/expert.rs]
          mlp_name  [src/cpu/expert.rs]
          swiglu  [src/cpu/expert.rs]
            silu  [src/cpu/math.rs]  ...
        add_scaled  [src/cpu/math.rs]
        shared_expert  [src/cpu/expert.rs]
          weight_matvec  [src/cpu/math.rs]  ...
          mlp_name  [src/cpu/expert.rs]
          swiglu  [src/cpu/expert.rs]  ...
        weight_matvec  [src/cpu/math.rs]  ...
        mlp_name  [src/cpu/expert.rs]
        sigmoid  [src/cpu/math.rs]
  logits  [src/cpu/model.rs]
    final_mix  [src/cpu/hyper.rs]
      normed_streams  [src/cpu/hyper.rs]  ...
      mixed_input  [src/cpu/hyper.rs]  ...
    weight_matvec  [src/cpu/math.rs]  ...

Model.drop_pages  [src/bin/check_model.rs]
  Model.forget  [src/cpu/model.rs]
    WeightSet.forget  [src/weights.rs]
      WeightFile.forget  [src/weights.rs]  (guess)

GpuModel.start  [src/bin/check_model.rs]
  GpuModel.new_state  [src/gpu/model.rs]
    GpuModel.kept  [src/gpu/model.rs]
      GpuModel.zeroed  [src/gpu/model.rs]
      GpuModel.streams_len  [src/gpu/model.rs]
      GpuModel.ple_history_len  [src/gpu/model.rs]
      new_recent_ids  [src/cpu/ngram.rs]
      GpuModel.delta_pool  [src/gpu/model.rs]
        GpuModel.delta_layer_indices  [src/gpu/model.rs]
          GpuModel.layer_kind  [src/gpu/model.rs]
        GpuModel.delta_heads_len  [src/gpu/model.rs]
        GpuModel.zeroed  [src/gpu/model.rs]
        Gpu.view_of  [src/gpu/mod.rs]
        GpuModel.copy_back  [src/gpu/model.rs]
        delta_name  [src/gpu/model.rs]
          layer_prefix  [src/gpu/model.rs]
        GpuModel.delta_channels  [src/gpu/model.rs]
        GpuModel.delta_memory_len  [src/gpu/model.rs]
        GpuModel.delta_history_len  [src/gpu/model.rs]
          GpuModel.delta_channels  [src/gpu/model.rs]
      GpuModel.experts_count  [src/gpu/model.rs]
        GpuModel.tensor  [src/gpu/model.rs]
          WeightSet.tensor  [src/weights.rs]
        mlp_name  [src/gpu/model.rs]
          layer_prefix  [src/gpu/model.rs]
      Gpu.expert_work  [src/gpu/mod.rs]
        Swaps.restart_counts  [src/gpu/swaps.rs]  (guess)
      GpuModel.delta_layers  [src/gpu/model.rs]
        GpuModel.delta_memory_len  [src/gpu/model.rs]
        GpuModel.delta_history_len  [src/gpu/model.rs]  ...
        GpuModel.delta_layer_indices  [src/gpu/model.rs]  ...
        Gpu.view_of  [src/gpu/mod.rs]
      GpuModel.attention_layers  [src/gpu/model.rs]
        key_value_width  [src/gpu/model.rs]
        GpuModel.attention_layer  [src/gpu/model.rs]
          GpuModel.zeroed  [src/gpu/model.rs]
      GpuModel.dflash_layers  [src/gpu/model.rs]
        dflash_key_value_width  [src/gpu/model.rs]
        GpuModel.attention_layer  [src/gpu/model.rs]  ...
    GpuModel.zeroed  [src/gpu/model.rs]
    GpuModel.streams_len  [src/gpu/model.rs]
    GpuModel.new_round  [src/gpu/model.rs]
      GpuModel.streams_len  [src/gpu/model.rs]
      GpuModel.tensor  [src/gpu/model.rs]  ...
      GpuModel.ple_scratch  [src/gpu/model.rs]
        GpuModel.tensor  [src/gpu/model.rs]  ...
        ple_name  [src/cpu/ngram.rs]
        GpuModel.streams_len  [src/gpu/model.rs]
        GpuModel.zeroed  [src/gpu/model.rs]
        GpuModel.ple_history_len  [src/gpu/model.rs]
      GpuModel.new_fuse  [src/gpu/model.rs]
        GpuModel.streams_len  [src/gpu/model.rs]
        GpuModel.zeroed  [src/gpu/model.rs]
        Gpu.quantized  [src/gpu/dense.rs]
          quantized_words  [src/gpu/dense.rs]
      GpuModel.new_check  [src/gpu/model.rs]
        GpuModel.zeroed  [src/gpu/model.rs]
        GpuModel.streams_len  [src/gpu/model.rs]
      GpuModel.zeroed  [src/gpu/model.rs]
      Gpu.quantized  [src/gpu/dense.rs]  ...
      GpuModel.delta_scratch  [src/gpu/model.rs]
        GpuModel.delta_channels  [src/gpu/model.rs]
        GpuModel.zeroed  [src/gpu/model.rs]
        Gpu.quantized  [src/gpu/dense.rs]  ...
      GpuModel.attention_scratch  [src/gpu/model.rs]
        query_width  [src/gpu/model.rs]
        key_value_width  [src/gpu/model.rs]
        GpuModel.zeroed  [src/gpu/model.rs]
        Gpu.quantized  [src/gpu/dense.rs]  ...
      GpuModel.moe_scratch  [src/gpu/model.rs]
        GpuModel.experts_count  [src/gpu/model.rs]  ...
        GpuModel.tensor  [src/gpu/model.rs]  ...
        mlp_name  [src/gpu/model.rs]  ...
        GpuModel.zeroed  [src/gpu/model.rs]
        Gpu.quantized  [src/gpu/dense.rs]  ...
      GpuModel.new_dflash_round  [src/gpu/model.rs]
        dflash_key_value_width  [src/gpu/model.rs]
        GpuModel.zeroed  [src/gpu/model.rs]
        Gpu.quantized  [src/gpu/dense.rs]  ...

GpuModel.step  [src/bin/check_model.rs]
  GpuModel.feed  [src/gpu/model.rs]
    GpuModel.feed_round  [src/gpu/model.rs]
      GpuModel.feed_round_with  [src/gpu/model.rs]
        check_round_limit  [src/gpu/model.rs]
        GpuModel.settle  [src/gpu/model.rs]
          GpuModel.commit_delta  [src/gpu/model.rs]
            GpuModel.delta_channels  [src/gpu/model.rs]
            launch_blocks  [src/gpu/mod.rs]
            Gpu.timer_on  [src/gpu/mod.rs]
        GpuModel.feed_in_round  [src/gpu/model.rs]
          GpuModel.feed_lane  [src/gpu/model.rs]
            Gpu.host_time  [src/gpu/mod.rs]
              Gpu.timer_on  [src/gpu/mod.rs]
              Gpu.with_timer  [src/gpu/mod.rs]
              Timer.add_host  [src/gpu/timer.rs]  (guess)
            GpuModel.stage_head  [src/gpu/model.rs]
              GpuModel.streams_len  [src/gpu/model.rs]
              embedding_streams  [src/cpu/model.rs]
                bf16_weight  [src/cpu/math.rs]
                  WeightSet.tensor  [src/weights.rs]
                  Dtype.name  [src/weights.rs]
                  WeightSet.bytes  [src/weights.rs]
                bf16_bytes_to_f32  [src/formats.rs]
                  from_bf16  [src/formats.rs]
            GpuModel.feed_overlapped  [src/gpu/model.rs]
              Gpu.host_time  [src/gpu/mod.rs]  ...
              GpuModel.capture_head  [src/gpu/model.rs]
                Gpu.begin_capture  [src/gpu/mod.rs]
                  Timer.clear_plan  [src/gpu/timer.rs]
                  Gpu.with_timer  [src/gpu/mod.rs]
                  Gpu.mark  [src/gpu/mod.rs]
                    Gpu.timer_on  [src/gpu/mod.rs]
                    Gpu.is_capturing  [src/gpu/mod.rs]
                    Gpu.with_timer  [src/gpu/mod.rs]
                    Timer.mark  [src/gpu/timer.rs]  (guess)
                GpuModel.upload_head  [src/gpu/model.rs]
                  GpuModel.upload  [src/gpu/model.rs]
                  GpuModel.upload_fuse_embedding  [src/gpu/model.rs]
                    GpuModel.upload  [src/gpu/model.rs]
                GpuModel.run_layers  [src/gpu/model.rs]
                  GpuModel.run_layer  [src/gpu/model.rs]
                    GpuModel.next_read_norm  [src/gpu/model.rs]
                      layer_prefix  [src/gpu/model.rs]
                    GpuModel.ple  [src/gpu/model.rs]
                      GpuModel.ple_gated  [src/gpu/model.rs]
                        Gpu.multiply  [src/gpu/mod.rs]
                          Gpu.matrix  [src/gpu/mod.rs]
                          Gpu.count_reads  [src/gpu/mod.rs]
                            Gpu.timer_on  [src/gpu/mod.rs]
                            Gpu.is_capturing  [src/gpu/mod.rs]
                            Gpu.with_timer  [src/gpu/mod.rs]
                            Timer.count_reads  [src/gpu/timer.rs]  (guess)
                          matrix_bytes  [src/gpu/mod.rs]
                          checked_columns  [src/gpu/mod.rs]
                          Gpu.launch_bf16  [src/gpu/mod.rs]
                            launch_blocks  [src/gpu/mod.rs]
                          bf16_kernel_for  [src/gpu/mod.rs]
                          Gpu.launch_int8  [src/gpu/mod.rs]
                            launch_blocks  [src/gpu/mod.rs]
                          int8_kernel_for  [src/gpu/mod.rs]
                          Gpu.launch_int8_matmul  [src/gpu/mod.rs]
                            launch_blocks  [src/gpu/mod.rs]
                        ple_name  [src/cpu/ngram.rs]
                        GpuModel.rms_norm  [src/gpu/model.rs]
                          GpuModel.rms_norm_with  [src/gpu/model.rs]
                            launch_blocks  [src/gpu/mod.rs]
                      GpuModel.ple_conv  [src/gpu/model.rs]
                        GpuModel.rms_norm  [src/gpu/model.rs]  ...
                        ple_name  [src/cpu/ngram.rs]
                        GpuModel.column  [src/gpu/model.rs]
                          Gpu.view_of  [src/gpu/mod.rs]
                        GpuModel.copy_back  [src/gpu/model.rs]
                      GpuModel.add  [src/gpu/model.rs]
                    GpuModel.copy_back  [src/gpu/model.rs]
                    Gpu.mark  [src/gpu/mod.rs]  ...
                    GpuModel.hyper_mix  [src/gpu/model.rs]
                      layer_prefix  [src/gpu/model.rs]
                      GpuModel.read_normed  [src/gpu/model.rs]
                        GpuModel.rms_norm  [src/gpu/model.rs]  ...
                      GpuModel.quantized_input  [src/gpu/model.rs]
                        Gpu.quantize  [src/gpu/dense.rs]
                          checked_quantized  [src/gpu/dense.rs]
                            quantized_words  [src/gpu/dense.rs]
                          launch_blocks  [src/gpu/mod.rs]
                      Gpu.is_dense  [src/gpu/dense.rs]
                        is_dense_matrix  [src/gpu/dense.rs]
                        Gpu.matrix  [src/gpu/mod.rs]
                      Gpu.multiply_dense_pair  [src/gpu/dense.rs]
                        Gpu.matrix  [src/gpu/mod.rs]
                        checked_dense  [src/gpu/dense.rs]
                          is_dense_matrix  [src/gpu/dense.rs]
                        checked_columns  [src/gpu/mod.rs]
                        checked_quantized  [src/gpu/dense.rs]  ...
                        Gpu.count_reads  [src/gpu/mod.rs]  ...
                        matrix_bytes  [src/gpu/mod.rs]
                        int8_parts  [src/gpu/dense.rs]
                        launch_blocks  [src/gpu/mod.rs]
                      Gpu.multiply_pair  [src/gpu/mod.rs]
                        Gpu.matrix  [src/gpu/mod.rs]
                        pairs_in_one_launch  [src/gpu/mod.rs]
                          is_block_int8  [src/gpu/mod.rs]
                            int8_kernel_for  [src/gpu/mod.rs]
                        Gpu.multiply  [src/gpu/mod.rs]  ...
                        Gpu.count_reads  [src/gpu/mod.rs]  ...
                        matrix_bytes  [src/gpu/mod.rs]
                        checked_columns  [src/gpu/mod.rs]
                        Gpu.launch_int8_pair  [src/gpu/mod.rs]
                          launch_blocks  [src/gpu/mod.rs]
                      Gpu.multiply  [src/gpu/mod.rs]  ...
                      GpuModel.finish_mix  [src/gpu/model.rs]
                        Gpu.multiply  [src/gpu/mod.rs]  ...
                    GpuModel.save_tap  [src/gpu/model.rs]
                      GpuModel.column  [src/gpu/model.rs]  ...
                      Gpu.view_of  [src/gpu/mod.rs]
                      GpuModel.copy_back  [src/gpu/model.rs]
                      Gpu.mark  [src/gpu/mod.rs]  ...
                    GpuModel.block_output  [src/gpu/model.rs]
                      GpuModel.layer_kind  [src/gpu/model.rs]
                      GpuModel.delta_net_pooled  [src/gpu/model.rs]
                        GpuModel.delta_logs  [src/gpu/model.rs]
                          GpuModel.delta_channels  [src/gpu/model.rs]
                          GpuModel.delta_heads_len  [src/gpu/model.rs]
                          Gpu.view_of  [src/gpu/mod.rs]
                        GpuModel.quantized_input  [src/gpu/model.rs]  ...
                        Gpu.multiply_read  [src/gpu/dense.rs]
                          Gpu.is_dense  [src/gpu/dense.rs]  ...
                          Gpu.multiply_dense  [src/gpu/dense.rs]
                            Gpu.matrix  [src/gpu/mod.rs]
                            checked_dense  [src/gpu/dense.rs]  ...
                            checked_columns  [src/gpu/mod.rs]
                            checked_quantized  [src/gpu/dense.rs]  ...
                            Gpu.count_reads  [src/gpu/mod.rs]  ...
                            matrix_bytes  [src/gpu/mod.rs]
                            int8_parts  [src/gpu/dense.rs]
                            launch_blocks  [src/gpu/mod.rs]
                          Gpu.multiply  [src/gpu/mod.rs]  ...
                        delta_name  [src/gpu/model.rs]
                          layer_prefix  [src/gpu/model.rs]
                        Gpu.mark  [src/gpu/mod.rs]  ...
                        GpuModel.delta_conv_pooled  [src/gpu/model.rs]
                          delta_name  [src/gpu/model.rs]  ...
                          GpuModel.delta_channels  [src/gpu/model.rs]
                          Gpu.mark  [src/gpu/mod.rs]  ...
                        Gpu.view_of  [src/gpu/mod.rs]
                        Gpu.multiply_read_pair  [src/gpu/dense.rs]
                          Gpu.is_dense  [src/gpu/dense.rs]  ...
                          Gpu.multiply_dense_pair  [src/gpu/dense.rs]  ...
                          Gpu.multiply_read  [src/gpu/dense.rs]  ...
                        GpuModel.delta_step_pooled  [src/gpu/model.rs]
                          Gpu.count_reads  [src/gpu/mod.rs]  ...
                          launch_blocks  [src/gpu/mod.rs]
                          Gpu.mark  [src/gpu/mod.rs]  ...
                        GpuModel.delta_gated_norm  [src/gpu/model.rs]
                          delta_name  [src/gpu/model.rs]  ...
                      GpuModel.delta_net  [src/gpu/model.rs]
                        GpuModel.quantized_input  [src/gpu/model.rs]  ...
                        Gpu.multiply_read  [src/gpu/dense.rs]  ...
                        delta_name  [src/gpu/model.rs]  ...
                        Gpu.mark  [src/gpu/mod.rs]  ...
                        GpuModel.delta_conv  [src/gpu/model.rs]
                          delta_name  [src/gpu/model.rs]  ...
                          GpuModel.column  [src/gpu/model.rs]  ...
                          GpuModel.copy_back  [src/gpu/model.rs]
                          Gpu.mark  [src/gpu/mod.rs]  ...
                        Gpu.multiply_read_pair  [src/gpu/dense.rs]  ...
                        GpuModel.delta_step  [src/gpu/model.rs]
                          delta_name  [src/gpu/model.rs]  ...
                          Gpu.count_reads  [src/gpu/mod.rs]  ...
                          GpuModel.column  [src/gpu/model.rs]  ...
                          launch_blocks  [src/gpu/mod.rs]
                          Gpu.mark  [src/gpu/mod.rs]  ...
                          GpuModel.copy_back  [src/gpu/model.rs]
                        GpuModel.delta_gated_norm  [src/gpu/model.rs]  ...
                      GpuModel.attention  [src/gpu/model.rs]
                        GpuModel.quantized_input  [src/gpu/model.rs]  ...
                        Gpu.multiply_read  [src/gpu/dense.rs]  ...
                        attention_name  [src/gpu/model.rs]
                          layer_prefix  [src/gpu/model.rs]
                        GpuModel.split_query_gate  [src/gpu/model.rs]
                        GpuModel.rms_norm  [src/gpu/model.rs]  ...
                        Gpu.multiply_read_pair  [src/gpu/dense.rs]  ...
                        Gpu.mark  [src/gpu/mod.rs]  ...
                        GpuModel.attention_columns  [src/gpu/model.rs]
                          GpuModel.rotary_columns  [src/gpu/model.rs]
                          GpuModel.kv_append_columns  [src/gpu/model.rs]
                          GpuModel.attend_columns  [src/gpu/model.rs]
                            launch_blocks  [src/gpu/mod.rs]
                            key_value_width  [src/gpu/model.rs]
                        GpuModel.attention_column  [src/gpu/model.rs]
                          GpuModel.column  [src/gpu/model.rs]  ...
                          GpuModel.rotary  [src/gpu/model.rs]
                            GpuModel.rotary_with  [src/gpu/model.rs]
                              GpuModel.rotary  [src/gpu/model.rs]  ...
                          GpuModel.kv_append  [src/gpu/model.rs]
                          GpuModel.attend  [src/gpu/model.rs]
                            GpuModel.attend_with  [src/gpu/model.rs]
                              GpuModel.attend  [src/gpu/model.rs]  ...
                              launch_blocks  [src/gpu/mod.rs]
                            key_value_width  [src/gpu/model.rs]
                        GpuModel.mul_sigmoid  [src/gpu/model.rs]
                    layer_prefix  [src/gpu/model.rs]
                    GpuModel.inject_norm  [src/gpu/model.rs]
                      launch_blocks  [src/gpu/mod.rs]
                    GpuModel.inject  [src/gpu/model.rs]
                    GpuModel.moe  [src/gpu/model.rs]
                      GpuModel.quantized_input  [src/gpu/model.rs]  ...
                      Gpu.multiply_read  [src/gpu/dense.rs]  ...
                      mlp_name  [src/gpu/model.rs]
                        layer_prefix  [src/gpu/model.rs]
                      GpuModel.tensor  [src/gpu/model.rs]
                        WeightSet.tensor  [src/weights.rs]
                      Gpu.mark  [src/gpu/mod.rs]  ...
                      GpuModel.moe_batched  [src/gpu/model.rs]
                        mlp_name  [src/gpu/model.rs]  ...
                        GpuModel.shared_expert  [src/gpu/model.rs]
                          GpuModel.quantized_input  [src/gpu/model.rs]  ...
                          Gpu.multiply_read_pair  [src/gpu/dense.rs]  ...
                          mlp_name  [src/gpu/model.rs]  ...
                          GpuModel.swiglu  [src/gpu/model.rs]
                          Gpu.multiply_read  [src/gpu/dense.rs]  ...
                        Gpu.mark  [src/gpu/mod.rs]  ...
                        Gpu.host_fits  [src/gpu/mod.rs]
                        Gpu.choose_experts_split  [src/gpu/mod.rs]
                          Gpu.expert_layer  [src/gpu/mod.rs]
                          box_words  [src/gpu/mod.rs]
                            box_output  [src/gpu/mod.rs]
                          HostExperts.start  [src/gpu/host_experts.rs]
                            vnni_available  [src/cpu/expert_int8.rs]
                            serve  [src/gpu/host_experts.rs]  (new thread)
                              host_threads  [src/gpu/host_experts.rs]
                              flag  [src/gpu/host_experts.rs]
                                ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
                              answer  [src/gpu/host_experts.rs]
                                pinned_jobs  [src/gpu/host_experts.rs]
                                  read_word  [src/gpu/host_experts.rs]
                                    ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
                                read_word  [src/gpu/host_experts.rs]  ...
                                run_job  [src/gpu/host_experts.rs]
                                  read_word  [src/gpu/host_experts.rs]  ...
                                  expert_forward  [src/cpu/expert_int8.rs]
                                    vnni_available  [src/cpu/expert_int8.rs]
                                    from_fp4  [src/formats.rs]
                                    from_fp8  [src/formats.rs]
                                    dot_row  [src/cpu/expert_int8.rs]
                                    silu  [src/cpu/math.rs]
                                      sigmoid  [src/cpu/math.rs]
                                    quantize  [src/cpu/expert_int8.rs]
                                      quantize_value  [src/cpu/expert_int8.rs]
                                  quantize  [src/cpu/expert_int8.rs]  ...
                                write_word  [src/gpu/host_experts.rs]
                                  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
                                box_output  [src/gpu/mod.rs]
                          HostExperts.register  [src/gpu/host_experts.rs]  (guess)
                          layer_number  [src/gpu/mod.rs]
                            ExpertUse.parse  [src/gpu/expert_use.rs]  (guess)
                          Gpu.pick  [src/gpu/mod.rs]
                            Gpu.expert_layer  [src/gpu/mod.rs]
                            round_columns  [src/gpu/mod.rs]
                            launch_blocks  [src/gpu/mod.rs]
                          Gpu.pinned_view  [src/gpu/mod.rs]
                          HostExperts.mailbox  [src/gpu/host_experts.rs]  (guess)
                          launch_blocks  [src/gpu/mod.rs]
                        Gpu.choose_experts  [src/gpu/mod.rs]
                          Gpu.pick  [src/gpu/mod.rs]  ...
                        tiles_fit  [src/gpu/tiles.rs]
                        Gpu.multiply_expert_tiles  [src/gpu/tiles.rs]
                          tiles_fit  [src/gpu/tiles.rs]
                          round_columns  [src/gpu/mod.rs]
                          Gpu.gate_up_tiles  [src/gpu/tiles.rs]
                            Gpu.expert_layer  [src/gpu/mod.rs]
                            Gpu.pinned_view  [src/gpu/mod.rs]
                            launch_blocks  [src/gpu/mod.rs]
                          Gpu.down_tiles  [src/gpu/tiles.rs]
                            Gpu.expert_layer  [src/gpu/mod.rs]
                            Gpu.pinned_view  [src/gpu/mod.rs]
                            launch_blocks  [src/gpu/mod.rs]
                        Gpu.multiply_experts  [src/gpu/mod.rs]
                          Gpu.expert_layer  [src/gpu/mod.rs]
                          round_columns  [src/gpu/mod.rs]
                          Gpu.pinned_view  [src/gpu/mod.rs]
                          launch_blocks  [src/gpu/mod.rs]
                        Gpu.merge_host_experts  [src/gpu/mod.rs]
                          Gpu.pinned_view  [src/gpu/mod.rs]
                          HostExperts.mailbox  [src/gpu/host_experts.rs]  (guess)
                          launch_blocks  [src/gpu/mod.rs]
                          box_output  [src/gpu/mod.rs]
                        Gpu.combine_experts  [src/gpu/mod.rs]
                      GpuModel.read_router  [src/gpu/model.rs]
                      pick_experts  [src/gpu/mod.rs]
                        ranks_of  [src/gpu/mod.rs]
                          rank_in_column  [src/gpu/mod.rs]
                            Timer.take  [src/gpu/timer.rs]  (guess)
                        count_picks  [src/gpu/mod.rs]
                        ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
                        flags_below  [src/gpu/mod.rs]
                      GpuModel.moe_one_by_one  [src/gpu/model.rs]
                        GpuModel.routed_expert  [src/gpu/model.rs]
                          GpuModel.expert_multiply  [src/gpu/model.rs]
                            GpuModel.tensor  [src/gpu/model.rs]  ...
                            WeightSet.bytes  [src/weights.rs]
                            Gpu.multiply_bf16_expert  [src/gpu/mod.rs]
                          mlp_name  [src/gpu/model.rs]  ...
                          GpuModel.swiglu  [src/gpu/model.rs]
                        GpuModel.add_scaled  [src/gpu/model.rs]
                        GpuModel.shared_expert  [src/gpu/model.rs]  ...
                        GpuModel.add_sigmoid_scaled  [src/gpu/model.rs]
                Gpu.end_capture  [src/gpu/mod.rs]
                  Gpu.take_marks  [src/gpu/mod.rs]
                    Timer.take_plan  [src/gpu/timer.rs]  (guess)
              GpuModel.capture_tail  [src/gpu/model.rs]
                Gpu.begin_capture  [src/gpu/mod.rs]  ...
                GpuModel.upload_ple_rows  [src/gpu/model.rs]
                  GpuModel.upload  [src/gpu/model.rs]
                GpuModel.run_layers  [src/gpu/model.rs]  ...
                GpuModel.run_after_layers  [src/gpu/model.rs]
                  GpuModel.run_dflash_fill  [src/gpu/model.rs]
                    GpuModel.fill_context  [src/gpu/model.rs]
                      GpuModel.quantized_input  [src/gpu/model.rs]  ...
                      Gpu.multiply_read  [src/gpu/dense.rs]  ...
                      GpuModel.rms_norm_with  [src/gpu/model.rs]  ...
                    GpuModel.quantized_input  [src/gpu/model.rs]  ...
                    Gpu.multiply_read  [src/gpu/dense.rs]  ...
                    dflash_layer_name  [src/gpu/model.rs]
                    GpuModel.rms_norm_with  [src/gpu/model.rs]  ...
                    GpuModel.rotary_columns  [src/gpu/model.rs]
                    GpuModel.kv_append_columns  [src/gpu/model.rs]
                    GpuModel.column  [src/gpu/model.rs]  ...
                    GpuModel.rotary_with  [src/gpu/model.rs]  ...
                    GpuModel.kv_append  [src/gpu/model.rs]
                    Gpu.mark  [src/gpu/mod.rs]  ...
                  GpuModel.run_check  [src/gpu/model.rs]
                    GpuModel.copy_back  [src/gpu/model.rs]
                    GpuModel.mix  [src/gpu/model.rs]
                      GpuModel.read_normed  [src/gpu/model.rs]  ...
                      GpuModel.quantized_input  [src/gpu/model.rs]  ...
                      Gpu.multiply_read  [src/gpu/dense.rs]  ...
                      GpuModel.finish_mix  [src/gpu/model.rs]  ...
                    GpuModel.lm_head  [src/gpu/model.rs]
                      GpuModel.quantized_input  [src/gpu/model.rs]  ...
                      Gpu.multiply_read  [src/gpu/dense.rs]  ...
                    Gpu.mark  [src/gpu/mod.rs]  ...
                  GpuModel.gather_hidden  [src/gpu/model.rs]
                    GpuModel.streams_len  [src/gpu/model.rs]
                    GpuModel.column  [src/gpu/model.rs]  ...
                    GpuModel.copy_back  [src/gpu/model.rs]
                    Gpu.view_of  [src/gpu/mod.rs]
                  GpuModel.column  [src/gpu/model.rs]  ...
                  GpuModel.copy_back  [src/gpu/model.rs]
                  GpuModel.run_mtp  [src/gpu/model.rs]
                    GpuModel.upload  [src/gpu/model.rs]
                    GpuModel.fuse  [src/gpu/model.rs]
                      GpuModel.rms_norm  [src/gpu/model.rs]  ...
                      GpuModel.streams_len  [src/gpu/model.rs]
                      GpuModel.column  [src/gpu/model.rs]  ...
                      GpuModel.quantized_input  [src/gpu/model.rs]  ...
                      Gpu.multiply_read  [src/gpu/dense.rs]  ...
                      GpuModel.add  [src/gpu/model.rs]
                    GpuModel.run_layer  [src/gpu/model.rs]  ...
                Gpu.end_capture  [src/gpu/mod.rs]  ...
              Gpu.launch_graph  [src/gpu/mod.rs]
                Gpu.launch  [src/gpu/mod.rs]
                Gpu.with_timer  [src/gpu/mod.rs]
                Timer.collect  [src/gpu/timer.rs]  (guess)
              GpuModel.stage_ple_rows  [src/gpu/model.rs]
                Gpu.host_time  [src/gpu/mod.rs]  ...
                GpuModel.stage_rows_at_once  [src/gpu/model.rs]
                  ple_rows_of_round  [src/cpu/ngram.rs]
                    read_hashing  [src/cpu/ngram.rs]
                      i64_values  [src/cpu/ngram.rs]
                        WeightSet.bytes  [src/weights.rs]
                      ple_name  [src/cpu/ngram.rs]
                    row_ids  [src/cpu/ngram.rs]
                      mixed_hash  [src/cpu/ngram.rs]
                    shifted_ids  [src/cpu/ngram.rs]
                      shifted_token  [src/cpu/ngram.rs]
                    io_pool  [src/cpu/ngram.rs]
                    ngram_row  [src/cpu/ngram.rs]
                      WeightSet.tensor  [src/weights.rs]
                      shard_name  [src/cpu/ngram.rs]
                        ple_name  [src/cpu/ngram.rs]
                      WeightSet.bytes  [src/weights.rs]
                      Dtype.size  [src/weights.rs]  (guess)
                      bf16_bytes_to_f32  [src/formats.rs]  ...
                      f32_at  [src/cpu/ngram.rs]
                        Dtype.size  [src/weights.rs]  (guess)
                      from_fp8  [src/formats.rs]
                    row_index  [src/cpu/ngram.rs]
                GpuModel.stage_rows_per_token  [src/gpu/model.rs]
                  ple_embeddings  [src/cpu/ngram.rs]
                    ngram_embeddings  [src/cpu/ngram.rs]
                      read_hashing  [src/cpu/ngram.rs]  ...
                      row_ids  [src/cpu/ngram.rs]  ...
                      shifted_ids  [src/cpu/ngram.rs]  ...
                      ngram_row  [src/cpu/ngram.rs]  ...
                      row_index  [src/cpu/ngram.rs]
            GpuModel.feed_whole  [src/gpu/model.rs]
              GpuModel.stage_ple_rows  [src/gpu/model.rs]  ...
              Gpu.host_time  [src/gpu/mod.rs]  ...
              GpuModel.capture_round  [src/gpu/model.rs]
                Gpu.begin_capture  [src/gpu/mod.rs]  ...
                GpuModel.upload_inputs  [src/gpu/model.rs]
                  GpuModel.upload_head  [src/gpu/model.rs]  ...
                  GpuModel.upload_ple_rows  [src/gpu/model.rs]  ...
                GpuModel.run_round  [src/gpu/model.rs]
                  GpuModel.run_layers  [src/gpu/model.rs]  ...
                  GpuModel.run_after_layers  [src/gpu/model.rs]  ...
                Gpu.end_capture  [src/gpu/mod.rs]  ...
              Gpu.launch_graph  [src/gpu/mod.rs]  ...
              GpuModel.upload_inputs  [src/gpu/model.rs]  ...
              GpuModel.run_round  [src/gpu/model.rs]  ...
            GpuModel.finish_round  [src/gpu/model.rs]
              Gpu.check_host_experts  [src/gpu/mod.rs]
                HostExperts.check  [src/gpu/host_experts.rs]  (guess)
              Steps.swaps_on  [src/gpu/model.rs]
              Gpu.swap_round  [src/gpu/swaps.rs]
                land  [src/gpu/swaps.rs]
                Gpu.read_counts  [src/gpu/mod.rs]
                  Timer.collect  [src/gpu/timer.rs]  (guess)
                  Gpu.count_tables  [src/gpu/mod.rs]
                    layer_number  [src/gpu/mod.rs]  ...
                Swaps.take_picks  [src/gpu/swaps.rs]
                Usage.add_round  [src/gpu/swaps.rs]
                Gpu.start_swaps  [src/gpu/swaps.rs]
                  Usage.choose  [src/gpu/swaps.rs]
                    layer_swaps  [src/gpu/swaps.rs]
                      Timer.take  [src/gpu/timer.rs]  (guess)
                    Timer.take  [src/gpu/timer.rs]  (guess)
                  Gpu.start_move  [src/gpu/swaps.rs]
                    Gpu.expert_layer  [src/gpu/mod.rs]
                    slot_of  [src/gpu/swaps.rs]
                    copy_out_of_vram  [src/gpu/swaps.rs]
                      ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
                    copy_into_vram  [src/gpu/swaps.rs]
                      ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
                Gpu.write_homes  [src/gpu/swaps.rs]
                  Gpu.expert_layer  [src/gpu/mod.rs]
          GpuModel.new_round  [src/gpu/model.rs]
            GpuModel.streams_len  [src/gpu/model.rs]
            GpuModel.tensor  [src/gpu/model.rs]  ...
            GpuModel.ple_scratch  [src/gpu/model.rs]
              GpuModel.tensor  [src/gpu/model.rs]  ...
              ple_name  [src/cpu/ngram.rs]
              GpuModel.streams_len  [src/gpu/model.rs]
              GpuModel.zeroed  [src/gpu/model.rs]
              GpuModel.ple_history_len  [src/gpu/model.rs]
            GpuModel.new_fuse  [src/gpu/model.rs]
              GpuModel.streams_len  [src/gpu/model.rs]
              GpuModel.zeroed  [src/gpu/model.rs]
              Gpu.quantized  [src/gpu/dense.rs]
                quantized_words  [src/gpu/dense.rs]
            GpuModel.new_check  [src/gpu/model.rs]
              GpuModel.zeroed  [src/gpu/model.rs]
              GpuModel.streams_len  [src/gpu/model.rs]
            GpuModel.zeroed  [src/gpu/model.rs]
            Gpu.quantized  [src/gpu/dense.rs]  ...
            GpuModel.delta_scratch  [src/gpu/model.rs]
              GpuModel.delta_channels  [src/gpu/model.rs]
              GpuModel.zeroed  [src/gpu/model.rs]
              Gpu.quantized  [src/gpu/dense.rs]  ...
            GpuModel.attention_scratch  [src/gpu/model.rs]
              query_width  [src/gpu/model.rs]
              key_value_width  [src/gpu/model.rs]
              GpuModel.zeroed  [src/gpu/model.rs]
              Gpu.quantized  [src/gpu/dense.rs]  ...
            GpuModel.moe_scratch  [src/gpu/model.rs]
              GpuModel.experts_count  [src/gpu/model.rs]
                GpuModel.tensor  [src/gpu/model.rs]  ...
                mlp_name  [src/gpu/model.rs]  ...
              GpuModel.tensor  [src/gpu/model.rs]  ...
              mlp_name  [src/gpu/model.rs]  ...
              GpuModel.zeroed  [src/gpu/model.rs]
              Gpu.quantized  [src/gpu/dense.rs]  ...
            GpuModel.new_dflash_round  [src/gpu/model.rs]
              dflash_key_value_width  [src/gpu/model.rs]
              GpuModel.zeroed  [src/gpu/model.rs]
              Gpu.quantized  [src/gpu/dense.rs]  ...
  GpuModel.scores  [src/gpu/model.rs]
    Gpu.host_time  [src/gpu/mod.rs]  ...
    GpuModel.final_mix  [src/gpu/model.rs]
      GpuModel.mix  [src/gpu/model.rs]  ...
    GpuModel.lm_head  [src/gpu/model.rs]  ...

GpuModel.step_fed  [src/bin/check_model.rs]
  GpuModel.feed_fed  [src/gpu/model.rs]
    check_round_limit  [src/gpu/model.rs]
    GpuModel.settle  [src/gpu/model.rs]
      GpuModel.commit_delta  [src/gpu/model.rs]
        GpuModel.delta_channels  [src/gpu/model.rs]
        launch_blocks  [src/gpu/mod.rs]
        Gpu.timer_on  [src/gpu/mod.rs]
    GpuModel.stage_round  [src/gpu/model.rs]
      GpuModel.stage_head  [src/gpu/model.rs]
        GpuModel.streams_len  [src/gpu/model.rs]
        embedding_streams  [src/cpu/model.rs]
          bf16_weight  [src/cpu/math.rs]
            WeightSet.tensor  [src/weights.rs]
            Dtype.name  [src/weights.rs]
            WeightSet.bytes  [src/weights.rs]
          bf16_bytes_to_f32  [src/formats.rs]
            from_bf16  [src/formats.rs]
      GpuModel.stage_ple_rows  [src/gpu/model.rs]
        Gpu.host_time  [src/gpu/mod.rs]
          Gpu.timer_on  [src/gpu/mod.rs]
          Gpu.with_timer  [src/gpu/mod.rs]
          Timer.add_host  [src/gpu/timer.rs]  (guess)
        GpuModel.stage_rows_at_once  [src/gpu/model.rs]
          ple_rows_of_round  [src/cpu/ngram.rs]
            read_hashing  [src/cpu/ngram.rs]
              i64_values  [src/cpu/ngram.rs]
                WeightSet.bytes  [src/weights.rs]
              ple_name  [src/cpu/ngram.rs]
            row_ids  [src/cpu/ngram.rs]
              mixed_hash  [src/cpu/ngram.rs]
            shifted_ids  [src/cpu/ngram.rs]
              shifted_token  [src/cpu/ngram.rs]
            io_pool  [src/cpu/ngram.rs]
            ngram_row  [src/cpu/ngram.rs]
              WeightSet.tensor  [src/weights.rs]
              shard_name  [src/cpu/ngram.rs]
                ple_name  [src/cpu/ngram.rs]
              WeightSet.bytes  [src/weights.rs]
              Dtype.size  [src/weights.rs]  (guess)
              bf16_bytes_to_f32  [src/formats.rs]  ...
              f32_at  [src/cpu/ngram.rs]
                Dtype.size  [src/weights.rs]  (guess)
              from_fp8  [src/formats.rs]
            row_index  [src/cpu/ngram.rs]
        GpuModel.stage_rows_per_token  [src/gpu/model.rs]
          ple_embeddings  [src/cpu/ngram.rs]
            ngram_embeddings  [src/cpu/ngram.rs]
              read_hashing  [src/cpu/ngram.rs]  ...
              row_ids  [src/cpu/ngram.rs]  ...
              shifted_ids  [src/cpu/ngram.rs]  ...
              ngram_row  [src/cpu/ngram.rs]  ...
              row_index  [src/cpu/ngram.rs]
    GpuModel.upload_inputs  [src/gpu/model.rs]
      GpuModel.upload_head  [src/gpu/model.rs]
        GpuModel.upload  [src/gpu/model.rs]
        GpuModel.upload_fuse_embedding  [src/gpu/model.rs]
          GpuModel.upload  [src/gpu/model.rs]
      GpuModel.upload_ple_rows  [src/gpu/model.rs]
        GpuModel.upload  [src/gpu/model.rs]
    GpuModel.run_layer  [src/gpu/model.rs]
      GpuModel.next_read_norm  [src/gpu/model.rs]
        layer_prefix  [src/gpu/model.rs]
      GpuModel.ple  [src/gpu/model.rs]
        GpuModel.ple_gated  [src/gpu/model.rs]
          Gpu.multiply  [src/gpu/mod.rs]
            Gpu.matrix  [src/gpu/mod.rs]
            Gpu.count_reads  [src/gpu/mod.rs]
              Gpu.timer_on  [src/gpu/mod.rs]
              Gpu.is_capturing  [src/gpu/mod.rs]
              Gpu.with_timer  [src/gpu/mod.rs]
              Timer.count_reads  [src/gpu/timer.rs]  (guess)
            matrix_bytes  [src/gpu/mod.rs]
            checked_columns  [src/gpu/mod.rs]
            Gpu.launch_bf16  [src/gpu/mod.rs]
              launch_blocks  [src/gpu/mod.rs]
            bf16_kernel_for  [src/gpu/mod.rs]
            Gpu.launch_int8  [src/gpu/mod.rs]
              launch_blocks  [src/gpu/mod.rs]
            int8_kernel_for  [src/gpu/mod.rs]
            Gpu.launch_int8_matmul  [src/gpu/mod.rs]
              launch_blocks  [src/gpu/mod.rs]
          ple_name  [src/cpu/ngram.rs]
          GpuModel.rms_norm  [src/gpu/model.rs]
            GpuModel.rms_norm_with  [src/gpu/model.rs]
              launch_blocks  [src/gpu/mod.rs]
        GpuModel.ple_conv  [src/gpu/model.rs]
          GpuModel.rms_norm  [src/gpu/model.rs]  ...
          ple_name  [src/cpu/ngram.rs]
          GpuModel.column  [src/gpu/model.rs]
            Gpu.view_of  [src/gpu/mod.rs]
          GpuModel.copy_back  [src/gpu/model.rs]
        GpuModel.add  [src/gpu/model.rs]
      GpuModel.copy_back  [src/gpu/model.rs]
      Gpu.mark  [src/gpu/mod.rs]
        Gpu.timer_on  [src/gpu/mod.rs]
        Gpu.is_capturing  [src/gpu/mod.rs]
        Gpu.with_timer  [src/gpu/mod.rs]
        Timer.mark  [src/gpu/timer.rs]  (guess)
      GpuModel.hyper_mix  [src/gpu/model.rs]
        layer_prefix  [src/gpu/model.rs]
        GpuModel.read_normed  [src/gpu/model.rs]
          GpuModel.rms_norm  [src/gpu/model.rs]  ...
        GpuModel.quantized_input  [src/gpu/model.rs]
          Gpu.quantize  [src/gpu/dense.rs]
            checked_quantized  [src/gpu/dense.rs]
              quantized_words  [src/gpu/dense.rs]
            launch_blocks  [src/gpu/mod.rs]
        Gpu.is_dense  [src/gpu/dense.rs]
          is_dense_matrix  [src/gpu/dense.rs]
          Gpu.matrix  [src/gpu/mod.rs]
        Gpu.multiply_dense_pair  [src/gpu/dense.rs]
          Gpu.matrix  [src/gpu/mod.rs]
          checked_dense  [src/gpu/dense.rs]
            is_dense_matrix  [src/gpu/dense.rs]
          checked_columns  [src/gpu/mod.rs]
          checked_quantized  [src/gpu/dense.rs]  ...
          Gpu.count_reads  [src/gpu/mod.rs]  ...
          matrix_bytes  [src/gpu/mod.rs]
          int8_parts  [src/gpu/dense.rs]
          launch_blocks  [src/gpu/mod.rs]
        Gpu.multiply_pair  [src/gpu/mod.rs]
          Gpu.matrix  [src/gpu/mod.rs]
          pairs_in_one_launch  [src/gpu/mod.rs]
            is_block_int8  [src/gpu/mod.rs]
              int8_kernel_for  [src/gpu/mod.rs]
          Gpu.multiply  [src/gpu/mod.rs]  ...
          Gpu.count_reads  [src/gpu/mod.rs]  ...
          matrix_bytes  [src/gpu/mod.rs]
          checked_columns  [src/gpu/mod.rs]
          Gpu.launch_int8_pair  [src/gpu/mod.rs]
            launch_blocks  [src/gpu/mod.rs]
        Gpu.multiply  [src/gpu/mod.rs]  ...
        GpuModel.finish_mix  [src/gpu/model.rs]
          Gpu.multiply  [src/gpu/mod.rs]  ...
      GpuModel.save_tap  [src/gpu/model.rs]
        GpuModel.column  [src/gpu/model.rs]  ...
        Gpu.view_of  [src/gpu/mod.rs]
        GpuModel.copy_back  [src/gpu/model.rs]
        Gpu.mark  [src/gpu/mod.rs]  ...
      GpuModel.block_output  [src/gpu/model.rs]
        GpuModel.layer_kind  [src/gpu/model.rs]
        GpuModel.delta_net_pooled  [src/gpu/model.rs]
          GpuModel.delta_logs  [src/gpu/model.rs]
            GpuModel.delta_channels  [src/gpu/model.rs]
            GpuModel.delta_heads_len  [src/gpu/model.rs]
            Gpu.view_of  [src/gpu/mod.rs]
          GpuModel.quantized_input  [src/gpu/model.rs]  ...
          Gpu.multiply_read  [src/gpu/dense.rs]
            Gpu.is_dense  [src/gpu/dense.rs]  ...
            Gpu.multiply_dense  [src/gpu/dense.rs]
              Gpu.matrix  [src/gpu/mod.rs]
              checked_dense  [src/gpu/dense.rs]  ...
              checked_columns  [src/gpu/mod.rs]
              checked_quantized  [src/gpu/dense.rs]  ...
              Gpu.count_reads  [src/gpu/mod.rs]  ...
              matrix_bytes  [src/gpu/mod.rs]
              int8_parts  [src/gpu/dense.rs]
              launch_blocks  [src/gpu/mod.rs]
            Gpu.multiply  [src/gpu/mod.rs]  ...
          delta_name  [src/gpu/model.rs]
            layer_prefix  [src/gpu/model.rs]
          Gpu.mark  [src/gpu/mod.rs]  ...
          GpuModel.delta_conv_pooled  [src/gpu/model.rs]
            delta_name  [src/gpu/model.rs]  ...
            GpuModel.delta_channels  [src/gpu/model.rs]
            Gpu.mark  [src/gpu/mod.rs]  ...
          Gpu.view_of  [src/gpu/mod.rs]
          Gpu.multiply_read_pair  [src/gpu/dense.rs]
            Gpu.is_dense  [src/gpu/dense.rs]  ...
            Gpu.multiply_dense_pair  [src/gpu/dense.rs]  ...
            Gpu.multiply_read  [src/gpu/dense.rs]  ...
          GpuModel.delta_step_pooled  [src/gpu/model.rs]
            Gpu.count_reads  [src/gpu/mod.rs]  ...
            launch_blocks  [src/gpu/mod.rs]
            Gpu.mark  [src/gpu/mod.rs]  ...
          GpuModel.delta_gated_norm  [src/gpu/model.rs]
            delta_name  [src/gpu/model.rs]  ...
        GpuModel.delta_net  [src/gpu/model.rs]
          GpuModel.quantized_input  [src/gpu/model.rs]  ...
          Gpu.multiply_read  [src/gpu/dense.rs]  ...
          delta_name  [src/gpu/model.rs]  ...
          Gpu.mark  [src/gpu/mod.rs]  ...
          GpuModel.delta_conv  [src/gpu/model.rs]
            delta_name  [src/gpu/model.rs]  ...
            GpuModel.column  [src/gpu/model.rs]  ...
            GpuModel.copy_back  [src/gpu/model.rs]
            Gpu.mark  [src/gpu/mod.rs]  ...
          Gpu.multiply_read_pair  [src/gpu/dense.rs]  ...
          GpuModel.delta_step  [src/gpu/model.rs]
            delta_name  [src/gpu/model.rs]  ...
            Gpu.count_reads  [src/gpu/mod.rs]  ...
            GpuModel.column  [src/gpu/model.rs]  ...
            launch_blocks  [src/gpu/mod.rs]
            Gpu.mark  [src/gpu/mod.rs]  ...
            GpuModel.copy_back  [src/gpu/model.rs]
          GpuModel.delta_gated_norm  [src/gpu/model.rs]  ...
        GpuModel.attention  [src/gpu/model.rs]
          GpuModel.quantized_input  [src/gpu/model.rs]  ...
          Gpu.multiply_read  [src/gpu/dense.rs]  ...
          attention_name  [src/gpu/model.rs]
            layer_prefix  [src/gpu/model.rs]
          GpuModel.split_query_gate  [src/gpu/model.rs]
          GpuModel.rms_norm  [src/gpu/model.rs]  ...
          Gpu.multiply_read_pair  [src/gpu/dense.rs]  ...
          Gpu.mark  [src/gpu/mod.rs]  ...
          GpuModel.attention_columns  [src/gpu/model.rs]
            GpuModel.rotary_columns  [src/gpu/model.rs]
            GpuModel.kv_append_columns  [src/gpu/model.rs]
            GpuModel.attend_columns  [src/gpu/model.rs]
              launch_blocks  [src/gpu/mod.rs]
              key_value_width  [src/gpu/model.rs]
          GpuModel.attention_column  [src/gpu/model.rs]
            GpuModel.column  [src/gpu/model.rs]  ...
            GpuModel.rotary  [src/gpu/model.rs]
              GpuModel.rotary_with  [src/gpu/model.rs]
                GpuModel.rotary  [src/gpu/model.rs]  ...
            GpuModel.kv_append  [src/gpu/model.rs]
            GpuModel.attend  [src/gpu/model.rs]
              GpuModel.attend_with  [src/gpu/model.rs]
                GpuModel.attend  [src/gpu/model.rs]  ...
                launch_blocks  [src/gpu/mod.rs]
              key_value_width  [src/gpu/model.rs]
          GpuModel.mul_sigmoid  [src/gpu/model.rs]
      layer_prefix  [src/gpu/model.rs]
      GpuModel.inject_norm  [src/gpu/model.rs]
        launch_blocks  [src/gpu/mod.rs]
      GpuModel.inject  [src/gpu/model.rs]
      GpuModel.moe  [src/gpu/model.rs]
        GpuModel.quantized_input  [src/gpu/model.rs]  ...
        Gpu.multiply_read  [src/gpu/dense.rs]  ...
        mlp_name  [src/gpu/model.rs]
          layer_prefix  [src/gpu/model.rs]
        GpuModel.tensor  [src/gpu/model.rs]
          WeightSet.tensor  [src/weights.rs]
        Gpu.mark  [src/gpu/mod.rs]  ...
        GpuModel.moe_batched  [src/gpu/model.rs]
          mlp_name  [src/gpu/model.rs]  ...
          GpuModel.shared_expert  [src/gpu/model.rs]
            GpuModel.quantized_input  [src/gpu/model.rs]  ...
            Gpu.multiply_read_pair  [src/gpu/dense.rs]  ...
            mlp_name  [src/gpu/model.rs]  ...
            GpuModel.swiglu  [src/gpu/model.rs]
            Gpu.multiply_read  [src/gpu/dense.rs]  ...
          Gpu.mark  [src/gpu/mod.rs]  ...
          Gpu.host_fits  [src/gpu/mod.rs]
          Gpu.choose_experts_split  [src/gpu/mod.rs]
            Gpu.expert_layer  [src/gpu/mod.rs]
            box_words  [src/gpu/mod.rs]
              box_output  [src/gpu/mod.rs]
            HostExperts.start  [src/gpu/host_experts.rs]
              vnni_available  [src/cpu/expert_int8.rs]
              serve  [src/gpu/host_experts.rs]  (new thread)
                host_threads  [src/gpu/host_experts.rs]
                flag  [src/gpu/host_experts.rs]
                  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
                answer  [src/gpu/host_experts.rs]
                  pinned_jobs  [src/gpu/host_experts.rs]
                    read_word  [src/gpu/host_experts.rs]
                      ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
                  read_word  [src/gpu/host_experts.rs]  ...
                  run_job  [src/gpu/host_experts.rs]
                    read_word  [src/gpu/host_experts.rs]  ...
                    expert_forward  [src/cpu/expert_int8.rs]
                      vnni_available  [src/cpu/expert_int8.rs]
                      from_fp4  [src/formats.rs]
                      from_fp8  [src/formats.rs]
                      dot_row  [src/cpu/expert_int8.rs]
                      silu  [src/cpu/math.rs]
                        sigmoid  [src/cpu/math.rs]
                      quantize  [src/cpu/expert_int8.rs]
                        quantize_value  [src/cpu/expert_int8.rs]
                    quantize  [src/cpu/expert_int8.rs]  ...
                  write_word  [src/gpu/host_experts.rs]
                    ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
                  box_output  [src/gpu/mod.rs]
            HostExperts.register  [src/gpu/host_experts.rs]  (guess)
            layer_number  [src/gpu/mod.rs]
              ExpertUse.parse  [src/gpu/expert_use.rs]  (guess)
            Gpu.pick  [src/gpu/mod.rs]
              Gpu.expert_layer  [src/gpu/mod.rs]
              round_columns  [src/gpu/mod.rs]
              launch_blocks  [src/gpu/mod.rs]
            Gpu.pinned_view  [src/gpu/mod.rs]
            HostExperts.mailbox  [src/gpu/host_experts.rs]  (guess)
            launch_blocks  [src/gpu/mod.rs]
          Gpu.choose_experts  [src/gpu/mod.rs]
            Gpu.pick  [src/gpu/mod.rs]  ...
          tiles_fit  [src/gpu/tiles.rs]
          Gpu.multiply_expert_tiles  [src/gpu/tiles.rs]
            tiles_fit  [src/gpu/tiles.rs]
            round_columns  [src/gpu/mod.rs]
            Gpu.gate_up_tiles  [src/gpu/tiles.rs]
              Gpu.expert_layer  [src/gpu/mod.rs]
              Gpu.pinned_view  [src/gpu/mod.rs]
              launch_blocks  [src/gpu/mod.rs]
            Gpu.down_tiles  [src/gpu/tiles.rs]
              Gpu.expert_layer  [src/gpu/mod.rs]
              Gpu.pinned_view  [src/gpu/mod.rs]
              launch_blocks  [src/gpu/mod.rs]
          Gpu.multiply_experts  [src/gpu/mod.rs]
            Gpu.expert_layer  [src/gpu/mod.rs]
            round_columns  [src/gpu/mod.rs]
            Gpu.pinned_view  [src/gpu/mod.rs]
            launch_blocks  [src/gpu/mod.rs]
          Gpu.merge_host_experts  [src/gpu/mod.rs]
            Gpu.pinned_view  [src/gpu/mod.rs]
            HostExperts.mailbox  [src/gpu/host_experts.rs]  (guess)
            launch_blocks  [src/gpu/mod.rs]
            box_output  [src/gpu/mod.rs]
          Gpu.combine_experts  [src/gpu/mod.rs]
        GpuModel.read_router  [src/gpu/model.rs]
        pick_experts  [src/gpu/mod.rs]
          ranks_of  [src/gpu/mod.rs]
            rank_in_column  [src/gpu/mod.rs]
              Timer.take  [src/gpu/timer.rs]  (guess)
          count_picks  [src/gpu/mod.rs]
          ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
          flags_below  [src/gpu/mod.rs]
        GpuModel.moe_one_by_one  [src/gpu/model.rs]
          GpuModel.routed_expert  [src/gpu/model.rs]
            GpuModel.expert_multiply  [src/gpu/model.rs]
              GpuModel.tensor  [src/gpu/model.rs]  ...
              WeightSet.bytes  [src/weights.rs]
              Gpu.multiply_bf16_expert  [src/gpu/mod.rs]
            mlp_name  [src/gpu/model.rs]  ...
            GpuModel.swiglu  [src/gpu/model.rs]
          GpuModel.add_scaled  [src/gpu/model.rs]
          GpuModel.shared_expert  [src/gpu/model.rs]  ...
          GpuModel.add_sigmoid_scaled  [src/gpu/model.rs]
    GpuModel.copy_back  [src/gpu/model.rs]
  GpuModel.scores  [src/gpu/model.rs]
    Gpu.host_time  [src/gpu/mod.rs]  ...
    GpuModel.final_mix  [src/gpu/model.rs]
      GpuModel.mix  [src/gpu/model.rs]
        GpuModel.read_normed  [src/gpu/model.rs]  ...
        GpuModel.quantized_input  [src/gpu/model.rs]  ...
        Gpu.multiply_read  [src/gpu/dense.rs]  ...
        GpuModel.finish_mix  [src/gpu/model.rs]  ...
    GpuModel.lm_head  [src/gpu/model.rs]
      GpuModel.quantized_input  [src/gpu/model.rs]  ...
      Gpu.multiply_read  [src/gpu/dense.rs]  ...

GpuModel.drop_pages  [src/bin/check_model.rs]
  GpuModel.forget  [src/gpu/model.rs]
    WeightSet.forget  [src/weights.rs]
      WeightFile.forget  [src/weights.rs]  (guess)

with_safety_headers  [src/bin/serve.rs]

shared_tokenizers  [src/chat.rs]
  load_tokenizers  [src/chat.rs]
    tokenizer_of  [src/chat.rs]

check  [src/cpu/check.rs]

token_ids  [src/cpu/check.rs]
  WeightFile.bytes  [src/weights.rs]
    WeightFile.tensor_named  [src/weights.rs]

nvfp4_experts  [src/cpu/expert.rs]
  nvfp4_tensor_scale  [src/formats.rs]
    largest_magnitude  [src/formats.rs]
  quantize_nvfp4  [src/formats.rs]
    largest_magnitude  [src/formats.rs]
    to_fp8  [src/formats.rs]
      code_at_or_below  [src/formats.rs]
      nearer_code  [src/formats.rs]
    from_fp8  [src/formats.rs]
    to_fp4  [src/formats.rs]
      code_at_or_below  [src/formats.rs]
      nearer_code  [src/formats.rs]
    pack  [src/formats.rs]
  dequantize_nvfp4  [src/formats.rs]
    unpack  [src/formats.rs]
    from_fp8  [src/formats.rs]
    from_fp4  [src/formats.rs]
  NewTensor.new  [src/weights.rs]
  header_bytes  [src/weights.rs]
    tensor_end  [src/weights.rs]
      byte_count  [src/weights.rs]
        Dtype.size  [src/weights.rs]
  WeightSet.open_dir  [src/weights.rs]
    safetensors_paths  [src/weights.rs]
    WeightFile.open  [src/weights.rs]
      map_file  [src/weights.rs]
      header_object  [src/weights.rs]
      read_tensor  [src/weights.rs]
        number_list  [src/weights.rs]
          whole_number  [src/weights.rs]
        tensor_end  [src/weights.rs]  ...

Model.open  [src/cpu/model.rs]
  WeightSet.open_dir  [src/weights.rs]
    safetensors_paths  [src/weights.rs]
    WeightFile.open  [src/weights.rs]
      map_file  [src/weights.rs]
      header_object  [src/weights.rs]
      read_tensor  [src/weights.rs]
        number_list  [src/weights.rs]
          whole_number  [src/weights.rs]
        tensor_end  [src/weights.rs]
          byte_count  [src/weights.rs]
            Dtype.size  [src/weights.rs]
  Config.from_json  [src/cpu/config.rs]
    missing  [src/cpu/config.rs]
    whole  [src/cpu/config.rs]
      whole_number  [src/weights.rs]
    layer_kinds_of  [src/cpu/config.rs]
    decimal  [src/cpu/config.rs]
    token_id  [src/cpu/config.rs]
      whole  [src/cpu/config.rs]  ...
    ple_layers_of  [src/cpu/config.rs]
      whole_number  [src/weights.rs]

shape_of  [src/gpu/dflash.rs]
  WeightSet.tensor  [src/weights.rs]

ExpertUse.add  [src/gpu/expert_use.rs]

HostExperts.mailbox  [src/gpu/host_experts.rs]

HostExperts.register  [src/gpu/host_experts.rs]

HostExperts.check  [src/gpu/host_experts.rs]
  HostExperts.word  [src/gpu/host_experts.rs]
    read_word  [src/gpu/host_experts.rs]
      ExpertUse.add  [src/gpu/expert_use.rs]  (guess)

HostExperts.drop  [src/gpu/host_experts.rs]
  HostExperts.stop  [src/gpu/host_experts.rs]

bf16_matvec  [src/gpu/mod.rs]
  from_bf16  [src/formats.rs]

bf16_matvec_warp  [src/gpu/mod.rs]
  from_bf16  [src/formats.rs]
  store_warp_total  [src/gpu/mod.rs]

bf16_matvec_wide  [src/gpu/mod.rs]
  stride_sum  [src/gpu/mod.rs]
    from_bf16  [src/formats.rs]
  store_warp_total  [src/gpu/mod.rs]

bf16_matvec_block  [src/gpu/mod.rs]
  stride_sum  [src/gpu/mod.rs]
    from_bf16  [src/formats.rs]
  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)

int8_matvec_wide  [src/gpu/mod.rs]
  int8_stride_sum  [src/gpu/mod.rs]
  store_warp_total  [src/gpu/mod.rs]

int8_matvec_block  [src/gpu/mod.rs]
  int8_stride_sum  [src/gpu/mod.rs]
  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)

int8_matmul_wide  [src/gpu/mod.rs]
  int8_warp_sums  [src/gpu/mod.rs]
    add_group_to_rows  [src/gpu/mod.rs]
      add_word  [src/gpu/mod.rs]
  reduce_columns  [src/gpu/mod.rs]
  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)

int8_matmul_block  [src/gpu/mod.rs]
  int8_stride_sums  [src/gpu/mod.rs]
    add_word  [src/gpu/mod.rs]
  reduce_columns  [src/gpu/mod.rs]
  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)

int8_matmul_block_pair  [src/gpu/mod.rs]
  int8_stride_sums  [src/gpu/mod.rs]
    add_word  [src/gpu/mod.rs]
  reduce_columns  [src/gpu/mod.rs]
  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)

quantize_activation  [src/gpu/mod.rs]
  quantize_block_amax  [src/gpu/mod.rs]
  put_word  [src/gpu/mod.rs]
    ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
  pack_word  [src/gpu/mod.rs]
    code_byte  [src/gpu/mod.rs]

dense_matmul  [src/gpu/mod.rs]
  dense_row_totals  [src/gpu/mod.rs]
    dense_column_sums  [src/gpu/mod.rs]
      dense_dot  [src/gpu/mod.rs]
    parity_sum  [src/gpu/mod.rs]
  write_dense_totals  [src/gpu/mod.rs]
    ExpertUse.add  [src/gpu/expert_use.rs]  (guess)

dense_matmul_pair  [src/gpu/mod.rs]
  dense_row_totals  [src/gpu/mod.rs]
    dense_column_sums  [src/gpu/mod.rs]
      dense_dot  [src/gpu/mod.rs]
    parity_sum  [src/gpu/mod.rs]
  write_dense_totals  [src/gpu/mod.rs]
    ExpertUse.add  [src/gpu/expert_use.rs]  (guess)

nvfp4_matvec  [src/gpu/mod.rs]
  from_fp8  [src/formats.rs]
  from_fp4  [src/formats.rs]

experts_gate_up  [src/gpu/mod.rs]
  fill_tables  [src/gpu/mod.rs]
    from_fp4  [src/formats.rs]
    from_fp8  [src/formats.rs]
  expert_records  [src/gpu/mod.rs]
  expert_slot  [src/gpu/mod.rs]
  picked_ranks  [src/gpu/mod.rs]
  vector_dot  [src/gpu/mod.rs]
    word_dot  [src/gpu/mod.rs]
      byte_dot  [src/gpu/mod.rs]
        table_value  [src/gpu/mod.rs]
  block_scales  [src/gpu/mod.rs]
    table_value  [src/gpu/mod.rs]
    byte_at  [src/gpu/mod.rs]
  reduce_columns  [src/gpu/mod.rs]
  silu  [src/gpu/mod.rs]
    sigmoid  [src/gpu/mod.rs]
  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)

experts_down  [src/gpu/mod.rs]
  fill_tables  [src/gpu/mod.rs]
    from_fp4  [src/formats.rs]
    from_fp8  [src/formats.rs]
  expert_records  [src/gpu/mod.rs]
  expert_slot  [src/gpu/mod.rs]
  picked_ranks  [src/gpu/mod.rs]
  vector_dot  [src/gpu/mod.rs]
    word_dot  [src/gpu/mod.rs]
      byte_dot  [src/gpu/mod.rs]
        table_value  [src/gpu/mod.rs]
  block_scales  [src/gpu/mod.rs]
    table_value  [src/gpu/mod.rs]
    byte_at  [src/gpu/mod.rs]
  reduce_half_columns  [src/gpu/mod.rs]
    half_warp_sum  [src/gpu/mod.rs]
  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)

experts_gate_up_tiles  [src/gpu/mod.rs]
  expert_records  [src/gpu/mod.rs]
  expert_slot  [src/gpu/mod.rs]
  group_fragments  [src/gpu/mod.rs]
    activation_fragment  [src/gpu/mod.rs]
      activation_pair  [src/gpu/mod.rs]
  tile_run  [src/gpu/mod.rs]
    from_fp8  [src/formats.rs]
    byte_at  [src/gpu/mod.rs]
  add_group  [src/gpu/mod.rs]
  group_sums  [src/gpu/mod.rs]
    k16_product  [src/gpu/mod.rs]
      run_pair  [src/gpu/mod.rs]
        from_fp4  [src/formats.rs]
  store_element  [src/gpu/mod.rs]
    ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
  gated  [src/gpu/mod.rs]
    silu  [src/gpu/mod.rs]
      sigmoid  [src/gpu/mod.rs]

experts_down_tiles  [src/gpu/mod.rs]
  expert_records  [src/gpu/mod.rs]
  expert_slot  [src/gpu/mod.rs]
  group_fragments  [src/gpu/mod.rs]
    activation_fragment  [src/gpu/mod.rs]
      activation_pair  [src/gpu/mod.rs]
  tile_run  [src/gpu/mod.rs]
    from_fp8  [src/formats.rs]
    byte_at  [src/gpu/mod.rs]
  add_group  [src/gpu/mod.rs]
  group_sums  [src/gpu/mod.rs]
    k16_product  [src/gpu/mod.rs]
      run_pair  [src/gpu/mod.rs]
        from_fp4  [src/formats.rs]
  store_element  [src/gpu/mod.rs]
    ExpertUse.add  [src/gpu/expert_use.rs]  (guess)

moe_combine  [src/gpu/mod.rs]
  sigmoid  [src/gpu/mod.rs]

split_for_host  [src/gpu/mod.rs]
  put  [src/gpu/mod.rs]
    ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
  compact_vram  [src/gpu/mod.rs]
    put  [src/gpu/mod.rs]  ...
  word_at  [src/gpu/mod.rs]
    ExpertUse.add  [src/gpu/expert_use.rs]  (guess)

wait_for_host  [src/gpu/mod.rs]
  word_at  [src/gpu/mod.rs]
    ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
  put  [src/gpu/mod.rs]
    ExpertUse.add  [src/gpu/expert_use.rs]  (guess)

merge_from_host  [src/gpu/mod.rs]

scaled_silu  [src/gpu/mod.rs]
  silu  [src/gpu/mod.rs]
    sigmoid  [src/gpu/mod.rs]

rms_norm_groups  [src/gpu/mod.rs]
  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)

hyper_mix_sum  [src/gpu/mod.rs]
  sigmoid  [src/gpu/mod.rs]

hyper_inject  [src/gpu/mod.rs]
  sigmoid  [src/gpu/mod.rs]

hyper_inject_norm  [src/gpu/mod.rs]
  sigmoid  [src/gpu/mod.rs]
  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)

add  [src/gpu/mod.rs]

ple_gated_value  [src/gpu/mod.rs]
  sigmoid  [src/gpu/mod.rs]
  signed_root  [src/gpu/mod.rs]

conv_silu  [src/gpu/mod.rs]
  silu  [src/gpu/mod.rs]
    sigmoid  [src/gpu/mod.rs]

shift_history  [src/gpu/mod.rs]

delta_net_step  [src/gpu/mod.rs]
  sigmoid  [src/gpu/mod.rs]
  softplus  [src/gpu/mod.rs]
  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)

delta_conv_columns  [src/gpu/mod.rs]
  silu  [src/gpu/mod.rs]
    sigmoid  [src/gpu/mod.rs]

delta_history_commit  [src/gpu/mod.rs]

delta_net_columns  [src/gpu/mod.rs]
  sigmoid  [src/gpu/mod.rs]
  softplus  [src/gpu/mod.rs]
  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)

gated_rms_norm  [src/gpu/mod.rs]
  sigmoid  [src/gpu/mod.rs]

split_query_gate  [src/gpu/mod.rs]

rotary  [src/gpu/mod.rs]

rotary_columns  [src/gpu/mod.rs]

kv_append  [src/gpu/mod.rs]
  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)

kv_append_columns  [src/gpu/mod.rs]
  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)

attend  [src/gpu/mod.rs]
  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)

attend_columns  [src/gpu/mod.rs]
  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)

mul_sigmoid  [src/gpu/mod.rs]
  sigmoid  [src/gpu/mod.rs]

swiglu  [src/gpu/mod.rs]
  silu  [src/gpu/mod.rs]
    sigmoid  [src/gpu/mod.rs]

add_scaled  [src/gpu/mod.rs]

grouped_conv  [src/gpu/mod.rs]

add_sigmoid_scaled  [src/gpu/mod.rs]
  sigmoid  [src/gpu/mod.rs]

PickHomes.since  [src/gpu/mod.rs]

Gpu.options  [src/gpu/mod.rs]

Gpu.open  [src/gpu/mod.rs]
  Gpu.open_with_use  [src/gpu/mod.rs]
    Gpu.open_with_dflash  [src/gpu/mod.rs]
      Gpu.open_with_options  [src/gpu/mod.rs]
        Gpu.start  [src/gpu/mod.rs]
          Swaps.new  [src/gpu/swaps.rs]
            Usage.new  [src/gpu/swaps.rs]
        Gpu.load_weights  [src/gpu/mod.rs]  (guess)

Gpu.load_weights  [src/gpu/mod.rs]
  expert_groups  [src/gpu/mod.rs]
    WeightSet.tensors  [src/weights.rs]
    expert_source  [src/gpu/mod.rs]
      WeightSet.bytes  [src/weights.rs]
    group_by_layer  [src/gpu/mod.rs]
      group_name  [src/gpu/mod.rs]
      layer_number  [src/gpu/mod.rs]
        ExpertUse.parse  [src/gpu/expert_use.rs]  (guess)
      expert_group  [src/gpu/mod.rs]
        fits_together  [src/gpu/mod.rs]
  Gpu.load_groups  [src/gpu/mod.rs]
    ExpertGroup.experts  [src/gpu/mod.rs]
    reserve_bytes  [src/gpu/mod.rs]
    placing_order  [src/gpu/expert_use.rs]
      by_use  [src/gpu/expert_use.rs]
      no_picks  [src/gpu/expert_use.rs]
      shape_refusal  [src/gpu/expert_use.rs]
    Gpu.upload_weights  [src/gpu/mod.rs]
      Gpu.upload_matrices  [src/gpu/mod.rs]
        WeightSet.tensors  [src/weights.rs]
        is_matrix_in_vram  [src/gpu/mod.rs]
        WeightSet.bytes  [src/weights.rs]
        int8_matrix_on_card  [src/gpu/mod.rs]
          int8_matrix  [src/gpu/mod.rs]
            quantize_int8_rows  [src/formats.rs]
              largest_magnitude  [src/formats.rs]
            bf16_bytes_to_f32  [src/formats.rs]
              from_bf16  [src/formats.rs]
        bf16_matrix_on_card  [src/gpu/mod.rs]
      Gpu.upload_dflash  [src/gpu/mod.rs]
        WeightSet.tensors  [src/weights.rs]  (guess)
        is_dflash_matrix  [src/gpu/mod.rs]
        int8_matrix_on_card  [src/gpu/mod.rs]  ...
    Gpu.place_drafter  [src/gpu/mod.rs]
      Gpu.place_each  [src/gpu/mod.rs]
        Gpu.place_group  [src/gpu/mod.rs]
          split_numbers  [src/gpu/mod.rs]
          Gpu.upload_vram  [src/gpu/mod.rs]
            ExpertGroup.record_bytes  [src/gpu/mod.rs]
              ExpertGroup.bytes  [src/gpu/mod.rs]
              ExpertGroup.experts  [src/gpu/mod.rs]
            write_records  [src/gpu/mod.rs]
              ExpertGroup.experts  [src/gpu/mod.rs]
              ExpertGroup.record_bytes  [src/gpu/mod.rs]  ...
              copy_expert  [src/gpu/mod.rs]
          Gpu.pin_records  [src/gpu/mod.rs]
            ExpertGroup.record_bytes  [src/gpu/mod.rs]  ...
            write_records  [src/gpu/mod.rs]  ...
          Gpu.insert_layer  [src/gpu/mod.rs]
            ExpertGroup.record_bytes  [src/gpu/mod.rs]  ...
            homes_of  [src/gpu/mod.rs]
            Swaps.add_layer  [src/gpu/swaps.rs]  (guess)
            SwapLayer.new  [src/gpu/swaps.rs]
          WeightSet.forget  [src/weights.rs]
            WeightFile.forget  [src/weights.rs]  (guess)
    Gpu.place_groups  [src/gpu/mod.rs]
      expert_budget  [src/gpu/mod.rs]
        free_vram_bytes  [src/gpu/mod.rs]
      Gpu.place_by_budget  [src/gpu/mod.rs]
        in_vram_by_group  [src/gpu/mod.rs]
          ExpertGroup.record_bytes  [src/gpu/mod.rs]  (guess)
        Gpu.place_each  [src/gpu/mod.rs]  ...

Gpu.matvec  [src/gpu/mod.rs]
  Gpu.read_matvec  [src/gpu/mod.rs]
    Gpu.matrix  [src/gpu/mod.rs]
  Gpu.multiply  [src/gpu/mod.rs]
    Gpu.matrix  [src/gpu/mod.rs]
    Gpu.count_reads  [src/gpu/mod.rs]
      Gpu.timer_on  [src/gpu/mod.rs]
      Gpu.is_capturing  [src/gpu/mod.rs]
      Gpu.with_timer  [src/gpu/mod.rs]
      Timer.count_reads  [src/gpu/timer.rs]  (guess)
    matrix_bytes  [src/gpu/mod.rs]
    checked_columns  [src/gpu/mod.rs]
    Gpu.launch_bf16  [src/gpu/mod.rs]
      launch_blocks  [src/gpu/mod.rs]
    bf16_kernel_for  [src/gpu/mod.rs]
    Gpu.launch_int8  [src/gpu/mod.rs]
      launch_blocks  [src/gpu/mod.rs]
    int8_kernel_for  [src/gpu/mod.rs]
    Gpu.launch_int8_matmul  [src/gpu/mod.rs]
      launch_blocks  [src/gpu/mod.rs]

Gpu.matvec_with  [src/gpu/mod.rs]
  Gpu.read_matvec  [src/gpu/mod.rs]
    Gpu.matrix  [src/gpu/mod.rs]
  Gpu.launch_bf16  [src/gpu/mod.rs]
    launch_blocks  [src/gpu/mod.rs]
  Gpu.matrix  [src/gpu/mod.rs]

Gpu.matvec_int8_with  [src/gpu/mod.rs]
  Gpu.read_matvec  [src/gpu/mod.rs]
    Gpu.matrix  [src/gpu/mod.rs]
  Gpu.launch_int8  [src/gpu/mod.rs]
    launch_blocks  [src/gpu/mod.rs]
  Gpu.matrix  [src/gpu/mod.rs]

Gpu.matmul_int8_with  [src/gpu/mod.rs]
  Gpu.read_matvec  [src/gpu/mod.rs]
    Gpu.matrix  [src/gpu/mod.rs]
  Gpu.launch_int8_matmul  [src/gpu/mod.rs]
    launch_blocks  [src/gpu/mod.rs]
  Gpu.matrix  [src/gpu/mod.rs]

Gpu.matvec_bf16  [src/gpu/mod.rs]
  Gpu.multiply_bf16_expert  [src/gpu/mod.rs]

Gpu.host  [src/gpu/mod.rs]

Gpu.host_mut  [src/gpu/mod.rs]

TokenGraph.drop  [src/gpu/mod.rs]

Capture.drop  [src/gpu/mod.rs]

GpuModel.feed_round_eager  [src/gpu/model.rs]
  GpuModel.feed_round_with  [src/gpu/model.rs]
    check_round_limit  [src/gpu/model.rs]
    GpuModel.settle  [src/gpu/model.rs]
      GpuModel.commit_delta  [src/gpu/model.rs]
        GpuModel.delta_channels  [src/gpu/model.rs]
        launch_blocks  [src/gpu/mod.rs]
        Gpu.timer_on  [src/gpu/mod.rs]
    GpuModel.feed_in_round  [src/gpu/model.rs]
      GpuModel.feed_lane  [src/gpu/model.rs]
        Gpu.host_time  [src/gpu/mod.rs]
          Gpu.timer_on  [src/gpu/mod.rs]
          Gpu.with_timer  [src/gpu/mod.rs]
          Timer.add_host  [src/gpu/timer.rs]  (guess)
        GpuModel.stage_head  [src/gpu/model.rs]
          GpuModel.streams_len  [src/gpu/model.rs]
          embedding_streams  [src/cpu/model.rs]
            bf16_weight  [src/cpu/math.rs]
              WeightSet.tensor  [src/weights.rs]
              Dtype.name  [src/weights.rs]
              WeightSet.bytes  [src/weights.rs]
            bf16_bytes_to_f32  [src/formats.rs]
              from_bf16  [src/formats.rs]
        GpuModel.feed_overlapped  [src/gpu/model.rs]
          Gpu.host_time  [src/gpu/mod.rs]  ...
          GpuModel.capture_head  [src/gpu/model.rs]
            Gpu.begin_capture  [src/gpu/mod.rs]
              Timer.clear_plan  [src/gpu/timer.rs]
              Gpu.with_timer  [src/gpu/mod.rs]
              Gpu.mark  [src/gpu/mod.rs]
                Gpu.timer_on  [src/gpu/mod.rs]
                Gpu.is_capturing  [src/gpu/mod.rs]
                Gpu.with_timer  [src/gpu/mod.rs]
                Timer.mark  [src/gpu/timer.rs]  (guess)
            GpuModel.upload_head  [src/gpu/model.rs]
              GpuModel.upload  [src/gpu/model.rs]
              GpuModel.upload_fuse_embedding  [src/gpu/model.rs]
                GpuModel.upload  [src/gpu/model.rs]
            GpuModel.run_layers  [src/gpu/model.rs]
              GpuModel.run_layer  [src/gpu/model.rs]
                GpuModel.next_read_norm  [src/gpu/model.rs]
                  layer_prefix  [src/gpu/model.rs]
                GpuModel.ple  [src/gpu/model.rs]
                  GpuModel.ple_gated  [src/gpu/model.rs]
                    Gpu.multiply  [src/gpu/mod.rs]
                      Gpu.matrix  [src/gpu/mod.rs]
                      Gpu.count_reads  [src/gpu/mod.rs]
                        Gpu.timer_on  [src/gpu/mod.rs]
                        Gpu.is_capturing  [src/gpu/mod.rs]
                        Gpu.with_timer  [src/gpu/mod.rs]
                        Timer.count_reads  [src/gpu/timer.rs]  (guess)
                      matrix_bytes  [src/gpu/mod.rs]
                      checked_columns  [src/gpu/mod.rs]
                      Gpu.launch_bf16  [src/gpu/mod.rs]
                        launch_blocks  [src/gpu/mod.rs]
                      bf16_kernel_for  [src/gpu/mod.rs]
                      Gpu.launch_int8  [src/gpu/mod.rs]
                        launch_blocks  [src/gpu/mod.rs]
                      int8_kernel_for  [src/gpu/mod.rs]
                      Gpu.launch_int8_matmul  [src/gpu/mod.rs]
                        launch_blocks  [src/gpu/mod.rs]
                    ple_name  [src/cpu/ngram.rs]
                    GpuModel.rms_norm  [src/gpu/model.rs]
                      GpuModel.rms_norm_with  [src/gpu/model.rs]
                        launch_blocks  [src/gpu/mod.rs]
                  GpuModel.ple_conv  [src/gpu/model.rs]
                    GpuModel.rms_norm  [src/gpu/model.rs]  ...
                    ple_name  [src/cpu/ngram.rs]
                    GpuModel.column  [src/gpu/model.rs]
                      Gpu.view_of  [src/gpu/mod.rs]
                    GpuModel.copy_back  [src/gpu/model.rs]
                  GpuModel.add  [src/gpu/model.rs]
                GpuModel.copy_back  [src/gpu/model.rs]
                Gpu.mark  [src/gpu/mod.rs]  ...
                GpuModel.hyper_mix  [src/gpu/model.rs]
                  layer_prefix  [src/gpu/model.rs]
                  GpuModel.read_normed  [src/gpu/model.rs]
                    GpuModel.rms_norm  [src/gpu/model.rs]  ...
                  GpuModel.quantized_input  [src/gpu/model.rs]
                    Gpu.quantize  [src/gpu/dense.rs]
                      checked_quantized  [src/gpu/dense.rs]
                        quantized_words  [src/gpu/dense.rs]
                      launch_blocks  [src/gpu/mod.rs]
                  Gpu.is_dense  [src/gpu/dense.rs]
                    is_dense_matrix  [src/gpu/dense.rs]
                    Gpu.matrix  [src/gpu/mod.rs]
                  Gpu.multiply_dense_pair  [src/gpu/dense.rs]
                    Gpu.matrix  [src/gpu/mod.rs]
                    checked_dense  [src/gpu/dense.rs]
                      is_dense_matrix  [src/gpu/dense.rs]
                    checked_columns  [src/gpu/mod.rs]
                    checked_quantized  [src/gpu/dense.rs]  ...
                    Gpu.count_reads  [src/gpu/mod.rs]  ...
                    matrix_bytes  [src/gpu/mod.rs]
                    int8_parts  [src/gpu/dense.rs]
                    launch_blocks  [src/gpu/mod.rs]
                  Gpu.multiply_pair  [src/gpu/mod.rs]
                    Gpu.matrix  [src/gpu/mod.rs]
                    pairs_in_one_launch  [src/gpu/mod.rs]
                      is_block_int8  [src/gpu/mod.rs]
                        int8_kernel_for  [src/gpu/mod.rs]
                    Gpu.multiply  [src/gpu/mod.rs]  ...
                    Gpu.count_reads  [src/gpu/mod.rs]  ...
                    matrix_bytes  [src/gpu/mod.rs]
                    checked_columns  [src/gpu/mod.rs]
                    Gpu.launch_int8_pair  [src/gpu/mod.rs]
                      launch_blocks  [src/gpu/mod.rs]
                  Gpu.multiply  [src/gpu/mod.rs]  ...
                  GpuModel.finish_mix  [src/gpu/model.rs]
                    Gpu.multiply  [src/gpu/mod.rs]  ...
                GpuModel.save_tap  [src/gpu/model.rs]
                  GpuModel.column  [src/gpu/model.rs]  ...
                  Gpu.view_of  [src/gpu/mod.rs]
                  GpuModel.copy_back  [src/gpu/model.rs]
                  Gpu.mark  [src/gpu/mod.rs]  ...
                GpuModel.block_output  [src/gpu/model.rs]
                  GpuModel.layer_kind  [src/gpu/model.rs]
                  GpuModel.delta_net_pooled  [src/gpu/model.rs]
                    GpuModel.delta_logs  [src/gpu/model.rs]
                      GpuModel.delta_channels  [src/gpu/model.rs]
                      GpuModel.delta_heads_len  [src/gpu/model.rs]
                      Gpu.view_of  [src/gpu/mod.rs]
                    GpuModel.quantized_input  [src/gpu/model.rs]  ...
                    Gpu.multiply_read  [src/gpu/dense.rs]
                      Gpu.is_dense  [src/gpu/dense.rs]  ...
                      Gpu.multiply_dense  [src/gpu/dense.rs]
                        Gpu.matrix  [src/gpu/mod.rs]
                        checked_dense  [src/gpu/dense.rs]  ...
                        checked_columns  [src/gpu/mod.rs]
                        checked_quantized  [src/gpu/dense.rs]  ...
                        Gpu.count_reads  [src/gpu/mod.rs]  ...
                        matrix_bytes  [src/gpu/mod.rs]
                        int8_parts  [src/gpu/dense.rs]
                        launch_blocks  [src/gpu/mod.rs]
                      Gpu.multiply  [src/gpu/mod.rs]  ...
                    delta_name  [src/gpu/model.rs]
                      layer_prefix  [src/gpu/model.rs]
                    Gpu.mark  [src/gpu/mod.rs]  ...
                    GpuModel.delta_conv_pooled  [src/gpu/model.rs]
                      delta_name  [src/gpu/model.rs]  ...
                      GpuModel.delta_channels  [src/gpu/model.rs]
                      Gpu.mark  [src/gpu/mod.rs]  ...
                    Gpu.view_of  [src/gpu/mod.rs]
                    Gpu.multiply_read_pair  [src/gpu/dense.rs]
                      Gpu.is_dense  [src/gpu/dense.rs]  ...
                      Gpu.multiply_dense_pair  [src/gpu/dense.rs]  ...
                      Gpu.multiply_read  [src/gpu/dense.rs]  ...
                    GpuModel.delta_step_pooled  [src/gpu/model.rs]
                      Gpu.count_reads  [src/gpu/mod.rs]  ...
                      launch_blocks  [src/gpu/mod.rs]
                      Gpu.mark  [src/gpu/mod.rs]  ...
                    GpuModel.delta_gated_norm  [src/gpu/model.rs]
                      delta_name  [src/gpu/model.rs]  ...
                  GpuModel.delta_net  [src/gpu/model.rs]
                    GpuModel.quantized_input  [src/gpu/model.rs]  ...
                    Gpu.multiply_read  [src/gpu/dense.rs]  ...
                    delta_name  [src/gpu/model.rs]  ...
                    Gpu.mark  [src/gpu/mod.rs]  ...
                    GpuModel.delta_conv  [src/gpu/model.rs]
                      delta_name  [src/gpu/model.rs]  ...
                      GpuModel.column  [src/gpu/model.rs]  ...
                      GpuModel.copy_back  [src/gpu/model.rs]
                      Gpu.mark  [src/gpu/mod.rs]  ...
                    Gpu.multiply_read_pair  [src/gpu/dense.rs]  ...
                    GpuModel.delta_step  [src/gpu/model.rs]
                      delta_name  [src/gpu/model.rs]  ...
                      Gpu.count_reads  [src/gpu/mod.rs]  ...
                      GpuModel.column  [src/gpu/model.rs]  ...
                      launch_blocks  [src/gpu/mod.rs]
                      Gpu.mark  [src/gpu/mod.rs]  ...
                      GpuModel.copy_back  [src/gpu/model.rs]
                    GpuModel.delta_gated_norm  [src/gpu/model.rs]  ...
                  GpuModel.attention  [src/gpu/model.rs]
                    GpuModel.quantized_input  [src/gpu/model.rs]  ...
                    Gpu.multiply_read  [src/gpu/dense.rs]  ...
                    attention_name  [src/gpu/model.rs]
                      layer_prefix  [src/gpu/model.rs]
                    GpuModel.split_query_gate  [src/gpu/model.rs]
                    GpuModel.rms_norm  [src/gpu/model.rs]  ...
                    Gpu.multiply_read_pair  [src/gpu/dense.rs]  ...
                    Gpu.mark  [src/gpu/mod.rs]  ...
                    GpuModel.attention_columns  [src/gpu/model.rs]
                      GpuModel.rotary_columns  [src/gpu/model.rs]
                      GpuModel.kv_append_columns  [src/gpu/model.rs]
                      GpuModel.attend_columns  [src/gpu/model.rs]
                        launch_blocks  [src/gpu/mod.rs]
                        key_value_width  [src/gpu/model.rs]
                    GpuModel.attention_column  [src/gpu/model.rs]
                      GpuModel.column  [src/gpu/model.rs]  ...
                      GpuModel.rotary  [src/gpu/model.rs]
                        GpuModel.rotary_with  [src/gpu/model.rs]
                          GpuModel.rotary  [src/gpu/model.rs]  ...
                      GpuModel.kv_append  [src/gpu/model.rs]
                      GpuModel.attend  [src/gpu/model.rs]
                        GpuModel.attend_with  [src/gpu/model.rs]
                          GpuModel.attend  [src/gpu/model.rs]  ...
                          launch_blocks  [src/gpu/mod.rs]
                        key_value_width  [src/gpu/model.rs]
                    GpuModel.mul_sigmoid  [src/gpu/model.rs]
                layer_prefix  [src/gpu/model.rs]
                GpuModel.inject_norm  [src/gpu/model.rs]
                  launch_blocks  [src/gpu/mod.rs]
                GpuModel.inject  [src/gpu/model.rs]
                GpuModel.moe  [src/gpu/model.rs]
                  GpuModel.quantized_input  [src/gpu/model.rs]  ...
                  Gpu.multiply_read  [src/gpu/dense.rs]  ...
                  mlp_name  [src/gpu/model.rs]
                    layer_prefix  [src/gpu/model.rs]
                  GpuModel.tensor  [src/gpu/model.rs]
                    WeightSet.tensor  [src/weights.rs]
                  Gpu.mark  [src/gpu/mod.rs]  ...
                  GpuModel.moe_batched  [src/gpu/model.rs]
                    mlp_name  [src/gpu/model.rs]  ...
                    GpuModel.shared_expert  [src/gpu/model.rs]
                      GpuModel.quantized_input  [src/gpu/model.rs]  ...
                      Gpu.multiply_read_pair  [src/gpu/dense.rs]  ...
                      mlp_name  [src/gpu/model.rs]  ...
                      GpuModel.swiglu  [src/gpu/model.rs]
                      Gpu.multiply_read  [src/gpu/dense.rs]  ...
                    Gpu.mark  [src/gpu/mod.rs]  ...
                    Gpu.host_fits  [src/gpu/mod.rs]
                    Gpu.choose_experts_split  [src/gpu/mod.rs]
                      Gpu.expert_layer  [src/gpu/mod.rs]
                      box_words  [src/gpu/mod.rs]
                        box_output  [src/gpu/mod.rs]
                      HostExperts.start  [src/gpu/host_experts.rs]
                        vnni_available  [src/cpu/expert_int8.rs]
                        serve  [src/gpu/host_experts.rs]  (new thread)
                          host_threads  [src/gpu/host_experts.rs]
                          flag  [src/gpu/host_experts.rs]
                            ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
                          answer  [src/gpu/host_experts.rs]
                            pinned_jobs  [src/gpu/host_experts.rs]
                              read_word  [src/gpu/host_experts.rs]
                                ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
                            read_word  [src/gpu/host_experts.rs]  ...
                            run_job  [src/gpu/host_experts.rs]
                              read_word  [src/gpu/host_experts.rs]  ...
                              expert_forward  [src/cpu/expert_int8.rs]
                                vnni_available  [src/cpu/expert_int8.rs]
                                from_fp4  [src/formats.rs]
                                from_fp8  [src/formats.rs]
                                dot_row  [src/cpu/expert_int8.rs]
                                silu  [src/cpu/math.rs]
                                  sigmoid  [src/cpu/math.rs]
                                quantize  [src/cpu/expert_int8.rs]
                                  quantize_value  [src/cpu/expert_int8.rs]
                              quantize  [src/cpu/expert_int8.rs]  ...
                            write_word  [src/gpu/host_experts.rs]
                              ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
                            box_output  [src/gpu/mod.rs]
                      HostExperts.register  [src/gpu/host_experts.rs]  (guess)
                      layer_number  [src/gpu/mod.rs]
                        ExpertUse.parse  [src/gpu/expert_use.rs]  (guess)
                      Gpu.pick  [src/gpu/mod.rs]
                        Gpu.expert_layer  [src/gpu/mod.rs]
                        round_columns  [src/gpu/mod.rs]
                        launch_blocks  [src/gpu/mod.rs]
                      Gpu.pinned_view  [src/gpu/mod.rs]
                      HostExperts.mailbox  [src/gpu/host_experts.rs]  (guess)
                      launch_blocks  [src/gpu/mod.rs]
                    Gpu.choose_experts  [src/gpu/mod.rs]
                      Gpu.pick  [src/gpu/mod.rs]  ...
                    tiles_fit  [src/gpu/tiles.rs]
                    Gpu.multiply_expert_tiles  [src/gpu/tiles.rs]
                      tiles_fit  [src/gpu/tiles.rs]
                      round_columns  [src/gpu/mod.rs]
                      Gpu.gate_up_tiles  [src/gpu/tiles.rs]
                        Gpu.expert_layer  [src/gpu/mod.rs]
                        Gpu.pinned_view  [src/gpu/mod.rs]
                        launch_blocks  [src/gpu/mod.rs]
                      Gpu.down_tiles  [src/gpu/tiles.rs]
                        Gpu.expert_layer  [src/gpu/mod.rs]
                        Gpu.pinned_view  [src/gpu/mod.rs]
                        launch_blocks  [src/gpu/mod.rs]
                    Gpu.multiply_experts  [src/gpu/mod.rs]
                      Gpu.expert_layer  [src/gpu/mod.rs]
                      round_columns  [src/gpu/mod.rs]
                      Gpu.pinned_view  [src/gpu/mod.rs]
                      launch_blocks  [src/gpu/mod.rs]
                    Gpu.merge_host_experts  [src/gpu/mod.rs]
                      Gpu.pinned_view  [src/gpu/mod.rs]
                      HostExperts.mailbox  [src/gpu/host_experts.rs]  (guess)
                      launch_blocks  [src/gpu/mod.rs]
                      box_output  [src/gpu/mod.rs]
                    Gpu.combine_experts  [src/gpu/mod.rs]
                  GpuModel.read_router  [src/gpu/model.rs]
                  pick_experts  [src/gpu/mod.rs]
                    ranks_of  [src/gpu/mod.rs]
                      rank_in_column  [src/gpu/mod.rs]
                        Timer.take  [src/gpu/timer.rs]  (guess)
                    count_picks  [src/gpu/mod.rs]
                    ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
                    flags_below  [src/gpu/mod.rs]
                  GpuModel.moe_one_by_one  [src/gpu/model.rs]
                    GpuModel.routed_expert  [src/gpu/model.rs]
                      GpuModel.expert_multiply  [src/gpu/model.rs]
                        GpuModel.tensor  [src/gpu/model.rs]  ...
                        WeightSet.bytes  [src/weights.rs]
                        Gpu.multiply_bf16_expert  [src/gpu/mod.rs]
                      mlp_name  [src/gpu/model.rs]  ...
                      GpuModel.swiglu  [src/gpu/model.rs]
                    GpuModel.add_scaled  [src/gpu/model.rs]
                    GpuModel.shared_expert  [src/gpu/model.rs]  ...
                    GpuModel.add_sigmoid_scaled  [src/gpu/model.rs]
            Gpu.end_capture  [src/gpu/mod.rs]
              Gpu.take_marks  [src/gpu/mod.rs]
                Timer.take_plan  [src/gpu/timer.rs]  (guess)
          GpuModel.capture_tail  [src/gpu/model.rs]
            Gpu.begin_capture  [src/gpu/mod.rs]  ...
            GpuModel.upload_ple_rows  [src/gpu/model.rs]
              GpuModel.upload  [src/gpu/model.rs]
            GpuModel.run_layers  [src/gpu/model.rs]  ...
            GpuModel.run_after_layers  [src/gpu/model.rs]
              GpuModel.run_dflash_fill  [src/gpu/model.rs]
                GpuModel.fill_context  [src/gpu/model.rs]
                  GpuModel.quantized_input  [src/gpu/model.rs]  ...
                  Gpu.multiply_read  [src/gpu/dense.rs]  ...
                  GpuModel.rms_norm_with  [src/gpu/model.rs]  ...
                GpuModel.quantized_input  [src/gpu/model.rs]  ...
                Gpu.multiply_read  [src/gpu/dense.rs]  ...
                dflash_layer_name  [src/gpu/model.rs]
                GpuModel.rms_norm_with  [src/gpu/model.rs]  ...
                GpuModel.rotary_columns  [src/gpu/model.rs]
                GpuModel.kv_append_columns  [src/gpu/model.rs]
                GpuModel.column  [src/gpu/model.rs]  ...
                GpuModel.rotary_with  [src/gpu/model.rs]  ...
                GpuModel.kv_append  [src/gpu/model.rs]
                Gpu.mark  [src/gpu/mod.rs]  ...
              GpuModel.run_check  [src/gpu/model.rs]
                GpuModel.copy_back  [src/gpu/model.rs]
                GpuModel.mix  [src/gpu/model.rs]
                  GpuModel.read_normed  [src/gpu/model.rs]  ...
                  GpuModel.quantized_input  [src/gpu/model.rs]  ...
                  Gpu.multiply_read  [src/gpu/dense.rs]  ...
                  GpuModel.finish_mix  [src/gpu/model.rs]  ...
                GpuModel.lm_head  [src/gpu/model.rs]
                  GpuModel.quantized_input  [src/gpu/model.rs]  ...
                  Gpu.multiply_read  [src/gpu/dense.rs]  ...
                Gpu.mark  [src/gpu/mod.rs]  ...
              GpuModel.gather_hidden  [src/gpu/model.rs]
                GpuModel.streams_len  [src/gpu/model.rs]
                GpuModel.column  [src/gpu/model.rs]  ...
                GpuModel.copy_back  [src/gpu/model.rs]
                Gpu.view_of  [src/gpu/mod.rs]
              GpuModel.column  [src/gpu/model.rs]  ...
              GpuModel.copy_back  [src/gpu/model.rs]
              GpuModel.run_mtp  [src/gpu/model.rs]
                GpuModel.upload  [src/gpu/model.rs]
                GpuModel.fuse  [src/gpu/model.rs]
                  GpuModel.rms_norm  [src/gpu/model.rs]  ...
                  GpuModel.streams_len  [src/gpu/model.rs]
                  GpuModel.column  [src/gpu/model.rs]  ...
                  GpuModel.quantized_input  [src/gpu/model.rs]  ...
                  Gpu.multiply_read  [src/gpu/dense.rs]  ...
                  GpuModel.add  [src/gpu/model.rs]
                GpuModel.run_layer  [src/gpu/model.rs]  ...
            Gpu.end_capture  [src/gpu/mod.rs]  ...
          Gpu.launch_graph  [src/gpu/mod.rs]
            Gpu.launch  [src/gpu/mod.rs]
            Gpu.with_timer  [src/gpu/mod.rs]
            Timer.collect  [src/gpu/timer.rs]  (guess)
          GpuModel.stage_ple_rows  [src/gpu/model.rs]
            Gpu.host_time  [src/gpu/mod.rs]  ...
            GpuModel.stage_rows_at_once  [src/gpu/model.rs]
              ple_rows_of_round  [src/cpu/ngram.rs]
                read_hashing  [src/cpu/ngram.rs]
                  i64_values  [src/cpu/ngram.rs]
                    WeightSet.bytes  [src/weights.rs]
                  ple_name  [src/cpu/ngram.rs]
                row_ids  [src/cpu/ngram.rs]
                  mixed_hash  [src/cpu/ngram.rs]
                shifted_ids  [src/cpu/ngram.rs]
                  shifted_token  [src/cpu/ngram.rs]
                io_pool  [src/cpu/ngram.rs]
                ngram_row  [src/cpu/ngram.rs]
                  WeightSet.tensor  [src/weights.rs]
                  shard_name  [src/cpu/ngram.rs]
                    ple_name  [src/cpu/ngram.rs]
                  WeightSet.bytes  [src/weights.rs]
                  Dtype.size  [src/weights.rs]  (guess)
                  bf16_bytes_to_f32  [src/formats.rs]  ...
                  f32_at  [src/cpu/ngram.rs]
                    Dtype.size  [src/weights.rs]  (guess)
                  from_fp8  [src/formats.rs]
                row_index  [src/cpu/ngram.rs]
            GpuModel.stage_rows_per_token  [src/gpu/model.rs]
              ple_embeddings  [src/cpu/ngram.rs]
                ngram_embeddings  [src/cpu/ngram.rs]
                  read_hashing  [src/cpu/ngram.rs]  ...
                  row_ids  [src/cpu/ngram.rs]  ...
                  shifted_ids  [src/cpu/ngram.rs]  ...
                  ngram_row  [src/cpu/ngram.rs]  ...
                  row_index  [src/cpu/ngram.rs]
        GpuModel.feed_whole  [src/gpu/model.rs]
          GpuModel.stage_ple_rows  [src/gpu/model.rs]  ...
          Gpu.host_time  [src/gpu/mod.rs]  ...
          GpuModel.capture_round  [src/gpu/model.rs]
            Gpu.begin_capture  [src/gpu/mod.rs]  ...
            GpuModel.upload_inputs  [src/gpu/model.rs]
              GpuModel.upload_head  [src/gpu/model.rs]  ...
              GpuModel.upload_ple_rows  [src/gpu/model.rs]  ...
            GpuModel.run_round  [src/gpu/model.rs]
              GpuModel.run_layers  [src/gpu/model.rs]  ...
              GpuModel.run_after_layers  [src/gpu/model.rs]  ...
            Gpu.end_capture  [src/gpu/mod.rs]  ...
          Gpu.launch_graph  [src/gpu/mod.rs]  ...
          GpuModel.upload_inputs  [src/gpu/model.rs]  ...
          GpuModel.run_round  [src/gpu/model.rs]  ...
        GpuModel.finish_round  [src/gpu/model.rs]
          Gpu.check_host_experts  [src/gpu/mod.rs]
            HostExperts.check  [src/gpu/host_experts.rs]  (guess)
          Steps.swaps_on  [src/gpu/model.rs]
          Gpu.swap_round  [src/gpu/swaps.rs]
            land  [src/gpu/swaps.rs]
            Gpu.read_counts  [src/gpu/mod.rs]
              Timer.collect  [src/gpu/timer.rs]  (guess)
              Gpu.count_tables  [src/gpu/mod.rs]
                layer_number  [src/gpu/mod.rs]  ...
            Swaps.take_picks  [src/gpu/swaps.rs]
            Usage.add_round  [src/gpu/swaps.rs]
            Gpu.start_swaps  [src/gpu/swaps.rs]
              Usage.choose  [src/gpu/swaps.rs]
                layer_swaps  [src/gpu/swaps.rs]
                  Timer.take  [src/gpu/timer.rs]  (guess)
                Timer.take  [src/gpu/timer.rs]  (guess)
              Gpu.start_move  [src/gpu/swaps.rs]
                Gpu.expert_layer  [src/gpu/mod.rs]
                slot_of  [src/gpu/swaps.rs]
                copy_out_of_vram  [src/gpu/swaps.rs]
                  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
                copy_into_vram  [src/gpu/swaps.rs]
                  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
            Gpu.write_homes  [src/gpu/swaps.rs]
              Gpu.expert_layer  [src/gpu/mod.rs]
      GpuModel.new_round  [src/gpu/model.rs]
        GpuModel.streams_len  [src/gpu/model.rs]
        GpuModel.tensor  [src/gpu/model.rs]  ...
        GpuModel.ple_scratch  [src/gpu/model.rs]
          GpuModel.tensor  [src/gpu/model.rs]  ...
          ple_name  [src/cpu/ngram.rs]
          GpuModel.streams_len  [src/gpu/model.rs]
          GpuModel.zeroed  [src/gpu/model.rs]
          GpuModel.ple_history_len  [src/gpu/model.rs]
        GpuModel.new_fuse  [src/gpu/model.rs]
          GpuModel.streams_len  [src/gpu/model.rs]
          GpuModel.zeroed  [src/gpu/model.rs]
          Gpu.quantized  [src/gpu/dense.rs]
            quantized_words  [src/gpu/dense.rs]
        GpuModel.new_check  [src/gpu/model.rs]
          GpuModel.zeroed  [src/gpu/model.rs]
          GpuModel.streams_len  [src/gpu/model.rs]
        GpuModel.zeroed  [src/gpu/model.rs]
        Gpu.quantized  [src/gpu/dense.rs]  ...
        GpuModel.delta_scratch  [src/gpu/model.rs]
          GpuModel.delta_channels  [src/gpu/model.rs]
          GpuModel.zeroed  [src/gpu/model.rs]
          Gpu.quantized  [src/gpu/dense.rs]  ...
        GpuModel.attention_scratch  [src/gpu/model.rs]
          query_width  [src/gpu/model.rs]
          key_value_width  [src/gpu/model.rs]
          GpuModel.zeroed  [src/gpu/model.rs]
          Gpu.quantized  [src/gpu/dense.rs]  ...
        GpuModel.moe_scratch  [src/gpu/model.rs]
          GpuModel.experts_count  [src/gpu/model.rs]
            GpuModel.tensor  [src/gpu/model.rs]  ...
            mlp_name  [src/gpu/model.rs]  ...
          GpuModel.tensor  [src/gpu/model.rs]  ...
          mlp_name  [src/gpu/model.rs]  ...
          GpuModel.zeroed  [src/gpu/model.rs]
          Gpu.quantized  [src/gpu/dense.rs]  ...
        GpuModel.new_dflash_round  [src/gpu/model.rs]
          dflash_key_value_width  [src/gpu/model.rs]
          GpuModel.zeroed  [src/gpu/model.rs]
          Gpu.quantized  [src/gpu/dense.rs]  ...

GpuModel.check_eager  [src/gpu/model.rs]
  GpuModel.check_with  [src/gpu/model.rs]
    check_round_limit  [src/gpu/model.rs]
    GpuModel.settle  [src/gpu/model.rs]
      GpuModel.commit_delta  [src/gpu/model.rs]
        GpuModel.delta_channels  [src/gpu/model.rs]
        launch_blocks  [src/gpu/mod.rs]
        Gpu.timer_on  [src/gpu/mod.rs]
    GpuModel.new_round  [src/gpu/model.rs]
      GpuModel.streams_len  [src/gpu/model.rs]
      GpuModel.tensor  [src/gpu/model.rs]
        WeightSet.tensor  [src/weights.rs]
      GpuModel.ple_scratch  [src/gpu/model.rs]
        GpuModel.tensor  [src/gpu/model.rs]  ...
        ple_name  [src/cpu/ngram.rs]
        GpuModel.streams_len  [src/gpu/model.rs]
        GpuModel.zeroed  [src/gpu/model.rs]
        GpuModel.ple_history_len  [src/gpu/model.rs]
      GpuModel.new_fuse  [src/gpu/model.rs]
        GpuModel.streams_len  [src/gpu/model.rs]
        GpuModel.zeroed  [src/gpu/model.rs]
        Gpu.quantized  [src/gpu/dense.rs]
          quantized_words  [src/gpu/dense.rs]
      GpuModel.new_check  [src/gpu/model.rs]
        GpuModel.zeroed  [src/gpu/model.rs]
        GpuModel.streams_len  [src/gpu/model.rs]
      GpuModel.zeroed  [src/gpu/model.rs]
      Gpu.quantized  [src/gpu/dense.rs]  ...
      GpuModel.delta_scratch  [src/gpu/model.rs]
        GpuModel.delta_channels  [src/gpu/model.rs]
        GpuModel.zeroed  [src/gpu/model.rs]
        Gpu.quantized  [src/gpu/dense.rs]  ...
      GpuModel.attention_scratch  [src/gpu/model.rs]
        query_width  [src/gpu/model.rs]
        key_value_width  [src/gpu/model.rs]
        GpuModel.zeroed  [src/gpu/model.rs]
        Gpu.quantized  [src/gpu/dense.rs]  ...
      GpuModel.moe_scratch  [src/gpu/model.rs]
        GpuModel.experts_count  [src/gpu/model.rs]
          GpuModel.tensor  [src/gpu/model.rs]  ...
          mlp_name  [src/gpu/model.rs]
            layer_prefix  [src/gpu/model.rs]
        GpuModel.tensor  [src/gpu/model.rs]  ...
        mlp_name  [src/gpu/model.rs]  ...
        GpuModel.zeroed  [src/gpu/model.rs]
        Gpu.quantized  [src/gpu/dense.rs]  ...
      GpuModel.new_dflash_round  [src/gpu/model.rs]
        dflash_key_value_width  [src/gpu/model.rs]
        GpuModel.zeroed  [src/gpu/model.rs]
        Gpu.quantized  [src/gpu/dense.rs]  ...
    GpuModel.ensure_saved  [src/gpu/model.rs]
      GpuModel.zeroed  [src/gpu/model.rs]
    GpuModel.feed_lane  [src/gpu/model.rs]
      Gpu.host_time  [src/gpu/mod.rs]
        Gpu.timer_on  [src/gpu/mod.rs]
        Gpu.with_timer  [src/gpu/mod.rs]
        Timer.add_host  [src/gpu/timer.rs]  (guess)
      GpuModel.stage_head  [src/gpu/model.rs]
        GpuModel.streams_len  [src/gpu/model.rs]
        embedding_streams  [src/cpu/model.rs]
          bf16_weight  [src/cpu/math.rs]
            WeightSet.tensor  [src/weights.rs]
            Dtype.name  [src/weights.rs]
            WeightSet.bytes  [src/weights.rs]
          bf16_bytes_to_f32  [src/formats.rs]
            from_bf16  [src/formats.rs]
      GpuModel.feed_overlapped  [src/gpu/model.rs]
        Gpu.host_time  [src/gpu/mod.rs]  ...
        GpuModel.capture_head  [src/gpu/model.rs]
          Gpu.begin_capture  [src/gpu/mod.rs]
            Timer.clear_plan  [src/gpu/timer.rs]
            Gpu.with_timer  [src/gpu/mod.rs]
            Gpu.mark  [src/gpu/mod.rs]
              Gpu.timer_on  [src/gpu/mod.rs]
              Gpu.is_capturing  [src/gpu/mod.rs]
              Gpu.with_timer  [src/gpu/mod.rs]
              Timer.mark  [src/gpu/timer.rs]  (guess)
          GpuModel.upload_head  [src/gpu/model.rs]
            GpuModel.upload  [src/gpu/model.rs]
            GpuModel.upload_fuse_embedding  [src/gpu/model.rs]
              GpuModel.upload  [src/gpu/model.rs]
          GpuModel.run_layers  [src/gpu/model.rs]
            GpuModel.run_layer  [src/gpu/model.rs]
              GpuModel.next_read_norm  [src/gpu/model.rs]
                layer_prefix  [src/gpu/model.rs]
              GpuModel.ple  [src/gpu/model.rs]
                GpuModel.ple_gated  [src/gpu/model.rs]
                  Gpu.multiply  [src/gpu/mod.rs]
                    Gpu.matrix  [src/gpu/mod.rs]
                    Gpu.count_reads  [src/gpu/mod.rs]
                      Gpu.timer_on  [src/gpu/mod.rs]
                      Gpu.is_capturing  [src/gpu/mod.rs]
                      Gpu.with_timer  [src/gpu/mod.rs]
                      Timer.count_reads  [src/gpu/timer.rs]  (guess)
                    matrix_bytes  [src/gpu/mod.rs]
                    checked_columns  [src/gpu/mod.rs]
                    Gpu.launch_bf16  [src/gpu/mod.rs]
                      launch_blocks  [src/gpu/mod.rs]
                    bf16_kernel_for  [src/gpu/mod.rs]
                    Gpu.launch_int8  [src/gpu/mod.rs]
                      launch_blocks  [src/gpu/mod.rs]
                    int8_kernel_for  [src/gpu/mod.rs]
                    Gpu.launch_int8_matmul  [src/gpu/mod.rs]
                      launch_blocks  [src/gpu/mod.rs]
                  ple_name  [src/cpu/ngram.rs]
                  GpuModel.rms_norm  [src/gpu/model.rs]
                    GpuModel.rms_norm_with  [src/gpu/model.rs]
                      launch_blocks  [src/gpu/mod.rs]
                GpuModel.ple_conv  [src/gpu/model.rs]
                  GpuModel.rms_norm  [src/gpu/model.rs]  ...
                  ple_name  [src/cpu/ngram.rs]
                  GpuModel.column  [src/gpu/model.rs]
                    Gpu.view_of  [src/gpu/mod.rs]
                  GpuModel.copy_back  [src/gpu/model.rs]
                GpuModel.add  [src/gpu/model.rs]
              GpuModel.copy_back  [src/gpu/model.rs]
              Gpu.mark  [src/gpu/mod.rs]  ...
              GpuModel.hyper_mix  [src/gpu/model.rs]
                layer_prefix  [src/gpu/model.rs]
                GpuModel.read_normed  [src/gpu/model.rs]
                  GpuModel.rms_norm  [src/gpu/model.rs]  ...
                GpuModel.quantized_input  [src/gpu/model.rs]
                  Gpu.quantize  [src/gpu/dense.rs]
                    checked_quantized  [src/gpu/dense.rs]
                      quantized_words  [src/gpu/dense.rs]
                    launch_blocks  [src/gpu/mod.rs]
                Gpu.is_dense  [src/gpu/dense.rs]
                  is_dense_matrix  [src/gpu/dense.rs]
                  Gpu.matrix  [src/gpu/mod.rs]
                Gpu.multiply_dense_pair  [src/gpu/dense.rs]
                  Gpu.matrix  [src/gpu/mod.rs]
                  checked_dense  [src/gpu/dense.rs]
                    is_dense_matrix  [src/gpu/dense.rs]
                  checked_columns  [src/gpu/mod.rs]
                  checked_quantized  [src/gpu/dense.rs]  ...
                  Gpu.count_reads  [src/gpu/mod.rs]  ...
                  matrix_bytes  [src/gpu/mod.rs]
                  int8_parts  [src/gpu/dense.rs]
                  launch_blocks  [src/gpu/mod.rs]
                Gpu.multiply_pair  [src/gpu/mod.rs]
                  Gpu.matrix  [src/gpu/mod.rs]
                  pairs_in_one_launch  [src/gpu/mod.rs]
                    is_block_int8  [src/gpu/mod.rs]
                      int8_kernel_for  [src/gpu/mod.rs]
                  Gpu.multiply  [src/gpu/mod.rs]  ...
                  Gpu.count_reads  [src/gpu/mod.rs]  ...
                  matrix_bytes  [src/gpu/mod.rs]
                  checked_columns  [src/gpu/mod.rs]
                  Gpu.launch_int8_pair  [src/gpu/mod.rs]
                    launch_blocks  [src/gpu/mod.rs]
                Gpu.multiply  [src/gpu/mod.rs]  ...
                GpuModel.finish_mix  [src/gpu/model.rs]
                  Gpu.multiply  [src/gpu/mod.rs]  ...
              GpuModel.save_tap  [src/gpu/model.rs]
                GpuModel.column  [src/gpu/model.rs]  ...
                Gpu.view_of  [src/gpu/mod.rs]
                GpuModel.copy_back  [src/gpu/model.rs]
                Gpu.mark  [src/gpu/mod.rs]  ...
              GpuModel.block_output  [src/gpu/model.rs]
                GpuModel.layer_kind  [src/gpu/model.rs]
                GpuModel.delta_net_pooled  [src/gpu/model.rs]
                  GpuModel.delta_logs  [src/gpu/model.rs]
                    GpuModel.delta_channels  [src/gpu/model.rs]
                    GpuModel.delta_heads_len  [src/gpu/model.rs]
                    Gpu.view_of  [src/gpu/mod.rs]
                  GpuModel.quantized_input  [src/gpu/model.rs]  ...
                  Gpu.multiply_read  [src/gpu/dense.rs]
                    Gpu.is_dense  [src/gpu/dense.rs]  ...
                    Gpu.multiply_dense  [src/gpu/dense.rs]
                      Gpu.matrix  [src/gpu/mod.rs]
                      checked_dense  [src/gpu/dense.rs]  ...
                      checked_columns  [src/gpu/mod.rs]
                      checked_quantized  [src/gpu/dense.rs]  ...
                      Gpu.count_reads  [src/gpu/mod.rs]  ...
                      matrix_bytes  [src/gpu/mod.rs]
                      int8_parts  [src/gpu/dense.rs]
                      launch_blocks  [src/gpu/mod.rs]
                    Gpu.multiply  [src/gpu/mod.rs]  ...
                  delta_name  [src/gpu/model.rs]
                    layer_prefix  [src/gpu/model.rs]
                  Gpu.mark  [src/gpu/mod.rs]  ...
                  GpuModel.delta_conv_pooled  [src/gpu/model.rs]
                    delta_name  [src/gpu/model.rs]  ...
                    GpuModel.delta_channels  [src/gpu/model.rs]
                    Gpu.mark  [src/gpu/mod.rs]  ...
                  Gpu.view_of  [src/gpu/mod.rs]
                  Gpu.multiply_read_pair  [src/gpu/dense.rs]
                    Gpu.is_dense  [src/gpu/dense.rs]  ...
                    Gpu.multiply_dense_pair  [src/gpu/dense.rs]  ...
                    Gpu.multiply_read  [src/gpu/dense.rs]  ...
                  GpuModel.delta_step_pooled  [src/gpu/model.rs]
                    Gpu.count_reads  [src/gpu/mod.rs]  ...
                    launch_blocks  [src/gpu/mod.rs]
                    Gpu.mark  [src/gpu/mod.rs]  ...
                  GpuModel.delta_gated_norm  [src/gpu/model.rs]
                    delta_name  [src/gpu/model.rs]  ...
                GpuModel.delta_net  [src/gpu/model.rs]
                  GpuModel.quantized_input  [src/gpu/model.rs]  ...
                  Gpu.multiply_read  [src/gpu/dense.rs]  ...
                  delta_name  [src/gpu/model.rs]  ...
                  Gpu.mark  [src/gpu/mod.rs]  ...
                  GpuModel.delta_conv  [src/gpu/model.rs]
                    delta_name  [src/gpu/model.rs]  ...
                    GpuModel.column  [src/gpu/model.rs]  ...
                    GpuModel.copy_back  [src/gpu/model.rs]
                    Gpu.mark  [src/gpu/mod.rs]  ...
                  Gpu.multiply_read_pair  [src/gpu/dense.rs]  ...
                  GpuModel.delta_step  [src/gpu/model.rs]
                    delta_name  [src/gpu/model.rs]  ...
                    Gpu.count_reads  [src/gpu/mod.rs]  ...
                    GpuModel.column  [src/gpu/model.rs]  ...
                    launch_blocks  [src/gpu/mod.rs]
                    Gpu.mark  [src/gpu/mod.rs]  ...
                    GpuModel.copy_back  [src/gpu/model.rs]
                  GpuModel.delta_gated_norm  [src/gpu/model.rs]  ...
                GpuModel.attention  [src/gpu/model.rs]
                  GpuModel.quantized_input  [src/gpu/model.rs]  ...
                  Gpu.multiply_read  [src/gpu/dense.rs]  ...
                  attention_name  [src/gpu/model.rs]
                    layer_prefix  [src/gpu/model.rs]
                  GpuModel.split_query_gate  [src/gpu/model.rs]
                  GpuModel.rms_norm  [src/gpu/model.rs]  ...
                  Gpu.multiply_read_pair  [src/gpu/dense.rs]  ...
                  Gpu.mark  [src/gpu/mod.rs]  ...
                  GpuModel.attention_columns  [src/gpu/model.rs]
                    GpuModel.rotary_columns  [src/gpu/model.rs]
                    GpuModel.kv_append_columns  [src/gpu/model.rs]
                    GpuModel.attend_columns  [src/gpu/model.rs]
                      launch_blocks  [src/gpu/mod.rs]
                      key_value_width  [src/gpu/model.rs]
                  GpuModel.attention_column  [src/gpu/model.rs]
                    GpuModel.column  [src/gpu/model.rs]  ...
                    GpuModel.rotary  [src/gpu/model.rs]
                      GpuModel.rotary_with  [src/gpu/model.rs]
                        GpuModel.rotary  [src/gpu/model.rs]  ...
                    GpuModel.kv_append  [src/gpu/model.rs]
                    GpuModel.attend  [src/gpu/model.rs]
                      GpuModel.attend_with  [src/gpu/model.rs]
                        GpuModel.attend  [src/gpu/model.rs]  ...
                        launch_blocks  [src/gpu/mod.rs]
                      key_value_width  [src/gpu/model.rs]
                  GpuModel.mul_sigmoid  [src/gpu/model.rs]
              layer_prefix  [src/gpu/model.rs]
              GpuModel.inject_norm  [src/gpu/model.rs]
                launch_blocks  [src/gpu/mod.rs]
              GpuModel.inject  [src/gpu/model.rs]
              GpuModel.moe  [src/gpu/model.rs]
                GpuModel.quantized_input  [src/gpu/model.rs]  ...
                Gpu.multiply_read  [src/gpu/dense.rs]  ...
                mlp_name  [src/gpu/model.rs]  ...
                GpuModel.tensor  [src/gpu/model.rs]  ...
                Gpu.mark  [src/gpu/mod.rs]  ...
                GpuModel.moe_batched  [src/gpu/model.rs]
                  mlp_name  [src/gpu/model.rs]  ...
                  GpuModel.shared_expert  [src/gpu/model.rs]
                    GpuModel.quantized_input  [src/gpu/model.rs]  ...
                    Gpu.multiply_read_pair  [src/gpu/dense.rs]  ...
                    mlp_name  [src/gpu/model.rs]  ...
                    GpuModel.swiglu  [src/gpu/model.rs]
                    Gpu.multiply_read  [src/gpu/dense.rs]  ...
                  Gpu.mark  [src/gpu/mod.rs]  ...
                  Gpu.host_fits  [src/gpu/mod.rs]
                  Gpu.choose_experts_split  [src/gpu/mod.rs]
                    Gpu.expert_layer  [src/gpu/mod.rs]
                    box_words  [src/gpu/mod.rs]
                      box_output  [src/gpu/mod.rs]
                    HostExperts.start  [src/gpu/host_experts.rs]
                      vnni_available  [src/cpu/expert_int8.rs]
                      serve  [src/gpu/host_experts.rs]  (new thread)
                        host_threads  [src/gpu/host_experts.rs]
                        flag  [src/gpu/host_experts.rs]
                          ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
                        answer  [src/gpu/host_experts.rs]
                          pinned_jobs  [src/gpu/host_experts.rs]
                            read_word  [src/gpu/host_experts.rs]
                              ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
                          read_word  [src/gpu/host_experts.rs]  ...
                          run_job  [src/gpu/host_experts.rs]
                            read_word  [src/gpu/host_experts.rs]  ...
                            expert_forward  [src/cpu/expert_int8.rs]
                              vnni_available  [src/cpu/expert_int8.rs]
                              from_fp4  [src/formats.rs]
                              from_fp8  [src/formats.rs]
                              dot_row  [src/cpu/expert_int8.rs]
                              silu  [src/cpu/math.rs]
                                sigmoid  [src/cpu/math.rs]
                              quantize  [src/cpu/expert_int8.rs]
                                quantize_value  [src/cpu/expert_int8.rs]
                            quantize  [src/cpu/expert_int8.rs]  ...
                          write_word  [src/gpu/host_experts.rs]
                            ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
                          box_output  [src/gpu/mod.rs]
                    HostExperts.register  [src/gpu/host_experts.rs]  (guess)
                    layer_number  [src/gpu/mod.rs]
                      ExpertUse.parse  [src/gpu/expert_use.rs]  (guess)
                    Gpu.pick  [src/gpu/mod.rs]
                      Gpu.expert_layer  [src/gpu/mod.rs]
                      round_columns  [src/gpu/mod.rs]
                      launch_blocks  [src/gpu/mod.rs]
                    Gpu.pinned_view  [src/gpu/mod.rs]
                    HostExperts.mailbox  [src/gpu/host_experts.rs]  (guess)
                    launch_blocks  [src/gpu/mod.rs]
                  Gpu.choose_experts  [src/gpu/mod.rs]
                    Gpu.pick  [src/gpu/mod.rs]  ...
                  tiles_fit  [src/gpu/tiles.rs]
                  Gpu.multiply_expert_tiles  [src/gpu/tiles.rs]
                    tiles_fit  [src/gpu/tiles.rs]
                    round_columns  [src/gpu/mod.rs]
                    Gpu.gate_up_tiles  [src/gpu/tiles.rs]
                      Gpu.expert_layer  [src/gpu/mod.rs]
                      Gpu.pinned_view  [src/gpu/mod.rs]
                      launch_blocks  [src/gpu/mod.rs]
                    Gpu.down_tiles  [src/gpu/tiles.rs]
                      Gpu.expert_layer  [src/gpu/mod.rs]
                      Gpu.pinned_view  [src/gpu/mod.rs]
                      launch_blocks  [src/gpu/mod.rs]
                  Gpu.multiply_experts  [src/gpu/mod.rs]
                    Gpu.expert_layer  [src/gpu/mod.rs]
                    round_columns  [src/gpu/mod.rs]
                    Gpu.pinned_view  [src/gpu/mod.rs]
                    launch_blocks  [src/gpu/mod.rs]
                  Gpu.merge_host_experts  [src/gpu/mod.rs]
                    Gpu.pinned_view  [src/gpu/mod.rs]
                    HostExperts.mailbox  [src/gpu/host_experts.rs]  (guess)
                    launch_blocks  [src/gpu/mod.rs]
                    box_output  [src/gpu/mod.rs]
                  Gpu.combine_experts  [src/gpu/mod.rs]
                GpuModel.read_router  [src/gpu/model.rs]
                pick_experts  [src/gpu/mod.rs]
                  ranks_of  [src/gpu/mod.rs]
                    rank_in_column  [src/gpu/mod.rs]
                      Timer.take  [src/gpu/timer.rs]  (guess)
                  count_picks  [src/gpu/mod.rs]
                  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
                  flags_below  [src/gpu/mod.rs]
                GpuModel.moe_one_by_one  [src/gpu/model.rs]
                  GpuModel.routed_expert  [src/gpu/model.rs]
                    GpuModel.expert_multiply  [src/gpu/model.rs]
                      GpuModel.tensor  [src/gpu/model.rs]  ...
                      WeightSet.bytes  [src/weights.rs]
                      Gpu.multiply_bf16_expert  [src/gpu/mod.rs]
                    mlp_name  [src/gpu/model.rs]  ...
                    GpuModel.swiglu  [src/gpu/model.rs]
                  GpuModel.add_scaled  [src/gpu/model.rs]
                  GpuModel.shared_expert  [src/gpu/model.rs]  ...
                  GpuModel.add_sigmoid_scaled  [src/gpu/model.rs]
          Gpu.end_capture  [src/gpu/mod.rs]
            Gpu.take_marks  [src/gpu/mod.rs]
              Timer.take_plan  [src/gpu/timer.rs]  (guess)
        GpuModel.capture_tail  [src/gpu/model.rs]
          Gpu.begin_capture  [src/gpu/mod.rs]  ...
          GpuModel.upload_ple_rows  [src/gpu/model.rs]
            GpuModel.upload  [src/gpu/model.rs]
          GpuModel.run_layers  [src/gpu/model.rs]  ...
          GpuModel.run_after_layers  [src/gpu/model.rs]
            GpuModel.run_dflash_fill  [src/gpu/model.rs]
              GpuModel.fill_context  [src/gpu/model.rs]
                GpuModel.quantized_input  [src/gpu/model.rs]  ...
                Gpu.multiply_read  [src/gpu/dense.rs]  ...
                GpuModel.rms_norm_with  [src/gpu/model.rs]  ...
              GpuModel.quantized_input  [src/gpu/model.rs]  ...
              Gpu.multiply_read  [src/gpu/dense.rs]  ...
              dflash_layer_name  [src/gpu/model.rs]
              GpuModel.rms_norm_with  [src/gpu/model.rs]  ...
              GpuModel.rotary_columns  [src/gpu/model.rs]
              GpuModel.kv_append_columns  [src/gpu/model.rs]
              GpuModel.column  [src/gpu/model.rs]  ...
              GpuModel.rotary_with  [src/gpu/model.rs]  ...
              GpuModel.kv_append  [src/gpu/model.rs]
              Gpu.mark  [src/gpu/mod.rs]  ...
            GpuModel.run_check  [src/gpu/model.rs]
              GpuModel.copy_back  [src/gpu/model.rs]
              GpuModel.mix  [src/gpu/model.rs]
                GpuModel.read_normed  [src/gpu/model.rs]  ...
                GpuModel.quantized_input  [src/gpu/model.rs]  ...
                Gpu.multiply_read  [src/gpu/dense.rs]  ...
                GpuModel.finish_mix  [src/gpu/model.rs]  ...
              GpuModel.lm_head  [src/gpu/model.rs]
                GpuModel.quantized_input  [src/gpu/model.rs]  ...
                Gpu.multiply_read  [src/gpu/dense.rs]  ...
              Gpu.mark  [src/gpu/mod.rs]  ...
            GpuModel.gather_hidden  [src/gpu/model.rs]
              GpuModel.streams_len  [src/gpu/model.rs]
              GpuModel.column  [src/gpu/model.rs]  ...
              GpuModel.copy_back  [src/gpu/model.rs]
              Gpu.view_of  [src/gpu/mod.rs]
            GpuModel.column  [src/gpu/model.rs]  ...
            GpuModel.copy_back  [src/gpu/model.rs]
            GpuModel.run_mtp  [src/gpu/model.rs]
              GpuModel.upload  [src/gpu/model.rs]
              GpuModel.fuse  [src/gpu/model.rs]
                GpuModel.rms_norm  [src/gpu/model.rs]  ...
                GpuModel.streams_len  [src/gpu/model.rs]
                GpuModel.column  [src/gpu/model.rs]  ...
                GpuModel.quantized_input  [src/gpu/model.rs]  ...
                Gpu.multiply_read  [src/gpu/dense.rs]  ...
                GpuModel.add  [src/gpu/model.rs]
              GpuModel.run_layer  [src/gpu/model.rs]  ...
          Gpu.end_capture  [src/gpu/mod.rs]  ...
        Gpu.launch_graph  [src/gpu/mod.rs]
          Gpu.launch  [src/gpu/mod.rs]
          Gpu.with_timer  [src/gpu/mod.rs]
          Timer.collect  [src/gpu/timer.rs]  (guess)
        GpuModel.stage_ple_rows  [src/gpu/model.rs]
          Gpu.host_time  [src/gpu/mod.rs]  ...
          GpuModel.stage_rows_at_once  [src/gpu/model.rs]
            ple_rows_of_round  [src/cpu/ngram.rs]
              read_hashing  [src/cpu/ngram.rs]
                i64_values  [src/cpu/ngram.rs]
                  WeightSet.bytes  [src/weights.rs]
                ple_name  [src/cpu/ngram.rs]
              row_ids  [src/cpu/ngram.rs]
                mixed_hash  [src/cpu/ngram.rs]
              shifted_ids  [src/cpu/ngram.rs]
                shifted_token  [src/cpu/ngram.rs]
              io_pool  [src/cpu/ngram.rs]
              ngram_row  [src/cpu/ngram.rs]
                WeightSet.tensor  [src/weights.rs]
                shard_name  [src/cpu/ngram.rs]
                  ple_name  [src/cpu/ngram.rs]
                WeightSet.bytes  [src/weights.rs]
                Dtype.size  [src/weights.rs]  (guess)
                bf16_bytes_to_f32  [src/formats.rs]  ...
                f32_at  [src/cpu/ngram.rs]
                  Dtype.size  [src/weights.rs]  (guess)
                from_fp8  [src/formats.rs]
              row_index  [src/cpu/ngram.rs]
          GpuModel.stage_rows_per_token  [src/gpu/model.rs]
            ple_embeddings  [src/cpu/ngram.rs]
              ngram_embeddings  [src/cpu/ngram.rs]
                read_hashing  [src/cpu/ngram.rs]  ...
                row_ids  [src/cpu/ngram.rs]  ...
                shifted_ids  [src/cpu/ngram.rs]  ...
                ngram_row  [src/cpu/ngram.rs]  ...
                row_index  [src/cpu/ngram.rs]
      GpuModel.feed_whole  [src/gpu/model.rs]
        GpuModel.stage_ple_rows  [src/gpu/model.rs]  ...
        Gpu.host_time  [src/gpu/mod.rs]  ...
        GpuModel.capture_round  [src/gpu/model.rs]
          Gpu.begin_capture  [src/gpu/mod.rs]  ...
          GpuModel.upload_inputs  [src/gpu/model.rs]
            GpuModel.upload_head  [src/gpu/model.rs]  ...
            GpuModel.upload_ple_rows  [src/gpu/model.rs]  ...
          GpuModel.run_round  [src/gpu/model.rs]
            GpuModel.run_layers  [src/gpu/model.rs]  ...
            GpuModel.run_after_layers  [src/gpu/model.rs]  ...
          Gpu.end_capture  [src/gpu/mod.rs]  ...
        Gpu.launch_graph  [src/gpu/mod.rs]  ...
        GpuModel.upload_inputs  [src/gpu/model.rs]  ...
        GpuModel.run_round  [src/gpu/model.rs]  ...
      GpuModel.finish_round  [src/gpu/model.rs]
        Gpu.check_host_experts  [src/gpu/mod.rs]
          HostExperts.check  [src/gpu/host_experts.rs]  (guess)
        Steps.swaps_on  [src/gpu/model.rs]
        Gpu.swap_round  [src/gpu/swaps.rs]
          land  [src/gpu/swaps.rs]
          Gpu.read_counts  [src/gpu/mod.rs]
            Timer.collect  [src/gpu/timer.rs]  (guess)
            Gpu.count_tables  [src/gpu/mod.rs]
              layer_number  [src/gpu/mod.rs]  ...
          Swaps.take_picks  [src/gpu/swaps.rs]
          Usage.add_round  [src/gpu/swaps.rs]
          Gpu.start_swaps  [src/gpu/swaps.rs]
            Usage.choose  [src/gpu/swaps.rs]
              layer_swaps  [src/gpu/swaps.rs]
                Timer.take  [src/gpu/timer.rs]  (guess)
              Timer.take  [src/gpu/timer.rs]  (guess)
            Gpu.start_move  [src/gpu/swaps.rs]
              Gpu.expert_layer  [src/gpu/mod.rs]
              slot_of  [src/gpu/swaps.rs]
              copy_out_of_vram  [src/gpu/swaps.rs]
                ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
              copy_into_vram  [src/gpu/swaps.rs]
                ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
          Gpu.write_homes  [src/gpu/swaps.rs]
            Gpu.expert_layer  [src/gpu/mod.rs]
    Gpu.host_time  [src/gpu/mod.rs]  ...
    GpuModel.check_rows  [src/gpu/model.rs]

GpuModel.draft_eager  [src/gpu/model.rs]
  GpuModel.draft_with  [src/gpu/model.rs]
    GpuModel.has_drafter  [src/gpu/model.rs]
    GpuModel.stage_draft  [src/gpu/model.rs]
      GpuModel.streams_len  [src/gpu/model.rs]
      embedding_streams  [src/cpu/model.rs]
        bf16_weight  [src/cpu/math.rs]
          WeightSet.tensor  [src/weights.rs]
          Dtype.name  [src/weights.rs]
          WeightSet.bytes  [src/weights.rs]
        bf16_bytes_to_f32  [src/formats.rs]
          from_bf16  [src/formats.rs]
    Gpu.host_time  [src/gpu/mod.rs]
      Gpu.timer_on  [src/gpu/mod.rs]
      Gpu.with_timer  [src/gpu/mod.rs]
      Timer.add_host  [src/gpu/timer.rs]  (guess)
    GpuModel.capture_draft  [src/gpu/model.rs]
      Gpu.begin_capture  [src/gpu/mod.rs]
        Timer.clear_plan  [src/gpu/timer.rs]
        Gpu.with_timer  [src/gpu/mod.rs]
        Gpu.mark  [src/gpu/mod.rs]
          Gpu.timer_on  [src/gpu/mod.rs]
          Gpu.is_capturing  [src/gpu/mod.rs]
          Gpu.with_timer  [src/gpu/mod.rs]
          Timer.mark  [src/gpu/timer.rs]  (guess)
      GpuModel.run_draft  [src/gpu/model.rs]
        GpuModel.upload_fuse_embedding  [src/gpu/model.rs]
          GpuModel.upload  [src/gpu/model.rs]
        GpuModel.gather_hidden  [src/gpu/model.rs]
          GpuModel.streams_len  [src/gpu/model.rs]
          GpuModel.column  [src/gpu/model.rs]
            Gpu.view_of  [src/gpu/mod.rs]
          GpuModel.copy_back  [src/gpu/model.rs]
          Gpu.view_of  [src/gpu/mod.rs]
        GpuModel.run_mtp  [src/gpu/model.rs]
          GpuModel.upload  [src/gpu/model.rs]
          GpuModel.fuse  [src/gpu/model.rs]
            GpuModel.rms_norm  [src/gpu/model.rs]
              GpuModel.rms_norm_with  [src/gpu/model.rs]
                launch_blocks  [src/gpu/mod.rs]
            GpuModel.streams_len  [src/gpu/model.rs]
            GpuModel.column  [src/gpu/model.rs]  ...
            GpuModel.quantized_input  [src/gpu/model.rs]
              Gpu.quantize  [src/gpu/dense.rs]
                checked_quantized  [src/gpu/dense.rs]
                  quantized_words  [src/gpu/dense.rs]
                launch_blocks  [src/gpu/mod.rs]
            Gpu.multiply_read  [src/gpu/dense.rs]
              Gpu.is_dense  [src/gpu/dense.rs]
                is_dense_matrix  [src/gpu/dense.rs]
                Gpu.matrix  [src/gpu/mod.rs]
              Gpu.multiply_dense  [src/gpu/dense.rs]
                Gpu.matrix  [src/gpu/mod.rs]
                checked_dense  [src/gpu/dense.rs]
                  is_dense_matrix  [src/gpu/dense.rs]
                checked_columns  [src/gpu/mod.rs]
                checked_quantized  [src/gpu/dense.rs]  ...
                Gpu.count_reads  [src/gpu/mod.rs]
                  Gpu.timer_on  [src/gpu/mod.rs]
                  Gpu.is_capturing  [src/gpu/mod.rs]
                  Gpu.with_timer  [src/gpu/mod.rs]
                  Timer.count_reads  [src/gpu/timer.rs]  (guess)
                matrix_bytes  [src/gpu/mod.rs]
                int8_parts  [src/gpu/dense.rs]
                launch_blocks  [src/gpu/mod.rs]
              Gpu.multiply  [src/gpu/mod.rs]
                Gpu.matrix  [src/gpu/mod.rs]
                Gpu.count_reads  [src/gpu/mod.rs]  ...
                matrix_bytes  [src/gpu/mod.rs]
                checked_columns  [src/gpu/mod.rs]
                Gpu.launch_bf16  [src/gpu/mod.rs]
                  launch_blocks  [src/gpu/mod.rs]
                bf16_kernel_for  [src/gpu/mod.rs]
                Gpu.launch_int8  [src/gpu/mod.rs]
                  launch_blocks  [src/gpu/mod.rs]
                int8_kernel_for  [src/gpu/mod.rs]
                Gpu.launch_int8_matmul  [src/gpu/mod.rs]
                  launch_blocks  [src/gpu/mod.rs]
            GpuModel.add  [src/gpu/model.rs]
          GpuModel.run_layer  [src/gpu/model.rs]
            GpuModel.next_read_norm  [src/gpu/model.rs]
              layer_prefix  [src/gpu/model.rs]
            GpuModel.ple  [src/gpu/model.rs]
              GpuModel.ple_gated  [src/gpu/model.rs]
                Gpu.multiply  [src/gpu/mod.rs]  ...
                ple_name  [src/cpu/ngram.rs]
                GpuModel.rms_norm  [src/gpu/model.rs]  ...
              GpuModel.ple_conv  [src/gpu/model.rs]
                GpuModel.rms_norm  [src/gpu/model.rs]  ...
                ple_name  [src/cpu/ngram.rs]
                GpuModel.column  [src/gpu/model.rs]  ...
                GpuModel.copy_back  [src/gpu/model.rs]
              GpuModel.add  [src/gpu/model.rs]
            GpuModel.copy_back  [src/gpu/model.rs]
            Gpu.mark  [src/gpu/mod.rs]  ...
            GpuModel.hyper_mix  [src/gpu/model.rs]
              layer_prefix  [src/gpu/model.rs]
              GpuModel.read_normed  [src/gpu/model.rs]
                GpuModel.rms_norm  [src/gpu/model.rs]  ...
              GpuModel.quantized_input  [src/gpu/model.rs]  ...
              Gpu.is_dense  [src/gpu/dense.rs]  ...
              Gpu.multiply_dense_pair  [src/gpu/dense.rs]
                Gpu.matrix  [src/gpu/mod.rs]
                checked_dense  [src/gpu/dense.rs]  ...
                checked_columns  [src/gpu/mod.rs]
                checked_quantized  [src/gpu/dense.rs]  ...
                Gpu.count_reads  [src/gpu/mod.rs]  ...
                matrix_bytes  [src/gpu/mod.rs]
                int8_parts  [src/gpu/dense.rs]
                launch_blocks  [src/gpu/mod.rs]
              Gpu.multiply_pair  [src/gpu/mod.rs]
                Gpu.matrix  [src/gpu/mod.rs]
                pairs_in_one_launch  [src/gpu/mod.rs]
                  is_block_int8  [src/gpu/mod.rs]
                    int8_kernel_for  [src/gpu/mod.rs]
                Gpu.multiply  [src/gpu/mod.rs]  ...
                Gpu.count_reads  [src/gpu/mod.rs]  ...
                matrix_bytes  [src/gpu/mod.rs]
                checked_columns  [src/gpu/mod.rs]
                Gpu.launch_int8_pair  [src/gpu/mod.rs]
                  launch_blocks  [src/gpu/mod.rs]
              Gpu.multiply  [src/gpu/mod.rs]  ...
              GpuModel.finish_mix  [src/gpu/model.rs]
                Gpu.multiply  [src/gpu/mod.rs]  ...
            GpuModel.save_tap  [src/gpu/model.rs]
              GpuModel.column  [src/gpu/model.rs]  ...
              Gpu.view_of  [src/gpu/mod.rs]
              GpuModel.copy_back  [src/gpu/model.rs]
              Gpu.mark  [src/gpu/mod.rs]  ...
            GpuModel.block_output  [src/gpu/model.rs]
              GpuModel.layer_kind  [src/gpu/model.rs]
              GpuModel.delta_net_pooled  [src/gpu/model.rs]
                GpuModel.delta_logs  [src/gpu/model.rs]
                  GpuModel.delta_channels  [src/gpu/model.rs]
                  GpuModel.delta_heads_len  [src/gpu/model.rs]
                  Gpu.view_of  [src/gpu/mod.rs]
                GpuModel.quantized_input  [src/gpu/model.rs]  ...
                Gpu.multiply_read  [src/gpu/dense.rs]  ...
                delta_name  [src/gpu/model.rs]
                  layer_prefix  [src/gpu/model.rs]
                Gpu.mark  [src/gpu/mod.rs]  ...
                GpuModel.delta_conv_pooled  [src/gpu/model.rs]
                  delta_name  [src/gpu/model.rs]  ...
                  GpuModel.delta_channels  [src/gpu/model.rs]
                  Gpu.mark  [src/gpu/mod.rs]  ...
                Gpu.view_of  [src/gpu/mod.rs]
                Gpu.multiply_read_pair  [src/gpu/dense.rs]
                  Gpu.is_dense  [src/gpu/dense.rs]  ...
                  Gpu.multiply_dense_pair  [src/gpu/dense.rs]  ...
                  Gpu.multiply_read  [src/gpu/dense.rs]  ...
                GpuModel.delta_step_pooled  [src/gpu/model.rs]
                  Gpu.count_reads  [src/gpu/mod.rs]  ...
                  launch_blocks  [src/gpu/mod.rs]
                  Gpu.mark  [src/gpu/mod.rs]  ...
                GpuModel.delta_gated_norm  [src/gpu/model.rs]
                  delta_name  [src/gpu/model.rs]  ...
              GpuModel.delta_net  [src/gpu/model.rs]
                GpuModel.quantized_input  [src/gpu/model.rs]  ...
                Gpu.multiply_read  [src/gpu/dense.rs]  ...
                delta_name  [src/gpu/model.rs]  ...
                Gpu.mark  [src/gpu/mod.rs]  ...
                GpuModel.delta_conv  [src/gpu/model.rs]
                  delta_name  [src/gpu/model.rs]  ...
                  GpuModel.column  [src/gpu/model.rs]  ...
                  GpuModel.copy_back  [src/gpu/model.rs]
                  Gpu.mark  [src/gpu/mod.rs]  ...
                Gpu.multiply_read_pair  [src/gpu/dense.rs]  ...
                GpuModel.delta_step  [src/gpu/model.rs]
                  delta_name  [src/gpu/model.rs]  ...
                  Gpu.count_reads  [src/gpu/mod.rs]  ...
                  GpuModel.column  [src/gpu/model.rs]  ...
                  launch_blocks  [src/gpu/mod.rs]
                  Gpu.mark  [src/gpu/mod.rs]  ...
                  GpuModel.copy_back  [src/gpu/model.rs]
                GpuModel.delta_gated_norm  [src/gpu/model.rs]  ...
              GpuModel.attention  [src/gpu/model.rs]
                GpuModel.quantized_input  [src/gpu/model.rs]  ...
                Gpu.multiply_read  [src/gpu/dense.rs]  ...
                attention_name  [src/gpu/model.rs]
                  layer_prefix  [src/gpu/model.rs]
                GpuModel.split_query_gate  [src/gpu/model.rs]
                GpuModel.rms_norm  [src/gpu/model.rs]  ...
                Gpu.multiply_read_pair  [src/gpu/dense.rs]  ...
                Gpu.mark  [src/gpu/mod.rs]  ...
                GpuModel.attention_columns  [src/gpu/model.rs]
                  GpuModel.rotary_columns  [src/gpu/model.rs]
                  GpuModel.kv_append_columns  [src/gpu/model.rs]
                  GpuModel.attend_columns  [src/gpu/model.rs]
                    launch_blocks  [src/gpu/mod.rs]
                    key_value_width  [src/gpu/model.rs]
                GpuModel.attention_column  [src/gpu/model.rs]
                  GpuModel.column  [src/gpu/model.rs]  ...
                  GpuModel.rotary  [src/gpu/model.rs]
                    GpuModel.rotary_with  [src/gpu/model.rs]
                      GpuModel.rotary  [src/gpu/model.rs]  ...
                  GpuModel.kv_append  [src/gpu/model.rs]
                  GpuModel.attend  [src/gpu/model.rs]
                    GpuModel.attend_with  [src/gpu/model.rs]
                      GpuModel.attend  [src/gpu/model.rs]  ...
                      launch_blocks  [src/gpu/mod.rs]
                    key_value_width  [src/gpu/model.rs]
                GpuModel.mul_sigmoid  [src/gpu/model.rs]
            layer_prefix  [src/gpu/model.rs]
            GpuModel.inject_norm  [src/gpu/model.rs]
              launch_blocks  [src/gpu/mod.rs]
            GpuModel.inject  [src/gpu/model.rs]
            GpuModel.moe  [src/gpu/model.rs]
              GpuModel.quantized_input  [src/gpu/model.rs]  ...
              Gpu.multiply_read  [src/gpu/dense.rs]  ...
              mlp_name  [src/gpu/model.rs]
                layer_prefix  [src/gpu/model.rs]
              GpuModel.tensor  [src/gpu/model.rs]
                WeightSet.tensor  [src/weights.rs]
              Gpu.mark  [src/gpu/mod.rs]  ...
              GpuModel.moe_batched  [src/gpu/model.rs]
                mlp_name  [src/gpu/model.rs]  ...
                GpuModel.shared_expert  [src/gpu/model.rs]
                  GpuModel.quantized_input  [src/gpu/model.rs]  ...
                  Gpu.multiply_read_pair  [src/gpu/dense.rs]  ...
                  mlp_name  [src/gpu/model.rs]  ...
                  GpuModel.swiglu  [src/gpu/model.rs]
                  Gpu.multiply_read  [src/gpu/dense.rs]  ...
                Gpu.mark  [src/gpu/mod.rs]  ...
                Gpu.host_fits  [src/gpu/mod.rs]
                Gpu.choose_experts_split  [src/gpu/mod.rs]
                  Gpu.expert_layer  [src/gpu/mod.rs]
                  box_words  [src/gpu/mod.rs]
                    box_output  [src/gpu/mod.rs]
                  HostExperts.start  [src/gpu/host_experts.rs]
                    vnni_available  [src/cpu/expert_int8.rs]
                    serve  [src/gpu/host_experts.rs]  (new thread)
                      host_threads  [src/gpu/host_experts.rs]
                      flag  [src/gpu/host_experts.rs]
                        ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
                      answer  [src/gpu/host_experts.rs]
                        pinned_jobs  [src/gpu/host_experts.rs]
                          read_word  [src/gpu/host_experts.rs]
                            ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
                        read_word  [src/gpu/host_experts.rs]  ...
                        run_job  [src/gpu/host_experts.rs]
                          read_word  [src/gpu/host_experts.rs]  ...
                          expert_forward  [src/cpu/expert_int8.rs]
                            vnni_available  [src/cpu/expert_int8.rs]
                            from_fp4  [src/formats.rs]
                            from_fp8  [src/formats.rs]
                            dot_row  [src/cpu/expert_int8.rs]
                            silu  [src/cpu/math.rs]
                              sigmoid  [src/cpu/math.rs]
                            quantize  [src/cpu/expert_int8.rs]
                              quantize_value  [src/cpu/expert_int8.rs]
                          quantize  [src/cpu/expert_int8.rs]  ...
                        write_word  [src/gpu/host_experts.rs]
                          ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
                        box_output  [src/gpu/mod.rs]
                  HostExperts.register  [src/gpu/host_experts.rs]  (guess)
                  layer_number  [src/gpu/mod.rs]
                    ExpertUse.parse  [src/gpu/expert_use.rs]  (guess)
                  Gpu.pick  [src/gpu/mod.rs]
                    Gpu.expert_layer  [src/gpu/mod.rs]
                    round_columns  [src/gpu/mod.rs]
                    launch_blocks  [src/gpu/mod.rs]
                  Gpu.pinned_view  [src/gpu/mod.rs]
                  HostExperts.mailbox  [src/gpu/host_experts.rs]  (guess)
                  launch_blocks  [src/gpu/mod.rs]
                Gpu.choose_experts  [src/gpu/mod.rs]
                  Gpu.pick  [src/gpu/mod.rs]  ...
                tiles_fit  [src/gpu/tiles.rs]
                Gpu.multiply_expert_tiles  [src/gpu/tiles.rs]
                  tiles_fit  [src/gpu/tiles.rs]
                  round_columns  [src/gpu/mod.rs]
                  Gpu.gate_up_tiles  [src/gpu/tiles.rs]
                    Gpu.expert_layer  [src/gpu/mod.rs]
                    Gpu.pinned_view  [src/gpu/mod.rs]
                    launch_blocks  [src/gpu/mod.rs]
                  Gpu.down_tiles  [src/gpu/tiles.rs]
                    Gpu.expert_layer  [src/gpu/mod.rs]
                    Gpu.pinned_view  [src/gpu/mod.rs]
                    launch_blocks  [src/gpu/mod.rs]
                Gpu.multiply_experts  [src/gpu/mod.rs]
                  Gpu.expert_layer  [src/gpu/mod.rs]
                  round_columns  [src/gpu/mod.rs]
                  Gpu.pinned_view  [src/gpu/mod.rs]
                  launch_blocks  [src/gpu/mod.rs]
                Gpu.merge_host_experts  [src/gpu/mod.rs]
                  Gpu.pinned_view  [src/gpu/mod.rs]
                  HostExperts.mailbox  [src/gpu/host_experts.rs]  (guess)
                  launch_blocks  [src/gpu/mod.rs]
                  box_output  [src/gpu/mod.rs]
                Gpu.combine_experts  [src/gpu/mod.rs]
              GpuModel.read_router  [src/gpu/model.rs]
              pick_experts  [src/gpu/mod.rs]
                ranks_of  [src/gpu/mod.rs]
                  rank_in_column  [src/gpu/mod.rs]
                    Timer.take  [src/gpu/timer.rs]  (guess)
                count_picks  [src/gpu/mod.rs]
                ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
                flags_below  [src/gpu/mod.rs]
              GpuModel.moe_one_by_one  [src/gpu/model.rs]
                GpuModel.routed_expert  [src/gpu/model.rs]
                  GpuModel.expert_multiply  [src/gpu/model.rs]
                    GpuModel.tensor  [src/gpu/model.rs]  ...
                    WeightSet.bytes  [src/weights.rs]
                    Gpu.multiply_bf16_expert  [src/gpu/mod.rs]
                  mlp_name  [src/gpu/model.rs]  ...
                  GpuModel.swiglu  [src/gpu/model.rs]
                GpuModel.add_scaled  [src/gpu/model.rs]
                GpuModel.shared_expert  [src/gpu/model.rs]  ...
                GpuModel.add_sigmoid_scaled  [src/gpu/model.rs]
        GpuModel.mix  [src/gpu/model.rs]
          GpuModel.read_normed  [src/gpu/model.rs]  ...
          GpuModel.quantized_input  [src/gpu/model.rs]  ...
          Gpu.multiply_read  [src/gpu/dense.rs]  ...
          GpuModel.finish_mix  [src/gpu/model.rs]  ...
        GpuModel.lm_head  [src/gpu/model.rs]
          GpuModel.quantized_input  [src/gpu/model.rs]  ...
          Gpu.multiply_read  [src/gpu/dense.rs]  ...
      Gpu.end_capture  [src/gpu/mod.rs]
        Gpu.take_marks  [src/gpu/mod.rs]
          Timer.take_plan  [src/gpu/timer.rs]  (guess)
    Gpu.launch_graph  [src/gpu/mod.rs]
      Gpu.launch  [src/gpu/mod.rs]
      Gpu.with_timer  [src/gpu/mod.rs]
      Timer.collect  [src/gpu/timer.rs]  (guess)
    GpuModel.run_draft  [src/gpu/model.rs]  ...
    top_index  [src/cpu/check.rs]

GpuModel.draft_block_eager  [src/gpu/model.rs]
  GpuModel.draft_block_with  [src/gpu/model.rs]
    GpuModel.new_block  [src/gpu/model.rs]
      dflash_key_value_width  [src/gpu/model.rs]
      GpuModel.zeroed  [src/gpu/model.rs]
      Gpu.quantized  [src/gpu/dense.rs]
        quantized_words  [src/gpu/dense.rs]
    Gpu.host_time  [src/gpu/mod.rs]
      Gpu.timer_on  [src/gpu/mod.rs]
      Gpu.with_timer  [src/gpu/mod.rs]
      Timer.add_host  [src/gpu/timer.rs]  (guess)
    GpuModel.stage_block  [src/gpu/model.rs]
      embedding_streams  [src/cpu/model.rs]
        bf16_weight  [src/cpu/math.rs]
          WeightSet.tensor  [src/weights.rs]
          Dtype.name  [src/weights.rs]
          WeightSet.bytes  [src/weights.rs]
        bf16_bytes_to_f32  [src/formats.rs]
          from_bf16  [src/formats.rs]
    GpuModel.capture_block  [src/gpu/model.rs]
      Gpu.begin_capture  [src/gpu/mod.rs]
        Timer.clear_plan  [src/gpu/timer.rs]
        Gpu.with_timer  [src/gpu/mod.rs]
        Gpu.mark  [src/gpu/mod.rs]
          Gpu.timer_on  [src/gpu/mod.rs]
          Gpu.is_capturing  [src/gpu/mod.rs]
          Gpu.with_timer  [src/gpu/mod.rs]
          Timer.mark  [src/gpu/timer.rs]  (guess)
      GpuModel.run_block  [src/gpu/model.rs]
        GpuModel.upload  [src/gpu/model.rs]
        GpuModel.block_attention  [src/gpu/model.rs]
          dflash_layer_name  [src/gpu/model.rs]
          GpuModel.rms_norm_with  [src/gpu/model.rs]
            launch_blocks  [src/gpu/mod.rs]
          GpuModel.quantized_input  [src/gpu/model.rs]
            Gpu.quantize  [src/gpu/dense.rs]
              checked_quantized  [src/gpu/dense.rs]
                quantized_words  [src/gpu/dense.rs]
              launch_blocks  [src/gpu/mod.rs]
          Gpu.multiply_read  [src/gpu/dense.rs]
            Gpu.is_dense  [src/gpu/dense.rs]
              is_dense_matrix  [src/gpu/dense.rs]
              Gpu.matrix  [src/gpu/mod.rs]
            Gpu.multiply_dense  [src/gpu/dense.rs]
              Gpu.matrix  [src/gpu/mod.rs]
              checked_dense  [src/gpu/dense.rs]
                is_dense_matrix  [src/gpu/dense.rs]
              checked_columns  [src/gpu/mod.rs]
              checked_quantized  [src/gpu/dense.rs]  ...
              Gpu.count_reads  [src/gpu/mod.rs]
                Gpu.timer_on  [src/gpu/mod.rs]
                Gpu.is_capturing  [src/gpu/mod.rs]
                Gpu.with_timer  [src/gpu/mod.rs]
                Timer.count_reads  [src/gpu/timer.rs]  (guess)
              matrix_bytes  [src/gpu/mod.rs]
              int8_parts  [src/gpu/dense.rs]
              launch_blocks  [src/gpu/mod.rs]
            Gpu.multiply  [src/gpu/mod.rs]
              Gpu.matrix  [src/gpu/mod.rs]
              Gpu.count_reads  [src/gpu/mod.rs]  ...
              matrix_bytes  [src/gpu/mod.rs]
              checked_columns  [src/gpu/mod.rs]
              Gpu.launch_bf16  [src/gpu/mod.rs]
                launch_blocks  [src/gpu/mod.rs]
              bf16_kernel_for  [src/gpu/mod.rs]
              Gpu.launch_int8  [src/gpu/mod.rs]
                launch_blocks  [src/gpu/mod.rs]
              int8_kernel_for  [src/gpu/mod.rs]
              Gpu.launch_int8_matmul  [src/gpu/mod.rs]
                launch_blocks  [src/gpu/mod.rs]
          GpuModel.grouped_conv  [src/gpu/model.rs]
          GpuModel.block_column  [src/gpu/model.rs]
            GpuModel.column  [src/gpu/model.rs]
              Gpu.view_of  [src/gpu/mod.rs]
            GpuModel.rotary_with  [src/gpu/model.rs]
              GpuModel.rotary  [src/gpu/model.rs]
                GpuModel.rotary_with  [src/gpu/model.rs]  ...
            GpuModel.kv_append  [src/gpu/model.rs]
            GpuModel.attend_with  [src/gpu/model.rs]
              GpuModel.attend  [src/gpu/model.rs]
                GpuModel.attend_with  [src/gpu/model.rs]  ...
                key_value_width  [src/gpu/model.rs]
              launch_blocks  [src/gpu/mod.rs]
            dflash_key_value_width  [src/gpu/model.rs]
          GpuModel.add_scaled  [src/gpu/model.rs]
        GpuModel.block_mlp  [src/gpu/model.rs]
          dflash_layer_name  [src/gpu/model.rs]
          GpuModel.rms_norm_with  [src/gpu/model.rs]  ...
          GpuModel.quantized_input  [src/gpu/model.rs]  ...
          Gpu.multiply_read  [src/gpu/dense.rs]  ...
          GpuModel.grouped_conv  [src/gpu/model.rs]
          GpuModel.swiglu  [src/gpu/model.rs]
          GpuModel.add_scaled  [src/gpu/model.rs]
        Gpu.mark  [src/gpu/mod.rs]  ...
        GpuModel.rms_norm_with  [src/gpu/model.rs]  ...
        GpuModel.block_scores  [src/gpu/model.rs]
          Gpu.view_of  [src/gpu/mod.rs]
          GpuModel.quantized_input  [src/gpu/model.rs]  ...
          Gpu.multiply_read  [src/gpu/dense.rs]  ...
          Gpu.mark  [src/gpu/mod.rs]  ...
      Gpu.end_capture  [src/gpu/mod.rs]
        Gpu.take_marks  [src/gpu/mod.rs]
          Timer.take_plan  [src/gpu/timer.rs]  (guess)
    Gpu.launch_graph  [src/gpu/mod.rs]
      Gpu.launch  [src/gpu/mod.rs]
      Gpu.with_timer  [src/gpu/mod.rs]
      Timer.collect  [src/gpu/timer.rs]  (guess)
    GpuModel.run_block  [src/gpu/model.rs]  ...
    GpuModel.pick_block  [src/gpu/model.rs]
      Gpu.host_time  [src/gpu/mod.rs]  ...
      WeightSet.bytes  [src/weights.rs]
      select  [src/gpu/selector.rs]
        top_candidates  [src/gpu/selector.rs]
          ranking  [src/gpu/selector.rs]
        codebook_row  [src/gpu/selector.rs]
          bf16_bytes_to_f32  [src/formats.rs]  ...
        best_candidate  [src/gpu/selector.rs]
          codebook_row  [src/gpu/selector.rs]  ...
          path_score  [src/gpu/selector.rs]
          ranking  [src/gpu/selector.rs]

Swaps.add_layer  [src/gpu/swaps.rs]
  layer_number  [src/gpu/mod.rs]
    ExpertUse.parse  [src/gpu/expert_use.rs]  (guess)
  Usage.new  [src/gpu/swaps.rs]

Swaps.restart_counts  [src/gpu/swaps.rs]

Part.name  [src/gpu/timer.rs]

Part.is_card  [src/gpu/timer.rs]

Timer.take_plan  [src/gpu/timer.rs]

Timer.count_reads  [src/gpu/timer.rs]

Timer.mark  [src/gpu/timer.rs]

Timer.collect  [src/gpu/timer.rs]
  Timings.add  [src/gpu/timer.rs]
  Timings.add_bytes  [src/gpu/timer.rs]
  to_milliseconds  [src/gpu/timer.rs]

Timer.add_host  [src/gpu/timer.rs]
  Timings.add  [src/gpu/timer.rs]
  to_milliseconds  [src/gpu/timer.rs]

Timer.add_bytes  [src/gpu/timer.rs]
  Timings.add_bytes  [src/gpu/timer.rs]

Timer.take  [src/gpu/timer.rs]

WeightFile.advise_random  [src/weights.rs]
  WeightFile.tensor_named  [src/weights.rs]

WeightFile.read_through  [src/weights.rs]
  WeightFile.tensor_named  [src/weights.rs]
  WeightFile.bytes  [src/weights.rs]
    WeightFile.tensor_named  [src/weights.rs]

WeightFile.forget  [src/weights.rs]
  posix_fadvise  [src/weights.rs]

## Functions

ChatTokenizer.__init__(self, path: str) -> None  [answer-key/chat.py]
ChatTokenizer.tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]  [answer-key/chat.py]
message_content(parts: list[str]) -> str | list[TextPart] | None  [answer-key/chat.py]
conversation_row(encoder: Qwen4ChatEncoder, name: str, conversation: list[tuple[str, list[str]]]) -> ConversationRow  [answer-key/chat.py]
check_prompts(rows: list[ConversationRow]) -> None  [answer-key/chat.py]
main() -> None  [answer-key/chat.py]
ShardedRows.__init__(self, files: dict[str, str], table: str, shard_count: int) -> None  [answer-key/layerwise.py]
ShardedRows.weight(self) -> torch.Tensor  [answer-key/layerwise.py]
ShardedRows.forward(self, ids: torch.Tensor) -> torch.Tensor  [answer-key/layerwise.py]
ShardedRows.row(self, number: int) -> torch.Tensor  [answer-key/layerwise.py]
tensor_files(model_dir: str) -> dict[str, str]  [answer-key/layerwise.py]
read_tensor(files: dict[str, str], key: str) -> torch.Tensor  [answer-key/layerwise.py]
read_state(files: dict[str, str], prefix: str) -> dict[str, torch.Tensor]  [answer-key/layerwise.py]
build_layer(config: Qwen4MoeTextConfig, files: dict[str, str], index: int) -> Qwen4MoeTextDecoderLayer  [answer-key/layerwise.py]
build_mixer(config: Qwen4MoeTextConfig, files: dict[str, str]) -> Qwen4MoeTextGatedResidual  [answer-key/layerwise.py]
as_rows(tensor: torch.Tensor) -> torch.Tensor  [answer-key/layerwise.py]
tap_output(module: nn.Module, name: str, steps: dict[str, torch.Tensor]) -> RemovableHandle  [answer-key/layerwise.py]
hook(_module: nn.Module, _args: tuple, output: Any) -> None  [answer-key/layerwise.py]
tap_part(module: nn.Module, name: str, steps: dict[str, torch.Tensor], part: int) -> RemovableHandle  [answer-key/layerwise.py]
hook(_module: nn.Module, _args: tuple, output: Any) -> None  [answer-key/layerwise.py]
tap_input(module: nn.Module, name: str, steps: dict[str, torch.Tensor]) -> RemovableHandle  [answer-key/layerwise.py]
hook(_module: nn.Module, args: tuple) -> None  [answer-key/layerwise.py]
block_projection(layer: Qwen4MoeTextDecoderLayer) -> nn.Module  [answer-key/layerwise.py]
tap_layer(layer: Qwen4MoeTextDecoderLayer, name: str, steps: dict[str, torch.Tensor]) -> list[RemovableHandle]  [answer-key/layerwise.py]
make_inputs(config: Qwen4MoeTextConfig, rotary: Qwen4MoeTextRotaryEmbedding, embedded: torch.Tensor, token_ids: torch.Tensor) -> LayerInputs  [answer-key/layerwise.py]
run_layer(layer: Qwen4MoeTextDecoderLayer, index: int, streams: torch.Tensor, inputs: LayerInputs) -> tuple[torch.Tensor, dict[str, torch.Tensor]]  [answer-key/layerwise.py]
forget(files: dict[str, str]) -> None  [answer-key/layerwise.py]
replay(model_dir: str, prompts: list[list[int]]) -> list[dict[str, torch.Tensor]]  [answer-key/layerwise.py]
make_prompt(tokenizer: PreTrainedTokenizerBase, text: str, think: bool) -> Prompt  [answer-key/real.py]
write_prompts(prompts: list[Prompt]) -> None  [answer-key/real.py]
key_tensors(steps: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]  [answer-key/real.py]
likeliest_words(tokenizer: PreTrainedTokenizerBase, logits: torch.Tensor) -> list[str]  [answer-key/real.py]
check_expected_word(words: list[str]) -> None  [answer-key/real.py]
main() -> None  [answer-key/real.py]
tiny_text_config() -> Qwen4MoeTextConfig  [answer-key/tiny.py]
randomize(model: Qwen4MoeForCausalLM) -> None  [answer-key/tiny.py]
checkpoint_tensors(model: Qwen4MoeForCausalLM, shard_count: int) -> dict[str, torch.Tensor]  [answer-key/tiny.py]
write_model(model: Qwen4MoeForCausalLM, config: Qwen4MoeTextConfig) -> None  [answer-key/tiny.py]
check_logits(replayed: torch.Tensor, whole: torch.Tensor) -> None  [answer-key/tiny.py]
main() -> None  [answer-key/tiny.py]
kernel_table(con, names, tokens)  [scripts/nsys-table.py]
api_table(con, names, tokens, first, last)  [scripts/nsys-table.py]
window(con)  [scripts/nsys-table.py]
merged(intervals)  [scripts/nsys-table.py]
clipped(intervals, first, last)  [scripts/nsys-table.py]
gpu_time(con, tokens, first, last)  [scripts/nsys-table.py]
main()  [scripts/nsys-table.py]
open_model() -> Result<GpuModel, String>  [src/answer.rs]
drafts_of(text: &str) -> Result<usize, String>  [src/answer.rs]
command_of(words: &[String]) -> Result<CommandLine<'_>, String>  [src/answer.rs]
Engine.feed(&mut self, id: u32)  [src/answer.rs]
Engine.feed_round(&mut self, ids: &[u32])  [src/answer.rs]
Engine.scores(&mut self) -> Vec<f32>  [src/answer.rs]
Engine.draft_width(&self) -> usize  [src/answer.rs]
Engine.draft(&mut self, id: u32) -> Vec<u32>  [src/answer.rs]
Engine.check(&mut self, ids: &[u32]) -> Vec<Vec<f32>>  [src/answer.rs]
Engine.keep(&mut self, count: usize)  [src/answer.rs]
GpuEngine.new(model: &'a GpuModel) -> GpuEngine<'a>  [src/answer.rs]
GpuEngine.with_drafts(model: &'a GpuModel, drafts: usize) -> GpuEngine<'a>  [src/answer.rs]
GpuEngine.expert_use(&self) -> ExpertUse  [src/answer.rs]
GpuEngine.pick_homes(&self) -> PickHomes  [src/answer.rs]
GpuEngine.attention_read_bytes(&self) -> u64  [src/answer.rs]
GpuEngine.feed(&mut self, id: u32)  [src/answer.rs]
GpuEngine.feed_round(&mut self, ids: &[u32])  [src/answer.rs]
GpuEngine.scores(&mut self) -> Vec<f32>  [src/answer.rs]
GpuEngine.draft_width(&self) -> usize  [src/answer.rs]
GpuEngine.draft(&mut self, id: u32) -> Vec<u32>  [src/answer.rs]
GpuEngine.check(&mut self, ids: &[u32]) -> Vec<Vec<f32>>  [src/answer.rs]
GpuEngine.keep(&mut self, count: usize)  [src/answer.rs]
Run.choose(&mut self, full: &Tokenizer, on: &mut dyn FnMut(Progress) -> bool, token: u32, fed: usize) -> Step  [src/answer.rs]
Run.choose_drafts(&mut self, full: &Tokenizer, on: &mut dyn FnMut(Progress) -> bool, drafts: &[u32], fed: usize) -> Step  [src/answer.rs]
answer(full: &Tokenizer, ids: &[u32], max_tokens: Option<usize>, engine: &mut impl Engine, on: &mut dyn FnMut(Progress) -> bool) -> Option<Answer>  [src/answer.rs]
send_piece(on: &mut dyn FnMut(Progress) -> bool, piece: &str) -> bool  [src/answer.rs]
leading_matches(drafts: &[u32], rows: &[Vec<f32>]) -> usize  [src/answer.rs]
argmax(scores: &[f32]) -> u32  [src/answer.rs]
printable_text(decoded: &str, printed: usize) -> &str  [src/answer.rs]
decode(full: &Tokenizer, ids: &[u32]) -> String  [src/answer.rs]
Problem.new(tokens: usize) -> Problem  [src/bin/bench/cpu.rs]
pattern(count: usize, step: usize) -> Vec<f32>  [src/bin/bench/cpu.rs]
try1_one_core(p: &Problem) -> Vec<f32>  [src/bin/bench/cpu.rs]
try2_all_cores(p: &Problem) -> Vec<f32>  [src/bin/bench/cpu.rs]
try2_blocks(p: &Problem) -> Vec<f32>  [src/bin/bench/cpu.rs]
try2_sums16(p: &Problem) -> Vec<f32>  [src/bin/bench/cpu.rs]
try2_sums16_avx512(p: &Problem) -> Vec<f32>  [src/bin/bench/cpu.rs]
blocked(p: &Problem, row_dot: fn(&[f32], &[f32]) -> f32) -> Vec<f32>  [src/bin/bench/cpu.rs]
block_answers(rows: &[f32], x: &[f32], row_dot: fn(&[f32], &[f32]) -> f32) -> Vec<f32>  [src/bin/bench/cpu.rs]
dot(row: &[f32], token: &[f32]) -> f32  [src/bin/bench/cpu.rs]
dot16(row: &[f32], token: &[f32]) -> f32  [src/bin/bench/cpu.rs]
dot16_avx512(row: &[f32], token: &[f32]) -> f32  [src/bin/bench/cpu.rs]
dot16_compiled_for_avx512(row: &[f32], token: &[f32]) -> f32  [src/bin/bench/cpu.rs]
check(name: &str, want: &[f32], got: &[f32]) -> Result<f32, String>  [src/bin/bench/cpu.rs]
measure(name: &str, p: &Problem, solve: fn(&Problem) -> Vec<f32>, want: &[f32]) -> Measurement  [src/bin/bench/cpu.rs]
verify(name: &str, p: &Problem, want: &[f32], got: &[f32])  [src/bin/bench/cpu.rs]
row(name: &str, p: &Problem, run_ms: f64, weight_bytes: usize) -> Measurement  [src/bin/bench/cpu.rs]
ceiling(name: &str, p: &Problem, gb_per_s: f64, peak_gflop_per_s: f64) -> Measurement  [src/bin/bench/cpu.rs]
largest_difference(want: &[f32], got: &[f32]) -> f32  [src/bin/bench/cpu.rs]
empty()  [src/bin/bench/gpu.rs]
copy(input: &[f32], mut output: DisjointSlice<f32>)  [src/bin/bench/gpu.rs]
try3_naive(w: &[f32], x: &[f32], mut y: DisjointSlice<f32>)  [src/bin/bench/gpu.rs]
try4_warp(w: &[f32], x: &[f32], mut y: DisjointSlice<f32, WarpIndex>)  [src/bin/bench/gpu.rs]
try4_warp_bf16(w: &[u16], x: &[f32], mut y: DisjointSlice<f32, WarpIndex>)  [src/bin/bench/gpu.rs]
try5_tiles(w: &[f32], x: &[f32], mut y: DisjointSlice<f32, Index2D<OUT>>)  [src/bin/bench/gpu.rs]
bf16_answer_key(p: &Problem, w_bf16: &[u16]) -> Vec<f32>  [src/bin/bench/gpu.rs]
run(stream: &Stream, answers: usize, mut launch: impl FnMut(&mut DeviceBuffer<f32>)) -> GpuRun  [src/bin/bench/gpu.rs]
ladder(stream: &Stream, module: &kernels::LoadedModule, p: &Problem, want: &[f32]) -> Vec<Measurement>  [src/bin/bench/gpu.rs]
main()  [src/bin/bench/main.rs]
launch_cost(stream: &Stream, module: &LoadedModule) -> Measurement  [src/bin/bench/memory.rs]
vram_copy(stream: &Stream, module: &LoadedModule) -> Measurement  [src/bin/bench/memory.rs]
ram_read() -> Measurement  [src/bin/bench/memory.rs]
upload_normal(stream: &Stream) -> Measurement  [src/bin/bench/memory.rs]
upload_pinned(ctx: &Arc<CudaContext>, stream: &Stream) -> Measurement  [src/bin/bench/memory.rs]
largest_pinned_gib(ctx: &Arc<CudaContext>) -> usize  [src/bin/bench/memory.rs]
median_ms(mut work: impl FnMut()) -> f64  [src/bin/bench/timing.rs]
median_ms_gpu(stream: &Stream, mut work: impl FnMut()) -> f64  [src/bin/bench/timing.rs]
median_of_runs(mut one_run_ms: impl FnMut() -> f64) -> f64  [src/bin/bench/timing.rs]
run_ms(work: &mut impl FnMut()) -> f64  [src/bin/bench/timing.rs]
run_ms_gpu(stream: &Stream, work: &mut impl FnMut()) -> f64  [src/bin/bench/timing.rs]
gb_per_s(m: &Measurement) -> f64  [src/bin/bench/timing.rs]
gflop_per_s(m: &Measurement) -> f64  [src/bin/bench/timing.rs]
print_bars(title: &str, rows: &[Measurement], value: fn(&Measurement) -> f64, unit: &str)  [src/bin/bench/timing.rs]
append_csv(path: &str, run: u64, rows: &[Measurement])  [src/bin/bench/timing.rs]
Checkable.start(&self) -> Self::State  [src/bin/check_model.rs]
Checkable.step(&self, state: &mut Self::State, token: u32) -> Vec<f32>  [src/bin/check_model.rs]
Checkable.step_fed(&self, state: &mut Self::State, token: u32, key_layers: &[Vec<f32>]) -> (Vec<Vec<f32>>, Vec<f32>)  [src/bin/check_model.rs]
Checkable.drop_pages(&self) -> Result<(), String>  [src/bin/check_model.rs]
Model.start(&self) -> State  [src/bin/check_model.rs]
Model.step(&self, state: &mut State, token: u32) -> Vec<f32>  [src/bin/check_model.rs]
Model.step_fed(&self, state: &mut State, token: u32, key_layers: &[Vec<f32>]) -> (Vec<Vec<f32>>, Vec<f32>)  [src/bin/check_model.rs]
Model.drop_pages(&self) -> Result<(), String>  [src/bin/check_model.rs]
GpuModel.start(&self) -> GpuState  [src/bin/check_model.rs]
GpuModel.step(&self, state: &mut GpuState, token: u32) -> Vec<f32>  [src/bin/check_model.rs]
GpuModel.step_fed(&self, state: &mut GpuState, token: u32, key_layers: &[Vec<f32>]) -> (Vec<Vec<f32>>, Vec<f32>)  [src/bin/check_model.rs]
GpuModel.drop_pages(&self) -> Result<(), String>  [src/bin/check_model.rs]
main()  [src/bin/check_model.rs]
usage() -> !  [src/bin/check_model.rs]
check_original(open: fn(&str) -> Result<M, String>)  [src/bin/check_model.rs]
check_layers(prompt_number: usize, position: usize, want_layers: &[Vec<f32>], after_layers: &[Vec<f32>])  [src/bin/check_model.rs]
key_row_per_layer(want_layers: &[Vec<f32>], position: usize, positions_in_prompt: usize) -> Vec<Vec<f32>>  [src/bin/check_model.rs]
check_ours(open: fn(&str) -> Result<M, String>)  [src/bin/check_model.rs]
key_file(prompt: usize) -> WeightFile  [src/bin/check_model.rs]
row_at(values: &[f32], position: usize, width: usize) -> &[f32]  [src/bin/check_model.rs]
key_layers(key: &WeightFile) -> Vec<Vec<f32>>  [src/bin/check_model.rs]
main()  [src/bin/compare_radixark.rs]
tensor_name(part: &str) -> String  [src/bin/compare_radixark.rs]
expert_of(bytes: &[u8]) -> &[u8]  [src/bin/compare_radixark.rs]
open_with(dir: &str, tensor_name: &str) -> WeightFile  [src/bin/compare_radixark.rs]
original_values(part: &str) -> Vec<f32>  [src/bin/compare_radixark.rs]
ours_values(part: &str) -> Vec<f32>  [src/bin/compare_radixark.rs]
radixark_values(projection: &str) -> Vec<f32>  [src/bin/compare_radixark.rs]
dequantized(codes: &[u8], scales: &[u8], tensor_scale: f32) -> Vec<f32>  [src/bin/compare_radixark.rs]
print_comparison(name: &str, original: &[f32], ours: &[f32], radixark: &[f32])  [src/bin/compare_radixark.rs]
relative_error(want: &[f32], got: &[f32]) -> f64  [src/bin/compare_radixark.rs]
prompt_of(words: &[String]) -> Option<String>  [src/bin/generate.rs]
main()  [src/bin/generate.rs]
stop(message: &str) -> !  [src/bin/generate.rs]
answer_on_gpu(full: &Tokenizer, ids: &[u32], drafts: usize, started: Instant)  [src/bin/generate.rs]
Totals.add_tensor(&mut self, numbers: u64, bytes: u64)  [src/bin/inventory.rs]
LayerBytes.total(&self) -> u64  [src/bin/inventory.rs]
Inventory.add(&mut self, path: &str, tensor: &Tensor)  [src/bin/inventory.rs]
read_headers() -> Inventory  [src/bin/inventory.rs]
main()  [src/bin/inventory.rs]
read_index() -> (usize, u64)  [src/bin/inventory.rs]
print_groups(inventory: &Inventory)  [src/bin/inventory.rs]
print_group(name: &str, totals: &Totals)  [src/bin/inventory.rs]
print_layers(inventory: &Inventory)  [src/bin/inventory.rs]
print_layer(name: &str, row: &LayerBytes)  [src/bin/inventory.rs]
label(group: Group) -> &'static str  [src/bin/inventory.rs]
gigabytes(bytes: u64) -> f64  [src/bin/inventory.rs]
nvfp4_gigabytes(numbers: u64) -> f64  [src/bin/inventory.rs]
group_of(name: &str) -> Option<Group>  [src/bin/inventory.rs]
layer_of(name: &str) -> Option<usize>  [src/bin/inventory.rs]
part_of(name: &str) -> Part  [src/bin/inventory.rs]
check_against_index(found: &Totals, index_tensors: usize, index_bytes: u64) -> Result<String, String>  [src/bin/inventory.rs]
Profiled.new(model: &'a GpuModel, question_tokens: usize) -> Profiled<'a>  [src/bin/profile.rs]
Profiled.timed(&mut self, work: impl FnOnce(&mut GpuEngine<'a>) -> T) -> T  [src/bin/profile.rs]
Profiled.reading_section(&self) -> Section  [src/bin/profile.rs]
Profiled.into_sections(mut self, new_tokens: usize) -> (Section, Section)  [src/bin/profile.rs]
Profiled.feed(&mut self, id: u32)  [src/bin/profile.rs]
Profiled.feed_round(&mut self, ids: &[u32])  [src/bin/profile.rs]
Profiled.scores(&mut self) -> Vec<f32>  [src/bin/profile.rs]
Profiled.draft_width(&self) -> usize  [src/bin/profile.rs]
Profiled.draft(&mut self, id: u32) -> Vec<u32>  [src/bin/profile.rs]
Profiled.check(&mut self, ids: &[u32]) -> Vec<Vec<f32>>  [src/bin/profile.rs]
Profiled.keep(&mut self, count: usize)  [src/bin/profile.rs]
main()  [src/bin/profile.rs]
prompt_of(words: &[String]) -> Option<String>  [src/bin/profile.rs]
usage() -> !  [src/bin/profile.rs]
profile_on_gpu(full: &Tokenizer, ids: &[u32], started: Instant)  [src/bin/profile.rs]
section_rows(section: &Section) -> Vec<Row>  [src/bin/profile.rs]
traffic_of(section: &Section, part: Part) -> Traffic  [src/bin/profile.rs]
experts_traffic(picks: &PickHomes) -> Traffic  [src/bin/profile.rs]
traffic_at(bytes: u64, gb_per_s: f64) -> Traffic  [src/bin/profile.rs]
card_spans_ms(timings: &Timings) -> f64  [src/bin/profile.rs]
card_timer_ratio(timings: &Timings) -> f64  [src/bin/profile.rs]
section_table(section: &Section) -> String  [src/bin/profile.rs]
traffic_cells(row: &Row, rounds: usize) -> String  [src/bin/profile.rs]
a_round(amount: f64, rounds: usize) -> f64  [src/bin/profile.rs]
ms_per_token(first: (usize, f64), last: (usize, f64)) -> Option<f64>  [src/bin/profile.rs]
milliseconds(elapsed: Duration) -> f64  [src/bin/profile.rs]
main()  [src/bin/quantize.rs]
kind_of(name: &str) -> Kind  [src/bin/quantize.rs]
planned(tensor: &Tensor) -> Vec<NewTensor>  [src/bin/quantize.rs]
converted(tensor: &Tensor, bytes: &[u8]) -> Vec<Vec<u8>>  [src/bin/quantize.rs]
convert_experts(name: &str, experts: usize, bytes: &[u8]) -> Vec<Vec<u8>>  [src/bin/quantize.rs]
quantize_expert(name: &str, expert: usize, bytes: &[u8]) -> ExpertParts  [src/bin/quantize.rs]
convert_ngram(bytes: &[u8], columns: usize) -> Vec<Vec<u8>>  [src/bin/quantize.rs]
convert_file(name: &str, source_dir: &str, output_dir: &str) -> Totals  [src/bin/quantize.rs]
data_bytes(tensors: &[NewTensor]) -> usize  [src/bin/quantize.rs]
totals_of(output_path: &str) -> Totals  [src/bin/quantize.rs]
main()  [src/bin/record_expert_use.rs]
empty_use(model: &GpuModel) -> ExpertUse  [src/bin/record_expert_use.rs]
record_prompts(model: &GpuModel, tokenizers: &Tokenizers) -> ExpertUse  [src/bin/record_expert_use.rs]
held_out_uses(model: &GpuModel) -> Vec<ExpertUse>  [src/bin/record_expert_use.rs]
report_held_out(model: &GpuModel, profile: &ExpertUse)  [src/bin/record_expert_use.rs]
parse_request(body: Value) -> Result<Parsed, String>  [src/bin/serve.rs]
parsed_of(request: ChatRequest) -> Result<Parsed, String>  [src/bin/serve.rs]
messages_of(requests: Vec<RequestMessage>) -> Result<Vec<Message>, String>  [src/bin/serve.rs]
message_of(message: RequestMessage) -> Result<Message, String>  [src/bin/serve.rs]
parts_of(content: Option<Content>) -> Result<Vec<String>, String>  [src/bin/serve.rs]
texts_of(parts: Vec<Part>) -> Result<Vec<String>, String>  [src/bin/serve.rs]
text_of(part: Part) -> Result<String, String>  [src/bin/serve.rs]
limit_of(max_completion_tokens: Option<Number>, max_tokens: Option<Number>) -> Result<Option<usize>, String>  [src/bin/serve.rs]
whole_limit(name: &str, number: Number) -> Result<Option<usize>, String>  [src/bin/serve.rs]
router(app: Arc<App>) -> Router  [src/bin/serve.rs]
with_safety_headers(mut response: Response) -> Response  [src/bin/serve.rs]
models() -> Json<Value>  [src/bin/serve.rs]
completions(State(app): State<Arc<App>>, Json(body): Json<Value>) -> Response  [src/bin/serve.rs]
queue_and_answer(app: &App, id: u64, request: Parsed, ids: Vec<u32>) -> Response  [src/bin/serve.rs]
whole_answer(reply: Reply, prompt_tokens: usize, mut received: UnboundedReceiver<Event>) -> Response  [src/bin/serve.rs]
streamed_answer(reply: Reply, received: UnboundedReceiver<Event>) -> Response  [src/bin/serve.rs]
chunk_event(reply: Reply, event: Event) -> SseEvent  [src/bin/serve.rs]
sse_data(chunk: Value) -> SseEvent  [src/bin/serve.rs]
Reply.chat_id(self) -> String  [src/bin/serve.rs]
completion_json(reply: Reply, prompt_tokens: usize, text: &str, answer: &Answer) -> Value  [src/bin/serve.rs]
chunk_json(reply: Reply, delta: Value, finish_reason: Option<&str>) -> Value  [src/bin/serve.rs]
finish_name(finish: &Finish) -> &'static str  [src/bin/serve.rs]
error_response(status: StatusCode, kind: &str, message: &str) -> Response  [src/bin/serve.rs]
refuse(id: u64, message: String) -> Response  [src/bin/serve.rs]
model_stopped() -> Response  [src/bin/serve.rs]
now_seconds() -> u64  [src/bin/serve.rs]
on_progress(job_id: u64, events: &UnboundedSender<Event>, progress: Progress) -> bool  [src/bin/serve.rs]
run_job(job: Job, respond: impl FnOnce(&Job) -> Option<Answer>)  [src/bin/serve.rs]
drafts_to_check(words: &[String]) -> Result<usize, String>  [src/bin/serve.rs]
answer_job(full: &Tokenizer, model: &GpuModel, drafts: usize, job: &Job) -> Option<Answer>  [src/bin/serve.rs]
finish_job(job: Job, answer: Answer, started: Instant)  [src/bin/serve.rs]
serve(listener: TcpListener, app: Arc<App>)  [src/bin/serve.rs]
main()  [src/bin/serve.rs]
too_long(what: &str, count: usize) -> Option<String>  [src/chat.rs]
load_tokenizers() -> Tokenizers  [src/chat.rs]
shared_tokenizers() -> &'static Tokenizers  [src/chat.rs]
tokenizer_of(text: &str) -> Tokenizer  [src/chat.rs]
chat_ids(plain: &Tokenizer, messages: &[Message]) -> Vec<u32>  [src/chat.rs]
turn_start(plain: &Tokenizer, name: &str) -> Vec<u32>  [src/chat.rs]
turn_end(plain: &Tokenizer) -> Vec<u32>  [src/chat.rs]
turn(plain: &Tokenizer, name: &str, parts: &[String]) -> Vec<u32>  [src/chat.rs]
assistant_turn(plain: &Tokenizer, parts: &[String]) -> Vec<u32>  [src/chat.rs]
assistant_start(plain: &Tokenizer) -> Vec<u32>  [src/chat.rs]
outer_blanks_cut(parts: &[String]) -> Vec<&str>  [src/chat.rs]
is_blank(character: char) -> bool  [src/chat.rs]
encode(plain: &Tokenizer, text: &str) -> Vec<u32>  [src/chat.rs]
real_prompt_ids() -> Vec<Vec<u32>>  [src/chat.rs]
ids_of(prompt: &Value) -> Vec<u32>  [src/chat.rs]
attention(config: &Config, weights: &WeightSet, layer: usize, state: &mut AttentionState, x: &[f32]) -> Vec<f32>  [src/cpu/attention.rs]
tensor_name(layer: usize, part: &str) -> String  [src/cpu/attention.rs]
split_query_gate(config: &Config, values: &[f32]) -> (Vec<f32>, Vec<f32>)  [src/cpu/attention.rs]
norm_heads(config: &Config, weight: &[f32], values: &[f32]) -> Vec<f32>  [src/cpu/attention.rs]
rotary(config: &Config, position: usize, values: &[f32]) -> Vec<f32>  [src/cpu/attention.rs]
rotate_head(head: &[f32], sines_and_cosines: &[(f32, f32)]) -> Vec<f32>  [src/cpu/attention.rs]
attend(config: &Config, state: &AttentionState, query: &[f32]) -> Vec<f32>  [src/cpu/attention.rs]
attention_scores(query_head: &[f32], keys: &[Vec<f32>], kv_start: usize) -> Vec<f32>  [src/cpu/attention.rs]
softmax(scores: &[f32]) -> Vec<f32>  [src/cpu/attention.rs]
mix_values(probabilities: &[f32], values: &[Vec<f32>], kv_start: usize, head_dim: usize) -> Vec<f32>  [src/cpu/attention.rs]
check(name: &str, want: &[f32], got: &[f32]) -> Result<(), String>  [src/cpu/check.rs]
golden(file: &WeightFile, name: &str) -> Vec<f32>  [src/cpu/check.rs]
token_ids(steps: &WeightFile) -> Vec<u32>  [src/cpu/check.rs]
top_match_and_mean_kl(want: &[Vec<f32>], got: &[Vec<f32>]) -> (f64, f64)  [src/cpu/check.rs]
top_index(scores: &[f32]) -> usize  [src/cpu/check.rs]
kl_divergence(want: &[f32], got: &[f32]) -> f64  [src/cpu/check.rs]
log_softmax(scores: &[f32]) -> Vec<f64>  [src/cpu/check.rs]
Config.from_json(text: &str) -> Result<Config, String>  [src/cpu/config.rs]
missing(key: &str) -> String  [src/cpu/config.rs]
whole(object: &Map<String, Value>, key: &str) -> Option<usize>  [src/cpu/config.rs]
token_id(object: &Map<String, Value>, key: &str) -> Option<u32>  [src/cpu/config.rs]
decimal(object: &Map<String, Value>, key: &str) -> Option<f32>  [src/cpu/config.rs]
layer_kinds_of(fields: &Map<String, Value>) -> Option<Vec<LayerKind>>  [src/cpu/config.rs]
ple_layers_of(fields: &Map<String, Value>) -> Option<Vec<usize>>  [src/cpu/config.rs]
DeltaNetState.new(config: &Config) -> DeltaNetState  [src/cpu/deltanet.rs]
delta_net(config: &Config, weights: &WeightSet, layer: usize, state: &mut DeltaNetState, x: &[f32]) -> Vec<f32>  [src/cpu/deltanet.rs]
tensor_name(layer: usize, part: &str) -> String  [src/cpu/deltanet.rs]
causal_conv_silu(kernel: &[f32], kernel_size: usize, history: &mut [Vec<f32>], x: &[f32]) -> Vec<f32>  [src/cpu/deltanet.rs]
decay_factors(weights: &WeightSet, layer: usize, a: &[f32]) -> Vec<f32>  [src/cpu/deltanet.rs]
softplus(x: f32) -> f32  [src/cpu/deltanet.rs]
head_steps(config: &Config, mixed: &[f32], beta: &[f32], decay: &[f32]) -> Vec<HeadStep>  [src/cpu/deltanet.rs]
l2_normalize(values: &[f32]) -> Vec<f32>  [src/cpu/deltanet.rs]
normalized_query(values: &[f32]) -> Vec<f32>  [src/cpu/deltanet.rs]
step_head(memory: &mut [f32], step: &HeadStep) -> Vec<f32>  [src/cpu/deltanet.rs]
gated_norm(core: &[f32], gate: &[f32], weight: &[f32], eps: f32) -> Vec<f32>  [src/cpu/deltanet.rs]
gate_head(values: &[f32], gates: &[f32], weight: &[f32], eps: f32) -> Vec<f32>  [src/cpu/deltanet.rs]
moe(config: &Config, weights: &WeightSet, layer: usize, x: &[f32]) -> Vec<f32>  [src/cpu/expert.rs]
expert(config: &Config, weights: &WeightSet, layer: usize, number: usize, x: &[f32]) -> Vec<f32>  [src/cpu/expert.rs]
shared_expert(weights: &WeightSet, layer: usize, x: &[f32]) -> Vec<f32>  [src/cpu/expert.rs]
mlp_name(layer: usize, part: &str) -> String  [src/cpu/expert.rs]
swiglu(gate: &[f32], up: &[f32]) -> Vec<f32>  [src/cpu/expert.rs]
expert_matvec(weights: &WeightSet, name: &str, number: usize, x: &[f32]) -> Vec<f32>  [src/cpu/expert.rs]
bf16_expert_matvec(weights: &WeightSet, name: &str, number: usize, x: &[f32]) -> Vec<f32>  [src/cpu/expert.rs]
nvfp4_expert_matvec(weights: &WeightSet, name: &str, number: usize, x: &[f32]) -> Vec<f32>  [src/cpu/expert.rs]
code_at(packed: &[u8], at: usize) -> u8  [src/cpu/expert.rs]
tensor_info(weights: &'a WeightSet, name: &str) -> &'a Tensor  [src/cpu/expert.rs]
tensor_bytes(weights: &'a WeightSet, name: &str) -> &'a [u8]  [src/cpu/expert.rs]
nvfp4_experts(dir_name: &str) -> (WeightSet, std::path::PathBuf, Vec<f32>, Vec<Vec<f32>>)  [src/cpu/expert.rs]
vnni_available() -> bool  [src/cpu/expert_int8.rs]
quantize(x: &[f32]) -> Int8Vector  [src/cpu/expert_int8.rs]
quantize_value(value: f32, scale: f32) -> i8  [src/cpu/expert_int8.rs]
expert_forward(record: &[u8], hidden: usize, inner: usize, scales: (f32, f32), input: &Int8Vector) -> Vec<f32>  [src/cpu/expert_int8.rs]
dot_row(codes: &[u8], block_scales: &[u8], input: &Int8Vector, fp4: &[i8; 16], fp8: &[f32; 256]) -> f32  [src/cpu/expert_int8.rs]
hyper_mix(config: &Config, weights: &WeightSet, layer: usize, name: &str, x: &[f32]) -> HyperMix  [src/cpu/hyper.rs]
hyper_inject(config: &Config, x: &[f32], block_out: &[f32], inject: &[f32]) -> Vec<f32>  [src/cpu/hyper.rs]
final_mix(config: &Config, weights: &WeightSet, x: &[f32]) -> Vec<f32>  [src/cpu/hyper.rs]
normed_streams(config: &Config, weights: &WeightSet, prefix: &str, x: &[f32]) -> Vec<f32>  [src/cpu/hyper.rs]
mixed_input(config: &Config, weights: &WeightSet, prefix: &str, normed: &[f32]) -> Vec<f32>  [src/cpu/hyper.rs]
matvec_bf16(bytes: &[u8], rows: usize, cols: usize, x: &[f32]) -> Vec<f32>  [src/cpu/math.rs]
bf16_weight(weights: &'a WeightSet, name: &str) -> (&'a Tensor, &'a [u8])  [src/cpu/math.rs]
weight_matvec(weights: &WeightSet, name: &str, x: &[f32]) -> Vec<f32>  [src/cpu/math.rs]
weight_vector(weights: &WeightSet, name: &str) -> Vec<f32>  [src/cpu/math.rs]
rms_norm(x: &[f32], weight: &[f32], group: usize, eps: f32) -> Vec<f32>  [src/cpu/math.rs]
add_scaled(sum: &mut [f32], values: &[f32], scale: f32)  [src/cpu/math.rs]
silu(x: f32) -> f32  [src/cpu/math.rs]
sigmoid(x: f32) -> f32  [src/cpu/math.rs]
Model.open(dir: &str) -> Result<Model, String>  [src/cpu/model.rs]
Model.forget(&self) -> Result<(), String>  [src/cpu/model.rs]
State.new(model: &Model) -> State  [src/cpu/model.rs]
run_layers(model: &Model, state: &mut State, token: u32) -> Vec<Vec<f32>>  [src/cpu/model.rs]
run_layers_fed(model: &Model, state: &mut State, token: u32, key_layers: &[Vec<f32>]) -> Vec<Vec<f32>>  [src/cpu/model.rs]
check_context_limit(state: &State)  [src/cpu/model.rs]
logits(model: &Model, streams: &[f32]) -> Vec<f32>  [src/cpu/model.rs]
embedding_streams(config: &Config, weights: &WeightSet, token: u32) -> Vec<f32>  [src/cpu/model.rs]
run_layer(model: &Model, layer: &mut LayerState, streams: &[f32], token: u32) -> Vec<f32>  [src/cpu/model.rs]
with_ple(model: &Model, layer: &mut LayerState, streams: &[f32], token: u32) -> Vec<f32>  [src/cpu/model.rs]
PleState.new(config: &Config) -> PleState  [src/cpu/ngram.rs]
new_recent_ids(config: &Config) -> Vec<u32>  [src/cpu/ngram.rs]
ple_embeddings(config: &Config, weights: &WeightSet, layer: usize, recent_ids: &mut Vec<u32>, token: u32) -> Vec<f32>  [src/cpu/ngram.rs]
ple(config: &Config, weights: &WeightSet, layer: usize, state: &mut PleState, x: &[f32], token: u32) -> Vec<f32>  [src/cpu/ngram.rs]
ple_name(layer: usize, part: &str) -> String  [src/cpu/ngram.rs]
shard_name(layer: usize, shard: usize) -> String  [src/cpu/ngram.rs]
ple_norm(config: &Config, weights: &WeightSet, name: &str, x: &[f32]) -> Vec<f32>  [src/cpu/ngram.rs]
ple_rows_of_round(config: &Config, weights: &WeightSet, layer: usize, recent_ids: &mut Vec<u32>, tokens: &[u32]) -> Vec<Vec<f32>>  [src/cpu/ngram.rs]
io_pool() -> &'static ThreadPool  [src/cpu/ngram.rs]
ngram_embeddings(config: &Config, weights: &WeightSet, layer: usize, history: &[u32]) -> Vec<f32>  [src/cpu/ngram.rs]
shifted_ids(config: &Config, history: &[u32]) -> Vec<i64>  [src/cpu/ngram.rs]
row_index(id: i64) -> usize  [src/cpu/ngram.rs]
shifted_token(history: &[u32], shift: usize, eos: u32) -> u32  [src/cpu/ngram.rs]
read_hashing(weights: &WeightSet, layer: usize) -> NgramHashing  [src/cpu/ngram.rs]
i64_values(weights: &WeightSet, name: &str) -> Vec<i64>  [src/cpu/ngram.rs]
row_ids(config: &Config, hashing: &NgramHashing, shifted: &[i64]) -> Vec<i64>  [src/cpu/ngram.rs]
mixed_hash(multipliers: &[i64], shifted: &[i64], ngram: usize) -> i64  [src/cpu/ngram.rs]
ngram_row(weights: &WeightSet, layer: usize, row: usize) -> Vec<f32>  [src/cpu/ngram.rs]
f32_at(bytes: &[u8], index: usize) -> f32  [src/cpu/ngram.rs]
gated_value(config: &Config, key_normed: &[f32], query_normed: &[f32], value: &[f32]) -> Vec<f32>  [src/cpu/ngram.rs]
signed_root(gate: f32) -> f32  [src/cpu/ngram.rs]
sign(value: f32) -> f32  [src/cpu/ngram.rs]
dilated_conv_silu(config: &Config, kernel: &[f32], history: &mut [Vec<f32>], x: &[f32]) -> Vec<f32>  [src/cpu/ngram.rs]
route(config: &Config, weights: &WeightSet, layer: usize, x: &[f32]) -> Vec<(usize, f32)>  [src/cpu/router.rs]
pick_experts(config: &Config, logits: Vec<f32>) -> Vec<(usize, f32)>  [src/cpu/router.rs]
to_bf16(value: f32) -> u16  [src/formats.rs]
from_bf16(bits: u16) -> f32  [src/formats.rs]
bf16_bytes_to_f32(bytes: &[u8]) -> Vec<f32>  [src/formats.rs]
to_fp8(value: f32) -> u8  [src/formats.rs]
from_fp8(byte: u8) -> f32  [src/formats.rs]
to_fp4(value: f32) -> u8  [src/formats.rs]
from_fp4(code: u8) -> f32  [src/formats.rs]
code_at_or_below(magnitude: f32, largest_code: u8, value_of: fn(u8) -> f32) -> u8  [src/formats.rs]
nearer_code(magnitude: f32, low: u8, value_of: fn(u8) -> f32) -> u8  [src/formats.rs]
nvfp4_tensor_scale(values: &[f32]) -> f32  [src/formats.rs]
quantize_nvfp4(values: &[f32], block: usize, tensor_scale: f32) -> Result<Nvfp4, String>  [src/formats.rs]
dequantize_nvfp4(packed: &Nvfp4) -> Vec<f32>  [src/formats.rs]
quantize_fp8_rows(values: &[f32], row_len: usize) -> Fp8Rows  [src/formats.rs]
quantize_int8_rows(values: &[f32], row_len: usize) -> Int8Rows  [src/formats.rs]
largest_magnitude(values: &[f32]) -> f32  [src/formats.rs]
pack(codes: &[u8]) -> Vec<u8>  [src/formats.rs]
unpack(bytes: &[u8]) -> Vec<u8>  [src/formats.rs]
quantized_words(values: usize) -> usize  [src/gpu/dense.rs]
checked_quantized(what: &str, q: &Quantized, values: usize)  [src/gpu/dense.rs]
is_dense_matrix(matrix: &Matrix) -> bool  [src/gpu/dense.rs]
checked_dense(name: &str, matrix: &Matrix)  [src/gpu/dense.rs]
int8_parts(name: &str, matrix: &'a Matrix) -> (&'a DeviceBuffer<u32>, &'a DeviceBuffer<f32>)  [src/gpu/dense.rs]
Gpu.quantized(&self, values: usize) -> Quantized  [src/gpu/dense.rs]
Gpu.quantize(&self, x: &DeviceBuffer<f32>, q: &mut Quantized)  [src/gpu/dense.rs]
Gpu.is_dense(&self, name: &str) -> bool  [src/gpu/dense.rs]
Gpu.multiply_dense(&self, name: &str, q: &Quantized, y: &mut DeviceBuffer<f32>)  [src/gpu/dense.rs]
Gpu.multiply_dense_pair(&self, a: &str, b: &str, q: &Quantized, y_a: &mut DeviceBuffer<f32>, y_b: &mut DeviceBuffer<f32>)  [src/gpu/dense.rs]
Gpu.multiply_read(&self, name: &str, x: &DeviceBuffer<f32>, quantized: Option<&Quantized>, y: &mut DeviceBuffer<f32>)  [src/gpu/dense.rs]
Gpu.multiply_read_pair(&self, a: &str, b: &str, x: &DeviceBuffer<f32>, quantized: Option<&Quantized>, y_a: &mut DeviceBuffer<f32>, y_b: &mut DeviceBuffer<f32>)  [src/gpu/dense.rs]
missing(name: &str) -> String  [src/gpu/dflash.rs]
shape_of(weights: &WeightSet, name: &str) -> Option<[usize; N]>  [src/gpu/dflash.rs]
tap_layers_of(drafter: &Value) -> Option<Vec<usize>>  [src/gpu/dflash.rs]
token_of(drafter: &Value, name: &str) -> Option<u32>  [src/gpu/dflash.rs]
DflashConfig.from_json(json: &str, weights: &WeightSet) -> Result<DflashConfig, String>  [src/gpu/dflash.rs]
check_fits(config: &DflashConfig, weights: &WeightSet, main: &Config) -> Result<(), String>  [src/gpu/dflash.rs]
advise_codebooks(weights: &WeightSet) -> Result<(), String>  [src/gpu/dflash.rs]
DflashFiles.open(dir: &str, main: &Config) -> Result<DflashFiles, String>  [src/gpu/dflash.rs]
DflashFiles.read_config(weights: WeightSet, main: &Config) -> Result<DflashFiles, String>  [src/gpu/dflash.rs]
DflashFiles.check_and_keep(config: DflashConfig, weights: WeightSet, main: &Config) -> Result<DflashFiles, String>  [src/gpu/dflash.rs]
dflash_small(stream: &Stream, weights: &WeightSet) -> Result<HashMap<String, DeviceBuffer<f32>>, String>  [src/gpu/dflash.rs]
Dflash.upload(files: DflashFiles, stream: &Stream) -> Result<Dflash, String>  [src/gpu/dflash.rs]
Dflash.place(files: DflashFiles, small: HashMap<String, DeviceBuffer<f32>>, stream: &Stream) -> Result<Dflash, String>  [src/gpu/dflash.rs]
ExpertUse.parse(text: &str) -> Result<ExpertUse, String>  [src/gpu/expert_use.rs]
ExpertUse.text(&self) -> String  [src/gpu/expert_use.rs]
ExpertUse.add(&mut self, other: &ExpertUse)  [src/gpu/expert_use.rs]
line_counts(line: &str, line_number: usize) -> Result<Vec<u32>, String>  [src/gpu/expert_use.rs]
placing_order(uses: Option<&ExpertUse>, experts_in_layer: &[usize]) -> Result<Vec<(usize, usize)>, String>  [src/gpu/expert_use.rs]
read_use(dir: &str) -> Result<Option<ExpertUse>, String>  [src/gpu/expert_use.rs]
no_picks(experts_in_layer: &[usize]) -> ExpertUse  [src/gpu/expert_use.rs]
shape_refusal(uses: &ExpertUse, experts_in_layer: &[usize]) -> Option<String>  [src/gpu/expert_use.rs]
by_use(uses: &ExpertUse) -> Vec<(usize, usize)>  [src/gpu/expert_use.rs]
share_in_vram(order: &[(usize, usize)], vram_experts: usize, held_out: &ExpertUse) -> f64  [src/gpu/expert_use.rs]
HostExperts.start(mailbox: PinnedHostBuffer<u32>, hidden: usize, inner: usize) -> Result<HostExperts, String>  [src/gpu/host_experts.rs]
HostExperts.mailbox(&self) -> &PinnedHostBuffer<u32>  [src/gpu/host_experts.rs]
HostExperts.register(&self, layer: u32, records: Option<&PinnedHostBuffer<u8>>, record_bytes: usize)  [src/gpu/host_experts.rs]
HostExperts.word(&self, index: usize) -> u32  [src/gpu/host_experts.rs]
HostExperts.check(&self)  [src/gpu/host_experts.rs]
HostExperts.stop(&mut self)  [src/gpu/host_experts.rs]
HostExperts.drop(&mut self)  [src/gpu/host_experts.rs]
read_word(mailbox: usize, index: usize) -> u32  [src/gpu/host_experts.rs]
write_word(mailbox: usize, index: usize, value: u32)  [src/gpu/host_experts.rs]
flag(mailbox: usize, index: usize) -> &'a AtomicU32  [src/gpu/host_experts.rs]
host_threads() -> usize  [src/gpu/host_experts.rs]
serve(mailbox: usize, groups: Groups, answering: Arc<AtomicBool>, hidden: usize, inner: usize)  [src/gpu/host_experts.rs]
answer(pool: &rayon::ThreadPool, mailbox: usize, groups: &HashMap<u32, PinnedGroup>, hidden: usize, inner: usize)  [src/gpu/host_experts.rs]
pinned_jobs(mailbox: usize) -> Vec<Job>  [src/gpu/host_experts.rs]
run_job(mailbox: usize, group: &PinnedGroup, job: &Job, hidden: usize, inner: usize) -> Vec<f32>  [src/gpu/host_experts.rs]
box_output(hidden: usize) -> usize  [src/gpu/mod.rs]
box_words(hidden: usize) -> usize  [src/gpu/mod.rs]
Placement.vram_experts(&self) -> usize  [src/gpu/mod.rs]
Placement.pinned_experts(&self) -> usize  [src/gpu/mod.rs]
launch_blocks(blocks: usize, threads: usize) -> LaunchConfig  [src/gpu/mod.rs]
bf16_matvec(w: &[u8], x: &[f32], cols: u32, mut y: DisjointSlice<f32>)  [src/gpu/mod.rs]
bf16_matvec_warp(w: &[u16], x: &[f32], cols: u32, mut y: DisjointSlice<f32, WarpIndex>)  [src/gpu/mod.rs]
bf16_matvec_wide(w: &[u16], x: &[f32], cols: u32, mut y: DisjointSlice<f32, WarpIndex>)  [src/gpu/mod.rs]
bf16_matvec_block(w: &[u16], x: &[f32], cols: u32, mut y: DisjointSlice<f32>)  [src/gpu/mod.rs]
stride_sum(row_vectors: &[U16x8], x: &[f32], first: usize, step: usize) -> f32  [src/gpu/mod.rs]
store_warp_total(total: f32, y: &mut DisjointSlice<f32, WarpIndex>)  [src/gpu/mod.rs]
int8_matvec_wide(w: &[u32], row_scales: &[f32], x: &[f32], cols: u32, mut y: DisjointSlice<f32, WarpIndex>)  [src/gpu/mod.rs]
int8_matvec_block(w: &[u32], row_scales: &[f32], x: &[f32], cols: u32, mut y: DisjointSlice<f32>)  [src/gpu/mod.rs]
int8_stride_sum(row_vectors: &[U32x4], quads: &[F32x4], first: usize, step: usize) -> f32  [src/gpu/mod.rs]
int8_matmul_wide(w: &[u32], row_scales: &[f32], x: &[f32], cols: u32, columns: u32, mut y: DisjointSlice<f32>)  [src/gpu/mod.rs]
int8_warp_sums(vectors: &[U32x4], quads: &[F32x4], groups: usize, first_row: usize, rows: usize, columns: usize, lane: usize) -> [[f32; ROUND_WIDTH]; INT8_WIDE_ROWS]  [src/gpu/mod.rs]
add_group_to_rows(mut sums: [[f32; ROUND_WIDTH]; INT8_WIDE_ROWS], words: [[u32; WORDS_PER_VECTOR]; INT8_WIDE_ROWS], quads: &[F32x4], group: usize, columns: usize) -> [[f32; ROUND_WIDTH]; INT8_WIDE_ROWS]  [src/gpu/mod.rs]
int8_matmul_block(w: &[u32], row_scales: &[f32], x: &[f32], cols: u32, columns: u32, mut y: DisjointSlice<f32>)  [src/gpu/mod.rs]
int8_matmul_block_pair(w_a: &[u32], scales_a: &[f32], w_b: &[u32], scales_b: &[f32], x: &[f32], mut y_a: DisjointSlice<f32>, mut y_b: DisjointSlice<f32>)  [src/gpu/mod.rs]
put_word(q: &mut DisjointSlice<u32>, at: usize, word: u32)  [src/gpu/mod.rs]
code_byte(value: f32, scale: f32) -> u32  [src/gpu/mod.rs]
pack_word(quad: [f32; FLOATS_PER_QUAD], scale: f32) -> u32  [src/gpu/mod.rs]
quantize_block_amax(quad: [f32; FLOATS_PER_QUAD]) -> f32  [src/gpu/mod.rs]
quantize_activation(x: &[f32], mut q: DisjointSlice<u32>)  [src/gpu/mod.rs]
dense_dot(weight: [u32; WORDS_PER_VECTOR], code: [u32; WORDS_PER_VECTOR]) -> i32  [src/gpu/mod.rs]
dense_column_sums(weights: &[U32x4], codes: &[U32x4], scales: &[u32], cols: usize, columns: usize, lane: usize) -> [f32; ROUND_WIDTH]  [src/gpu/mod.rs]
parity_sum(value: f32) -> f32  [src/gpu/mod.rs]
dense_row_totals(row_weights: &[U32x4], codes: &[U32x4], scales: &[u32], cols: usize, columns: usize, lane: usize) -> [f32; ROUND_WIDTH]  [src/gpu/mod.rs]
write_dense_totals(totals: [f32; ROUND_WIDTH], columns: usize, row: usize, rows: usize, row_scale: f32, y: &mut DisjointSlice<f32>)  [src/gpu/mod.rs]
dense_matmul(w: &[u32], row_scales: &[f32], q: &[u32], mut y: DisjointSlice<f32>)  [src/gpu/mod.rs]
dense_matmul_pair(w_a: &[u32], scales_a: &[f32], w_b: &[u32], scales_b: &[f32], q: &[u32], mut y_a: DisjointSlice<f32>, mut y_b: DisjointSlice<f32>)  [src/gpu/mod.rs]
int8_stride_sums(row_vectors: &[U32x4], quads: &[F32x4], columns: usize, first: usize, step: usize) -> [f32; ROUND_WIDTH]  [src/gpu/mod.rs]
add_word(sum: f32, word: u32, x_values: [f32; FLOATS_PER_QUAD]) -> f32  [src/gpu/mod.rs]
reduce_columns(sums: [f32; ROUND_WIDTH], columns: usize) -> [f32; ROUND_WIDTH]  [src/gpu/mod.rs]
reduce_half_columns(sums: [f32; ROUND_WIDTH], columns: usize) -> [f32; ROUND_WIDTH]  [src/gpu/mod.rs]
half_warp_sum(value: f32) -> f32  [src/gpu/mod.rs]
nvfp4_matvec(codes: &[u8], block_scales: &[u8], x: &[f32], tensor_scale: f32, cols: u32, first_row: u32, mut y: DisjointSlice<f32>)  [src/gpu/mod.rs]
fill_tables(fp4: *mut f32, fp8: *mut f32)  [src/gpu/mod.rs]
table_value(table: *const f32, code: u8) -> f32  [src/gpu/mod.rs]
byte_at(records: &[u32], at: usize) -> u8  [src/gpu/mod.rs]
block_scales(fp8: *const f32, records: &[u32], at: usize) -> [f32; 2]  [src/gpu/mod.rs]
byte_dot(byte: u8, fp4: *const f32, low: f32, high: f32) -> f32  [src/gpu/mod.rs]
word_dot(word: u32, quads: &[F32x4], first_quad: usize, fp4: *const f32) -> f32  [src/gpu/mod.rs]
vector_dot(vector: U32x4, quads: &[F32x4], first_quad: usize, fp4: *const f32, scales: [f32; 2]) -> f32  [src/gpu/mod.rs]
expert_records(home: u32, vram_records: &'a [u32], pinned_records: &'a [u32]) -> &'a [u32]  [src/gpu/mod.rs]
expert_slot(home: u32) -> usize  [src/gpu/mod.rs]
picked_ranks(plan: &[u32], distinct_expert: usize) -> [u32; ROUND_WIDTH]  [src/gpu/mod.rs]
experts_gate_up(vram_records: &[u32], pinned_records: &[u32], x: &[f32], plan: &[u32], factors: &[f32], record_bytes: u32, mut act: DisjointSlice<f32>)  [src/gpu/mod.rs]
experts_down(vram_records: &[u32], pinned_records: &[u32], act: &[f32], plan: &[u32], factors: &[f32], record_bytes: u32, mut out: DisjointSlice<f32>)  [src/gpu/mod.rs]
tile_run(records: &[u32], matrix: TileMatrix, row: usize, group: usize, quad: usize) -> TileRun  [src/gpu/mod.rs]
run_pair(run: TileRun, byte: usize) -> u32  [src/gpu/mod.rs]
k16_product(lo: TileRun, hi: TileRun, byte: usize, b: [u32; 2]) -> [f32; 4]  [src/gpu/mod.rs]
group_sums(lo: TileRun, hi: TileRun, b: [[u32; 2]; 4]) -> [f32; 4]  [src/gpu/mod.rs]
add_group(total: [f32; 4], group: [f32; 4]) -> [f32; 4]  [src/gpu/mod.rs]
activation_pair(x: &[f32], start: Option<usize>, at: usize) -> u32  [src/gpu/mod.rs]
activation_fragment(x: &[f32], start: Option<usize>, at: usize) -> [u32; 2]  [src/gpu/mod.rs]
group_fragments(x: &[f32], start: Option<usize>, first: usize) -> [[u32; 2]; 4]  [src/gpu/mod.rs]
gated(gate: f32, up: f32, scale: f32) -> f32  [src/gpu/mod.rs]
store_element(target: &mut DisjointSlice<f32>, plan: &[u32], distinct_expert: usize, column: usize, row: usize, width: usize, value: f32)  [src/gpu/mod.rs]
experts_gate_up_tiles(vram_records: &[u32], pinned_records: &[u32], x: &[f32], plan: &[u32], factors: &[f32], record_bytes: u32, mut act: DisjointSlice<f32>)  [src/gpu/mod.rs]
experts_down_tiles(vram_records: &[u32], pinned_records: &[u32], act: &[f32], plan: &[u32], factors: &[f32], record_bytes: u32, mut out: DisjointSlice<f32>)  [src/gpu/mod.rs]
rank_in_column(logits: &[f32], experts: usize, column: usize, t: usize) -> u32  [src/gpu/mod.rs]
ranks_of(logits: &[f32], experts: usize, columns: usize, t: usize) -> [u32; ROUND_WIDTH]  [src/gpu/mod.rs]
count_picks(ranks: &[u32; ROUND_WIDTH]) -> u32  [src/gpu/mod.rs]
flags_below(flags: *const u32, end: usize) -> u32  [src/gpu/mod.rs]
pick_experts(logits: &[f32], gate_up_scales: &[f32], down_scales: &[f32], homes: &[u32], mut plan: DisjointSlice<u32>, mut factors: DisjointSlice<f32>, mut counts: DisjointSlice<u32>)  [src/gpu/mod.rs]
moe_combine(out: &[f32], factors: &[f32], shared: &[f32], gate_logit: &[f32], mut block: DisjointSlice<f32>)  [src/gpu/mod.rs]
put(slots: &mut DisjointSlice<T>, index: usize, value: T)  [src/gpu/mod.rs]
word_at(mailbox: &mut DisjointSlice<u32>, index: usize) -> u32  [src/gpu/mod.rs]
compact_vram(picked_plan: &[u32], picked_factors: &[f32], plan: &mut DisjointSlice<u32>, factors: &mut DisjointSlice<f32>)  [src/gpu/mod.rs]
split_for_host(picked_plan: &[u32], picked_factors: &[f32], x: &[f32], mut plan: DisjointSlice<u32>, mut factors: DisjointSlice<f32>, mut mailbox: DisjointSlice<u32>, group: u32)  [src/gpu/mod.rs]
wait_for_host(mut mailbox: DisjointSlice<u32>, polls: u32)  [src/gpu/mod.rs]
merge_from_host(mailbox: &[u32], output_at: u32, mut out: DisjointSlice<f32>)  [src/gpu/mod.rs]
sigmoid(x: f32) -> f32  [src/gpu/mod.rs]
silu(x: f32) -> f32  [src/gpu/mod.rs]
signed_root(gate: f32) -> f32  [src/gpu/mod.rs]
scaled_silu(x: &[f32], divisor: f32, mut out: DisjointSlice<f32>)  [src/gpu/mod.rs]
rms_norm_groups(x: &[f32], weight: &[f32], group: u32, eps: f32, mut out: DisjointSlice<f32>)  [src/gpu/mod.rs]
hyper_mix_sum(up: &[f32], normed: &[f32], hc_count: f32, columns: u32, mut mixed: DisjointSlice<f32>)  [src/gpu/mod.rs]
hyper_inject(x: &[f32], block: &[f32], logits: &[f32], hc_count: f32, columns: u32, mut out: DisjointSlice<f32>)  [src/gpu/mod.rs]
hyper_inject_norm(x: &[f32], block: &[f32], logits: &[f32], norm_weight: &[f32], eps: f32, mut out: DisjointSlice<f32>, mut normed: DisjointSlice<f32>)  [src/gpu/mod.rs]
add(a: &[f32], b: &[f32], mut out: DisjointSlice<f32>)  [src/gpu/mod.rs]
ple_gated_value(key_normed: &[f32], query_normed: &[f32], value: &[f32], columns: u32, mut out: DisjointSlice<f32>)  [src/gpu/mod.rs]
conv_silu(x: &[f32], taps: &[f32], kernel_size: u32, dilation: u32, history: &[f32], mut out: DisjointSlice<f32>)  [src/gpu/mod.rs]
shift_history(x: &[f32], history: &[f32], mut next: DisjointSlice<f32>)  [src/gpu/mod.rs]
softplus(x: f32) -> f32  [src/gpu/mod.rs]
delta_net_step(mixed: &[f32], b: &[f32], a: &[f32], a_log: &[f32], dt_bias: &[f32], mut memory: DisjointSlice<f32>, mut core: DisjointSlice<f32>)  [src/gpu/mod.rs]
delta_conv_columns(qkv: &[f32], taps: &[f32], kernel_size: u32, history: &[f32], columns: u32, mut conv: DisjointSlice<f32>)  [src/gpu/mod.rs]
delta_history_commit(qkv: &[f32], kernel_size: u32, channels: u32, count: u32, layers: u32, mut history: DisjointSlice<f32>)  [src/gpu/mod.rs]
delta_net_columns(conv: &[f32], heads: &[f32], shape: &[u32], columns: u32, mode: u32, mut memory: DisjointSlice<f32>, mut core: DisjointSlice<f32>)  [src/gpu/mod.rs]
gated_rms_norm(core: &[f32], gate: &[f32], weight: &[f32], eps: f32, mut out: DisjointSlice<f32>)  [src/gpu/mod.rs]
split_query_gate(query_gate: &[f32], head_dim: u32, mut query: DisjointSlice<f32>, mut gate: DisjointSlice<f32>)  [src/gpu/mod.rs]
rotary(values: &[f32], inv_freq: &[f32], position: &[u32], head_dim: u32, mut out: DisjointSlice<f32>)  [src/gpu/mod.rs]
rotary_columns(values: &[f32], inv_freq: &[f32], positions: &[u32], head_dim: u32, mut out: DisjointSlice<f32>)  [src/gpu/mod.rs]
kv_append(src: &[f32], position: &[u32], mut cache: DisjointSlice<f32>)  [src/gpu/mod.rs]
kv_append_columns(src: &[f32], positions: &[u32], mut cache: DisjointSlice<f32>)  [src/gpu/mod.rs]
attend(query: &[f32], keys: &[f32], values: &[f32], head_dim: u32, kv_width: u32, position: &[u32], mut out: DisjointSlice<f32>)  [src/gpu/mod.rs]
attend_columns(query: &[f32], keys: &[f32], values: &[f32], head_dim: u32, kv_width: u32, positions: &[u32], mut out: DisjointSlice<f32>)  [src/gpu/mod.rs]
mul_sigmoid(core: &[f32], gate: &[f32], mut out: DisjointSlice<f32>)  [src/gpu/mod.rs]
swiglu(gate: &[f32], up: &[f32], up_offset: u32, mut act: DisjointSlice<f32>)  [src/gpu/mod.rs]
add_scaled(y: &[f32], scale: f32, mut out: DisjointSlice<f32>)  [src/gpu/mod.rs]
grouped_conv(x: &[f32], dynamic: &[f32], base: &[f32], stage: u32, group_size: u32, channels: u32, mut out: DisjointSlice<f32>)  [src/gpu/mod.rs]
add_sigmoid_scaled(y: &[f32], gate_logit: &[f32], mut out: DisjointSlice<f32>)  [src/gpu/mod.rs]
bf16_kernel_for(matrix: &Matrix) -> Bf16Kernel  [src/gpu/mod.rs]
int8_kernel_for(matrix: &Matrix) -> Int8Kernel  [src/gpu/mod.rs]
is_block_int8(matrix: &Matrix) -> bool  [src/gpu/mod.rs]
pairs_in_one_launch(a: &Matrix, b: &Matrix) -> bool  [src/gpu/mod.rs]
round_columns(what: &str, len: usize, per_column: usize) -> usize  [src/gpu/mod.rs]
checked_columns(name: &str, matrix: &Matrix, x_len: usize, y_len: usize) -> usize  [src/gpu/mod.rs]
matrix_bytes(matrix: &Matrix) -> usize  [src/gpu/mod.rs]
PickHomes.since(&self, before: &PickHomes) -> PickHomes  [src/gpu/mod.rs]
ExpertGroup.experts(&self) -> usize  [src/gpu/mod.rs]
ExpertGroup.bytes(&self) -> usize  [src/gpu/mod.rs]
ExpertGroup.record_bytes(&self) -> usize  [src/gpu/mod.rs]
is_matrix_in_vram(tensor: &Tensor) -> bool  [src/gpu/mod.rs]
is_dflash_matrix(tensor: &Tensor) -> bool  [src/gpu/mod.rs]
bf16_matrix_on_card(stream: &Stream, tensor: &Tensor, bytes: &[u8]) -> Result<Matrix, String>  [src/gpu/mod.rs]
int8_matrix_on_card(stream: &Stream, tensor: &Tensor, bytes: &[u8]) -> Result<Matrix, String>  [src/gpu/mod.rs]
int8_matrix(bytes: &[u8], cols: usize) -> Int8Rows  [src/gpu/mod.rs]
Gpu.start() -> Result<Gpu, String>  [src/gpu/mod.rs]
Gpu.options(&self) -> PlacementOptions  [src/gpu/mod.rs]
Gpu.open(weights: &WeightSet) -> Result<Gpu, String>  [src/gpu/mod.rs]
Gpu.open_with_use(weights: &WeightSet, expert_vram_bytes: Option<usize>, uses: Option<&ExpertUse>) -> Result<Gpu, String>  [src/gpu/mod.rs]
Gpu.open_with_dflash(weights: &WeightSet, expert_vram_bytes: Option<usize>, uses: Option<&ExpertUse>, dflash: Option<&WeightSet>) -> Result<Gpu, String>  [src/gpu/mod.rs]
Gpu.open_with_options(weights: &WeightSet, expert_vram_bytes: Option<usize>, uses: Option<&ExpertUse>, dflash: Option<&WeightSet>, options: PlacementOptions) -> Result<Gpu, String>  [src/gpu/mod.rs]
Gpu.load_weights(&mut self, weights: &WeightSet, expert_vram_bytes: Option<usize>, uses: Option<&ExpertUse>, dflash: Option<&WeightSet>) -> Result<(), String>  [src/gpu/mod.rs]
Gpu.load_groups(&mut self, weights: &WeightSet, groups: Vec<ExpertGroup>, expert_vram_bytes: Option<usize>, uses: Option<&ExpertUse>, dflash: Option<&WeightSet>) -> Result<(), String>  [src/gpu/mod.rs]
Gpu.upload_weights(&mut self, weights: &WeightSet, eight_bit: bool, dflash: Option<&WeightSet>) -> Result<(), String>  [src/gpu/mod.rs]
Gpu.upload_matrices(&mut self, weights: &WeightSet, eight_bit: bool, with_mtp: bool) -> Result<(), String>  [src/gpu/mod.rs]
Gpu.upload_dflash(&mut self, dflash: Option<&WeightSet>) -> Result<(), String>  [src/gpu/mod.rs]
Gpu.place_groups(&mut self, weights: &WeightSet, groups: Vec<ExpertGroup>, expert_vram_bytes: Option<usize>, order: &[(usize, usize)], reserve: usize) -> Result<(), String>  [src/gpu/mod.rs]
Gpu.place_drafter(&mut self, weights: &WeightSet, drafter: Vec<ExpertGroup>) -> Result<(), String>  [src/gpu/mod.rs]
Gpu.place_by_budget(&mut self, weights: &WeightSet, groups: Vec<ExpertGroup>, budget_bytes: usize, order: &[(usize, usize)]) -> Result<(), String>  [src/gpu/mod.rs]
Gpu.place_each(&mut self, weights: &WeightSet, groups: Vec<ExpertGroup>, in_vram: &[Vec<bool>]) -> Result<(), String>  [src/gpu/mod.rs]
Gpu.place_group(&mut self, weights: &WeightSet, group: ExpertGroup, in_vram: &[bool]) -> Result<(), String>  [src/gpu/mod.rs]
Gpu.upload_vram(&self, group: &ExpertGroup, numbers: &[usize]) -> Result<Option<DeviceBuffer<u32>>, String>  [src/gpu/mod.rs]
Gpu.pin_records(&self, group: &ExpertGroup, numbers: &[usize], spare_slots: usize) -> Result<Option<PinnedHostBuffer<u8>>, String>  [src/gpu/mod.rs]
Gpu.insert_layer(&mut self, group: ExpertGroup, in_vram: &[bool], vram: Option<DeviceBuffer<u32>>, pinned: Option<PinnedHostBuffer<u8>>, spare_slots: usize)  [src/gpu/mod.rs]
Gpu.placement(&self) -> &Placement  [src/gpu/mod.rs]
Gpu.read_matvec(&self, name: &str, x: &[f32], launch: impl FnOnce(&DeviceBuffer<f32>, &mut DeviceBuffer<f32>)) -> Vec<f32>  [src/gpu/mod.rs]
Gpu.matvec(&self, name: &str, x: &[f32]) -> Vec<f32>  [src/gpu/mod.rs]
Gpu.matvec_with(&self, name: &str, x: &[f32], kernel: Bf16Kernel) -> Vec<f32>  [src/gpu/mod.rs]
Gpu.matvec_int8_with(&self, name: &str, x: &[f32], kernel: Int8Kernel) -> Vec<f32>  [src/gpu/mod.rs]
Gpu.matmul_int8_with(&self, name: &str, x: &[f32], kernel: Int8Kernel) -> Vec<f32>  [src/gpu/mod.rs]
Gpu.matrix(&self, name: &str) -> &Matrix  [src/gpu/mod.rs]
Gpu.multiply(&self, name: &str, x: &DeviceBuffer<f32>, y: &mut DeviceBuffer<f32>)  [src/gpu/mod.rs]
Gpu.multiply_pair(&self, a: &str, b: &str, x: &DeviceBuffer<f32>, y_a: &mut DeviceBuffer<f32>, y_b: &mut DeviceBuffer<f32>)  [src/gpu/mod.rs]
Gpu.launch_bf16(&self, kernel: Bf16Kernel, matrix: &Matrix, x: &DeviceBuffer<f32>, y: &mut DeviceBuffer<f32>)  [src/gpu/mod.rs]
Gpu.launch_int8(&self, kernel: Int8Kernel, matrix: &Matrix, x: &DeviceBuffer<f32>, y: &mut DeviceBuffer<f32>)  [src/gpu/mod.rs]
Gpu.launch_int8_matmul(&self, kernel: Int8Kernel, matrix: &Matrix, x: &DeviceBuffer<f32>, y: &mut DeviceBuffer<f32>)  [src/gpu/mod.rs]
Gpu.launch_int8_pair(&self, a: &Matrix, b: &Matrix, x: &DeviceBuffer<f32>, y_a: &mut DeviceBuffer<f32>, y_b: &mut DeviceBuffer<f32>)  [src/gpu/mod.rs]
Gpu.matvec_bf16(&self, bytes: &[u8], rows: usize, cols: usize, x: &[f32]) -> Vec<f32>  [src/gpu/mod.rs]
Gpu.multiply_bf16_expert(&self, bytes: &[u8], rows: usize, cols: usize, x: &DeviceBuffer<f32>, y: &mut DeviceBuffer<f32>)  [src/gpu/mod.rs]
Gpu.expert_work(&self, inner: usize, hidden: usize) -> Result<ExpertWork, String>  [src/gpu/mod.rs]
Gpu.expert_layer(&self, group: &str) -> &ExpertLayer  [src/gpu/mod.rs]
Gpu.choose_experts(&self, group: &str, router: &DeviceBuffer<f32>, work: &mut ExpertWork)  [src/gpu/mod.rs]
Gpu.pick(&self, group: &str, router: &DeviceBuffer<f32>, plan: &mut DeviceBuffer<u32>, factors: &mut DeviceBuffer<f32>, counts: &mut HashMap<String, DeviceBuffer<u32>>)  [src/gpu/mod.rs]
Gpu.host_fits(&self, work: &ExpertWork) -> bool  [src/gpu/mod.rs]
Gpu.choose_experts_split(&self, group: &str, router: &DeviceBuffer<f32>, x: &DeviceBuffer<f32>, work: &mut ExpertWork)  [src/gpu/mod.rs]
Gpu.merge_host_experts(&self, work: &mut ExpertWork)  [src/gpu/mod.rs]
Gpu.check_host_experts(&self)  [src/gpu/mod.rs]
Gpu.host(&self) -> Option<&HostExperts>  [src/gpu/mod.rs]
Gpu.host_mut(&mut self) -> Option<&mut HostExperts>  [src/gpu/mod.rs]
Gpu.count_tables(&self, work: &'a ExpertWork) -> Vec<(&'a String, &'a DeviceBuffer<u32>)>  [src/gpu/mod.rs]
Gpu.read_counts(&self, work: &ExpertWork) -> ExpertUse  [src/gpu/mod.rs]
Gpu.read_pick_homes(&self, work: &ExpertWork) -> PickHomes  [src/gpu/mod.rs]
Gpu.pinned_view(&self, records: &PinnedHostBuffer<T>) -> DeviceBuffer<u32>  [src/gpu/mod.rs]
Gpu.view_of(&self, buffer: &DeviceBuffer<T>, first: usize, len: usize) -> DeviceBuffer<T>  [src/gpu/mod.rs]
Gpu.multiply_experts(&self, group: &str, x: &DeviceBuffer<f32>, work: &mut ExpertWork)  [src/gpu/mod.rs]
Gpu.combine_experts(&self, work: &ExpertWork, shared: &DeviceBuffer<f32>, gate_logit: &DeviceBuffer<f32>, block: &mut DeviceBuffer<f32>)  [src/gpu/mod.rs]
Gpu.begin_capture(&self) -> Capture  [src/gpu/mod.rs]
Gpu.end_capture(&self, mut capture: Capture) -> Result<TokenGraph, String>  [src/gpu/mod.rs]
Gpu.launch_graph(&self, graph: &TokenGraph)  [src/gpu/mod.rs]
Gpu.launch(&self, graph: &TokenGraph)  [src/gpu/mod.rs]
Gpu.start_timer(&self)  [src/gpu/mod.rs]
Gpu.timer_on(&self) -> bool  [src/gpu/mod.rs]
Gpu.take_timings(&self) -> Timings  [src/gpu/mod.rs]
Gpu.mark(&self, part: Part)  [src/gpu/mod.rs]
Gpu.count_reads(&self, bytes: usize)  [src/gpu/mod.rs]
Gpu.host_time(&self, part: Part, work: impl FnOnce() -> T) -> T  [src/gpu/mod.rs]
Gpu.is_capturing(&self) -> bool  [src/gpu/mod.rs]
Gpu.with_timer(&self, record: impl FnOnce(&mut Timer))  [src/gpu/mod.rs]
Gpu.take_marks(&self) -> Vec<(Part, u64)>  [src/gpu/mod.rs]
TokenGraph.drop(&mut self)  [src/gpu/mod.rs]
Capture.drop(&mut self)  [src/gpu/mod.rs]
reserve_bytes(dflash: bool, low: bool) -> usize  [src/gpu/mod.rs]
expert_budget(expert_vram_bytes: Option<usize>, reserve: usize) -> Result<usize, String>  [src/gpu/mod.rs]
free_vram_bytes() -> Result<usize, String>  [src/gpu/mod.rs]
expert_groups(weights: &WeightSet) -> Result<Vec<ExpertGroup<'_>>, String>  [src/gpu/mod.rs]
expert_source(weights: &'a WeightSet, tensor: &Tensor) -> Result<ExpertSource<'a>, String>  [src/gpu/mod.rs]
group_by_layer(sources: Vec<ExpertSource<'_>>) -> Result<Vec<ExpertGroup<'_>>, String>  [src/gpu/mod.rs]
expert_group(name: String, members: Vec<ExpertSource<'a>>) -> Result<ExpertGroup<'a>, String>  [src/gpu/mod.rs]
fits_together(gate_up: &ExpertSource, down: &ExpertSource) -> bool  [src/gpu/mod.rs]
in_vram_by_group(groups: &[ExpertGroup], budget_bytes: usize, order: &[(usize, usize)]) -> Vec<Vec<bool>>  [src/gpu/mod.rs]
split_numbers(in_vram: &[bool]) -> (Vec<usize>, Vec<usize>)  [src/gpu/mod.rs]
homes_of(in_vram: &[bool]) -> Vec<u32>  [src/gpu/mod.rs]
write_records(target: &mut [u8], group: &ExpertGroup, numbers: &[usize])  [src/gpu/mod.rs]
copy_expert(out: &mut [u8], source: &[u8], number: usize)  [src/gpu/mod.rs]
group_name(tensor_name: &str) -> &str  [src/gpu/mod.rs]
layer_number(group: &str) -> usize  [src/gpu/mod.rs]
Steps.from_names(text: &str) -> Result<Steps, String>  [src/gpu/model.rs]
Steps.from_list(text: &str) -> Result<Steps, String>  [src/gpu/model.rs]
Steps.from_environment() -> Result<Steps, String>  [src/gpu/model.rs]
Steps.swaps_on(&self) -> bool  [src/gpu/model.rs]
unknown_step(bad: &str) -> String  [src/gpu/model.rs]
GpuModel.open(dir: &str) -> Result<GpuModel, String>  [src/gpu/model.rs]
GpuModel.open_with_budget(dir: &str, budget: Option<usize>) -> Result<GpuModel, String>  [src/gpu/model.rs]
GpuModel.open_with_dflash(dir: &str, budget: Option<usize>, dflash_dir: Option<&str>) -> Result<GpuModel, String>  [src/gpu/model.rs]
GpuModel.new_state(&self) -> GpuState  [src/gpu/model.rs]
GpuModel.expert_use(&self, state: &GpuState) -> ExpertUse  [src/gpu/model.rs]
GpuModel.pick_homes(&self, state: &GpuState) -> PickHomes  [src/gpu/model.rs]
GpuModel.attention_read_bytes(&self, state: &GpuState) -> u64  [src/gpu/model.rs]
GpuModel.start_timer(&self)  [src/gpu/model.rs]
GpuModel.take_timings(&self) -> Timings  [src/gpu/model.rs]
GpuModel.placement(&self) -> &Placement  [src/gpu/model.rs]
GpuModel.has_drafter(&self) -> bool  [src/gpu/model.rs]
GpuModel.has_dflash(&self) -> bool  [src/gpu/model.rs]
GpuModel.draft_width(&self) -> usize  [src/gpu/model.rs]
GpuModel.streams_len(&self) -> usize  [src/gpu/model.rs]
GpuModel.experts_count(&self) -> usize  [src/gpu/model.rs]
GpuModel.ple_history_len(&self) -> usize  [src/gpu/model.rs]
GpuModel.kept(&self) -> Kept  [src/gpu/model.rs]
GpuModel.ensure_saved(&self, kept: &mut Kept, count: usize)  [src/gpu/model.rs]
GpuModel.new_round(&self, columns: usize, check: bool) -> Round  [src/gpu/model.rs]
GpuModel.new_dflash_round(&self, config: &DflashConfig, columns: usize) -> DflashRound  [src/gpu/model.rs]
GpuModel.new_fuse(&self, columns: usize) -> Fuse  [src/gpu/model.rs]
GpuModel.new_check(&self, columns: usize) -> Check  [src/gpu/model.rs]
GpuModel.quantized_input(&self, x: &DeviceBuffer<f32>, quantized: &'a mut Quantized) -> Option<&'a Quantized>  [src/gpu/model.rs]
GpuModel.moe_scratch(&self, columns: usize) -> MoeScratch  [src/gpu/model.rs]
GpuModel.delta_pool(&self) -> DeltaPool  [src/gpu/model.rs]
GpuModel.delta_layer_indices(&self) -> Vec<usize>  [src/gpu/model.rs]
GpuModel.delta_layers(&self, pool: &DeltaPool) -> HashMap<usize, DeltaNetLayer>  [src/gpu/model.rs]
GpuModel.delta_memory_len(&self) -> usize  [src/gpu/model.rs]
GpuModel.delta_history_len(&self) -> usize  [src/gpu/model.rs]
GpuModel.delta_heads_len(&self) -> usize  [src/gpu/model.rs]
GpuModel.delta_scratch(&self, columns: usize, saves: bool) -> DeltaNetScratch  [src/gpu/model.rs]
GpuModel.delta_channels(&self) -> usize  [src/gpu/model.rs]
GpuModel.attention_layers(&self) -> HashMap<usize, AttentionLayer>  [src/gpu/model.rs]
GpuModel.dflash_layers(&self) -> Vec<AttentionLayer>  [src/gpu/model.rs]
GpuModel.layer_kind(&self, layer: usize) -> LayerKind  [src/gpu/model.rs]
GpuModel.attention_layer(&self, width: usize) -> AttentionLayer  [src/gpu/model.rs]
GpuModel.attention_scratch(&self, columns: usize) -> AttentionScratch  [src/gpu/model.rs]
GpuModel.ple_scratch(&self, layer: usize, columns: usize, saves: bool) -> PleScratch  [src/gpu/model.rs]
GpuModel.tensor(&self, name: &str) -> &Tensor  [src/gpu/model.rs]
GpuModel.zeroed(&self, len: usize) -> DeviceBuffer<f32>  [src/gpu/model.rs]
GpuModel.column(&self, buffer: &DeviceBuffer<T>, index: usize, columns: usize) -> DeviceBuffer<T>  [src/gpu/model.rs]
GpuModel.ple(&self, layer: usize, state: &mut PleState, scratch: &mut PleScratch, columns: usize, x: &DeviceBuffer<f32>, out: &mut DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.ple_gated(&self, layer: usize, x: &DeviceBuffer<f32>, scratch: &mut PleScratch, columns: usize)  [src/gpu/model.rs]
GpuModel.ple_conv(&self, layer: usize, state: &mut PleState, scratch: &mut PleScratch, columns: usize)  [src/gpu/model.rs]
GpuModel.rms_norm(&self, x: &DeviceBuffer<f32>, weight: &str, group: usize, out: &mut DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.rms_norm_with(&self, x: &DeviceBuffer<f32>, weight: &DeviceBuffer<f32>, group: usize, out: &mut DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.add(&self, a: &DeviceBuffer<f32>, b: &DeviceBuffer<f32>, out: &mut DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.hyper_mix(&self, mix: &mut Mix, columns: usize, layer: usize, name: &str, x: &DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.final_mix(&self, state: &mut GpuState)  [src/gpu/model.rs]
GpuModel.scores(&self, state: &mut GpuState) -> Vec<f32>  [src/gpu/model.rs]
GpuModel.lm_head(&self, mix: &mut Mix, logits: &mut DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.mix(&self, mix: &mut Mix, columns: usize, prefix: &str, x: &DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.read_normed(&self, mix: &mut Mix, prefix: &str, x: &DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.finish_mix(&self, mix: &mut Mix, columns: usize, prefix: &str)  [src/gpu/model.rs]
GpuModel.inject(&self, x: &DeviceBuffer<f32>, block: &DeviceBuffer<f32>, logits: &DeviceBuffer<f32>, columns: usize, out: &mut DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.run_layer(&self, kept: &mut Kept, round: &mut Round, layer: usize)  [src/gpu/model.rs]
GpuModel.inject_norm(&self, mix: &mut Mix, x: &DeviceBuffer<f32>, block: &DeviceBuffer<f32>, out: &mut DeviceBuffer<f32>, norm: &str)  [src/gpu/model.rs]
GpuModel.next_read_norm(&self, layer: usize, check: Option<&Check>) -> Option<String>  [src/gpu/model.rs]
GpuModel.save_tap(&self, dflash: &mut Option<DflashRound>, layer: usize, columns: usize, mixed: &DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.block_output(&self, layer: usize, kept: &mut Kept, delta: &'a mut DeltaNetScratch, attention: &'a mut AttentionScratch, columns: usize, x: &DeviceBuffer<f32>) -> &'a DeviceBuffer<f32>  [src/gpu/model.rs]
GpuModel.delta_net(&self, layer: usize, state: &mut DeltaNetLayer, delta: &mut DeltaNetScratch, columns: usize, x: &DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.delta_net_pooled(&self, layer: usize, state: &mut DeltaNetLayer, pool: &DeltaPool, delta: &mut DeltaNetScratch, columns: usize, x: &DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.delta_logs(&self, pool: &DeltaPool, index: usize, columns: usize) -> DeltaLogs  [src/gpu/model.rs]
GpuModel.delta_conv_pooled(&self, layer: usize, state: &mut DeltaNetLayer, logs: &mut DeltaLogs, delta: &DeltaNetScratch, columns: usize)  [src/gpu/model.rs]
GpuModel.delta_step_pooled(&self, state: &mut DeltaNetLayer, pool: &DeltaPool, logs: &DeltaLogs, delta: &mut DeltaNetScratch, columns: usize)  [src/gpu/model.rs]
GpuModel.delta_conv(&self, layer: usize, state: &mut DeltaNetLayer, delta: &mut DeltaNetScratch, columns: usize)  [src/gpu/model.rs]
GpuModel.delta_step(&self, layer: usize, state: &mut DeltaNetLayer, delta: &mut DeltaNetScratch, columns: usize)  [src/gpu/model.rs]
GpuModel.delta_gated_norm(&self, layer: usize, delta: &mut DeltaNetScratch)  [src/gpu/model.rs]
GpuModel.attention(&self, layer: usize, cache: &mut AttentionLayer, scratch: &mut AttentionScratch, columns: usize, x: &DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.attention_column(&self, cache: &mut AttentionLayer, scratch: &mut AttentionScratch, index: usize, columns: usize)  [src/gpu/model.rs]
GpuModel.attention_columns(&self, cache: &mut AttentionLayer, scratch: &mut AttentionScratch)  [src/gpu/model.rs]
GpuModel.split_query_gate(&self, scratch: &mut AttentionScratch)  [src/gpu/model.rs]
GpuModel.rotary(&self, values: &DeviceBuffer<f32>, position: &DeviceBuffer<u32>, out: &mut DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.rotary_with(&self, values: &DeviceBuffer<f32>, inv_freq: &DeviceBuffer<f32>, head_dim: usize, position: &DeviceBuffer<u32>, out: &mut DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.kv_append(&self, src: &DeviceBuffer<f32>, position: &DeviceBuffer<u32>, cache: &mut DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.attend(&self, query: &DeviceBuffer<f32>, cache: &AttentionLayer, position: &DeviceBuffer<u32>, core: &mut DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.attend_with(&self, query: &DeviceBuffer<f32>, cache: &AttentionLayer, head_dim: usize, kv_width: usize, position: &DeviceBuffer<u32>, core: &mut DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.rotary_columns(&self, values: &DeviceBuffer<f32>, inv_freq: &DeviceBuffer<f32>, head_dim: usize, positions: &DeviceBuffer<u32>, out: &mut DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.kv_append_columns(&self, src: &DeviceBuffer<f32>, positions: &DeviceBuffer<u32>, cache: &mut DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.attend_columns(&self, query: &DeviceBuffer<f32>, cache: &AttentionLayer, positions: &DeviceBuffer<u32>, core: &mut DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.mul_sigmoid(&self, scratch: &mut AttentionScratch)  [src/gpu/model.rs]
GpuModel.moe(&self, kept: &mut Kept, scratch: &mut MoeScratch, layer: usize, x: &DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.read_router(&self, host: &mut PinnedHostBuffer<f32>, router: &DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.moe_batched(&self, experts: &mut ExpertWork, scratch: &mut MoeScratch, layer: usize, x: &DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.moe_one_by_one(&self, scratch: &mut MoeScratch, layer: usize, chosen: &[(usize, f32)], x: &DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.routed_expert(&self, scratch: &mut MoeScratch, layer: usize, number: usize, x: &DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.shared_expert(&self, scratch: &mut MoeScratch, layer: usize, x: &DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.expert_multiply(&self, name: &str, number: usize, x: &DeviceBuffer<f32>, y: &mut DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.swiglu(&self, gate: &DeviceBuffer<f32>, up: &DeviceBuffer<f32>, up_offset: usize, act: &mut DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.add_scaled(&self, y: &DeviceBuffer<f32>, scale: f32, out: &mut DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.add_sigmoid_scaled(&self, y: &DeviceBuffer<f32>, gate_logit: &DeviceBuffer<f32>, out: &mut DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.stage_round(&self, kept: &mut Kept, round: &mut Round, tokens: &[u32])  [src/gpu/model.rs]
GpuModel.stage_head(&self, position: usize, inputs: &mut Inputs, tokens: &[u32])  [src/gpu/model.rs]
GpuModel.stage_ple_rows(&self, kept: &mut Kept, inputs: &mut Inputs, tokens: &[u32])  [src/gpu/model.rs]
GpuModel.stage_rows_at_once(&self, kept: &mut Kept, inputs: &mut Inputs, tokens: &[u32])  [src/gpu/model.rs]
GpuModel.stage_rows_per_token(&self, kept: &mut Kept, inputs: &mut Inputs, tokens: &[u32])  [src/gpu/model.rs]
GpuModel.upload_inputs(&self, round: &mut Round)  [src/gpu/model.rs]
GpuModel.upload_head(&self, round: &mut Round)  [src/gpu/model.rs]
GpuModel.upload_ple_rows(&self, round: &mut Round)  [src/gpu/model.rs]
GpuModel.upload_fuse_embedding(&self, round: &mut Round)  [src/gpu/model.rs]
GpuModel.copy_back(&self, source: &DeviceBuffer<T>, target: &mut DeviceBuffer<T>)  [src/gpu/model.rs]
GpuModel.upload(&self, host: &PinnedHostBuffer<T>, device: &mut DeviceBuffer<T>)  [src/gpu/model.rs]
GpuModel.run_round(&self, kept: &mut Kept, round: &mut Round, out: &mut DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.run_layers(&self, kept: &mut Kept, round: &mut Round, layers: Range<usize>)  [src/gpu/model.rs]
GpuModel.run_after_layers(&self, kept: &mut Kept, round: &mut Round, out: &mut DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.fill_context(&self, drafter: &Dflash, fill: &mut DflashRound)  [src/gpu/model.rs]
GpuModel.run_dflash_fill(&self, kept: &mut Kept, round: &mut Round)  [src/gpu/model.rs]
GpuModel.run_check(&self, round: &mut Round)  [src/gpu/model.rs]
GpuModel.gather_hidden(&self, round: &mut Round, previous: &DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.fuse(&self, round: &mut Round)  [src/gpu/model.rs]
GpuModel.run_mtp(&self, kept: &mut Kept, round: &mut Round)  [src/gpu/model.rs]
GpuModel.capture_round(&self, kept: &mut Kept, round: &mut Round, out: &mut DeviceBuffer<f32>) -> TokenGraph  [src/gpu/model.rs]
GpuModel.capture_head(&self, kept: &mut Kept, round: &mut Round, split: usize) -> TokenGraph  [src/gpu/model.rs]
GpuModel.capture_tail(&self, kept: &mut Kept, round: &mut Round, out: &mut DeviceBuffer<f32>, split: usize) -> TokenGraph  [src/gpu/model.rs]
GpuModel.feed_lane(&self, kept: &mut Kept, round: &mut Round, out: &mut DeviceBuffer<f32>, tokens: &[u32], capture: bool)  [src/gpu/model.rs]
GpuModel.feed_whole(&self, kept: &mut Kept, round: &mut Round, out: &mut DeviceBuffer<f32>, tokens: &[u32], capture: bool)  [src/gpu/model.rs]
GpuModel.feed_overlapped(&self, kept: &mut Kept, round: &mut Round, out: &mut DeviceBuffer<f32>, tokens: &[u32], split: usize)  [src/gpu/model.rs]
GpuModel.finish_round(&self, kept: &mut Kept, columns: usize)  [src/gpu/model.rs]
GpuModel.feed_in_round(&self, state: &mut GpuState, tokens: &[u32], capture: bool)  [src/gpu/model.rs]
GpuModel.feed_round_with(&self, state: &mut GpuState, tokens: &[u32], capture: bool)  [src/gpu/model.rs]
GpuModel.feed(&self, state: &mut GpuState, token: u32)  [src/gpu/model.rs]
GpuModel.feed_round(&self, state: &mut GpuState, tokens: &[u32])  [src/gpu/model.rs]
GpuModel.feed_round_eager(&self, state: &mut GpuState, tokens: &[u32])  [src/gpu/model.rs]
GpuModel.check(&self, state: &mut GpuState, tokens: &[u32]) -> Vec<Vec<f32>>  [src/gpu/model.rs]
GpuModel.check_eager(&self, state: &mut GpuState, tokens: &[u32]) -> Vec<Vec<f32>>  [src/gpu/model.rs]
GpuModel.check_with(&self, state: &mut GpuState, tokens: &[u32], capture: bool) -> Vec<Vec<f32>>  [src/gpu/model.rs]
GpuModel.check_rows(&self, round: &Round) -> Vec<Vec<f32>>  [src/gpu/model.rs]
GpuModel.settle(&self, state: &mut GpuState)  [src/gpu/model.rs]
GpuModel.commit_delta(&self, kept: &mut Kept, count: usize)  [src/gpu/model.rs]
GpuModel.keep(&self, state: &mut GpuState, count: usize)  [src/gpu/model.rs]
GpuModel.roll_back(&self, state: &mut GpuState, pending: &Pending, count: usize)  [src/gpu/model.rs]
GpuModel.stage_draft(&self, kept: &Kept, round: &mut Round, token: u32)  [src/gpu/model.rs]
GpuModel.run_draft(&self, kept: &mut Kept, round: &mut Round, previous: &DeviceBuffer<f32>, logits: &mut DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.capture_draft(&self, kept: &mut Kept, round: &mut Round, previous: &DeviceBuffer<f32>, logits: &mut DeviceBuffer<f32>) -> TokenGraph  [src/gpu/model.rs]
GpuModel.draft_with(&self, state: &mut GpuState, token: u32, capture: bool) -> u32  [src/gpu/model.rs]
GpuModel.draft(&self, state: &mut GpuState, token: u32) -> u32  [src/gpu/model.rs]
GpuModel.draft_eager(&self, state: &mut GpuState, token: u32) -> u32  [src/gpu/model.rs]
GpuModel.new_block(&self, drafter: &Dflash) -> Block  [src/gpu/model.rs]
GpuModel.stage_block(&self, drafter: &Dflash, kept: &Kept, block: &mut Block, token: u32)  [src/gpu/model.rs]
GpuModel.grouped_conv(&self, x: &DeviceBuffer<f32>, dynamic: &DeviceBuffer<f32>, base: &DeviceBuffer<f32>, stage: u32, out: &mut DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.block_column(&self, drafter: &Dflash, cache: &mut AttentionLayer, block: &mut Block, index: usize)  [src/gpu/model.rs]
GpuModel.block_attention(&self, drafter: &Dflash, layer: usize, cache: &mut AttentionLayer, block: &mut Block)  [src/gpu/model.rs]
GpuModel.block_mlp(&self, drafter: &Dflash, layer: usize, block: &mut Block)  [src/gpu/model.rs]
GpuModel.block_scores(&self, drafter: &Dflash, block: &mut Block)  [src/gpu/model.rs]
GpuModel.run_block(&self, drafter: &Dflash, kept: &mut Kept, block: &mut Block)  [src/gpu/model.rs]
GpuModel.capture_block(&self, drafter: &Dflash, kept: &mut Kept, block: &mut Block) -> TokenGraph  [src/gpu/model.rs]
GpuModel.pick_block(&self, drafter: &Dflash, token: u32, block: &Block) -> Vec<u32>  [src/gpu/model.rs]
GpuModel.draft_block_with(&self, state: &mut GpuState, token: u32, capture: bool) -> Vec<u32>  [src/gpu/model.rs]
GpuModel.draft_block(&self, state: &mut GpuState, token: u32) -> Vec<u32>  [src/gpu/model.rs]
GpuModel.draft_block_eager(&self, state: &mut GpuState, token: u32) -> Vec<u32>  [src/gpu/model.rs]
GpuModel.feed_fed(&self, state: &mut GpuState, token: u32, key_layers: &[Vec<f32>]) -> Vec<Vec<f32>>  [src/gpu/model.rs]
GpuModel.forget(&self) -> Result<(), String>  [src/gpu/model.rs]
report_placement(placement: &Placement, uses: Option<&ExpertUse>)  [src/gpu/model.rs]
layer_prefix(layer: usize) -> String  [src/gpu/model.rs]
mlp_name(layer: usize, part: &str) -> String  [src/gpu/model.rs]
delta_name(layer: usize, part: &str) -> String  [src/gpu/model.rs]
attention_name(layer: usize, part: &str) -> String  [src/gpu/model.rs]
dflash_layer_name(layer: usize, part: &str) -> String  [src/gpu/model.rs]
check_round_limit(position: usize, columns: usize)  [src/gpu/model.rs]
check_kernel_limits(config: &Config) -> Result<(), String>  [src/gpu/model.rs]
check_expert_limits(config: &Config, four_bit_experts: Option<&Tensor>) -> Result<(), String>  [src/gpu/model.rs]
query_width(config: &Config) -> usize  [src/gpu/model.rs]
key_value_width(config: &Config) -> usize  [src/gpu/model.rs]
dflash_key_value_width(config: &DflashConfig) -> usize  [src/gpu/model.rs]
inverse_frequencies(rotary_dims: usize, rope_theta: f32) -> Vec<f32>  [src/gpu/model.rs]
small_weights(stream: &Stream, weights: &WeightSet) -> Result<HashMap<String, DeviceBuffer<f32>>, String>  [src/gpu/model.rs]
is_small_weight(tensor: &Tensor) -> bool  [src/gpu/model.rs]
advise_random_reads(weights: &WeightSet) -> Result<(), String>  [src/gpu/model.rs]
is_random_read(tensor: &Tensor) -> bool  [src/gpu/model.rs]
read_warm_tables(weights: &WeightSet, dflash: Option<&Dflash>) -> Result<(), String>  [src/gpu/model.rs]
read_codebooks(drafter: &Dflash) -> Result<(), String>  [src/gpu/model.rs]
is_warm_table(tensor: &Tensor) -> bool  [src/gpu/model.rs]
select(anchor: u32, logits: &[&[f32]], projected: &[&[f32]], top_k: usize, predecessor: &[u8], successor: &[u8]) -> Vec<u32>  [src/gpu/selector.rs]
top_candidates(row: &[f32], top_k: usize) -> Vec<(u32, f32)>  [src/gpu/selector.rs]
ranking(a: &(u32, f32), b: &(u32, f32)) -> Ordering  [src/gpu/selector.rs]
best_candidate(options: &[(u32, f32)], before: &[f32], projected: &[f32], successor: &[u8]) -> (u32, f32)  [src/gpu/selector.rs]
path_score(before: &[f32], projected: &[f32], after: &[f32]) -> f32  [src/gpu/selector.rs]
codebook_row(codebook: &[u8], id: u32, rank: usize) -> Vec<f32>  [src/gpu/selector.rs]
Usage.new(layers: usize, experts: usize) -> Usage  [src/gpu/swaps.rs]
Usage.add_round(&mut self, picks: &[Vec<u32>])  [src/gpu/swaps.rs]
Usage.choose(&self, in_vram: &[Vec<bool>], spares: &[usize], most: usize) -> Vec<Swap>  [src/gpu/swaps.rs]
layer_swaps(layer: usize, usage: &[f32], in_vram: &[bool], spares: usize) -> Vec<Found>  [src/gpu/swaps.rs]
SwapLayer.new(group: String, homes: Vec<u32>, spare: Vec<usize>) -> SwapLayer  [src/gpu/swaps.rs]
Swaps.new(copy: Arc<Stream>) -> Swaps  [src/gpu/swaps.rs]
Swaps.add_layer(&mut self, layer: SwapLayer)  [src/gpu/swaps.rs]
Swaps.restart_counts(&mut self)  [src/gpu/swaps.rs]
Swaps.take_picks(&mut self, totals: &[Vec<u32>]) -> Vec<Vec<u32>>  [src/gpu/swaps.rs]
land(swaps: &mut Swaps) -> bool  [src/gpu/swaps.rs]
slot_of(home: u32) -> usize  [src/gpu/swaps.rs]
copy_out_of_vram(card: &ExpertLayer, copy: &Stream, vram_slot: usize, spare: usize)  [src/gpu/swaps.rs]
copy_into_vram(card: &ExpertLayer, copy: &Stream, pinned_slot: usize, vram_slot: usize)  [src/gpu/swaps.rs]
Gpu.swap_round(&self, work: &ExpertWork)  [src/gpu/swaps.rs]
Gpu.start_swaps(&self, swaps: &mut Swaps) -> bool  [src/gpu/swaps.rs]
Gpu.start_move(&self, copy: &Stream, layer: &mut SwapLayer, swap: Swap) -> Landing  [src/gpu/swaps.rs]
Gpu.write_homes(&self, swaps: &Swaps)  [src/gpu/swaps.rs]
tiles_fit(inner: usize, hidden: usize) -> bool  [src/gpu/tiles.rs]
Gpu.multiply_expert_tiles(&self, group: &str, x: &DeviceBuffer<f32>, work: &mut ExpertWork)  [src/gpu/tiles.rs]
Gpu.gate_up_tiles(&self, group: &str, x: &DeviceBuffer<f32>, work: &mut ExpertWork)  [src/gpu/tiles.rs]
Gpu.down_tiles(&self, group: &str, work: &mut ExpertWork)  [src/gpu/tiles.rs]
Part.name(self) -> &'static str  [src/gpu/timer.rs]
Part.is_card(self) -> bool  [src/gpu/timer.rs]
Timings.ms(&self, part: Part) -> f64  [src/gpu/timer.rs]
Timings.bytes(&self, part: Part) -> u64  [src/gpu/timer.rs]
Timings.add(&mut self, part: Part, milliseconds: f64)  [src/gpu/timer.rs]
Timings.add_bytes(&mut self, part: Part, bytes: u64)  [src/gpu/timer.rs]
Timer.clear_plan(&mut self)  [src/gpu/timer.rs]
Timer.take_plan(&mut self) -> Vec<(Part, u64)>  [src/gpu/timer.rs]
Timer.count_reads(&mut self, bytes: u64)  [src/gpu/timer.rs]
Timer.mark(&mut self, stream: &Stream, part: Part)  [src/gpu/timer.rs]
Timer.collect(&mut self, marks: &[(Part, u64)], waited: Duration)  [src/gpu/timer.rs]
Timer.add_host(&mut self, part: Part, elapsed: Duration)  [src/gpu/timer.rs]
Timer.add_bytes(&mut self, part: Part, bytes: u64)  [src/gpu/timer.rs]
Timer.take(&mut self) -> Timings  [src/gpu/timer.rs]
to_milliseconds(elapsed: Duration) -> f64  [src/gpu/timer.rs]
posix_fadvise(fd: i32, offset: i64, length: i64, advice: i32) -> i32  [src/weights.rs]
Dtype.name(self) -> &'static str  [src/weights.rs]
Dtype.size(self) -> usize  [src/weights.rs]
Tensor.numbers(&self) -> usize  [src/weights.rs]
WeightFile.open(path: &str) -> Result<WeightFile, String>  [src/weights.rs]
WeightFile.tensor_named(&self, name: &str) -> Option<&Tensor>  [src/weights.rs]
WeightFile.bytes(&self, name: &str) -> Result<&[u8], String>  [src/weights.rs]
WeightFile.advise_random(&self, name: &str) -> Result<(), String>  [src/weights.rs]
WeightFile.read_through(&self, name: &str) -> Result<(), String>  [src/weights.rs]
WeightFile.forget(&self) -> Result<(), String>  [src/weights.rs]
WeightSet.open_dir(dir: &str) -> Result<WeightSet, String>  [src/weights.rs]
WeightSet.tensor(&self, name: &str) -> Result<&Tensor, String>  [src/weights.rs]
WeightSet.bytes(&self, name: &str) -> Result<&[u8], String>  [src/weights.rs]
WeightSet.tensors(&self) -> Vec<&Tensor>  [src/weights.rs]
WeightSet.advise_random(&self, name: &str) -> Result<(), String>  [src/weights.rs]
WeightSet.read_through(&self, name: &str) -> Result<(), String>  [src/weights.rs]
WeightSet.forget(&self) -> Result<(), String>  [src/weights.rs]
safetensors_paths(dir: &str) -> Result<Vec<String>, String>  [src/weights.rs]
NewTensor.new(name: &str, dtype: Dtype, shape: Vec<usize>) -> NewTensor  [src/weights.rs]
header_bytes(tensors: &[NewTensor]) -> Result<Vec<u8>, String>  [src/weights.rs]
map_file(path: &str) -> Result<Mmap, String>  [src/weights.rs]
header_object(bytes: &[u8]) -> Result<Map<String, Value>, String>  [src/weights.rs]
read_tensor(name: &str, entry: &Value) -> Result<Tensor, String>  [src/weights.rs]
number_list(value: Option<&Value>) -> Option<Vec<usize>>  [src/weights.rs]
whole_number(value: &Value) -> Option<usize>  [src/weights.rs]
byte_count(shape: &[usize], dtype: Dtype) -> Option<usize>  [src/weights.rs]
tensor_end(start: usize, shape: &[usize], dtype: Dtype) -> Option<usize>  [src/weights.rs]
