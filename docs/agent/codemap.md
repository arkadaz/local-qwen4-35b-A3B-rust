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

main  [scripts/pi-session-text.py]
  text_of  [scripts/pi-session-text.py]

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
        largest  [src/cpu/check.rs]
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
        NgramTable.open  [src/cpu/ngram.rs]
          WeightSet.tensor  [src/weights.rs]
          shard_name  [src/cpu/ngram.rs]
            ple_name  [src/cpu/ngram.rs]
          open_shard  [src/cpu/ngram.rs]
            WeightSet.tensor  [src/weights.rs]
            WeightSet.span  [src/weights.rs]
              WeightSet.bytes  [src/weights.rs]
          from_fp8  [src/formats.rs]
    GpuEngine.with_drafts  [src/answer.rs]
      GpuModel.new_state  [src/gpu/model.rs]
        GpuModel.kept  [src/gpu/model.rs]
          GpuModel.zeroed  [src/gpu/model.rs]
            GpuModel.lent_buffer  [src/gpu/model.rs]
              Gpu.view_of  [src/gpu/mod.rs]
          GpuModel.streams_len  [src/gpu/model.rs]
          GpuModel.ple_history_len  [src/gpu/model.rs]
          new_recent_ids  [src/cpu/ngram.rs]
          GpuModel.delta_pool  [src/gpu/model.rs]
            GpuModel.delta_layer_indices  [src/gpu/model.rs]
              GpuModel.layer_kind  [src/gpu/model.rs]
            GpuModel.delta_heads_len  [src/gpu/model.rs]
            GpuModel.zeroed  [src/gpu/model.rs]  ...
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
              PagedAttentionLayer.with_format  [src/gpu/kv.rs]
              GpuModel.kv_format  [src/gpu/model.rs]
                key_value_width  [src/gpu/model.rs]
          GpuModel.dflash_layers  [src/gpu/model.rs]
            dflash_key_value_width  [src/gpu/model.rs]
            DflashCache.new  [src/gpu/kv.rs]
        GpuModel.zeroed  [src/gpu/model.rs]  ...
        GpuModel.streams_len  [src/gpu/model.rs]
        GpuModel.new_round  [src/gpu/model.rs]
          GpuModel.streams_len  [src/gpu/model.rs]
          GpuModel.tensor  [src/gpu/model.rs]  ...
          GpuModel.ple_scratch  [src/gpu/model.rs]
            GpuModel.tensor  [src/gpu/model.rs]  ...
            ple_name  [src/cpu/ngram.rs]
            GpuModel.streams_len  [src/gpu/model.rs]
            GpuModel.zeroed  [src/gpu/model.rs]  ...
            GpuModel.ple_history_len  [src/gpu/model.rs]
          GpuModel.new_fuse  [src/gpu/model.rs]
            GpuModel.streams_len  [src/gpu/model.rs]
            GpuModel.zeroed  [src/gpu/model.rs]  ...
            Gpu.quantized  [src/gpu/dense.rs]
              quantized_words  [src/gpu/dense.rs]
          GpuModel.new_check  [src/gpu/model.rs]
            GpuModel.zeroed  [src/gpu/model.rs]  ...
            GpuModel.streams_len  [src/gpu/model.rs]
          GpuModel.zeroed  [src/gpu/model.rs]  ...
          Gpu.quantized  [src/gpu/dense.rs]  ...
          GpuModel.delta_scratch  [src/gpu/model.rs]
            GpuModel.delta_channels  [src/gpu/model.rs]
            GpuModel.zeroed  [src/gpu/model.rs]  ...
            Gpu.quantized  [src/gpu/dense.rs]  ...
          GpuModel.attention_scratch  [src/gpu/model.rs]
            query_width  [src/gpu/model.rs]
            key_value_width  [src/gpu/model.rs]
            GpuModel.zeroed  [src/gpu/model.rs]  ...
            attn_splits  [src/gpu/mod.rs]
            Gpu.quantized  [src/gpu/dense.rs]  ...
          GpuModel.moe_scratch  [src/gpu/model.rs]
            GpuModel.experts_count  [src/gpu/model.rs]  ...
            GpuModel.tensor  [src/gpu/model.rs]  ...
            mlp_name  [src/gpu/model.rs]  ...
            GpuModel.zeroed  [src/gpu/model.rs]  ...
            Gpu.quantized  [src/gpu/dense.rs]  ...
          GpuModel.new_dflash_round  [src/gpu/model.rs]
            dflash_key_value_width  [src/gpu/model.rs]
            GpuModel.zeroed  [src/gpu/model.rs]  ...
            Gpu.quantized  [src/gpu/dense.rs]  ...
      adaptive_drafts_from_env  [src/answer.rs]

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
        NgramTable.open  [src/cpu/ngram.rs]
          WeightSet.tensor  [src/weights.rs]
          shard_name  [src/cpu/ngram.rs]
            ple_name  [src/cpu/ngram.rs]
          open_shard  [src/cpu/ngram.rs]
            WeightSet.tensor  [src/weights.rs]
            WeightSet.span  [src/weights.rs]
              WeightSet.bytes  [src/weights.rs]
          from_fp8  [src/formats.rs]
    Profiled.new  [src/bin/profile.rs]
      GpuEngine.new  [src/answer.rs]
        GpuEngine.with_drafts  [src/answer.rs]
          GpuModel.new_state  [src/gpu/model.rs]
            GpuModel.kept  [src/gpu/model.rs]
              GpuModel.zeroed  [src/gpu/model.rs]
                GpuModel.lent_buffer  [src/gpu/model.rs]
                  Gpu.view_of  [src/gpu/mod.rs]
              GpuModel.streams_len  [src/gpu/model.rs]
              GpuModel.ple_history_len  [src/gpu/model.rs]
              new_recent_ids  [src/cpu/ngram.rs]
              GpuModel.delta_pool  [src/gpu/model.rs]
                GpuModel.delta_layer_indices  [src/gpu/model.rs]
                  GpuModel.layer_kind  [src/gpu/model.rs]
                GpuModel.delta_heads_len  [src/gpu/model.rs]
                GpuModel.zeroed  [src/gpu/model.rs]  ...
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
                  PagedAttentionLayer.with_format  [src/gpu/kv.rs]
                  GpuModel.kv_format  [src/gpu/model.rs]
                    key_value_width  [src/gpu/model.rs]
              GpuModel.dflash_layers  [src/gpu/model.rs]
                dflash_key_value_width  [src/gpu/model.rs]
                DflashCache.new  [src/gpu/kv.rs]
            GpuModel.zeroed  [src/gpu/model.rs]  ...
            GpuModel.streams_len  [src/gpu/model.rs]
            GpuModel.new_round  [src/gpu/model.rs]
              GpuModel.streams_len  [src/gpu/model.rs]
              GpuModel.tensor  [src/gpu/model.rs]  ...
              GpuModel.ple_scratch  [src/gpu/model.rs]
                GpuModel.tensor  [src/gpu/model.rs]  ...
                ple_name  [src/cpu/ngram.rs]
                GpuModel.streams_len  [src/gpu/model.rs]
                GpuModel.zeroed  [src/gpu/model.rs]  ...
                GpuModel.ple_history_len  [src/gpu/model.rs]
              GpuModel.new_fuse  [src/gpu/model.rs]
                GpuModel.streams_len  [src/gpu/model.rs]
                GpuModel.zeroed  [src/gpu/model.rs]  ...
                Gpu.quantized  [src/gpu/dense.rs]
                  quantized_words  [src/gpu/dense.rs]
              GpuModel.new_check  [src/gpu/model.rs]
                GpuModel.zeroed  [src/gpu/model.rs]  ...
                GpuModel.streams_len  [src/gpu/model.rs]
              GpuModel.zeroed  [src/gpu/model.rs]  ...
              Gpu.quantized  [src/gpu/dense.rs]  ...
              GpuModel.delta_scratch  [src/gpu/model.rs]
                GpuModel.delta_channels  [src/gpu/model.rs]
                GpuModel.zeroed  [src/gpu/model.rs]  ...
                Gpu.quantized  [src/gpu/dense.rs]  ...
              GpuModel.attention_scratch  [src/gpu/model.rs]
                query_width  [src/gpu/model.rs]
                key_value_width  [src/gpu/model.rs]
                GpuModel.zeroed  [src/gpu/model.rs]  ...
                attn_splits  [src/gpu/mod.rs]
                Gpu.quantized  [src/gpu/dense.rs]  ...
              GpuModel.moe_scratch  [src/gpu/model.rs]
                GpuModel.experts_count  [src/gpu/model.rs]  ...
                GpuModel.tensor  [src/gpu/model.rs]  ...
                mlp_name  [src/gpu/model.rs]  ...
                GpuModel.zeroed  [src/gpu/model.rs]  ...
                Gpu.quantized  [src/gpu/dense.rs]  ...
              GpuModel.new_dflash_round  [src/gpu/model.rs]
                dflash_key_value_width  [src/gpu/model.rs]
                GpuModel.zeroed  [src/gpu/model.rs]  ...
                Gpu.quantized  [src/gpu/dense.rs]  ...
          adaptive_drafts_from_env  [src/answer.rs]
    Profiled.into_sections  [src/bin/profile.rs]
      milliseconds  [src/bin/profile.rs]
      GpuModel.take_timings  [src/gpu/model.rs]
        Gpu.take_timings  [src/gpu/mod.rs]
          Timer.take  [src/gpu/timer.rs]  (guess)
      PickHomes.since  [src/gpu/mod.rs]  (guess)
      GpuEngine.pick_homes  [src/answer.rs]
        GpuModel.pick_homes  [src/gpu/model.rs]
          Gpu.read_pick_homes  [src/gpu/mod.rs]
            Gpu.count_tables  [src/gpu/mod.rs]
              layer_number  [src/gpu/mod.rs]
                ExpertUse.parse  [src/gpu/expert_use.rs]  (guess)
            Gpu.expert_layer  [src/gpu/mod.rs]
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
        NgramTable.open  [src/cpu/ngram.rs]
          WeightSet.tensor  [src/weights.rs]
          shard_name  [src/cpu/ngram.rs]
            ple_name  [src/cpu/ngram.rs]
          open_shard  [src/cpu/ngram.rs]
            WeightSet.tensor  [src/weights.rs]
            WeightSet.span  [src/weights.rs]
              WeightSet.bytes  [src/weights.rs]
          from_fp8  [src/formats.rs]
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
                GpuModel.lent_buffer  [src/gpu/model.rs]
                  Gpu.view_of  [src/gpu/mod.rs]
              GpuModel.streams_len  [src/gpu/model.rs]
              GpuModel.ple_history_len  [src/gpu/model.rs]
              new_recent_ids  [src/cpu/ngram.rs]
              GpuModel.delta_pool  [src/gpu/model.rs]
                GpuModel.delta_layer_indices  [src/gpu/model.rs]
                  GpuModel.layer_kind  [src/gpu/model.rs]
                GpuModel.delta_heads_len  [src/gpu/model.rs]
                GpuModel.zeroed  [src/gpu/model.rs]  ...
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
                  PagedAttentionLayer.with_format  [src/gpu/kv.rs]
                  GpuModel.kv_format  [src/gpu/model.rs]
                    key_value_width  [src/gpu/model.rs]
              GpuModel.dflash_layers  [src/gpu/model.rs]
                dflash_key_value_width  [src/gpu/model.rs]
                DflashCache.new  [src/gpu/kv.rs]
            GpuModel.zeroed  [src/gpu/model.rs]  ...
            GpuModel.streams_len  [src/gpu/model.rs]
            GpuModel.new_round  [src/gpu/model.rs]
              GpuModel.streams_len  [src/gpu/model.rs]
              GpuModel.tensor  [src/gpu/model.rs]  ...
              GpuModel.ple_scratch  [src/gpu/model.rs]
                GpuModel.tensor  [src/gpu/model.rs]  ...
                ple_name  [src/cpu/ngram.rs]
                GpuModel.streams_len  [src/gpu/model.rs]
                GpuModel.zeroed  [src/gpu/model.rs]  ...
                GpuModel.ple_history_len  [src/gpu/model.rs]
              GpuModel.new_fuse  [src/gpu/model.rs]
                GpuModel.streams_len  [src/gpu/model.rs]
                GpuModel.zeroed  [src/gpu/model.rs]  ...
                Gpu.quantized  [src/gpu/dense.rs]
                  quantized_words  [src/gpu/dense.rs]
              GpuModel.new_check  [src/gpu/model.rs]
                GpuModel.zeroed  [src/gpu/model.rs]  ...
                GpuModel.streams_len  [src/gpu/model.rs]
              GpuModel.zeroed  [src/gpu/model.rs]  ...
              Gpu.quantized  [src/gpu/dense.rs]  ...
              GpuModel.delta_scratch  [src/gpu/model.rs]
                GpuModel.delta_channels  [src/gpu/model.rs]
                GpuModel.zeroed  [src/gpu/model.rs]  ...
                Gpu.quantized  [src/gpu/dense.rs]  ...
              GpuModel.attention_scratch  [src/gpu/model.rs]
                query_width  [src/gpu/model.rs]
                key_value_width  [src/gpu/model.rs]
                GpuModel.zeroed  [src/gpu/model.rs]  ...
                attn_splits  [src/gpu/mod.rs]
                Gpu.quantized  [src/gpu/dense.rs]  ...
              GpuModel.moe_scratch  [src/gpu/model.rs]
                GpuModel.experts_count  [src/gpu/model.rs]  ...
                GpuModel.tensor  [src/gpu/model.rs]  ...
                mlp_name  [src/gpu/model.rs]  ...
                GpuModel.zeroed  [src/gpu/model.rs]  ...
                Gpu.quantized  [src/gpu/dense.rs]  ...
              GpuModel.new_dflash_round  [src/gpu/model.rs]
                dflash_key_value_width  [src/gpu/model.rs]
                GpuModel.zeroed  [src/gpu/model.rs]  ...
                Gpu.quantized  [src/gpu/dense.rs]  ...
          adaptive_drafts_from_env  [src/answer.rs]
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
  record_file  [src/bin/record_expert_use.rs]
    empty_use  [src/bin/record_expert_use.rs]  ...
    Timer.take  [src/gpu/timer.rs]  (guess)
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

GET /health  [src/bin/serve.rs]
GET /health/liveliness  [src/bin/serve.rs]
GET /health/readiness  [src/bin/serve.rs]
  health  [src/bin/serve.rs]

GET /v1/models  [src/bin/serve.rs]
GET /models  [src/bin/serve.rs]
  models  [src/bin/serve.rs]
    now_seconds  [src/bin/serve.rs]

POST /v1/chat/completions  [src/bin/serve.rs]
  completions  [src/bin/serve.rs]
    parse_request  [src/bin/serve.rs]
      parsed_of  [src/bin/serve.rs]
        normalize_reasoning_effort  [src/tool_calls.rs]
        parse_tools  [src/bin/serve.rs]
        env_default  [src/bin/serve.rs]
        penalty_of  [src/bin/serve.rs]
        messages_of  [src/bin/serve.rs]
          message_of  [src/bin/serve.rs]
            parts_of  [src/bin/serve.rs]
              texts_of  [src/bin/serve.rs]
                text_of  [src/bin/serve.rs]
        limit_of  [src/bin/serve.rs]
          whole_limit  [src/bin/serve.rs]
    refuse  [src/bin/serve.rs]
      error_response  [src/bin/serve.rs]
    encode_openai_prompt  [src/tool_calls.rs]
      reorder_tool_results  [src/tool_calls.rs]
        turn  [src/chat.rs]
          turn_start  [src/chat.rs]
            encode  [src/chat.rs]
          encode  [src/chat.rs]
          turn_end  [src/chat.rs]
            encode  [src/chat.rs]
      extend_plain  [src/tool_calls.rs]
      append_tools_block  [src/tool_calls.rs]
        extend_plain  [src/tool_calls.rs]
      trim_outer_blanks  [src/tool_calls.rs]
      append_tool_call  [src/tool_calls.rs]
        extend_plain  [src/tool_calls.rs]
    thinking_limit_of  [src/bin/serve.rs]
      thinking_tokens  [src/tool_calls.rs]
    closing_thought  [src/tool_calls.rs]
      extend_plain  [src/tool_calls.rs]
    too_long  [src/chat.rs]
    queue_and_answer  [src/bin/serve.rs]
      now_seconds  [src/bin/serve.rs]
      model_stopped  [src/bin/serve.rs]
        error_response  [src/bin/serve.rs]
      streamed_answer  [src/bin/serve.rs]
        Qwen4StreamParser.new  [src/tool_calls.rs]  (new thread)
        sse_data  [src/bin/serve.rs]  (new thread)
        chunk_json  [src/bin/serve.rs]  (new thread)
          Reply.chat_id  [src/bin/serve.rs]
        Qwen4StreamParser.push  [src/tool_calls.rs]  (new thread)
          Qwen4StreamParser.drain  [src/tool_calls.rs]
            safe_prefix_len  [src/tool_calls.rs]
            pick_earliest_tag  [src/tool_calls.rs]
            decode_xml_call  [src/tool_calls.rs]
              function_properties  [src/tool_calls.rs]
              parse_parameters  [src/tool_calls.rs]
                decode_value  [src/tool_calls.rs]
                  schema_type  [src/tool_calls.rs]
        stream_event_delta  [src/bin/serve.rs]  (new thread)
        Qwen4StreamParser.finish  [src/tool_calls.rs]  (new thread)
          Qwen4StreamParser.drain  [src/tool_calls.rs]  ...
          decode_partial_or_complete_call  [src/tool_calls.rs]
            decode_xml_call  [src/tool_calls.rs]  ...
            function_properties  [src/tool_calls.rs]
            parse_parameters  [src/tool_calls.rs]  ...
        finish_name  [src/bin/serve.rs]  (new thread)
        usage_json  [src/bin/serve.rs]  (new thread)
      whole_answer  [src/bin/serve.rs]
        completion_json  [src/bin/serve.rs]
          parse_full_response  [src/tool_calls.rs]
            Qwen4StreamParser.new  [src/tool_calls.rs]
            Qwen4StreamParser.push  [src/tool_calls.rs]  (guess)
            Qwen4StreamParser.finish  [src/tool_calls.rs]  (guess)
          finish_name  [src/bin/serve.rs]
          Reply.chat_id  [src/bin/serve.rs]
          usage_json  [src/bin/serve.rs]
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
      NgramTable.open  [src/cpu/ngram.rs]
        WeightSet.tensor  [src/weights.rs]
        shard_name  [src/cpu/ngram.rs]
          ple_name  [src/cpu/ngram.rs]
        open_shard  [src/cpu/ngram.rs]
          WeightSet.tensor  [src/weights.rs]
          WeightSet.span  [src/weights.rs]
            WeightSet.bytes  [src/weights.rs]
        from_fp8  [src/formats.rs]
  GpuModel.cache_tag  [src/gpu/model.rs]
    GpuModel.has_dflash  [src/gpu/model.rs]
  prefix_cache_path  [src/bin/serve.rs]
  session_cache_path  [src/bin/serve.rs]
  GpuEngine.with_drafts  [src/answer.rs]
    GpuModel.new_state  [src/gpu/model.rs]
      GpuModel.kept  [src/gpu/model.rs]
        GpuModel.zeroed  [src/gpu/model.rs]
          GpuModel.lent_buffer  [src/gpu/model.rs]
            Gpu.view_of  [src/gpu/mod.rs]
        GpuModel.streams_len  [src/gpu/model.rs]
        GpuModel.ple_history_len  [src/gpu/model.rs]
        new_recent_ids  [src/cpu/ngram.rs]
        GpuModel.delta_pool  [src/gpu/model.rs]
          GpuModel.delta_layer_indices  [src/gpu/model.rs]
            GpuModel.layer_kind  [src/gpu/model.rs]
          GpuModel.delta_heads_len  [src/gpu/model.rs]
          GpuModel.zeroed  [src/gpu/model.rs]  ...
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
            PagedAttentionLayer.with_format  [src/gpu/kv.rs]
            GpuModel.kv_format  [src/gpu/model.rs]
              key_value_width  [src/gpu/model.rs]
        GpuModel.dflash_layers  [src/gpu/model.rs]
          dflash_key_value_width  [src/gpu/model.rs]
          DflashCache.new  [src/gpu/kv.rs]
      GpuModel.zeroed  [src/gpu/model.rs]  ...
      GpuModel.streams_len  [src/gpu/model.rs]
      GpuModel.new_round  [src/gpu/model.rs]
        GpuModel.streams_len  [src/gpu/model.rs]
        GpuModel.tensor  [src/gpu/model.rs]  ...
        GpuModel.ple_scratch  [src/gpu/model.rs]
          GpuModel.tensor  [src/gpu/model.rs]  ...
          ple_name  [src/cpu/ngram.rs]
          GpuModel.streams_len  [src/gpu/model.rs]
          GpuModel.zeroed  [src/gpu/model.rs]  ...
          GpuModel.ple_history_len  [src/gpu/model.rs]
        GpuModel.new_fuse  [src/gpu/model.rs]
          GpuModel.streams_len  [src/gpu/model.rs]
          GpuModel.zeroed  [src/gpu/model.rs]  ...
          Gpu.quantized  [src/gpu/dense.rs]
            quantized_words  [src/gpu/dense.rs]
        GpuModel.new_check  [src/gpu/model.rs]
          GpuModel.zeroed  [src/gpu/model.rs]  ...
          GpuModel.streams_len  [src/gpu/model.rs]
        GpuModel.zeroed  [src/gpu/model.rs]  ...
        Gpu.quantized  [src/gpu/dense.rs]  ...
        GpuModel.delta_scratch  [src/gpu/model.rs]
          GpuModel.delta_channels  [src/gpu/model.rs]
          GpuModel.zeroed  [src/gpu/model.rs]  ...
          Gpu.quantized  [src/gpu/dense.rs]  ...
        GpuModel.attention_scratch  [src/gpu/model.rs]
          query_width  [src/gpu/model.rs]
          key_value_width  [src/gpu/model.rs]
          GpuModel.zeroed  [src/gpu/model.rs]  ...
          attn_splits  [src/gpu/mod.rs]
          Gpu.quantized  [src/gpu/dense.rs]  ...
        GpuModel.moe_scratch  [src/gpu/model.rs]
          GpuModel.experts_count  [src/gpu/model.rs]  ...
          GpuModel.tensor  [src/gpu/model.rs]  ...
          mlp_name  [src/gpu/model.rs]  ...
          GpuModel.zeroed  [src/gpu/model.rs]  ...
          Gpu.quantized  [src/gpu/dense.rs]  ...
        GpuModel.new_dflash_round  [src/gpu/model.rs]
          dflash_key_value_width  [src/gpu/model.rs]
          GpuModel.zeroed  [src/gpu/model.rs]  ...
          Gpu.quantized  [src/gpu/dense.rs]  ...
    adaptive_drafts_from_env  [src/answer.rs]
  load_disk_checkpoints  [src/bin/serve.rs]
    load_checkpoints  [src/gpu/model.rs]
      PrefixCheckpoint.read_from  [src/gpu/model.rs]
        read_str  [src/gpu/model.rs]
          read_usize  [src/gpu/model.rs]
        read_u32_vec  [src/gpu/model.rs]
          read_usize  [src/gpu/model.rs]
        read_usize  [src/gpu/model.rs]
        read_f32_vec  [src/gpu/model.rs]
          read_usize  [src/gpu/model.rs]
        read_u8_vec  [src/gpu/model.rs]
          read_usize  [src/gpu/model.rs]
  GpuEngine.set_static_checkpoint  [src/answer.rs]
  Session.from_checkpoints  [src/sessions.rs]
  GpuEngine.add_session  [src/answer.rs]
    Sessions.park  [src/sessions.rs]
      Sessions.park_within  [src/sessions.rs]
        common_prefix_len  [src/sessions.rs]
        Session.bytes  [src/sessions.rs]
          PrefixCheckpoint.bytes  [src/gpu/model.rs]
            PrefixCheckpoint.kv_bytes  [src/gpu/model.rs]
              KvSlab.byte_len  [src/gpu/kv.rs]  (guess)
  serve  [src/bin/serve.rs]  (new thread)
    router  [src/bin/serve.rs]
  GpuEngine.checkpoint_stream  [src/answer.rs]
    GpuModel.checkpoint_stream  [src/gpu/model.rs]
  DiskWriter.start  [src/bin/serve.rs]
    save_checkpoints  [src/gpu/model.rs]  (new thread)
      PrefixCheckpoint.write_to  [src/gpu/model.rs]  (guess)
  GpuEngine.static_checkpoint  [src/answer.rs]
  DiskCaches.save_session  [src/bin/serve.rs]
    GpuEngine.park_live  [src/answer.rs]
      GpuModel.fed_tokens  [src/gpu/model.rs]
      Sessions.covering  [src/sessions.rs]
      Sessions.closest  [src/sessions.rs]
        common_prefix_len  [src/sessions.rs]
      GpuModel.parked_checkpoint  [src/gpu/model.rs]
        GpuModel.checkpoint  [src/gpu/model.rs]
          PagedAttentionLayer.snapshot_shared_up_to  [src/gpu/kv.rs]  (guess)
        common_prefix_len  [src/sessions.rs]
        PagedAttentionLayer.snapshot_bytes_up_to  [src/gpu/kv.rs]  (guess)
      Session.new  [src/sessions.rs]
      Sessions.park  [src/sessions.rs]  ...
    DiskWriter.queue  [src/bin/serve.rs]
    Session.checkpoints  [src/sessions.rs]  (guess)
  run_job  [src/bin/serve.rs]
    finish_job  [src/bin/serve.rs]
      finish_name  [src/bin/serve.rs]
  answer_job  [src/bin/serve.rs]
    on_progress  [src/bin/serve.rs]
    answer_with  [src/answer.rs]
      Engine.prefill_cached  [src/answer.rs]
        GpuEngine.prefill_cached  [src/answer.rs]  (impl)
          GpuModel.fed_tokens  [src/gpu/model.rs]
          common_prefix_len  [src/sessions.rs]
          GpuEngine.park_live  [src/answer.rs]  ...
          GpuEngine.start_from_best  [src/answer.rs]
            GpuModel.fed_tokens  [src/gpu/model.rs]
            Sessions.best_start  [src/sessions.rs]
              Sessions.closest  [src/sessions.rs]  ...
              common_prefix_len  [src/sessions.rs]
              PrefixCheckpoint.has_kv  [src/gpu/model.rs]  (guess)
            GpuModel.restore_checkpoint  [src/gpu/model.rs]
              PagedAttentionLayer.clear_pages  [src/gpu/kv.rs]  (guess)
              PagedAttentionLayer.restore_shared_pages  [src/gpu/kv.rs]  (guess)
              Gpu.make_room_for_kv  [src/gpu/mod.rs]
                free_vram_bytes  [src/gpu/mod.rs]
                Gpu.finish_vram_frees  [src/gpu/mod.rs]
                Gpu.current_expert_vram_bytes  [src/gpu/mod.rs]
                Gpu.rebalance_expert_vram  [src/gpu/mod.rs]
                  Gpu.finish_vram_frees  [src/gpu/mod.rs]
                  free_vram_bytes  [src/gpu/mod.rs]
                  Timer.take  [src/gpu/timer.rs]  (guess)
                  Gpu.read_homes  [src/gpu/mod.rs]
                  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
                  Gpu.live_table  [src/gpu/mod.rs]
                    Timer.take  [src/gpu/timer.rs]  (guess)
              GpuModel.kv_bytes_for_tokens  [src/gpu/model.rs]
                key_value_width  [src/gpu/model.rs]
                KvFormat.slab_bytes  [src/gpu/kv.rs]  (guess)
                GpuModel.kv_format  [src/gpu/model.rs]  ...
              PagedAttentionLayer.restore_bytes_pages  [src/gpu/kv.rs]  (guess)
            GpuModel.reset_state  [src/gpu/model.rs]
              new_recent_ids  [src/cpu/ngram.rs]
              PagedAttentionLayer.clear_pages  [src/gpu/kv.rs]  (guess)
          GpuEngine.feed_range_chunked  [src/answer.rs]
            GpuModel.feed_chunk  [src/gpu/model.rs]
              Steps.swaps_on  [src/gpu/model.rs]
              GpuModel.feed_round_with  [src/gpu/model.rs]
                check_round_limit  [src/gpu/model.rs]
                GpuModel.settle  [src/gpu/model.rs]
                  GpuModel.commit_delta  [src/gpu/model.rs]
                    GpuModel.delta_channels  [src/gpu/model.rs]
                    launch_blocks  [src/gpu/mod.rs]
                    Gpu.timer_on  [src/gpu/mod.rs]
                GpuModel.ensure_kv_pages  [src/gpu/model.rs]
                  GpuModel.kv_bytes_for_tokens  [src/gpu/model.rs]  ...
                  Gpu.make_room_for_kv  [src/gpu/mod.rs]  ...
                  PagedAttentionLayer.ensure_positions  [src/gpu/kv.rs]  (guess)
                GpuModel.sync_graph_generation  [src/gpu/model.rs]
                  Gpu.expert_vram_generation  [src/gpu/mod.rs]
                  Gpu.expert_stage  [src/gpu/stage.rs]
                    Gpu.read_homes  [src/gpu/mod.rs]
                    Swaps.copy_stream  [src/gpu/swaps.rs]  (guess)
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
                        bf16_bytes_to_f32  [src/formats.rs]  ...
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
                                  Gpu.launch_int8_matmul_columns  [src/gpu/mod.rs]
                                ple_name  [src/cpu/ngram.rs]
                                GpuModel.rms_norm  [src/gpu/model.rs]
                                  GpuModel.rms_norm_with  [src/gpu/model.rs]
                                    launch_blocks  [src/gpu/mod.rs]
                              GpuModel.ple_conv  [src/gpu/model.rs]
                                GpuModel.rms_norm  [src/gpu/model.rs]  ...
                                ple_name  [src/cpu/ngram.rs]
                                GpuModel.ple_conv_at_once  [src/gpu/model.rs]
                                  GpuModel.streams_len  [src/gpu/model.rs]
                                  GpuModel.ple_history_len  [src/gpu/model.rs]
                                GpuModel.column  [src/gpu/model.rs]
                                  Gpu.view_of  [src/gpu/mod.rs]
                                GpuModel.copy_back  [src/gpu/model.rs]
                              GpuModel.add  [src/gpu/model.rs]
                            GpuModel.copy_back  [src/gpu/model.rs]
                            Gpu.mark  [src/gpu/mod.rs]  ...
                            GpuModel.hyper_mix  [src/gpu/model.rs]
                              layer_prefix  [src/gpu/model.rs]
                              Gpu.is_dense  [src/gpu/dense.rs]
                                is_dense_matrix  [src/gpu/dense.rs]
                                Gpu.matrix  [src/gpu/mod.rs]
                              Gpu.rms_norm_quantize  [src/gpu/dense.rs]
                                checked_quantized  [src/gpu/dense.rs]
                                  quantized_words  [src/gpu/dense.rs]
                                launch_blocks  [src/gpu/mod.rs]
                              Gpu.multiply_dense_pair  [src/gpu/dense.rs]
                                Gpu.matrix  [src/gpu/mod.rs]
                                checked_columns  [src/gpu/mod.rs]
                                checked_quantized  [src/gpu/dense.rs]  ...
                                Gpu.count_reads  [src/gpu/mod.rs]  ...
                                matrix_bytes  [src/gpu/mod.rs]
                                int8_parts  [src/gpu/dense.rs]
                                is_dense_matrix  [src/gpu/dense.rs]
                                launch_blocks  [src/gpu/mod.rs]
                                checked_dense  [src/gpu/dense.rs]
                              GpuModel.read_normed  [src/gpu/model.rs]
                                GpuModel.rms_norm  [src/gpu/model.rs]  ...
                                GpuModel.quantized_input  [src/gpu/model.rs]
                                  Gpu.quantize  [src/gpu/dense.rs]
                                    checked_quantized  [src/gpu/dense.rs]  ...
                                    launch_blocks  [src/gpu/mod.rs]
                              GpuModel.when_dense  [src/gpu/model.rs]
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
                                Gpu.is_dense_for  [src/gpu/dense.rs]
                                  Gpu.matrix  [src/gpu/mod.rs]
                                  is_dense_matrix  [src/gpu/dense.rs]
                                Gpu.scaled_silu_quantize  [src/gpu/dense.rs]
                                  checked_quantized  [src/gpu/dense.rs]  ...
                                  launch_blocks  [src/gpu/mod.rs]
                                Gpu.multiply_dense  [src/gpu/dense.rs]
                                  Gpu.matrix  [src/gpu/mod.rs]
                                  checked_columns  [src/gpu/mod.rs]
                                  checked_quantized  [src/gpu/dense.rs]  ...
                                  Gpu.count_reads  [src/gpu/mod.rs]  ...
                                  matrix_bytes  [src/gpu/mod.rs]
                                  int8_parts  [src/gpu/dense.rs]
                                  is_dense_matrix  [src/gpu/dense.rs]
                                  launch_blocks  [src/gpu/mod.rs]
                                  checked_dense  [src/gpu/dense.rs]
                                Gpu.is_dense_tiles  [src/gpu/dense.rs]
                                  Gpu.matrix  [src/gpu/mod.rs]
                                GpuModel.quantized_input  [src/gpu/model.rs]  ...
                                Gpu.multiply  [src/gpu/mod.rs]  ...
                                Quantized.words_mut  [src/gpu/dense.rs]
                            GpuModel.save_tap  [src/gpu/model.rs]
                              GpuModel.column  [src/gpu/model.rs]  ...
                              Gpu.view_of  [src/gpu/mod.rs]
                              GpuModel.copy_back  [src/gpu/model.rs]
                              Gpu.mark  [src/gpu/mod.rs]  ...
                            GpuModel.when_dense  [src/gpu/model.rs]
                            GpuModel.block_output  [src/gpu/model.rs]
                              GpuModel.layer_kind  [src/gpu/model.rs]
                              GpuModel.delta_net_pooled  [src/gpu/model.rs]
                                GpuModel.delta_logs  [src/gpu/model.rs]
                                  GpuModel.delta_channels  [src/gpu/model.rs]
                                  GpuModel.delta_heads_len  [src/gpu/model.rs]
                                  Gpu.view_of  [src/gpu/mod.rs]
                                Gpu.multiply_read_pair  [src/gpu/dense.rs]
                                  Gpu.matrix  [src/gpu/mod.rs]
                                  Gpu.is_dense_for  [src/gpu/dense.rs]  ...
                                  Gpu.multiply_dense_pair  [src/gpu/dense.rs]  ...
                                  Gpu.multiply_read  [src/gpu/dense.rs]
                                    Gpu.matrix  [src/gpu/mod.rs]
                                    Gpu.is_dense_for  [src/gpu/dense.rs]  ...
                                    Gpu.multiply_dense  [src/gpu/dense.rs]  ...
                                    Gpu.multiply  [src/gpu/mod.rs]  ...
                                delta_name  [src/gpu/model.rs]  ...
                                Gpu.view_of  [src/gpu/mod.rs]
                                Gpu.mark  [src/gpu/mod.rs]  ...
                                GpuModel.delta_conv_pooled  [src/gpu/model.rs]
                                  delta_name  [src/gpu/model.rs]  ...
                                  GpuModel.delta_channels  [src/gpu/model.rs]
                                  launch_blocks  [src/gpu/mod.rs]
                                  Gpu.mark  [src/gpu/mod.rs]  ...
                                GpuModel.delta_step_pooled  [src/gpu/model.rs]
                                  Gpu.count_reads  [src/gpu/mod.rs]  ...
                                  launch_blocks  [src/gpu/mod.rs]
                                  Gpu.mark  [src/gpu/mod.rs]  ...
                                Gpu.is_dense_for  [src/gpu/dense.rs]  ...
                                Gpu.gated_rms_norm_quantize  [src/gpu/dense.rs]
                                  checked_quantized  [src/gpu/dense.rs]  ...
                                  launch_blocks  [src/gpu/mod.rs]
                                Gpu.multiply_dense  [src/gpu/dense.rs]  ...
                                GpuModel.delta_gated_norm  [src/gpu/model.rs]
                                  delta_name  [src/gpu/model.rs]  ...
                                GpuModel.quantized_input  [src/gpu/model.rs]  ...
                                Gpu.multiply_read  [src/gpu/dense.rs]  ...
                              GpuModel.delta_net  [src/gpu/model.rs]
                                Gpu.multiply_read_pair  [src/gpu/dense.rs]  ...
                                delta_name  [src/gpu/model.rs]  ...
                                Gpu.mark  [src/gpu/mod.rs]  ...
                                GpuModel.delta_conv  [src/gpu/model.rs]
                                  delta_name  [src/gpu/model.rs]  ...
                                  GpuModel.column  [src/gpu/model.rs]  ...
                                  GpuModel.copy_back  [src/gpu/model.rs]
                                  Gpu.mark  [src/gpu/mod.rs]  ...
                                GpuModel.delta_step  [src/gpu/model.rs]
                                  delta_name  [src/gpu/model.rs]  ...
                                  Gpu.count_reads  [src/gpu/mod.rs]  ...
                                  GpuModel.column  [src/gpu/model.rs]  ...
                                  launch_blocks  [src/gpu/mod.rs]
                                  Gpu.mark  [src/gpu/mod.rs]  ...
                                  GpuModel.copy_back  [src/gpu/model.rs]
                                Gpu.is_dense_for  [src/gpu/dense.rs]  ...
                                Gpu.gated_rms_norm_quantize  [src/gpu/dense.rs]  ...
                                Gpu.multiply_dense  [src/gpu/dense.rs]  ...
                                GpuModel.delta_gated_norm  [src/gpu/model.rs]  ...
                                GpuModel.quantized_input  [src/gpu/model.rs]  ...
                                Gpu.multiply_read  [src/gpu/dense.rs]  ...
                              GpuModel.attention  [src/gpu/model.rs]
                                Gpu.multiply_read  [src/gpu/dense.rs]  ...
                                attention_name  [src/gpu/model.rs]
                                  layer_prefix  [src/gpu/model.rs]
                                GpuModel.split_query_gate_rms_norm  [src/gpu/model.rs]
                                  launch_blocks  [src/gpu/mod.rs]
                                Gpu.multiply_read_pair  [src/gpu/dense.rs]  ...
                                GpuModel.rms_norm  [src/gpu/model.rs]  ...
                                Gpu.mark  [src/gpu/mod.rs]  ...
                                GpuModel.attention_columns  [src/gpu/model.rs]
                                  GpuModel.rotary_qk_columns  [src/gpu/model.rs]
                                  PagedAttentionLayer.format  [src/gpu/kv.rs]
                                  GpuModel.kv_append_paged_fp8_pair  [src/gpu/model.rs]
                                    launch_blocks  [src/gpu/mod.rs]
                                  GpuModel.kv_append_paged_columns  [src/gpu/model.rs]
                                  GpuModel.attend_paged_columns  [src/gpu/model.rs]
                                    GpuModel.attend_paged_gqa  [src/gpu/model.rs]
                                      key_value_width  [src/gpu/model.rs]
                                      attn_splits  [src/gpu/mod.rs]
                                      PagedAttentionLayer.format  [src/gpu/kv.rs]
                                      launch_blocks  [src/gpu/mod.rs]
                                    launch_blocks  [src/gpu/mod.rs]
                                    key_value_width  [src/gpu/model.rs]
                                GpuModel.attention_column  [src/gpu/model.rs]
                                  GpuModel.column  [src/gpu/model.rs]  ...
                                  GpuModel.rotary_qk_columns  [src/gpu/model.rs]
                                  PagedAttentionLayer.format  [src/gpu/kv.rs]
                                  GpuModel.kv_append_paged_fp8_pair  [src/gpu/model.rs]  ...
                                  GpuModel.kv_append_paged  [src/gpu/model.rs]
                                  Gpu.view_of  [src/gpu/mod.rs]
                                  attn_splits  [src/gpu/mod.rs]
                                  GpuModel.attend_paged  [src/gpu/model.rs]
                                    GpuModel.attend_paged_gqa  [src/gpu/model.rs]  ...
                                    launch_blocks  [src/gpu/mod.rs]
                                    key_value_width  [src/gpu/model.rs]
                                GpuModel.mul_sigmoid  [src/gpu/model.rs]
                                GpuModel.quantized_input  [src/gpu/model.rs]  ...
                            layer_prefix  [src/gpu/model.rs]
                            GpuModel.inject_norm  [src/gpu/model.rs]
                              launch_blocks  [src/gpu/mod.rs]
                              Quantized.words_mut  [src/gpu/dense.rs]
                            GpuModel.inject  [src/gpu/model.rs]
                            GpuModel.moe  [src/gpu/model.rs]
                              GpuModel.router  [src/gpu/model.rs]
                                Gpu.multiply_read_pair  [src/gpu/dense.rs]  ...
                                mlp_name  [src/gpu/model.rs]  ...
                              GpuModel.tensor  [src/gpu/model.rs]  ...
                              mlp_name  [src/gpu/model.rs]  ...
                              Gpu.mark  [src/gpu/mod.rs]  ...
                              GpuModel.shared_expert  [src/gpu/model.rs]
                                Gpu.multiply_read_pair  [src/gpu/dense.rs]  ...
                                mlp_name  [src/gpu/model.rs]  ...
                                Gpu.is_dense_for  [src/gpu/dense.rs]  ...
                                Gpu.swiglu_quantize  [src/gpu/dense.rs]
                                  checked_quantized  [src/gpu/dense.rs]  ...
                                  launch_blocks  [src/gpu/mod.rs]
                                Gpu.multiply_dense  [src/gpu/dense.rs]  ...
                                GpuModel.swiglu  [src/gpu/model.rs]
                                GpuModel.quantized_input  [src/gpu/model.rs]  ...
                                Gpu.multiply_read  [src/gpu/dense.rs]  ...
                              GpuModel.moe_batched  [src/gpu/model.rs]
                                mlp_name  [src/gpu/model.rs]  ...
                                Gpu.host_fits  [src/gpu/mod.rs]
                                tiles_fit  [src/gpu/tiles.rs]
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
                                    round_columns  [src/gpu/mod.rs]
                                    launch_blocks  [src/gpu/mod.rs]
                                  Gpu.pinned_view  [src/gpu/mod.rs]
                                  HostExperts.mailbox  [src/gpu/host_experts.rs]  (guess)
                                  launch_blocks  [src/gpu/mod.rs]
                                Gpu.choose_experts  [src/gpu/mod.rs]
                                  Gpu.pick  [src/gpu/mod.rs]  ...
                                Gpu.multiply_expert_tiles  [src/gpu/tiles.rs]
                                  tiles_fit  [src/gpu/tiles.rs]
                                  round_columns  [src/gpu/mod.rs]
                                  Gpu.gate_up_tiles  [src/gpu/tiles.rs]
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
                                Gpu.mark  [src/gpu/mod.rs]  ...
                              GpuModel.read_router  [src/gpu/model.rs]
                                GpuModel.copy_to_host  [src/gpu/model.rs]
                              pick_experts  [src/gpu/mod.rs]
                                rank_in_column  [src/gpu/mod.rs]
                                flags_below  [src/gpu/mod.rs]
                                ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
                                expert_slot  [src/gpu/mod.rs]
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
                            GpuModel.kv_append_ring_columns  [src/gpu/model.rs]
                            GpuModel.column  [src/gpu/model.rs]  ...
                            GpuModel.rotary_with  [src/gpu/model.rs]
                            GpuModel.kv_append_ring  [src/gpu/model.rs]
                            Gpu.mark  [src/gpu/mod.rs]  ...
                          GpuModel.run_check  [src/gpu/model.rs]
                            GpuModel.copy_back  [src/gpu/model.rs]
                            GpuModel.mix  [src/gpu/model.rs]
                              Gpu.is_dense_for  [src/gpu/dense.rs]  ...
                              Gpu.rms_norm_quantize  [src/gpu/dense.rs]  ...
                              Gpu.multiply_dense  [src/gpu/dense.rs]  ...
                              GpuModel.read_normed  [src/gpu/model.rs]  ...
                              GpuModel.when_dense  [src/gpu/model.rs]
                              Gpu.multiply_read  [src/gpu/dense.rs]  ...
                              GpuModel.finish_mix  [src/gpu/model.rs]  ...
                            GpuModel.lm_head  [src/gpu/model.rs]
                              Gpu.multiply_read  [src/gpu/dense.rs]  ...
                              GpuModel.when_dense  [src/gpu/model.rs]
                            GpuModel.copy_to_host  [src/gpu/model.rs]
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
                            row_index  [src/cpu/ngram.rs]
                            io_pool  [src/cpu/ngram.rs]
                            NgramTable.row  [src/cpu/ngram.rs]
                              NgramTable.row_bytes  [src/cpu/ngram.rs]
                                Dtype.size  [src/weights.rs]  (guess)
                              WeightSet.span_bytes  [src/weights.rs]
                              bf16_bytes_to_f32  [src/formats.rs]  ...
                              f32_at  [src/cpu/ngram.rs]
                                Dtype.size  [src/weights.rs]  (guess)
                            NgramTable.read_ahead  [src/cpu/ngram.rs]
                              NgramTable.row_bytes  [src/cpu/ngram.rs]  ...
                              WeightSet.read_ahead  [src/weights.rs]
                        GpuModel.stage_rows_per_token  [src/gpu/model.rs]
                          ple_embeddings  [src/cpu/ngram.rs]
                            ngram_embeddings  [src/cpu/ngram.rs]
                              NgramTable.open  [src/cpu/ngram.rs]  ...
                              read_hashing  [src/cpu/ngram.rs]  ...
                              row_ids  [src/cpu/ngram.rs]  ...
                              shifted_ids  [src/cpu/ngram.rs]  ...
                              NgramTable.row  [src/cpu/ngram.rs]  ...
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
                      Gpu.note_homes_moved  [src/gpu/mod.rs]
                  GpuModel.new_round  [src/gpu/model.rs]  ...
              check_round_limit  [src/gpu/model.rs]
              GpuModel.settle  [src/gpu/model.rs]  ...
              GpuModel.ensure_kv_pages  [src/gpu/model.rs]  ...
              Gpu.make_room_for_kv  [src/gpu/mod.rs]  ...
              GpuModel.sync_graph_generation  [src/gpu/model.rs]  ...
              GpuModel.restage_moved_experts  [src/gpu/model.rs]
                Gpu.take_homes_moved  [src/gpu/mod.rs]
                Timer.take  [src/gpu/timer.rs]  (guess)
                Gpu.expert_stage  [src/gpu/stage.rs]  ...
              GpuModel.new_chunk_scratch  [src/gpu/model.rs]
                GpuModel.streams_len  [src/gpu/model.rs]
                GpuModel.experts_count  [src/gpu/model.rs]  ...
                Gpu.expert_chunk_work  [src/gpu/mod.rs]
                  Gpu.view_of  [src/gpu/mod.rs]
                GpuModel.chunk_tiles  [src/gpu/model.rs]
                  tiles_fit  [src/gpu/tiles.rs]
                Gpu.expert_stage  [src/gpu/stage.rs]  ...
                GpuModel.new_batch_round  [src/gpu/model.rs]
                  Gpu.view_of  [src/gpu/mod.rs]
                  GpuModel.new_round  [src/gpu/model.rs]  ...
                GpuModel.new_chunk_micro  [src/gpu/model.rs]
                  GpuModel.tensor  [src/gpu/model.rs]  ...
                  ple_name  [src/cpu/ngram.rs]
                  GpuModel.zeroed  [src/gpu/model.rs]  ...
                GpuModel.zeroed  [src/gpu/model.rs]  ...
              Timer.take  [src/gpu/timer.rs]  (guess)
              GpuModel.new_batch_round  [src/gpu/model.rs]  ...
              GpuModel.rows_fit  [src/gpu/model.rs]
              GpuModel.chunk_rows  [src/gpu/model.rs]
                ple_rows_of_round  [src/cpu/ngram.rs]  ...
              GpuModel.streams_len  [src/gpu/model.rs]
              GpuModel.new_chunk_micro  [src/gpu/model.rs]  ...
              GpuModel.stage_head  [src/gpu/model.rs]  ...
              GpuModel.upload  [src/gpu/model.rs]
              Gpu.view_of  [src/gpu/mod.rs]
              Gpu.begin_capture  [src/gpu/mod.rs]  ...
              GpuModel.run_chunk_layers  [src/gpu/model.rs]
                GpuModel.streams_len  [src/gpu/model.rs]
                GpuModel.experts_count  [src/gpu/model.rs]  ...
                GpuModel.stage_layer  [src/gpu/model.rs]
                  Gpu.start_stage  [src/gpu/stage.rs]
                    Gpu.expert_layer  [src/gpu/mod.rs]
                    ExpertStage.group  [src/gpu/stage.rs]
                    ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
                  mlp_name  [src/gpu/model.rs]  ...
                Gpu.view_of  [src/gpu/mod.rs]
                GpuModel.copy_back  [src/gpu/model.rs]
                GpuModel.ple  [src/gpu/model.rs]  ...
                GpuModel.hyper_mix  [src/gpu/model.rs]  ...
                GpuModel.save_tap  [src/gpu/model.rs]  ...
                GpuModel.block_output  [src/gpu/model.rs]  ...
                GpuModel.when_dense  [src/gpu/model.rs]
                layer_prefix  [src/gpu/model.rs]
                GpuModel.inject_norm  [src/gpu/model.rs]  ...
                GpuModel.inject  [src/gpu/model.rs]
                GpuModel.router  [src/gpu/model.rs]  ...
                GpuModel.shared_expert  [src/gpu/model.rs]  ...
                mlp_name  [src/gpu/model.rs]  ...
                Gpu.choose_experts_chunk  [src/gpu/mod.rs]
                  Gpu.expert_layer  [src/gpu/mod.rs]
                  ExpertStage.homes  [src/gpu/stage.rs]  (guess)
                  launch_blocks  [src/gpu/mod.rs]
                GpuModel.chunk_tiles  [src/gpu/model.rs]  ...
                Gpu.multiply_experts_chunk_tiles  [src/gpu/mod.rs]
                  tiles_fit  [src/gpu/tiles.rs]
                  Gpu.expert_layer  [src/gpu/mod.rs]
                  Gpu.pinned_view  [src/gpu/mod.rs]
                  Gpu.wait_stage  [src/gpu/stage.rs]
                  Gpu.words_of  [src/gpu/mod.rs]
                    Gpu.view_of  [src/gpu/mod.rs]
                  launch_blocks  [src/gpu/mod.rs]
                Gpu.multiply_experts_chunk  [src/gpu/mod.rs]
                  Gpu.expert_layer  [src/gpu/mod.rs]
                  Gpu.pinned_view  [src/gpu/mod.rs]
                  launch_blocks  [src/gpu/mod.rs]
                Gpu.combine_experts_chunk  [src/gpu/mod.rs]
              Gpu.end_capture  [src/gpu/mod.rs]  ...
              Gpu.launch_graph  [src/gpu/mod.rs]  ...
              GpuModel.has_dflash  [src/gpu/model.rs]
              GpuModel.copy_back  [src/gpu/model.rs]
              GpuModel.run_dflash_fill  [src/gpu/model.rs]  ...
              GpuModel.final_mix  [src/gpu/model.rs]
                GpuModel.mix  [src/gpu/model.rs]  ...
            GpuEngine.push_ring_checkpoint  [src/answer.rs]
            GpuModel.checkpoint  [src/gpu/model.rs]  ...
          should_save_static  [src/answer.rs]
            common_prefix_len  [src/sessions.rs]
          GpuEngine.set_static_checkpoint  [src/answer.rs]
          GpuModel.checkpoint  [src/gpu/model.rs]  ...
          GpuModel.release_chunk_and_promote  [src/gpu/model.rs]
            PagedAttentionLayer.host_pages  [src/gpu/kv.rs]  (guess)
            Gpu.restore_expert_vram  [src/gpu/mod.rs]
              Gpu.finish_vram_frees  [src/gpu/mod.rs]
              free_vram_bytes  [src/gpu/mod.rs]
              Gpu.current_expert_vram_bytes  [src/gpu/mod.rs]
              Gpu.rebalance_expert_vram  [src/gpu/mod.rs]  ...
            PagedAttentionLayer.promote_host_pages  [src/gpu/kv.rs]  (guess)
          GpuEngine.push_ring_checkpoint  [src/answer.rs]
        Profiled.prefill_cached  [src/bin/profile.rs]  (impl)
          Profiled.timed  [src/bin/profile.rs]
            milliseconds  [src/bin/profile.rs]
          GpuModel.start_timer  [src/gpu/model.rs]
            Gpu.start_timer  [src/gpu/mod.rs]
        Engine.feed_round  [src/answer.rs]
          GpuEngine.feed_round  [src/answer.rs]  (impl)
            GpuModel.feed_round  [src/gpu/model.rs]
              GpuModel.feed_round_with  [src/gpu/model.rs]  ...
          Profiled.feed_round  [src/bin/profile.rs]  (impl)
            Profiled.timed  [src/bin/profile.rs]  ...
            GpuEngine.attention_read_bytes  [src/answer.rs]
              GpuModel.attention_read_bytes  [src/gpu/model.rs]
                key_value_width  [src/gpu/model.rs]
      Engine.scores  [src/answer.rs]
        GpuEngine.scores  [src/answer.rs]  (impl)
          GpuModel.scores  [src/gpu/model.rs]
            Gpu.host_time  [src/gpu/mod.rs]  ...
            GpuModel.final_mix  [src/gpu/model.rs]  ...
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
      GeneratedCounts.apply  [src/answer.rs]
      earliest_stop_index  [src/answer.rs]
      Run.choose_all  [src/answer.rs]
        Run.choose  [src/answer.rs]
          decode  [src/answer.rs]
          printable_text  [src/answer.rs]
          send_piece  [src/answer.rs]
      Engine.feed_round  [src/answer.rs]  ...
      select_token  [src/answer.rs]
        argmax  [src/answer.rs]
          top_index  [src/cpu/check.rs]
            largest  [src/cpu/check.rs]
        candidate_probs  [src/answer.rs]
          largest  [src/cpu/check.rs]
          argmax  [src/answer.rs]  ...
        next_u01  [src/answer.rs]
      Run.choose  [src/answer.rs]  ...
      GeneratedCounts.add  [src/answer.rs]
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
          GpuModel.draft_block_adaptive  [src/gpu/model.rs]
            GpuModel.draft_block_with  [src/gpu/model.rs]
              GpuModel.sync_graph_generation  [src/gpu/model.rs]  ...
              GpuModel.new_block  [src/gpu/model.rs]
                dflash_key_value_width  [src/gpu/model.rs]
                GpuModel.zeroed  [src/gpu/model.rs]  ...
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
                    GpuModel.block_columns  [src/gpu/model.rs]
                      GpuModel.rotary_columns  [src/gpu/model.rs]
                      GpuModel.kv_append_ring_columns  [src/gpu/model.rs]
                      GpuModel.attend_ring  [src/gpu/model.rs]
                        launch_blocks  [src/gpu/mod.rs]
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
                    GpuModel.copy_to_host  [src/gpu/model.rs]
                    Gpu.mark  [src/gpu/mod.rs]  ...
                Gpu.end_capture  [src/gpu/mod.rs]  ...
              Gpu.launch_graph  [src/gpu/mod.rs]  ...
              GpuModel.run_block  [src/gpu/model.rs]  ...
              GpuModel.pick_block  [src/gpu/model.rs]
                WeightSet.bytes  [src/weights.rs]
                Gpu.host_time  [src/gpu/mod.rs]  ...
                select_adaptive  [src/gpu/selector.rs]
                  select_with_confidence  [src/gpu/selector.rs]
                    top_candidates  [src/gpu/selector.rs]
                      ranking  [src/gpu/selector.rs]
                    codebook_row  [src/gpu/selector.rs]
                      bf16_bytes_to_f32  [src/formats.rs]  ...
                    best_candidate  [src/gpu/selector.rs]
                      codebook_row  [src/gpu/selector.rs]  ...
                      path_score  [src/gpu/selector.rs]
                      ranking  [src/gpu/selector.rs]
                    candidate_prob  [src/gpu/selector.rs]
                select  [src/gpu/selector.rs]
                  select_with_confidence  [src/gpu/selector.rs]  ...
          GpuModel.draft_block  [src/gpu/model.rs]
            GpuModel.draft_block_with  [src/gpu/model.rs]  ...
          GpuModel.draft  [src/gpu/model.rs]
            GpuModel.draft_with  [src/gpu/model.rs]
              GpuModel.has_drafter  [src/gpu/model.rs]
              GpuModel.ensure_kv_pages  [src/gpu/model.rs]  ...
              GpuModel.sync_graph_generation  [src/gpu/model.rs]  ...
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
              top_index  [src/cpu/check.rs]  ...
        Profiled.draft  [src/bin/profile.rs]  (impl)
          Profiled.timed  [src/bin/profile.rs]  ...
      Engine.check  [src/answer.rs]
        GpuEngine.check  [src/answer.rs]  (impl)
          GpuModel.check_scores  [src/gpu/model.rs]
            GpuModel.check_with  [src/gpu/model.rs]
              check_round_limit  [src/gpu/model.rs]
              GpuModel.settle  [src/gpu/model.rs]  ...
              GpuModel.ensure_kv_pages  [src/gpu/model.rs]  ...
              GpuModel.sync_graph_generation  [src/gpu/model.rs]  ...
              GpuModel.new_round  [src/gpu/model.rs]  ...
              GpuModel.ensure_saved  [src/gpu/model.rs]
                GpuModel.zeroed  [src/gpu/model.rs]  ...
              GpuModel.feed_lane  [src/gpu/model.rs]  ...
        Profiled.check  [src/bin/profile.rs]  (impl)
          GpuEngine.attention_read_bytes  [src/answer.rs]  ...
          GpuEngine.check  [src/answer.rs]  ...
          milliseconds  [src/bin/profile.rs]
      accept_stochastic_drafts  [src/answer.rs]
        GeneratedCounts.apply  [src/answer.rs]
        candidate_probs  [src/answer.rs]  ...
        next_u01  [src/answer.rs]
        GeneratedCounts.add  [src/answer.rs]
      leading_matches  [src/answer.rs]
        GeneratedCounts.apply  [src/answer.rs]
        argmax  [src/answer.rs]  ...
        GeneratedCounts.add  [src/answer.rs]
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
      decode  [src/answer.rs]
      send_piece  [src/answer.rs]
  DiskCaches.save_prefix  [src/bin/serve.rs]
    GpuEngine.static_checkpoint  [src/answer.rs]
    DiskWriter.queue  [src/bin/serve.rs]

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
  answer_with  [src/answer.rs]
    Engine.prefill_cached  [src/answer.rs]
      GpuEngine.prefill_cached  [src/answer.rs]  (impl)
        GpuModel.fed_tokens  [src/gpu/model.rs]
        common_prefix_len  [src/sessions.rs]
        GpuEngine.park_live  [src/answer.rs]
          GpuModel.fed_tokens  [src/gpu/model.rs]
          Sessions.covering  [src/sessions.rs]
          Sessions.closest  [src/sessions.rs]
            common_prefix_len  [src/sessions.rs]
          GpuModel.parked_checkpoint  [src/gpu/model.rs]
            GpuModel.checkpoint  [src/gpu/model.rs]
              PagedAttentionLayer.snapshot_shared_up_to  [src/gpu/kv.rs]  (guess)
            common_prefix_len  [src/sessions.rs]
            PagedAttentionLayer.snapshot_bytes_up_to  [src/gpu/kv.rs]  (guess)
          Session.new  [src/sessions.rs]
          Sessions.park  [src/sessions.rs]
            Sessions.park_within  [src/sessions.rs]
              common_prefix_len  [src/sessions.rs]
              Session.bytes  [src/sessions.rs]
                PrefixCheckpoint.bytes  [src/gpu/model.rs]
                  PrefixCheckpoint.kv_bytes  [src/gpu/model.rs]
                    KvSlab.byte_len  [src/gpu/kv.rs]  (guess)
        GpuEngine.start_from_best  [src/answer.rs]
          GpuModel.fed_tokens  [src/gpu/model.rs]
          Sessions.best_start  [src/sessions.rs]
            Sessions.closest  [src/sessions.rs]  ...
            common_prefix_len  [src/sessions.rs]
            PrefixCheckpoint.has_kv  [src/gpu/model.rs]  (guess)
          GpuModel.restore_checkpoint  [src/gpu/model.rs]
            PagedAttentionLayer.clear_pages  [src/gpu/kv.rs]  (guess)
            PagedAttentionLayer.restore_shared_pages  [src/gpu/kv.rs]  (guess)
            Gpu.make_room_for_kv  [src/gpu/mod.rs]
              free_vram_bytes  [src/gpu/mod.rs]
              Gpu.finish_vram_frees  [src/gpu/mod.rs]
              Gpu.current_expert_vram_bytes  [src/gpu/mod.rs]
              Gpu.rebalance_expert_vram  [src/gpu/mod.rs]
                Gpu.finish_vram_frees  [src/gpu/mod.rs]
                free_vram_bytes  [src/gpu/mod.rs]
                Timer.take  [src/gpu/timer.rs]  (guess)
                Gpu.read_homes  [src/gpu/mod.rs]
                ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
                Gpu.live_table  [src/gpu/mod.rs]
                  Timer.take  [src/gpu/timer.rs]  (guess)
            GpuModel.kv_bytes_for_tokens  [src/gpu/model.rs]
              key_value_width  [src/gpu/model.rs]
              KvFormat.slab_bytes  [src/gpu/kv.rs]  (guess)
              GpuModel.kv_format  [src/gpu/model.rs]
                key_value_width  [src/gpu/model.rs]
            PagedAttentionLayer.restore_bytes_pages  [src/gpu/kv.rs]  (guess)
          GpuModel.reset_state  [src/gpu/model.rs]
            new_recent_ids  [src/cpu/ngram.rs]
            PagedAttentionLayer.clear_pages  [src/gpu/kv.rs]  (guess)
        GpuEngine.feed_range_chunked  [src/answer.rs]
          GpuModel.feed_chunk  [src/gpu/model.rs]
            Steps.swaps_on  [src/gpu/model.rs]
            GpuModel.feed_round_with  [src/gpu/model.rs]
              check_round_limit  [src/gpu/model.rs]
              GpuModel.settle  [src/gpu/model.rs]
                GpuModel.commit_delta  [src/gpu/model.rs]
                  GpuModel.delta_channels  [src/gpu/model.rs]
                  launch_blocks  [src/gpu/mod.rs]
                  Gpu.timer_on  [src/gpu/mod.rs]
              GpuModel.ensure_kv_pages  [src/gpu/model.rs]
                GpuModel.kv_bytes_for_tokens  [src/gpu/model.rs]  ...
                Gpu.make_room_for_kv  [src/gpu/mod.rs]  ...
                PagedAttentionLayer.ensure_positions  [src/gpu/kv.rs]  (guess)
              GpuModel.sync_graph_generation  [src/gpu/model.rs]
                Gpu.expert_vram_generation  [src/gpu/mod.rs]
                Gpu.expert_stage  [src/gpu/stage.rs]
                  Gpu.read_homes  [src/gpu/mod.rs]
                  Swaps.copy_stream  [src/gpu/swaps.rs]  (guess)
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
                                Gpu.launch_int8_matmul_columns  [src/gpu/mod.rs]
                              ple_name  [src/cpu/ngram.rs]
                              GpuModel.rms_norm  [src/gpu/model.rs]
                                GpuModel.rms_norm_with  [src/gpu/model.rs]
                                  launch_blocks  [src/gpu/mod.rs]
                            GpuModel.ple_conv  [src/gpu/model.rs]
                              GpuModel.rms_norm  [src/gpu/model.rs]  ...
                              ple_name  [src/cpu/ngram.rs]
                              GpuModel.ple_conv_at_once  [src/gpu/model.rs]
                                GpuModel.streams_len  [src/gpu/model.rs]
                                GpuModel.ple_history_len  [src/gpu/model.rs]
                              GpuModel.column  [src/gpu/model.rs]
                                Gpu.view_of  [src/gpu/mod.rs]
                              GpuModel.copy_back  [src/gpu/model.rs]
                            GpuModel.add  [src/gpu/model.rs]
                          GpuModel.copy_back  [src/gpu/model.rs]
                          Gpu.mark  [src/gpu/mod.rs]  ...
                          GpuModel.hyper_mix  [src/gpu/model.rs]
                            layer_prefix  [src/gpu/model.rs]
                            Gpu.is_dense  [src/gpu/dense.rs]
                              is_dense_matrix  [src/gpu/dense.rs]
                              Gpu.matrix  [src/gpu/mod.rs]
                            Gpu.rms_norm_quantize  [src/gpu/dense.rs]
                              checked_quantized  [src/gpu/dense.rs]
                                quantized_words  [src/gpu/dense.rs]
                              launch_blocks  [src/gpu/mod.rs]
                            Gpu.multiply_dense_pair  [src/gpu/dense.rs]
                              Gpu.matrix  [src/gpu/mod.rs]
                              checked_columns  [src/gpu/mod.rs]
                              checked_quantized  [src/gpu/dense.rs]  ...
                              Gpu.count_reads  [src/gpu/mod.rs]  ...
                              matrix_bytes  [src/gpu/mod.rs]
                              int8_parts  [src/gpu/dense.rs]
                              is_dense_matrix  [src/gpu/dense.rs]
                              launch_blocks  [src/gpu/mod.rs]
                              checked_dense  [src/gpu/dense.rs]
                            GpuModel.read_normed  [src/gpu/model.rs]
                              GpuModel.rms_norm  [src/gpu/model.rs]  ...
                              GpuModel.quantized_input  [src/gpu/model.rs]
                                Gpu.quantize  [src/gpu/dense.rs]
                                  checked_quantized  [src/gpu/dense.rs]  ...
                                  launch_blocks  [src/gpu/mod.rs]
                            GpuModel.when_dense  [src/gpu/model.rs]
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
                              Gpu.is_dense_for  [src/gpu/dense.rs]
                                Gpu.matrix  [src/gpu/mod.rs]
                                is_dense_matrix  [src/gpu/dense.rs]
                              Gpu.scaled_silu_quantize  [src/gpu/dense.rs]
                                checked_quantized  [src/gpu/dense.rs]  ...
                                launch_blocks  [src/gpu/mod.rs]
                              Gpu.multiply_dense  [src/gpu/dense.rs]
                                Gpu.matrix  [src/gpu/mod.rs]
                                checked_columns  [src/gpu/mod.rs]
                                checked_quantized  [src/gpu/dense.rs]  ...
                                Gpu.count_reads  [src/gpu/mod.rs]  ...
                                matrix_bytes  [src/gpu/mod.rs]
                                int8_parts  [src/gpu/dense.rs]
                                is_dense_matrix  [src/gpu/dense.rs]
                                launch_blocks  [src/gpu/mod.rs]
                                checked_dense  [src/gpu/dense.rs]
                              Gpu.is_dense_tiles  [src/gpu/dense.rs]
                                Gpu.matrix  [src/gpu/mod.rs]
                              GpuModel.quantized_input  [src/gpu/model.rs]  ...
                              Gpu.multiply  [src/gpu/mod.rs]  ...
                              Quantized.words_mut  [src/gpu/dense.rs]
                          GpuModel.save_tap  [src/gpu/model.rs]
                            GpuModel.column  [src/gpu/model.rs]  ...
                            Gpu.view_of  [src/gpu/mod.rs]
                            GpuModel.copy_back  [src/gpu/model.rs]
                            Gpu.mark  [src/gpu/mod.rs]  ...
                          GpuModel.when_dense  [src/gpu/model.rs]
                          GpuModel.block_output  [src/gpu/model.rs]
                            GpuModel.layer_kind  [src/gpu/model.rs]
                            GpuModel.delta_net_pooled  [src/gpu/model.rs]
                              GpuModel.delta_logs  [src/gpu/model.rs]
                                GpuModel.delta_channels  [src/gpu/model.rs]
                                GpuModel.delta_heads_len  [src/gpu/model.rs]
                                Gpu.view_of  [src/gpu/mod.rs]
                              Gpu.multiply_read_pair  [src/gpu/dense.rs]
                                Gpu.matrix  [src/gpu/mod.rs]
                                Gpu.is_dense_for  [src/gpu/dense.rs]  ...
                                Gpu.multiply_dense_pair  [src/gpu/dense.rs]  ...
                                Gpu.multiply_read  [src/gpu/dense.rs]
                                  Gpu.matrix  [src/gpu/mod.rs]
                                  Gpu.is_dense_for  [src/gpu/dense.rs]  ...
                                  Gpu.multiply_dense  [src/gpu/dense.rs]  ...
                                  Gpu.multiply  [src/gpu/mod.rs]  ...
                              delta_name  [src/gpu/model.rs]
                                layer_prefix  [src/gpu/model.rs]
                              Gpu.view_of  [src/gpu/mod.rs]
                              Gpu.mark  [src/gpu/mod.rs]  ...
                              GpuModel.delta_conv_pooled  [src/gpu/model.rs]
                                delta_name  [src/gpu/model.rs]  ...
                                GpuModel.delta_channels  [src/gpu/model.rs]
                                launch_blocks  [src/gpu/mod.rs]
                                Gpu.mark  [src/gpu/mod.rs]  ...
                              GpuModel.delta_step_pooled  [src/gpu/model.rs]
                                Gpu.count_reads  [src/gpu/mod.rs]  ...
                                launch_blocks  [src/gpu/mod.rs]
                                Gpu.mark  [src/gpu/mod.rs]  ...
                              Gpu.is_dense_for  [src/gpu/dense.rs]  ...
                              Gpu.gated_rms_norm_quantize  [src/gpu/dense.rs]
                                checked_quantized  [src/gpu/dense.rs]  ...
                                launch_blocks  [src/gpu/mod.rs]
                              Gpu.multiply_dense  [src/gpu/dense.rs]  ...
                              GpuModel.delta_gated_norm  [src/gpu/model.rs]
                                delta_name  [src/gpu/model.rs]  ...
                              GpuModel.quantized_input  [src/gpu/model.rs]  ...
                              Gpu.multiply_read  [src/gpu/dense.rs]  ...
                            GpuModel.delta_net  [src/gpu/model.rs]
                              Gpu.multiply_read_pair  [src/gpu/dense.rs]  ...
                              delta_name  [src/gpu/model.rs]  ...
                              Gpu.mark  [src/gpu/mod.rs]  ...
                              GpuModel.delta_conv  [src/gpu/model.rs]
                                delta_name  [src/gpu/model.rs]  ...
                                GpuModel.column  [src/gpu/model.rs]  ...
                                GpuModel.copy_back  [src/gpu/model.rs]
                                Gpu.mark  [src/gpu/mod.rs]  ...
                              GpuModel.delta_step  [src/gpu/model.rs]
                                delta_name  [src/gpu/model.rs]  ...
                                Gpu.count_reads  [src/gpu/mod.rs]  ...
                                GpuModel.column  [src/gpu/model.rs]  ...
                                launch_blocks  [src/gpu/mod.rs]
                                Gpu.mark  [src/gpu/mod.rs]  ...
                                GpuModel.copy_back  [src/gpu/model.rs]
                              Gpu.is_dense_for  [src/gpu/dense.rs]  ...
                              Gpu.gated_rms_norm_quantize  [src/gpu/dense.rs]  ...
                              Gpu.multiply_dense  [src/gpu/dense.rs]  ...
                              GpuModel.delta_gated_norm  [src/gpu/model.rs]  ...
                              GpuModel.quantized_input  [src/gpu/model.rs]  ...
                              Gpu.multiply_read  [src/gpu/dense.rs]  ...
                            GpuModel.attention  [src/gpu/model.rs]
                              Gpu.multiply_read  [src/gpu/dense.rs]  ...
                              attention_name  [src/gpu/model.rs]
                                layer_prefix  [src/gpu/model.rs]
                              GpuModel.split_query_gate_rms_norm  [src/gpu/model.rs]
                                launch_blocks  [src/gpu/mod.rs]
                              Gpu.multiply_read_pair  [src/gpu/dense.rs]  ...
                              GpuModel.rms_norm  [src/gpu/model.rs]  ...
                              Gpu.mark  [src/gpu/mod.rs]  ...
                              GpuModel.attention_columns  [src/gpu/model.rs]
                                GpuModel.rotary_qk_columns  [src/gpu/model.rs]
                                PagedAttentionLayer.format  [src/gpu/kv.rs]
                                GpuModel.kv_append_paged_fp8_pair  [src/gpu/model.rs]
                                  launch_blocks  [src/gpu/mod.rs]
                                GpuModel.kv_append_paged_columns  [src/gpu/model.rs]
                                GpuModel.attend_paged_columns  [src/gpu/model.rs]
                                  GpuModel.attend_paged_gqa  [src/gpu/model.rs]
                                    key_value_width  [src/gpu/model.rs]
                                    attn_splits  [src/gpu/mod.rs]
                                    PagedAttentionLayer.format  [src/gpu/kv.rs]
                                    launch_blocks  [src/gpu/mod.rs]
                                  launch_blocks  [src/gpu/mod.rs]
                                  key_value_width  [src/gpu/model.rs]
                              GpuModel.attention_column  [src/gpu/model.rs]
                                GpuModel.column  [src/gpu/model.rs]  ...
                                GpuModel.rotary_qk_columns  [src/gpu/model.rs]
                                PagedAttentionLayer.format  [src/gpu/kv.rs]
                                GpuModel.kv_append_paged_fp8_pair  [src/gpu/model.rs]  ...
                                GpuModel.kv_append_paged  [src/gpu/model.rs]
                                Gpu.view_of  [src/gpu/mod.rs]
                                attn_splits  [src/gpu/mod.rs]
                                GpuModel.attend_paged  [src/gpu/model.rs]
                                  GpuModel.attend_paged_gqa  [src/gpu/model.rs]  ...
                                  launch_blocks  [src/gpu/mod.rs]
                                  key_value_width  [src/gpu/model.rs]
                              GpuModel.mul_sigmoid  [src/gpu/model.rs]
                              GpuModel.quantized_input  [src/gpu/model.rs]  ...
                          layer_prefix  [src/gpu/model.rs]
                          GpuModel.inject_norm  [src/gpu/model.rs]
                            launch_blocks  [src/gpu/mod.rs]
                            Quantized.words_mut  [src/gpu/dense.rs]
                          GpuModel.inject  [src/gpu/model.rs]
                          GpuModel.moe  [src/gpu/model.rs]
                            GpuModel.router  [src/gpu/model.rs]
                              Gpu.multiply_read_pair  [src/gpu/dense.rs]  ...
                              mlp_name  [src/gpu/model.rs]
                                layer_prefix  [src/gpu/model.rs]
                            GpuModel.tensor  [src/gpu/model.rs]
                              WeightSet.tensor  [src/weights.rs]
                            mlp_name  [src/gpu/model.rs]  ...
                            Gpu.mark  [src/gpu/mod.rs]  ...
                            GpuModel.shared_expert  [src/gpu/model.rs]
                              Gpu.multiply_read_pair  [src/gpu/dense.rs]  ...
                              mlp_name  [src/gpu/model.rs]  ...
                              Gpu.is_dense_for  [src/gpu/dense.rs]  ...
                              Gpu.swiglu_quantize  [src/gpu/dense.rs]
                                checked_quantized  [src/gpu/dense.rs]  ...
                                launch_blocks  [src/gpu/mod.rs]
                              Gpu.multiply_dense  [src/gpu/dense.rs]  ...
                              GpuModel.swiglu  [src/gpu/model.rs]
                              GpuModel.quantized_input  [src/gpu/model.rs]  ...
                              Gpu.multiply_read  [src/gpu/dense.rs]  ...
                            GpuModel.moe_batched  [src/gpu/model.rs]
                              mlp_name  [src/gpu/model.rs]  ...
                              Gpu.host_fits  [src/gpu/mod.rs]
                              tiles_fit  [src/gpu/tiles.rs]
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
                                  round_columns  [src/gpu/mod.rs]
                                  launch_blocks  [src/gpu/mod.rs]
                                Gpu.pinned_view  [src/gpu/mod.rs]
                                HostExperts.mailbox  [src/gpu/host_experts.rs]  (guess)
                                launch_blocks  [src/gpu/mod.rs]
                              Gpu.choose_experts  [src/gpu/mod.rs]
                                Gpu.pick  [src/gpu/mod.rs]  ...
                              Gpu.multiply_expert_tiles  [src/gpu/tiles.rs]
                                tiles_fit  [src/gpu/tiles.rs]
                                round_columns  [src/gpu/mod.rs]
                                Gpu.gate_up_tiles  [src/gpu/tiles.rs]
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
                              Gpu.mark  [src/gpu/mod.rs]  ...
                            GpuModel.read_router  [src/gpu/model.rs]
                              GpuModel.copy_to_host  [src/gpu/model.rs]
                            pick_experts  [src/gpu/mod.rs]
                              rank_in_column  [src/gpu/mod.rs]
                              flags_below  [src/gpu/mod.rs]
                              ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
                              expert_slot  [src/gpu/mod.rs]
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
                          GpuModel.kv_append_ring_columns  [src/gpu/model.rs]
                          GpuModel.column  [src/gpu/model.rs]  ...
                          GpuModel.rotary_with  [src/gpu/model.rs]
                          GpuModel.kv_append_ring  [src/gpu/model.rs]
                          Gpu.mark  [src/gpu/mod.rs]  ...
                        GpuModel.run_check  [src/gpu/model.rs]
                          GpuModel.copy_back  [src/gpu/model.rs]
                          GpuModel.mix  [src/gpu/model.rs]
                            Gpu.is_dense_for  [src/gpu/dense.rs]  ...
                            Gpu.rms_norm_quantize  [src/gpu/dense.rs]  ...
                            Gpu.multiply_dense  [src/gpu/dense.rs]  ...
                            GpuModel.read_normed  [src/gpu/model.rs]  ...
                            GpuModel.when_dense  [src/gpu/model.rs]
                            Gpu.multiply_read  [src/gpu/dense.rs]  ...
                            GpuModel.finish_mix  [src/gpu/model.rs]  ...
                          GpuModel.lm_head  [src/gpu/model.rs]
                            Gpu.multiply_read  [src/gpu/dense.rs]  ...
                            GpuModel.when_dense  [src/gpu/model.rs]
                          GpuModel.copy_to_host  [src/gpu/model.rs]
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
                          row_index  [src/cpu/ngram.rs]
                          io_pool  [src/cpu/ngram.rs]
                          NgramTable.row  [src/cpu/ngram.rs]
                            NgramTable.row_bytes  [src/cpu/ngram.rs]
                              Dtype.size  [src/weights.rs]  (guess)
                            WeightSet.span_bytes  [src/weights.rs]
                            bf16_bytes_to_f32  [src/formats.rs]  ...
                            f32_at  [src/cpu/ngram.rs]
                              Dtype.size  [src/weights.rs]  (guess)
                          NgramTable.read_ahead  [src/cpu/ngram.rs]
                            NgramTable.row_bytes  [src/cpu/ngram.rs]  ...
                            WeightSet.read_ahead  [src/weights.rs]
                      GpuModel.stage_rows_per_token  [src/gpu/model.rs]
                        ple_embeddings  [src/cpu/ngram.rs]
                          ngram_embeddings  [src/cpu/ngram.rs]
                            NgramTable.open  [src/cpu/ngram.rs]
                              WeightSet.tensor  [src/weights.rs]
                              shard_name  [src/cpu/ngram.rs]
                                ple_name  [src/cpu/ngram.rs]
                              open_shard  [src/cpu/ngram.rs]
                                WeightSet.tensor  [src/weights.rs]
                                WeightSet.span  [src/weights.rs]
                                  WeightSet.bytes  [src/weights.rs]
                              from_fp8  [src/formats.rs]
                            read_hashing  [src/cpu/ngram.rs]  ...
                            row_ids  [src/cpu/ngram.rs]  ...
                            shifted_ids  [src/cpu/ngram.rs]  ...
                            NgramTable.row  [src/cpu/ngram.rs]  ...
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
                    Gpu.note_homes_moved  [src/gpu/mod.rs]
                GpuModel.new_round  [src/gpu/model.rs]
                  GpuModel.streams_len  [src/gpu/model.rs]
                  GpuModel.tensor  [src/gpu/model.rs]  ...
                  GpuModel.ple_scratch  [src/gpu/model.rs]
                    GpuModel.tensor  [src/gpu/model.rs]  ...
                    ple_name  [src/cpu/ngram.rs]
                    GpuModel.streams_len  [src/gpu/model.rs]
                    GpuModel.zeroed  [src/gpu/model.rs]
                      GpuModel.lent_buffer  [src/gpu/model.rs]
                        Gpu.view_of  [src/gpu/mod.rs]
                    GpuModel.ple_history_len  [src/gpu/model.rs]
                  GpuModel.new_fuse  [src/gpu/model.rs]
                    GpuModel.streams_len  [src/gpu/model.rs]
                    GpuModel.zeroed  [src/gpu/model.rs]  ...
                    Gpu.quantized  [src/gpu/dense.rs]
                      quantized_words  [src/gpu/dense.rs]
                  GpuModel.new_check  [src/gpu/model.rs]
                    GpuModel.zeroed  [src/gpu/model.rs]  ...
                    GpuModel.streams_len  [src/gpu/model.rs]
                  GpuModel.zeroed  [src/gpu/model.rs]  ...
                  Gpu.quantized  [src/gpu/dense.rs]  ...
                  GpuModel.delta_scratch  [src/gpu/model.rs]
                    GpuModel.delta_channels  [src/gpu/model.rs]
                    GpuModel.zeroed  [src/gpu/model.rs]  ...
                    Gpu.quantized  [src/gpu/dense.rs]  ...
                  GpuModel.attention_scratch  [src/gpu/model.rs]
                    query_width  [src/gpu/model.rs]
                    key_value_width  [src/gpu/model.rs]
                    GpuModel.zeroed  [src/gpu/model.rs]  ...
                    attn_splits  [src/gpu/mod.rs]
                    Gpu.quantized  [src/gpu/dense.rs]  ...
                  GpuModel.moe_scratch  [src/gpu/model.rs]
                    GpuModel.experts_count  [src/gpu/model.rs]
                      GpuModel.tensor  [src/gpu/model.rs]  ...
                      mlp_name  [src/gpu/model.rs]  ...
                    GpuModel.tensor  [src/gpu/model.rs]  ...
                    mlp_name  [src/gpu/model.rs]  ...
                    GpuModel.zeroed  [src/gpu/model.rs]  ...
                    Gpu.quantized  [src/gpu/dense.rs]  ...
                  GpuModel.new_dflash_round  [src/gpu/model.rs]
                    dflash_key_value_width  [src/gpu/model.rs]
                    GpuModel.zeroed  [src/gpu/model.rs]  ...
                    Gpu.quantized  [src/gpu/dense.rs]  ...
            check_round_limit  [src/gpu/model.rs]
            GpuModel.settle  [src/gpu/model.rs]  ...
            GpuModel.ensure_kv_pages  [src/gpu/model.rs]  ...
            Gpu.make_room_for_kv  [src/gpu/mod.rs]  ...
            GpuModel.sync_graph_generation  [src/gpu/model.rs]  ...
            GpuModel.restage_moved_experts  [src/gpu/model.rs]
              Gpu.take_homes_moved  [src/gpu/mod.rs]
              Timer.take  [src/gpu/timer.rs]  (guess)
              Gpu.expert_stage  [src/gpu/stage.rs]  ...
            GpuModel.new_chunk_scratch  [src/gpu/model.rs]
              GpuModel.streams_len  [src/gpu/model.rs]
              GpuModel.experts_count  [src/gpu/model.rs]  ...
              Gpu.expert_chunk_work  [src/gpu/mod.rs]
                Gpu.view_of  [src/gpu/mod.rs]
              GpuModel.chunk_tiles  [src/gpu/model.rs]
                tiles_fit  [src/gpu/tiles.rs]
              Gpu.expert_stage  [src/gpu/stage.rs]  ...
              GpuModel.new_batch_round  [src/gpu/model.rs]
                Gpu.view_of  [src/gpu/mod.rs]
                GpuModel.new_round  [src/gpu/model.rs]  ...
              GpuModel.new_chunk_micro  [src/gpu/model.rs]
                GpuModel.tensor  [src/gpu/model.rs]  ...
                ple_name  [src/cpu/ngram.rs]
                GpuModel.zeroed  [src/gpu/model.rs]  ...
              GpuModel.zeroed  [src/gpu/model.rs]  ...
            Timer.take  [src/gpu/timer.rs]  (guess)
            GpuModel.new_batch_round  [src/gpu/model.rs]  ...
            GpuModel.rows_fit  [src/gpu/model.rs]
            GpuModel.chunk_rows  [src/gpu/model.rs]
              ple_rows_of_round  [src/cpu/ngram.rs]  ...
            GpuModel.streams_len  [src/gpu/model.rs]
            GpuModel.new_chunk_micro  [src/gpu/model.rs]  ...
            GpuModel.stage_head  [src/gpu/model.rs]  ...
            GpuModel.upload  [src/gpu/model.rs]
            Gpu.view_of  [src/gpu/mod.rs]
            Gpu.begin_capture  [src/gpu/mod.rs]  ...
            GpuModel.run_chunk_layers  [src/gpu/model.rs]
              GpuModel.streams_len  [src/gpu/model.rs]
              GpuModel.experts_count  [src/gpu/model.rs]  ...
              GpuModel.stage_layer  [src/gpu/model.rs]
                Gpu.start_stage  [src/gpu/stage.rs]
                  Gpu.expert_layer  [src/gpu/mod.rs]
                  ExpertStage.group  [src/gpu/stage.rs]
                  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
                mlp_name  [src/gpu/model.rs]  ...
              Gpu.view_of  [src/gpu/mod.rs]
              GpuModel.copy_back  [src/gpu/model.rs]
              GpuModel.ple  [src/gpu/model.rs]  ...
              GpuModel.hyper_mix  [src/gpu/model.rs]  ...
              GpuModel.save_tap  [src/gpu/model.rs]  ...
              GpuModel.block_output  [src/gpu/model.rs]  ...
              GpuModel.when_dense  [src/gpu/model.rs]
              layer_prefix  [src/gpu/model.rs]
              GpuModel.inject_norm  [src/gpu/model.rs]  ...
              GpuModel.inject  [src/gpu/model.rs]
              GpuModel.router  [src/gpu/model.rs]  ...
              GpuModel.shared_expert  [src/gpu/model.rs]  ...
              mlp_name  [src/gpu/model.rs]  ...
              Gpu.choose_experts_chunk  [src/gpu/mod.rs]
                Gpu.expert_layer  [src/gpu/mod.rs]
                ExpertStage.homes  [src/gpu/stage.rs]  (guess)
                launch_blocks  [src/gpu/mod.rs]
              GpuModel.chunk_tiles  [src/gpu/model.rs]  ...
              Gpu.multiply_experts_chunk_tiles  [src/gpu/mod.rs]
                tiles_fit  [src/gpu/tiles.rs]
                Gpu.expert_layer  [src/gpu/mod.rs]
                Gpu.pinned_view  [src/gpu/mod.rs]
                Gpu.wait_stage  [src/gpu/stage.rs]
                Gpu.words_of  [src/gpu/mod.rs]
                  Gpu.view_of  [src/gpu/mod.rs]
                launch_blocks  [src/gpu/mod.rs]
              Gpu.multiply_experts_chunk  [src/gpu/mod.rs]
                Gpu.expert_layer  [src/gpu/mod.rs]
                Gpu.pinned_view  [src/gpu/mod.rs]
                launch_blocks  [src/gpu/mod.rs]
              Gpu.combine_experts_chunk  [src/gpu/mod.rs]
            Gpu.end_capture  [src/gpu/mod.rs]  ...
            Gpu.launch_graph  [src/gpu/mod.rs]  ...
            GpuModel.has_dflash  [src/gpu/model.rs]
            GpuModel.copy_back  [src/gpu/model.rs]
            GpuModel.run_dflash_fill  [src/gpu/model.rs]  ...
            GpuModel.final_mix  [src/gpu/model.rs]
              GpuModel.mix  [src/gpu/model.rs]  ...
          GpuEngine.push_ring_checkpoint  [src/answer.rs]
          GpuModel.checkpoint  [src/gpu/model.rs]  ...
        should_save_static  [src/answer.rs]
          common_prefix_len  [src/sessions.rs]
        GpuEngine.set_static_checkpoint  [src/answer.rs]
        GpuModel.checkpoint  [src/gpu/model.rs]  ...
        GpuModel.release_chunk_and_promote  [src/gpu/model.rs]
          PagedAttentionLayer.host_pages  [src/gpu/kv.rs]  (guess)
          Gpu.restore_expert_vram  [src/gpu/mod.rs]
            Gpu.finish_vram_frees  [src/gpu/mod.rs]
            free_vram_bytes  [src/gpu/mod.rs]
            Gpu.current_expert_vram_bytes  [src/gpu/mod.rs]
            Gpu.rebalance_expert_vram  [src/gpu/mod.rs]  ...
          PagedAttentionLayer.promote_host_pages  [src/gpu/kv.rs]  (guess)
        GpuEngine.push_ring_checkpoint  [src/answer.rs]
      Profiled.prefill_cached  [src/bin/profile.rs]  (impl)
        Profiled.timed  [src/bin/profile.rs]
          milliseconds  [src/bin/profile.rs]
        GpuModel.start_timer  [src/gpu/model.rs]
          Gpu.start_timer  [src/gpu/mod.rs]
      Engine.feed_round  [src/answer.rs]
        GpuEngine.feed_round  [src/answer.rs]  (impl)
          GpuModel.feed_round  [src/gpu/model.rs]
            GpuModel.feed_round_with  [src/gpu/model.rs]  ...
        Profiled.feed_round  [src/bin/profile.rs]  (impl)
          Profiled.timed  [src/bin/profile.rs]  ...
          GpuEngine.attention_read_bytes  [src/answer.rs]
            GpuModel.attention_read_bytes  [src/gpu/model.rs]
              key_value_width  [src/gpu/model.rs]
    Engine.scores  [src/answer.rs]
      GpuEngine.scores  [src/answer.rs]  (impl)
        GpuModel.scores  [src/gpu/model.rs]
          Gpu.host_time  [src/gpu/mod.rs]  ...
          GpuModel.final_mix  [src/gpu/model.rs]  ...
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
    GeneratedCounts.apply  [src/answer.rs]
    earliest_stop_index  [src/answer.rs]
    Run.choose_all  [src/answer.rs]
      Run.choose  [src/answer.rs]
        decode  [src/answer.rs]
        printable_text  [src/answer.rs]
        send_piece  [src/answer.rs]
    Engine.feed_round  [src/answer.rs]  ...
    select_token  [src/answer.rs]
      argmax  [src/answer.rs]
        top_index  [src/cpu/check.rs]
          largest  [src/cpu/check.rs]
      candidate_probs  [src/answer.rs]
        largest  [src/cpu/check.rs]
        argmax  [src/answer.rs]  ...
      next_u01  [src/answer.rs]
    Run.choose  [src/answer.rs]  ...
    GeneratedCounts.add  [src/answer.rs]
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
        GpuModel.draft_block_adaptive  [src/gpu/model.rs]
          GpuModel.draft_block_with  [src/gpu/model.rs]
            GpuModel.sync_graph_generation  [src/gpu/model.rs]  ...
            GpuModel.new_block  [src/gpu/model.rs]
              dflash_key_value_width  [src/gpu/model.rs]
              GpuModel.zeroed  [src/gpu/model.rs]  ...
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
                  GpuModel.block_columns  [src/gpu/model.rs]
                    GpuModel.rotary_columns  [src/gpu/model.rs]
                    GpuModel.kv_append_ring_columns  [src/gpu/model.rs]
                    GpuModel.attend_ring  [src/gpu/model.rs]
                      launch_blocks  [src/gpu/mod.rs]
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
                  GpuModel.copy_to_host  [src/gpu/model.rs]
                  Gpu.mark  [src/gpu/mod.rs]  ...
              Gpu.end_capture  [src/gpu/mod.rs]  ...
            Gpu.launch_graph  [src/gpu/mod.rs]  ...
            GpuModel.run_block  [src/gpu/model.rs]  ...
            GpuModel.pick_block  [src/gpu/model.rs]
              WeightSet.bytes  [src/weights.rs]
              Gpu.host_time  [src/gpu/mod.rs]  ...
              select_adaptive  [src/gpu/selector.rs]
                select_with_confidence  [src/gpu/selector.rs]
                  top_candidates  [src/gpu/selector.rs]
                    ranking  [src/gpu/selector.rs]
                  codebook_row  [src/gpu/selector.rs]
                    bf16_bytes_to_f32  [src/formats.rs]  ...
                  best_candidate  [src/gpu/selector.rs]
                    codebook_row  [src/gpu/selector.rs]  ...
                    path_score  [src/gpu/selector.rs]
                    ranking  [src/gpu/selector.rs]
                  candidate_prob  [src/gpu/selector.rs]
              select  [src/gpu/selector.rs]
                select_with_confidence  [src/gpu/selector.rs]  ...
        GpuModel.draft_block  [src/gpu/model.rs]
          GpuModel.draft_block_with  [src/gpu/model.rs]  ...
        GpuModel.draft  [src/gpu/model.rs]
          GpuModel.draft_with  [src/gpu/model.rs]
            GpuModel.has_drafter  [src/gpu/model.rs]
            GpuModel.ensure_kv_pages  [src/gpu/model.rs]  ...
            GpuModel.sync_graph_generation  [src/gpu/model.rs]  ...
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
            top_index  [src/cpu/check.rs]  ...
      Profiled.draft  [src/bin/profile.rs]  (impl)
        Profiled.timed  [src/bin/profile.rs]  ...
    Engine.check  [src/answer.rs]
      GpuEngine.check  [src/answer.rs]  (impl)
        GpuModel.check_scores  [src/gpu/model.rs]
          GpuModel.check_with  [src/gpu/model.rs]
            check_round_limit  [src/gpu/model.rs]
            GpuModel.settle  [src/gpu/model.rs]  ...
            GpuModel.ensure_kv_pages  [src/gpu/model.rs]  ...
            GpuModel.sync_graph_generation  [src/gpu/model.rs]  ...
            GpuModel.new_round  [src/gpu/model.rs]  ...
            GpuModel.ensure_saved  [src/gpu/model.rs]
              GpuModel.zeroed  [src/gpu/model.rs]  ...
            GpuModel.feed_lane  [src/gpu/model.rs]  ...
      Profiled.check  [src/bin/profile.rs]  (impl)
        GpuEngine.attention_read_bytes  [src/answer.rs]  ...
        GpuEngine.check  [src/answer.rs]  ...
        milliseconds  [src/bin/profile.rs]
    accept_stochastic_drafts  [src/answer.rs]
      GeneratedCounts.apply  [src/answer.rs]
      candidate_probs  [src/answer.rs]  ...
      next_u01  [src/answer.rs]
      GeneratedCounts.add  [src/answer.rs]
    leading_matches  [src/answer.rs]
      GeneratedCounts.apply  [src/answer.rs]
      argmax  [src/answer.rs]  ...
      GeneratedCounts.add  [src/answer.rs]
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
    decode  [src/answer.rs]
    send_piece  [src/answer.rs]
  SampleOptions.default  [src/answer.rs]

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
              NgramTable.open  [src/cpu/ngram.rs]
                WeightSet.tensor  [src/weights.rs]
                shard_name  [src/cpu/ngram.rs]
                  ple_name  [src/cpu/ngram.rs]
                open_shard  [src/cpu/ngram.rs]
                  WeightSet.tensor  [src/weights.rs]
                  WeightSet.span  [src/weights.rs]
                    WeightSet.bytes  [src/weights.rs]
                from_fp8  [src/formats.rs]
              read_hashing  [src/cpu/ngram.rs]
                i64_values  [src/cpu/ngram.rs]
                  WeightSet.bytes  [src/weights.rs]
                ple_name  [src/cpu/ngram.rs]
              row_ids  [src/cpu/ngram.rs]
                mixed_hash  [src/cpu/ngram.rs]
              shifted_ids  [src/cpu/ngram.rs]
                shifted_token  [src/cpu/ngram.rs]
              NgramTable.row  [src/cpu/ngram.rs]
                NgramTable.row_bytes  [src/cpu/ngram.rs]
                  Dtype.size  [src/weights.rs]  (guess)
                WeightSet.span_bytes  [src/weights.rs]
                bf16_bytes_to_f32  [src/formats.rs]  ...
                f32_at  [src/cpu/ngram.rs]
                  Dtype.size  [src/weights.rs]  (guess)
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
              NgramTable.open  [src/cpu/ngram.rs]
                WeightSet.tensor  [src/weights.rs]
                shard_name  [src/cpu/ngram.rs]
                  ple_name  [src/cpu/ngram.rs]
                open_shard  [src/cpu/ngram.rs]
                  WeightSet.tensor  [src/weights.rs]
                  WeightSet.span  [src/weights.rs]
                    WeightSet.bytes  [src/weights.rs]
                from_fp8  [src/formats.rs]
              read_hashing  [src/cpu/ngram.rs]
                i64_values  [src/cpu/ngram.rs]
                  WeightSet.bytes  [src/weights.rs]
                ple_name  [src/cpu/ngram.rs]
              row_ids  [src/cpu/ngram.rs]
                mixed_hash  [src/cpu/ngram.rs]
              shifted_ids  [src/cpu/ngram.rs]
                shifted_token  [src/cpu/ngram.rs]
              NgramTable.row  [src/cpu/ngram.rs]
                NgramTable.row_bytes  [src/cpu/ngram.rs]
                  Dtype.size  [src/weights.rs]  (guess)
                WeightSet.span_bytes  [src/weights.rs]
                bf16_bytes_to_f32  [src/formats.rs]  ...
                f32_at  [src/cpu/ngram.rs]
                  Dtype.size  [src/weights.rs]  (guess)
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
        GpuModel.lent_buffer  [src/gpu/model.rs]
          Gpu.view_of  [src/gpu/mod.rs]
      GpuModel.streams_len  [src/gpu/model.rs]
      GpuModel.ple_history_len  [src/gpu/model.rs]
      new_recent_ids  [src/cpu/ngram.rs]
      GpuModel.delta_pool  [src/gpu/model.rs]
        GpuModel.delta_layer_indices  [src/gpu/model.rs]
          GpuModel.layer_kind  [src/gpu/model.rs]
        GpuModel.delta_heads_len  [src/gpu/model.rs]
        GpuModel.zeroed  [src/gpu/model.rs]  ...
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
          PagedAttentionLayer.with_format  [src/gpu/kv.rs]
          GpuModel.kv_format  [src/gpu/model.rs]
            key_value_width  [src/gpu/model.rs]
      GpuModel.dflash_layers  [src/gpu/model.rs]
        dflash_key_value_width  [src/gpu/model.rs]
        DflashCache.new  [src/gpu/kv.rs]
    GpuModel.zeroed  [src/gpu/model.rs]  ...
    GpuModel.streams_len  [src/gpu/model.rs]
    GpuModel.new_round  [src/gpu/model.rs]
      GpuModel.streams_len  [src/gpu/model.rs]
      GpuModel.tensor  [src/gpu/model.rs]  ...
      GpuModel.ple_scratch  [src/gpu/model.rs]
        GpuModel.tensor  [src/gpu/model.rs]  ...
        ple_name  [src/cpu/ngram.rs]
        GpuModel.streams_len  [src/gpu/model.rs]
        GpuModel.zeroed  [src/gpu/model.rs]  ...
        GpuModel.ple_history_len  [src/gpu/model.rs]
      GpuModel.new_fuse  [src/gpu/model.rs]
        GpuModel.streams_len  [src/gpu/model.rs]
        GpuModel.zeroed  [src/gpu/model.rs]  ...
        Gpu.quantized  [src/gpu/dense.rs]
          quantized_words  [src/gpu/dense.rs]
      GpuModel.new_check  [src/gpu/model.rs]
        GpuModel.zeroed  [src/gpu/model.rs]  ...
        GpuModel.streams_len  [src/gpu/model.rs]
      GpuModel.zeroed  [src/gpu/model.rs]  ...
      Gpu.quantized  [src/gpu/dense.rs]  ...
      GpuModel.delta_scratch  [src/gpu/model.rs]
        GpuModel.delta_channels  [src/gpu/model.rs]
        GpuModel.zeroed  [src/gpu/model.rs]  ...
        Gpu.quantized  [src/gpu/dense.rs]  ...
      GpuModel.attention_scratch  [src/gpu/model.rs]
        query_width  [src/gpu/model.rs]
        key_value_width  [src/gpu/model.rs]
        GpuModel.zeroed  [src/gpu/model.rs]  ...
        attn_splits  [src/gpu/mod.rs]
        Gpu.quantized  [src/gpu/dense.rs]  ...
      GpuModel.moe_scratch  [src/gpu/model.rs]
        GpuModel.experts_count  [src/gpu/model.rs]  ...
        GpuModel.tensor  [src/gpu/model.rs]  ...
        mlp_name  [src/gpu/model.rs]  ...
        GpuModel.zeroed  [src/gpu/model.rs]  ...
        Gpu.quantized  [src/gpu/dense.rs]  ...
      GpuModel.new_dflash_round  [src/gpu/model.rs]
        dflash_key_value_width  [src/gpu/model.rs]
        GpuModel.zeroed  [src/gpu/model.rs]  ...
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
        GpuModel.ensure_kv_pages  [src/gpu/model.rs]
          GpuModel.kv_bytes_for_tokens  [src/gpu/model.rs]
            key_value_width  [src/gpu/model.rs]
            KvFormat.slab_bytes  [src/gpu/kv.rs]  (guess)
            GpuModel.kv_format  [src/gpu/model.rs]
              key_value_width  [src/gpu/model.rs]
          Gpu.make_room_for_kv  [src/gpu/mod.rs]
            free_vram_bytes  [src/gpu/mod.rs]
            Gpu.finish_vram_frees  [src/gpu/mod.rs]
            Gpu.current_expert_vram_bytes  [src/gpu/mod.rs]
            Gpu.rebalance_expert_vram  [src/gpu/mod.rs]
              Gpu.finish_vram_frees  [src/gpu/mod.rs]
              free_vram_bytes  [src/gpu/mod.rs]
              Timer.take  [src/gpu/timer.rs]  (guess)
              Gpu.read_homes  [src/gpu/mod.rs]
              ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
              Gpu.live_table  [src/gpu/mod.rs]
                Timer.take  [src/gpu/timer.rs]  (guess)
          PagedAttentionLayer.ensure_positions  [src/gpu/kv.rs]  (guess)
        GpuModel.sync_graph_generation  [src/gpu/model.rs]
          Gpu.expert_vram_generation  [src/gpu/mod.rs]
          Gpu.expert_stage  [src/gpu/stage.rs]
            Gpu.read_homes  [src/gpu/mod.rs]
            Swaps.copy_stream  [src/gpu/swaps.rs]  (guess)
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
                          Gpu.launch_int8_matmul_columns  [src/gpu/mod.rs]
                        ple_name  [src/cpu/ngram.rs]
                        GpuModel.rms_norm  [src/gpu/model.rs]
                          GpuModel.rms_norm_with  [src/gpu/model.rs]
                            launch_blocks  [src/gpu/mod.rs]
                      GpuModel.ple_conv  [src/gpu/model.rs]
                        GpuModel.rms_norm  [src/gpu/model.rs]  ...
                        ple_name  [src/cpu/ngram.rs]
                        GpuModel.ple_conv_at_once  [src/gpu/model.rs]
                          GpuModel.streams_len  [src/gpu/model.rs]
                          GpuModel.ple_history_len  [src/gpu/model.rs]
                        GpuModel.column  [src/gpu/model.rs]
                          Gpu.view_of  [src/gpu/mod.rs]
                        GpuModel.copy_back  [src/gpu/model.rs]
                      GpuModel.add  [src/gpu/model.rs]
                    GpuModel.copy_back  [src/gpu/model.rs]
                    Gpu.mark  [src/gpu/mod.rs]  ...
                    GpuModel.hyper_mix  [src/gpu/model.rs]
                      layer_prefix  [src/gpu/model.rs]
                      Gpu.is_dense  [src/gpu/dense.rs]
                        is_dense_matrix  [src/gpu/dense.rs]
                        Gpu.matrix  [src/gpu/mod.rs]
                      Gpu.rms_norm_quantize  [src/gpu/dense.rs]
                        checked_quantized  [src/gpu/dense.rs]
                          quantized_words  [src/gpu/dense.rs]
                        launch_blocks  [src/gpu/mod.rs]
                      Gpu.multiply_dense_pair  [src/gpu/dense.rs]
                        Gpu.matrix  [src/gpu/mod.rs]
                        checked_columns  [src/gpu/mod.rs]
                        checked_quantized  [src/gpu/dense.rs]  ...
                        Gpu.count_reads  [src/gpu/mod.rs]  ...
                        matrix_bytes  [src/gpu/mod.rs]
                        int8_parts  [src/gpu/dense.rs]
                        is_dense_matrix  [src/gpu/dense.rs]
                        launch_blocks  [src/gpu/mod.rs]
                        checked_dense  [src/gpu/dense.rs]
                      GpuModel.read_normed  [src/gpu/model.rs]
                        GpuModel.rms_norm  [src/gpu/model.rs]  ...
                        GpuModel.quantized_input  [src/gpu/model.rs]
                          Gpu.quantize  [src/gpu/dense.rs]
                            checked_quantized  [src/gpu/dense.rs]  ...
                            launch_blocks  [src/gpu/mod.rs]
                      GpuModel.when_dense  [src/gpu/model.rs]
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
                        Gpu.is_dense_for  [src/gpu/dense.rs]
                          Gpu.matrix  [src/gpu/mod.rs]
                          is_dense_matrix  [src/gpu/dense.rs]
                        Gpu.scaled_silu_quantize  [src/gpu/dense.rs]
                          checked_quantized  [src/gpu/dense.rs]  ...
                          launch_blocks  [src/gpu/mod.rs]
                        Gpu.multiply_dense  [src/gpu/dense.rs]
                          Gpu.matrix  [src/gpu/mod.rs]
                          checked_columns  [src/gpu/mod.rs]
                          checked_quantized  [src/gpu/dense.rs]  ...
                          Gpu.count_reads  [src/gpu/mod.rs]  ...
                          matrix_bytes  [src/gpu/mod.rs]
                          int8_parts  [src/gpu/dense.rs]
                          is_dense_matrix  [src/gpu/dense.rs]
                          launch_blocks  [src/gpu/mod.rs]
                          checked_dense  [src/gpu/dense.rs]
                        Gpu.is_dense_tiles  [src/gpu/dense.rs]
                          Gpu.matrix  [src/gpu/mod.rs]
                        GpuModel.quantized_input  [src/gpu/model.rs]  ...
                        Gpu.multiply  [src/gpu/mod.rs]  ...
                        Quantized.words_mut  [src/gpu/dense.rs]
                    GpuModel.save_tap  [src/gpu/model.rs]
                      GpuModel.column  [src/gpu/model.rs]  ...
                      Gpu.view_of  [src/gpu/mod.rs]
                      GpuModel.copy_back  [src/gpu/model.rs]
                      Gpu.mark  [src/gpu/mod.rs]  ...
                    GpuModel.when_dense  [src/gpu/model.rs]
                    GpuModel.block_output  [src/gpu/model.rs]
                      GpuModel.layer_kind  [src/gpu/model.rs]
                      GpuModel.delta_net_pooled  [src/gpu/model.rs]
                        GpuModel.delta_logs  [src/gpu/model.rs]
                          GpuModel.delta_channels  [src/gpu/model.rs]
                          GpuModel.delta_heads_len  [src/gpu/model.rs]
                          Gpu.view_of  [src/gpu/mod.rs]
                        Gpu.multiply_read_pair  [src/gpu/dense.rs]
                          Gpu.matrix  [src/gpu/mod.rs]
                          Gpu.is_dense_for  [src/gpu/dense.rs]  ...
                          Gpu.multiply_dense_pair  [src/gpu/dense.rs]  ...
                          Gpu.multiply_read  [src/gpu/dense.rs]
                            Gpu.matrix  [src/gpu/mod.rs]
                            Gpu.is_dense_for  [src/gpu/dense.rs]  ...
                            Gpu.multiply_dense  [src/gpu/dense.rs]  ...
                            Gpu.multiply  [src/gpu/mod.rs]  ...
                        delta_name  [src/gpu/model.rs]
                          layer_prefix  [src/gpu/model.rs]
                        Gpu.view_of  [src/gpu/mod.rs]
                        Gpu.mark  [src/gpu/mod.rs]  ...
                        GpuModel.delta_conv_pooled  [src/gpu/model.rs]
                          delta_name  [src/gpu/model.rs]  ...
                          GpuModel.delta_channels  [src/gpu/model.rs]
                          launch_blocks  [src/gpu/mod.rs]
                          Gpu.mark  [src/gpu/mod.rs]  ...
                        GpuModel.delta_step_pooled  [src/gpu/model.rs]
                          Gpu.count_reads  [src/gpu/mod.rs]  ...
                          launch_blocks  [src/gpu/mod.rs]
                          Gpu.mark  [src/gpu/mod.rs]  ...
                        Gpu.is_dense_for  [src/gpu/dense.rs]  ...
                        Gpu.gated_rms_norm_quantize  [src/gpu/dense.rs]
                          checked_quantized  [src/gpu/dense.rs]  ...
                          launch_blocks  [src/gpu/mod.rs]
                        Gpu.multiply_dense  [src/gpu/dense.rs]  ...
                        GpuModel.delta_gated_norm  [src/gpu/model.rs]
                          delta_name  [src/gpu/model.rs]  ...
                        GpuModel.quantized_input  [src/gpu/model.rs]  ...
                        Gpu.multiply_read  [src/gpu/dense.rs]  ...
                      GpuModel.delta_net  [src/gpu/model.rs]
                        Gpu.multiply_read_pair  [src/gpu/dense.rs]  ...
                        delta_name  [src/gpu/model.rs]  ...
                        Gpu.mark  [src/gpu/mod.rs]  ...
                        GpuModel.delta_conv  [src/gpu/model.rs]
                          delta_name  [src/gpu/model.rs]  ...
                          GpuModel.column  [src/gpu/model.rs]  ...
                          GpuModel.copy_back  [src/gpu/model.rs]
                          Gpu.mark  [src/gpu/mod.rs]  ...
                        GpuModel.delta_step  [src/gpu/model.rs]
                          delta_name  [src/gpu/model.rs]  ...
                          Gpu.count_reads  [src/gpu/mod.rs]  ...
                          GpuModel.column  [src/gpu/model.rs]  ...
                          launch_blocks  [src/gpu/mod.rs]
                          Gpu.mark  [src/gpu/mod.rs]  ...
                          GpuModel.copy_back  [src/gpu/model.rs]
                        Gpu.is_dense_for  [src/gpu/dense.rs]  ...
                        Gpu.gated_rms_norm_quantize  [src/gpu/dense.rs]  ...
                        Gpu.multiply_dense  [src/gpu/dense.rs]  ...
                        GpuModel.delta_gated_norm  [src/gpu/model.rs]  ...
                        GpuModel.quantized_input  [src/gpu/model.rs]  ...
                        Gpu.multiply_read  [src/gpu/dense.rs]  ...
                      GpuModel.attention  [src/gpu/model.rs]
                        Gpu.multiply_read  [src/gpu/dense.rs]  ...
                        attention_name  [src/gpu/model.rs]
                          layer_prefix  [src/gpu/model.rs]
                        GpuModel.split_query_gate_rms_norm  [src/gpu/model.rs]
                          launch_blocks  [src/gpu/mod.rs]
                        Gpu.multiply_read_pair  [src/gpu/dense.rs]  ...
                        GpuModel.rms_norm  [src/gpu/model.rs]  ...
                        Gpu.mark  [src/gpu/mod.rs]  ...
                        GpuModel.attention_columns  [src/gpu/model.rs]
                          GpuModel.rotary_qk_columns  [src/gpu/model.rs]
                          PagedAttentionLayer.format  [src/gpu/kv.rs]
                          GpuModel.kv_append_paged_fp8_pair  [src/gpu/model.rs]
                            launch_blocks  [src/gpu/mod.rs]
                          GpuModel.kv_append_paged_columns  [src/gpu/model.rs]
                          GpuModel.attend_paged_columns  [src/gpu/model.rs]
                            GpuModel.attend_paged_gqa  [src/gpu/model.rs]
                              key_value_width  [src/gpu/model.rs]
                              attn_splits  [src/gpu/mod.rs]
                              PagedAttentionLayer.format  [src/gpu/kv.rs]
                              launch_blocks  [src/gpu/mod.rs]
                            launch_blocks  [src/gpu/mod.rs]
                            key_value_width  [src/gpu/model.rs]
                        GpuModel.attention_column  [src/gpu/model.rs]
                          GpuModel.column  [src/gpu/model.rs]  ...
                          GpuModel.rotary_qk_columns  [src/gpu/model.rs]
                          PagedAttentionLayer.format  [src/gpu/kv.rs]
                          GpuModel.kv_append_paged_fp8_pair  [src/gpu/model.rs]  ...
                          GpuModel.kv_append_paged  [src/gpu/model.rs]
                          Gpu.view_of  [src/gpu/mod.rs]
                          attn_splits  [src/gpu/mod.rs]
                          GpuModel.attend_paged  [src/gpu/model.rs]
                            GpuModel.attend_paged_gqa  [src/gpu/model.rs]  ...
                            launch_blocks  [src/gpu/mod.rs]
                            key_value_width  [src/gpu/model.rs]
                        GpuModel.mul_sigmoid  [src/gpu/model.rs]
                        GpuModel.quantized_input  [src/gpu/model.rs]  ...
                    layer_prefix  [src/gpu/model.rs]
                    GpuModel.inject_norm  [src/gpu/model.rs]
                      launch_blocks  [src/gpu/mod.rs]
                      Quantized.words_mut  [src/gpu/dense.rs]
                    GpuModel.inject  [src/gpu/model.rs]
                    GpuModel.moe  [src/gpu/model.rs]
                      GpuModel.router  [src/gpu/model.rs]
                        Gpu.multiply_read_pair  [src/gpu/dense.rs]  ...
                        mlp_name  [src/gpu/model.rs]
                          layer_prefix  [src/gpu/model.rs]
                      GpuModel.tensor  [src/gpu/model.rs]
                        WeightSet.tensor  [src/weights.rs]
                      mlp_name  [src/gpu/model.rs]  ...
                      Gpu.mark  [src/gpu/mod.rs]  ...
                      GpuModel.shared_expert  [src/gpu/model.rs]
                        Gpu.multiply_read_pair  [src/gpu/dense.rs]  ...
                        mlp_name  [src/gpu/model.rs]  ...
                        Gpu.is_dense_for  [src/gpu/dense.rs]  ...
                        Gpu.swiglu_quantize  [src/gpu/dense.rs]
                          checked_quantized  [src/gpu/dense.rs]  ...
                          launch_blocks  [src/gpu/mod.rs]
                        Gpu.multiply_dense  [src/gpu/dense.rs]  ...
                        GpuModel.swiglu  [src/gpu/model.rs]
                        GpuModel.quantized_input  [src/gpu/model.rs]  ...
                        Gpu.multiply_read  [src/gpu/dense.rs]  ...
                      GpuModel.moe_batched  [src/gpu/model.rs]
                        mlp_name  [src/gpu/model.rs]  ...
                        Gpu.host_fits  [src/gpu/mod.rs]
                        tiles_fit  [src/gpu/tiles.rs]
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
                            round_columns  [src/gpu/mod.rs]
                            launch_blocks  [src/gpu/mod.rs]
                          Gpu.pinned_view  [src/gpu/mod.rs]
                          HostExperts.mailbox  [src/gpu/host_experts.rs]  (guess)
                          launch_blocks  [src/gpu/mod.rs]
                        Gpu.choose_experts  [src/gpu/mod.rs]
                          Gpu.pick  [src/gpu/mod.rs]  ...
                        Gpu.multiply_expert_tiles  [src/gpu/tiles.rs]
                          tiles_fit  [src/gpu/tiles.rs]
                          round_columns  [src/gpu/mod.rs]
                          Gpu.gate_up_tiles  [src/gpu/tiles.rs]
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
                        Gpu.mark  [src/gpu/mod.rs]  ...
                      GpuModel.read_router  [src/gpu/model.rs]
                        GpuModel.copy_to_host  [src/gpu/model.rs]
                      pick_experts  [src/gpu/mod.rs]
                        rank_in_column  [src/gpu/mod.rs]
                        flags_below  [src/gpu/mod.rs]
                        ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
                        expert_slot  [src/gpu/mod.rs]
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
                    GpuModel.kv_append_ring_columns  [src/gpu/model.rs]
                    GpuModel.column  [src/gpu/model.rs]  ...
                    GpuModel.rotary_with  [src/gpu/model.rs]
                    GpuModel.kv_append_ring  [src/gpu/model.rs]
                    Gpu.mark  [src/gpu/mod.rs]  ...
                  GpuModel.run_check  [src/gpu/model.rs]
                    GpuModel.copy_back  [src/gpu/model.rs]
                    GpuModel.mix  [src/gpu/model.rs]
                      Gpu.is_dense_for  [src/gpu/dense.rs]  ...
                      Gpu.rms_norm_quantize  [src/gpu/dense.rs]  ...
                      Gpu.multiply_dense  [src/gpu/dense.rs]  ...
                      GpuModel.read_normed  [src/gpu/model.rs]  ...
                      GpuModel.when_dense  [src/gpu/model.rs]
                      Gpu.multiply_read  [src/gpu/dense.rs]  ...
                      GpuModel.finish_mix  [src/gpu/model.rs]  ...
                    GpuModel.lm_head  [src/gpu/model.rs]
                      Gpu.multiply_read  [src/gpu/dense.rs]  ...
                      GpuModel.when_dense  [src/gpu/model.rs]
                    GpuModel.copy_to_host  [src/gpu/model.rs]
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
                    row_index  [src/cpu/ngram.rs]
                    io_pool  [src/cpu/ngram.rs]
                    NgramTable.row  [src/cpu/ngram.rs]
                      NgramTable.row_bytes  [src/cpu/ngram.rs]
                        Dtype.size  [src/weights.rs]  (guess)
                      WeightSet.span_bytes  [src/weights.rs]
                      bf16_bytes_to_f32  [src/formats.rs]  ...
                      f32_at  [src/cpu/ngram.rs]
                        Dtype.size  [src/weights.rs]  (guess)
                    NgramTable.read_ahead  [src/cpu/ngram.rs]
                      NgramTable.row_bytes  [src/cpu/ngram.rs]  ...
                      WeightSet.read_ahead  [src/weights.rs]
                GpuModel.stage_rows_per_token  [src/gpu/model.rs]
                  ple_embeddings  [src/cpu/ngram.rs]
                    ngram_embeddings  [src/cpu/ngram.rs]
                      NgramTable.open  [src/cpu/ngram.rs]
                        WeightSet.tensor  [src/weights.rs]
                        shard_name  [src/cpu/ngram.rs]
                          ple_name  [src/cpu/ngram.rs]
                        open_shard  [src/cpu/ngram.rs]
                          WeightSet.tensor  [src/weights.rs]
                          WeightSet.span  [src/weights.rs]
                            WeightSet.bytes  [src/weights.rs]
                        from_fp8  [src/formats.rs]
                      read_hashing  [src/cpu/ngram.rs]  ...
                      row_ids  [src/cpu/ngram.rs]  ...
                      shifted_ids  [src/cpu/ngram.rs]  ...
                      NgramTable.row  [src/cpu/ngram.rs]  ...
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
              Gpu.note_homes_moved  [src/gpu/mod.rs]
          GpuModel.new_round  [src/gpu/model.rs]
            GpuModel.streams_len  [src/gpu/model.rs]
            GpuModel.tensor  [src/gpu/model.rs]  ...
            GpuModel.ple_scratch  [src/gpu/model.rs]
              GpuModel.tensor  [src/gpu/model.rs]  ...
              ple_name  [src/cpu/ngram.rs]
              GpuModel.streams_len  [src/gpu/model.rs]
              GpuModel.zeroed  [src/gpu/model.rs]
                GpuModel.lent_buffer  [src/gpu/model.rs]
                  Gpu.view_of  [src/gpu/mod.rs]
              GpuModel.ple_history_len  [src/gpu/model.rs]
            GpuModel.new_fuse  [src/gpu/model.rs]
              GpuModel.streams_len  [src/gpu/model.rs]
              GpuModel.zeroed  [src/gpu/model.rs]  ...
              Gpu.quantized  [src/gpu/dense.rs]
                quantized_words  [src/gpu/dense.rs]
            GpuModel.new_check  [src/gpu/model.rs]
              GpuModel.zeroed  [src/gpu/model.rs]  ...
              GpuModel.streams_len  [src/gpu/model.rs]
            GpuModel.zeroed  [src/gpu/model.rs]  ...
            Gpu.quantized  [src/gpu/dense.rs]  ...
            GpuModel.delta_scratch  [src/gpu/model.rs]
              GpuModel.delta_channels  [src/gpu/model.rs]
              GpuModel.zeroed  [src/gpu/model.rs]  ...
              Gpu.quantized  [src/gpu/dense.rs]  ...
            GpuModel.attention_scratch  [src/gpu/model.rs]
              query_width  [src/gpu/model.rs]
              key_value_width  [src/gpu/model.rs]
              GpuModel.zeroed  [src/gpu/model.rs]  ...
              attn_splits  [src/gpu/mod.rs]
              Gpu.quantized  [src/gpu/dense.rs]  ...
            GpuModel.moe_scratch  [src/gpu/model.rs]
              GpuModel.experts_count  [src/gpu/model.rs]
                GpuModel.tensor  [src/gpu/model.rs]  ...
                mlp_name  [src/gpu/model.rs]  ...
              GpuModel.tensor  [src/gpu/model.rs]  ...
              mlp_name  [src/gpu/model.rs]  ...
              GpuModel.zeroed  [src/gpu/model.rs]  ...
              Gpu.quantized  [src/gpu/dense.rs]  ...
            GpuModel.new_dflash_round  [src/gpu/model.rs]
              dflash_key_value_width  [src/gpu/model.rs]
              GpuModel.zeroed  [src/gpu/model.rs]  ...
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
    GpuModel.ensure_kv_pages  [src/gpu/model.rs]
      GpuModel.kv_bytes_for_tokens  [src/gpu/model.rs]
        key_value_width  [src/gpu/model.rs]
        KvFormat.slab_bytes  [src/gpu/kv.rs]  (guess)
        GpuModel.kv_format  [src/gpu/model.rs]
          key_value_width  [src/gpu/model.rs]
      Gpu.make_room_for_kv  [src/gpu/mod.rs]
        free_vram_bytes  [src/gpu/mod.rs]
        Gpu.finish_vram_frees  [src/gpu/mod.rs]
        Gpu.current_expert_vram_bytes  [src/gpu/mod.rs]
        Gpu.rebalance_expert_vram  [src/gpu/mod.rs]
          Gpu.finish_vram_frees  [src/gpu/mod.rs]
          free_vram_bytes  [src/gpu/mod.rs]
          Timer.take  [src/gpu/timer.rs]  (guess)
          Gpu.read_homes  [src/gpu/mod.rs]
          ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
          Gpu.live_table  [src/gpu/mod.rs]
            Timer.take  [src/gpu/timer.rs]  (guess)
      PagedAttentionLayer.ensure_positions  [src/gpu/kv.rs]  (guess)
    GpuModel.sync_graph_generation  [src/gpu/model.rs]
      Gpu.expert_vram_generation  [src/gpu/mod.rs]
      Gpu.expert_stage  [src/gpu/stage.rs]
        Gpu.read_homes  [src/gpu/mod.rs]
        Swaps.copy_stream  [src/gpu/swaps.rs]  (guess)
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
            row_index  [src/cpu/ngram.rs]
            io_pool  [src/cpu/ngram.rs]
            NgramTable.row  [src/cpu/ngram.rs]
              NgramTable.row_bytes  [src/cpu/ngram.rs]
                Dtype.size  [src/weights.rs]  (guess)
              WeightSet.span_bytes  [src/weights.rs]
              bf16_bytes_to_f32  [src/formats.rs]  ...
              f32_at  [src/cpu/ngram.rs]
                Dtype.size  [src/weights.rs]  (guess)
            NgramTable.read_ahead  [src/cpu/ngram.rs]
              NgramTable.row_bytes  [src/cpu/ngram.rs]  ...
              WeightSet.read_ahead  [src/weights.rs]
        GpuModel.stage_rows_per_token  [src/gpu/model.rs]
          ple_embeddings  [src/cpu/ngram.rs]
            ngram_embeddings  [src/cpu/ngram.rs]
              NgramTable.open  [src/cpu/ngram.rs]
                WeightSet.tensor  [src/weights.rs]
                shard_name  [src/cpu/ngram.rs]
                  ple_name  [src/cpu/ngram.rs]
                open_shard  [src/cpu/ngram.rs]
                  WeightSet.tensor  [src/weights.rs]
                  WeightSet.span  [src/weights.rs]
                    WeightSet.bytes  [src/weights.rs]
                from_fp8  [src/formats.rs]
              read_hashing  [src/cpu/ngram.rs]  ...
              row_ids  [src/cpu/ngram.rs]  ...
              shifted_ids  [src/cpu/ngram.rs]  ...
              NgramTable.row  [src/cpu/ngram.rs]  ...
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
            Gpu.launch_int8_matmul_columns  [src/gpu/mod.rs]
          ple_name  [src/cpu/ngram.rs]
          GpuModel.rms_norm  [src/gpu/model.rs]
            GpuModel.rms_norm_with  [src/gpu/model.rs]
              launch_blocks  [src/gpu/mod.rs]
        GpuModel.ple_conv  [src/gpu/model.rs]
          GpuModel.rms_norm  [src/gpu/model.rs]  ...
          ple_name  [src/cpu/ngram.rs]
          GpuModel.ple_conv_at_once  [src/gpu/model.rs]
            GpuModel.streams_len  [src/gpu/model.rs]
            GpuModel.ple_history_len  [src/gpu/model.rs]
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
        Gpu.is_dense  [src/gpu/dense.rs]
          is_dense_matrix  [src/gpu/dense.rs]
          Gpu.matrix  [src/gpu/mod.rs]
        Gpu.rms_norm_quantize  [src/gpu/dense.rs]
          checked_quantized  [src/gpu/dense.rs]
            quantized_words  [src/gpu/dense.rs]
          launch_blocks  [src/gpu/mod.rs]
        Gpu.multiply_dense_pair  [src/gpu/dense.rs]
          Gpu.matrix  [src/gpu/mod.rs]
          checked_columns  [src/gpu/mod.rs]
          checked_quantized  [src/gpu/dense.rs]  ...
          Gpu.count_reads  [src/gpu/mod.rs]  ...
          matrix_bytes  [src/gpu/mod.rs]
          int8_parts  [src/gpu/dense.rs]
          is_dense_matrix  [src/gpu/dense.rs]
          launch_blocks  [src/gpu/mod.rs]
          checked_dense  [src/gpu/dense.rs]
        GpuModel.read_normed  [src/gpu/model.rs]
          GpuModel.rms_norm  [src/gpu/model.rs]  ...
          GpuModel.quantized_input  [src/gpu/model.rs]
            Gpu.quantize  [src/gpu/dense.rs]
              checked_quantized  [src/gpu/dense.rs]  ...
              launch_blocks  [src/gpu/mod.rs]
        GpuModel.when_dense  [src/gpu/model.rs]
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
          Gpu.is_dense_for  [src/gpu/dense.rs]
            Gpu.matrix  [src/gpu/mod.rs]
            is_dense_matrix  [src/gpu/dense.rs]
          Gpu.scaled_silu_quantize  [src/gpu/dense.rs]
            checked_quantized  [src/gpu/dense.rs]  ...
            launch_blocks  [src/gpu/mod.rs]
          Gpu.multiply_dense  [src/gpu/dense.rs]
            Gpu.matrix  [src/gpu/mod.rs]
            checked_columns  [src/gpu/mod.rs]
            checked_quantized  [src/gpu/dense.rs]  ...
            Gpu.count_reads  [src/gpu/mod.rs]  ...
            matrix_bytes  [src/gpu/mod.rs]
            int8_parts  [src/gpu/dense.rs]
            is_dense_matrix  [src/gpu/dense.rs]
            launch_blocks  [src/gpu/mod.rs]
            checked_dense  [src/gpu/dense.rs]
          Gpu.is_dense_tiles  [src/gpu/dense.rs]
            Gpu.matrix  [src/gpu/mod.rs]
          GpuModel.quantized_input  [src/gpu/model.rs]  ...
          Gpu.multiply  [src/gpu/mod.rs]  ...
          Quantized.words_mut  [src/gpu/dense.rs]
      GpuModel.save_tap  [src/gpu/model.rs]
        GpuModel.column  [src/gpu/model.rs]  ...
        Gpu.view_of  [src/gpu/mod.rs]
        GpuModel.copy_back  [src/gpu/model.rs]
        Gpu.mark  [src/gpu/mod.rs]  ...
      GpuModel.when_dense  [src/gpu/model.rs]
      GpuModel.block_output  [src/gpu/model.rs]
        GpuModel.layer_kind  [src/gpu/model.rs]
        GpuModel.delta_net_pooled  [src/gpu/model.rs]
          GpuModel.delta_logs  [src/gpu/model.rs]
            GpuModel.delta_channels  [src/gpu/model.rs]
            GpuModel.delta_heads_len  [src/gpu/model.rs]
            Gpu.view_of  [src/gpu/mod.rs]
          Gpu.multiply_read_pair  [src/gpu/dense.rs]
            Gpu.matrix  [src/gpu/mod.rs]
            Gpu.is_dense_for  [src/gpu/dense.rs]  ...
            Gpu.multiply_dense_pair  [src/gpu/dense.rs]  ...
            Gpu.multiply_read  [src/gpu/dense.rs]
              Gpu.matrix  [src/gpu/mod.rs]
              Gpu.is_dense_for  [src/gpu/dense.rs]  ...
              Gpu.multiply_dense  [src/gpu/dense.rs]  ...
              Gpu.multiply  [src/gpu/mod.rs]  ...
          delta_name  [src/gpu/model.rs]
            layer_prefix  [src/gpu/model.rs]
          Gpu.view_of  [src/gpu/mod.rs]
          Gpu.mark  [src/gpu/mod.rs]  ...
          GpuModel.delta_conv_pooled  [src/gpu/model.rs]
            delta_name  [src/gpu/model.rs]  ...
            GpuModel.delta_channels  [src/gpu/model.rs]
            launch_blocks  [src/gpu/mod.rs]
            Gpu.mark  [src/gpu/mod.rs]  ...
          GpuModel.delta_step_pooled  [src/gpu/model.rs]
            Gpu.count_reads  [src/gpu/mod.rs]  ...
            launch_blocks  [src/gpu/mod.rs]
            Gpu.mark  [src/gpu/mod.rs]  ...
          Gpu.is_dense_for  [src/gpu/dense.rs]  ...
          Gpu.gated_rms_norm_quantize  [src/gpu/dense.rs]
            checked_quantized  [src/gpu/dense.rs]  ...
            launch_blocks  [src/gpu/mod.rs]
          Gpu.multiply_dense  [src/gpu/dense.rs]  ...
          GpuModel.delta_gated_norm  [src/gpu/model.rs]
            delta_name  [src/gpu/model.rs]  ...
          GpuModel.quantized_input  [src/gpu/model.rs]  ...
          Gpu.multiply_read  [src/gpu/dense.rs]  ...
        GpuModel.delta_net  [src/gpu/model.rs]
          Gpu.multiply_read_pair  [src/gpu/dense.rs]  ...
          delta_name  [src/gpu/model.rs]  ...
          Gpu.mark  [src/gpu/mod.rs]  ...
          GpuModel.delta_conv  [src/gpu/model.rs]
            delta_name  [src/gpu/model.rs]  ...
            GpuModel.column  [src/gpu/model.rs]  ...
            GpuModel.copy_back  [src/gpu/model.rs]
            Gpu.mark  [src/gpu/mod.rs]  ...
          GpuModel.delta_step  [src/gpu/model.rs]
            delta_name  [src/gpu/model.rs]  ...
            Gpu.count_reads  [src/gpu/mod.rs]  ...
            GpuModel.column  [src/gpu/model.rs]  ...
            launch_blocks  [src/gpu/mod.rs]
            Gpu.mark  [src/gpu/mod.rs]  ...
            GpuModel.copy_back  [src/gpu/model.rs]
          Gpu.is_dense_for  [src/gpu/dense.rs]  ...
          Gpu.gated_rms_norm_quantize  [src/gpu/dense.rs]  ...
          Gpu.multiply_dense  [src/gpu/dense.rs]  ...
          GpuModel.delta_gated_norm  [src/gpu/model.rs]  ...
          GpuModel.quantized_input  [src/gpu/model.rs]  ...
          Gpu.multiply_read  [src/gpu/dense.rs]  ...
        GpuModel.attention  [src/gpu/model.rs]
          Gpu.multiply_read  [src/gpu/dense.rs]  ...
          attention_name  [src/gpu/model.rs]
            layer_prefix  [src/gpu/model.rs]
          GpuModel.split_query_gate_rms_norm  [src/gpu/model.rs]
            launch_blocks  [src/gpu/mod.rs]
          Gpu.multiply_read_pair  [src/gpu/dense.rs]  ...
          GpuModel.rms_norm  [src/gpu/model.rs]  ...
          Gpu.mark  [src/gpu/mod.rs]  ...
          GpuModel.attention_columns  [src/gpu/model.rs]
            GpuModel.rotary_qk_columns  [src/gpu/model.rs]
            PagedAttentionLayer.format  [src/gpu/kv.rs]
            GpuModel.kv_append_paged_fp8_pair  [src/gpu/model.rs]
              launch_blocks  [src/gpu/mod.rs]
            GpuModel.kv_append_paged_columns  [src/gpu/model.rs]
            GpuModel.attend_paged_columns  [src/gpu/model.rs]
              GpuModel.attend_paged_gqa  [src/gpu/model.rs]
                key_value_width  [src/gpu/model.rs]
                attn_splits  [src/gpu/mod.rs]
                PagedAttentionLayer.format  [src/gpu/kv.rs]
                launch_blocks  [src/gpu/mod.rs]
              launch_blocks  [src/gpu/mod.rs]
              key_value_width  [src/gpu/model.rs]
          GpuModel.attention_column  [src/gpu/model.rs]
            GpuModel.column  [src/gpu/model.rs]  ...
            GpuModel.rotary_qk_columns  [src/gpu/model.rs]
            PagedAttentionLayer.format  [src/gpu/kv.rs]
            GpuModel.kv_append_paged_fp8_pair  [src/gpu/model.rs]  ...
            GpuModel.kv_append_paged  [src/gpu/model.rs]
            Gpu.view_of  [src/gpu/mod.rs]
            attn_splits  [src/gpu/mod.rs]
            GpuModel.attend_paged  [src/gpu/model.rs]
              GpuModel.attend_paged_gqa  [src/gpu/model.rs]  ...
              launch_blocks  [src/gpu/mod.rs]
              key_value_width  [src/gpu/model.rs]
          GpuModel.mul_sigmoid  [src/gpu/model.rs]
          GpuModel.quantized_input  [src/gpu/model.rs]  ...
      layer_prefix  [src/gpu/model.rs]
      GpuModel.inject_norm  [src/gpu/model.rs]
        launch_blocks  [src/gpu/mod.rs]
        Quantized.words_mut  [src/gpu/dense.rs]
      GpuModel.inject  [src/gpu/model.rs]
      GpuModel.moe  [src/gpu/model.rs]
        GpuModel.router  [src/gpu/model.rs]
          Gpu.multiply_read_pair  [src/gpu/dense.rs]  ...
          mlp_name  [src/gpu/model.rs]
            layer_prefix  [src/gpu/model.rs]
        GpuModel.tensor  [src/gpu/model.rs]
          WeightSet.tensor  [src/weights.rs]
        mlp_name  [src/gpu/model.rs]  ...
        Gpu.mark  [src/gpu/mod.rs]  ...
        GpuModel.shared_expert  [src/gpu/model.rs]
          Gpu.multiply_read_pair  [src/gpu/dense.rs]  ...
          mlp_name  [src/gpu/model.rs]  ...
          Gpu.is_dense_for  [src/gpu/dense.rs]  ...
          Gpu.swiglu_quantize  [src/gpu/dense.rs]
            checked_quantized  [src/gpu/dense.rs]  ...
            launch_blocks  [src/gpu/mod.rs]
          Gpu.multiply_dense  [src/gpu/dense.rs]  ...
          GpuModel.swiglu  [src/gpu/model.rs]
          GpuModel.quantized_input  [src/gpu/model.rs]  ...
          Gpu.multiply_read  [src/gpu/dense.rs]  ...
        GpuModel.moe_batched  [src/gpu/model.rs]
          mlp_name  [src/gpu/model.rs]  ...
          Gpu.host_fits  [src/gpu/mod.rs]
          tiles_fit  [src/gpu/tiles.rs]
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
              round_columns  [src/gpu/mod.rs]
              launch_blocks  [src/gpu/mod.rs]
            Gpu.pinned_view  [src/gpu/mod.rs]
            HostExperts.mailbox  [src/gpu/host_experts.rs]  (guess)
            launch_blocks  [src/gpu/mod.rs]
          Gpu.choose_experts  [src/gpu/mod.rs]
            Gpu.pick  [src/gpu/mod.rs]  ...
          Gpu.multiply_expert_tiles  [src/gpu/tiles.rs]
            tiles_fit  [src/gpu/tiles.rs]
            round_columns  [src/gpu/mod.rs]
            Gpu.gate_up_tiles  [src/gpu/tiles.rs]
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
          Gpu.mark  [src/gpu/mod.rs]  ...
        GpuModel.read_router  [src/gpu/model.rs]
          GpuModel.copy_to_host  [src/gpu/model.rs]
        pick_experts  [src/gpu/mod.rs]
          rank_in_column  [src/gpu/mod.rs]
          flags_below  [src/gpu/mod.rs]
          ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
          expert_slot  [src/gpu/mod.rs]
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
        Gpu.is_dense_for  [src/gpu/dense.rs]  ...
        Gpu.rms_norm_quantize  [src/gpu/dense.rs]  ...
        Gpu.multiply_dense  [src/gpu/dense.rs]  ...
        GpuModel.read_normed  [src/gpu/model.rs]  ...
        GpuModel.when_dense  [src/gpu/model.rs]
        Gpu.multiply_read  [src/gpu/dense.rs]  ...
        GpuModel.finish_mix  [src/gpu/model.rs]  ...
    GpuModel.lm_head  [src/gpu/model.rs]
      Gpu.multiply_read  [src/gpu/dense.rs]  ...
      GpuModel.when_dense  [src/gpu/model.rs]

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

KvFormat.token_bytes  [src/gpu/kv.rs]

KvSlab.read_all_sync  [src/gpu/kv.rs]

KvSlab.read_bytes  [src/gpu/kv.rs]

KvSlab.cow_clone  [src/gpu/kv.rs]
  KvSlab.byte_len  [src/gpu/kv.rs]
  KvSlab.is_vram  [src/gpu/kv.rs]
  free_vram_bytes  [src/gpu/kv.rs]
  KvSlab.read_all  [src/gpu/kv.rs]

PagePair.vram_bytes  [src/gpu/kv.rs]
  KvSlab.is_vram  [src/gpu/kv.rs]
  KvSlab.byte_len  [src/gpu/kv.rs]

PagedAttentionLayer.new  [src/gpu/kv.rs]
  PagedAttentionLayer.with_format  [src/gpu/kv.rs]

PagedAttentionLayer.width  [src/gpu/kv.rs]

PagedAttentionLayer.head_dim  [src/gpu/kv.rs]

PagedAttentionLayer.allocated_pages  [src/gpu/kv.rs]

PagedAttentionLayer.vram_pages  [src/gpu/kv.rs]
  KvSlab.is_vram  [src/gpu/kv.rs]  (guess)

PagedAttentionLayer.host_pages  [src/gpu/kv.rs]
  KvSlab.is_vram  [src/gpu/kv.rs]  (guess)

PagedAttentionLayer.clear_pages  [src/gpu/kv.rs]
  Timer.take  [src/gpu/timer.rs]  (guess)
  PagedAttentionLayer.sync_ptr_tables  [src/gpu/kv.rs]

PagedAttentionLayer.promote_host_pages  [src/gpu/kv.rs]
  KvFormat.slab_bytes  [src/gpu/kv.rs]
  KvSlab.is_vram  [src/gpu/kv.rs]  (guess)
  free_vram_bytes  [src/gpu/kv.rs]
  KvSlab.read_all_sync  [src/gpu/kv.rs]  (guess)
  PagedAttentionLayer.install_page  [src/gpu/kv.rs]
    KvSlab.dev_ptr  [src/gpu/kv.rs]
    PagedAttentionLayer.write_ptr_entry  [src/gpu/kv.rs]
  PagedAttentionLayer.sync_ptr_tables  [src/gpu/kv.rs]

PagedAttentionLayer.snapshot_shared_up_to  [src/gpu/kv.rs]

PagedAttentionLayer.restore_shared_pages  [src/gpu/kv.rs]
  KvSlab.dev_ptr  [src/gpu/kv.rs]  (guess)
  PagedAttentionLayer.sync_ptr_tables  [src/gpu/kv.rs]

PagedAttentionLayer.snapshot_bytes_up_to  [src/gpu/kv.rs]
  KvSlab.read_all  [src/gpu/kv.rs]  (guess)

PagedAttentionLayer.restore_bytes_pages  [src/gpu/kv.rs]
  PagedAttentionLayer.allocate_page  [src/gpu/kv.rs]
    KvFormat.slab_bytes  [src/gpu/kv.rs]
    free_vram_bytes  [src/gpu/kv.rs]
  write_slab_bytes  [src/gpu/kv.rs]
  KvSlab.dev_ptr  [src/gpu/kv.rs]
  PagedAttentionLayer.sync_ptr_tables  [src/gpu/kv.rs]

PagedAttentionLayer.read_keys_at  [src/gpu/kv.rs]
  PagedAttentionLayer.read_side_at  [src/gpu/kv.rs]
    KvSlab.read_bytes  [src/gpu/kv.rs]  (guess)
    from_f16  [src/formats.rs]
    from_fp8  [src/formats.rs]

PagedAttentionLayer.read_values_at  [src/gpu/kv.rs]
  PagedAttentionLayer.read_side_at  [src/gpu/kv.rs]
    KvSlab.read_bytes  [src/gpu/kv.rs]  (guess)
    from_f16  [src/formats.rs]
    from_fp8  [src/formats.rs]

PagedAttentionLayer.write_keys_at_host  [src/gpu/kv.rs]
  PagedAttentionLayer.ensure_positions  [src/gpu/kv.rs]
    KvSlab.cow_clone  [src/gpu/kv.rs]  (guess)
    PagedAttentionLayer.install_page  [src/gpu/kv.rs]
      KvSlab.dev_ptr  [src/gpu/kv.rs]
      PagedAttentionLayer.write_ptr_entry  [src/gpu/kv.rs]
    PagedAttentionLayer.allocate_page  [src/gpu/kv.rs]
      KvFormat.slab_bytes  [src/gpu/kv.rs]
      free_vram_bytes  [src/gpu/kv.rs]
  PagedAttentionLayer.make_writable_page  [src/gpu/kv.rs]
    KvSlab.cow_clone  [src/gpu/kv.rs]  (guess)
    PagedAttentionLayer.install_page  [src/gpu/kv.rs]  ...
  to_f16  [src/formats.rs]
  write_slab_bytes  [src/gpu/kv.rs]
  to_fp8  [src/formats.rs]
    code_at_or_below  [src/formats.rs]
    nearer_code  [src/formats.rs]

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

scaled_silu_quantize  [src/gpu/mod.rs]
  silu  [src/gpu/mod.rs]
    sigmoid  [src/gpu/mod.rs]
  quantize_block_amax  [src/gpu/mod.rs]
  put_word  [src/gpu/mod.rs]
    ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
  pack_word  [src/gpu/mod.rs]
    code_byte  [src/gpu/mod.rs]

swiglu_quantize  [src/gpu/mod.rs]
  silu  [src/gpu/mod.rs]
    sigmoid  [src/gpu/mod.rs]
  quantize_block_amax  [src/gpu/mod.rs]
  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
  put_word  [src/gpu/mod.rs]
    ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
  pack_word  [src/gpu/mod.rs]
    code_byte  [src/gpu/mod.rs]

rms_norm_groups_quantize  [src/gpu/mod.rs]
  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
  quantize_block_amax  [src/gpu/mod.rs]
  put_word  [src/gpu/mod.rs]
    ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
  pack_word  [src/gpu/mod.rs]
    code_byte  [src/gpu/mod.rs]

gated_rms_norm_quantize  [src/gpu/mod.rs]
  sigmoid  [src/gpu/mod.rs]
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

dense_matmul_pair_by_column  [src/gpu/mod.rs]
  dense_dot  [src/gpu/mod.rs]
  parity_sum  [src/gpu/mod.rs]

dense_matmul_split_tiles  [src/gpu/mod.rs]
  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)

dense_matmul_pair_split_tiles  [src/gpu/mod.rs]
  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)

int8_matmul_columns  [src/gpu/mod.rs]
  add_word  [src/gpu/mod.rs]
  reduce_columns  [src/gpu/mod.rs]
  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)

nvfp4_matvec  [src/gpu/mod.rs]
  from_fp8  [src/formats.rs]
  from_fp4  [src/formats.rs]

pack_halves  [src/gpu/mod.rs]
  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)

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

fetch_and_gate_up_tiles  [src/gpu/mod.rs]
  fetch_records  [src/gpu/mod.rs]
  is_fetched  [src/gpu/mod.rs]
  gate_up_tile  [src/gpu/mod.rs]
    expert_slot  [src/gpu/mod.rs]
    group_fragments  [src/gpu/mod.rs]
      activation_fragment  [src/gpu/mod.rs]
    tile_run  [src/gpu/mod.rs]
      fp8_halves  [src/gpu/mod.rs]
        half_products  [src/gpu/mod.rs]
      byte_at  [src/gpu/mod.rs]
    add_group  [src/gpu/mod.rs]
    group_sums  [src/gpu/mod.rs]
      k16_product  [src/gpu/mod.rs]
        run_pair  [src/gpu/mod.rs]
          half_products  [src/gpu/mod.rs]
          fp4_halves  [src/gpu/mod.rs]
            half_products  [src/gpu/mod.rs]
    store_element  [src/gpu/mod.rs]
      ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
    gated  [src/gpu/mod.rs]
      silu  [src/gpu/mod.rs]
        sigmoid  [src/gpu/mod.rs]

gate_up_fetched_tiles  [src/gpu/mod.rs]
  is_fetched  [src/gpu/mod.rs]
  expert_records  [src/gpu/mod.rs]
  gate_up_tile  [src/gpu/mod.rs]
    expert_slot  [src/gpu/mod.rs]
    group_fragments  [src/gpu/mod.rs]
      activation_fragment  [src/gpu/mod.rs]
    tile_run  [src/gpu/mod.rs]
      fp8_halves  [src/gpu/mod.rs]
        half_products  [src/gpu/mod.rs]
      byte_at  [src/gpu/mod.rs]
    add_group  [src/gpu/mod.rs]
    group_sums  [src/gpu/mod.rs]
      k16_product  [src/gpu/mod.rs]
        run_pair  [src/gpu/mod.rs]
          half_products  [src/gpu/mod.rs]
          fp4_halves  [src/gpu/mod.rs]
            half_products  [src/gpu/mod.rs]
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
  tile_run  [src/gpu/mod.rs]
    fp8_halves  [src/gpu/mod.rs]
      half_products  [src/gpu/mod.rs]
    byte_at  [src/gpu/mod.rs]
  add_group  [src/gpu/mod.rs]
  group_sums  [src/gpu/mod.rs]
    k16_product  [src/gpu/mod.rs]
      run_pair  [src/gpu/mod.rs]
        half_products  [src/gpu/mod.rs]
        fp4_halves  [src/gpu/mod.rs]
          half_products  [src/gpu/mod.rs]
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
  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
  quantize_block_amax  [src/gpu/mod.rs]
  put_quantized  [src/gpu/mod.rs]
    put_word  [src/gpu/mod.rs]
      ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
    pack_word  [src/gpu/mod.rs]
      code_byte  [src/gpu/mod.rs]

hyper_inject  [src/gpu/mod.rs]
  sigmoid  [src/gpu/mod.rs]

hyper_inject_norm  [src/gpu/mod.rs]
  sigmoid  [src/gpu/mod.rs]
  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
  quantize_block_amax  [src/gpu/mod.rs]
  put_quantized  [src/gpu/mod.rs]
    put_word  [src/gpu/mod.rs]
      ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
    pack_word  [src/gpu/mod.rs]
      code_byte  [src/gpu/mod.rs]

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

conv_silu_columns  [src/gpu/mod.rs]
  silu  [src/gpu/mod.rs]
    sigmoid  [src/gpu/mod.rs]

history_commit  [src/gpu/mod.rs]

delta_unit_heads  [src/gpu/mod.rs]
  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)

delta_net_columns  [src/gpu/mod.rs]
  sigmoid  [src/gpu/mod.rs]
  softplus  [src/gpu/mod.rs]
  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)

gated_rms_norm  [src/gpu/mod.rs]
  sigmoid  [src/gpu/mod.rs]

split_query_gate  [src/gpu/mod.rs]

rotary  [src/gpu/mod.rs]

split_query_gate_rms_norm  [src/gpu/mod.rs]
  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)

rotary_qk_columns  [src/gpu/mod.rs]

rotary_columns  [src/gpu/mod.rs]

kv_append  [src/gpu/mod.rs]
  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)

kv_append_columns  [src/gpu/mod.rs]
  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)

attend  [src/gpu/mod.rs]
  attend_over_cache  [src/gpu/mod.rs]
    fill_score_tile  [src/gpu/mod.rs]
  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)

attend_columns  [src/gpu/mod.rs]
  attend_over_cache  [src/gpu/mod.rs]
    fill_score_tile  [src/gpu/mod.rs]
  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)

pick_chunk_experts  [src/gpu/mod.rs]
  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)

group_chunk_picks  [src/gpu/mod.rs]
  rank_of  [src/gpu/mod.rs]
  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)

experts_gate_up_chunk  [src/gpu/mod.rs]
  fill_tables  [src/gpu/mod.rs]
    from_fp4  [src/formats.rs]
    from_fp8  [src/formats.rs]
  expert_records  [src/gpu/mod.rs]
  expert_slot  [src/gpu/mod.rs]
  block_scales  [src/gpu/mod.rs]
    table_value  [src/gpu/mod.rs]
    byte_at  [src/gpu/mod.rs]
  vector_dot  [src/gpu/mod.rs]
    word_dot  [src/gpu/mod.rs]
      byte_dot  [src/gpu/mod.rs]
        table_value  [src/gpu/mod.rs]
  reduce_columns  [src/gpu/mod.rs]
  silu  [src/gpu/mod.rs]
    sigmoid  [src/gpu/mod.rs]
  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)

experts_down_chunk  [src/gpu/mod.rs]
  fill_tables  [src/gpu/mod.rs]
    from_fp4  [src/formats.rs]
    from_fp8  [src/formats.rs]
  expert_records  [src/gpu/mod.rs]
  expert_slot  [src/gpu/mod.rs]
  block_scales  [src/gpu/mod.rs]
    table_value  [src/gpu/mod.rs]
    byte_at  [src/gpu/mod.rs]
  Timer.take  [src/gpu/timer.rs]  (guess)
  vector_dot  [src/gpu/mod.rs]
    word_dot  [src/gpu/mod.rs]
      byte_dot  [src/gpu/mod.rs]
        table_value  [src/gpu/mod.rs]
  reduce_half_columns  [src/gpu/mod.rs]
    half_warp_sum  [src/gpu/mod.rs]
  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)

experts_gate_up_chunk_tiles  [src/gpu/mod.rs]
  staged_or_home  [src/gpu/mod.rs]
    expert_records  [src/gpu/mod.rs]
  expert_slot  [src/gpu/mod.rs]
  tile_run  [src/gpu/mod.rs]
    fp8_halves  [src/gpu/mod.rs]
      half_products  [src/gpu/mod.rs]
    byte_at  [src/gpu/mod.rs]
  tile_a  [src/gpu/mod.rs]
    run_pair  [src/gpu/mod.rs]
      half_products  [src/gpu/mod.rs]
      fp4_halves  [src/gpu/mod.rs]
        half_products  [src/gpu/mod.rs]
  half_fragment  [src/gpu/mod.rs]
  put_half  [src/gpu/mod.rs]
    ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
  gated  [src/gpu/mod.rs]
    silu  [src/gpu/mod.rs]
      sigmoid  [src/gpu/mod.rs]

experts_down_chunk_tiles  [src/gpu/mod.rs]
  staged_or_home  [src/gpu/mod.rs]
    expert_records  [src/gpu/mod.rs]
  expert_slot  [src/gpu/mod.rs]
  tile_run  [src/gpu/mod.rs]
    fp8_halves  [src/gpu/mod.rs]
      half_products  [src/gpu/mod.rs]
    byte_at  [src/gpu/mod.rs]
  tile_a  [src/gpu/mod.rs]
    run_pair  [src/gpu/mod.rs]
      half_products  [src/gpu/mod.rs]
      fp4_halves  [src/gpu/mod.rs]
        half_products  [src/gpu/mod.rs]
  half_fragment  [src/gpu/mod.rs]
  put  [src/gpu/mod.rs]
    ExpertUse.add  [src/gpu/expert_use.rs]  (guess)

moe_combine_chunk  [src/gpu/mod.rs]
  sigmoid  [src/gpu/mod.rs]
  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)

kv_append_paged  [src/gpu/mod.rs]
  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
  to_f16  [src/formats.rs]

kv_append_paged_columns  [src/gpu/mod.rs]
  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
  to_f16  [src/formats.rs]

attend_paged  [src/gpu/mod.rs]
  attend_over_paged_cache  [src/gpu/mod.rs]
    attend_over_paged_cache_scalar  [src/gpu/mod.rs]
      fill_score_tile_paged  [src/gpu/mod.rs]
        from_f16  [src/formats.rs]
      from_f16  [src/formats.rs]
    from_f16  [src/formats.rs]
  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)

attend_paged_columns  [src/gpu/mod.rs]
  attend_over_paged_cache  [src/gpu/mod.rs]
    attend_over_paged_cache_scalar  [src/gpu/mod.rs]
      fill_score_tile_paged  [src/gpu/mod.rs]
        from_f16  [src/formats.rs]
      from_f16  [src/formats.rs]
    from_f16  [src/formats.rs]
  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)

attend_paged_gqa_prefill_split  [src/gpu/mod.rs]
  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
  prefill_q_frag  [src/gpu/mod.rs]
    prefill_q_pair  [src/gpu/mod.rs]
  prefill_pv_step  [src/gpu/mod.rs]

attend_paged_gqa_split  [src/gpu/mod.rs]
  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)

attend_paged_gqa_reduce  [src/gpu/mod.rs]
  joined_splits  [src/gpu/mod.rs]
  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)

kv_append_paged_fp8_columns  [src/gpu/mod.rs]
  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)

attend_paged_gqa_prefill_split_fp8  [src/gpu/mod.rs]
  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
  prefill_q_frag  [src/gpu/mod.rs]
    prefill_q_pair  [src/gpu/mod.rs]
  issue_kv8_tile_async  [src/gpu/mod.rs]
    ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
  fp8_value_frag  [src/gpu/mod.rs]
  scaled_frag  [src/gpu/mod.rs]

kv_append_ring  [src/gpu/mod.rs]
  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)

kv_append_ring_columns  [src/gpu/mod.rs]
  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)

attend_ring_split  [src/gpu/mod.rs]
  warp_sum  [src/gpu/mod.rs]
  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)

join_ring_splits  [src/gpu/mod.rs]
  joined_splits  [src/gpu/mod.rs]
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
          ExpertGroup.experts  [src/gpu/mod.rs]
          Gpu.pin_records  [src/gpu/mod.rs]
            ExpertGroup.record_bytes  [src/gpu/mod.rs]
              ExpertGroup.bytes  [src/gpu/mod.rs]
              ExpertGroup.experts  [src/gpu/mod.rs]
            write_records  [src/gpu/mod.rs]
              ExpertGroup.experts  [src/gpu/mod.rs]
              ExpertGroup.record_bytes  [src/gpu/mod.rs]  ...
              copy_expert  [src/gpu/mod.rs]
          Gpu.upload_vram_from_pinned  [src/gpu/mod.rs]
            ExpertGroup.record_bytes  [src/gpu/mod.rs]  ...
          Gpu.insert_layer  [src/gpu/mod.rs]
            ExpertGroup.record_bytes  [src/gpu/mod.rs]  ...
            homes_of_pinned_all  [src/gpu/mod.rs]
            homes_of  [src/gpu/mod.rs]
            split_numbers  [src/gpu/mod.rs]
            Swaps.add_layer  [src/gpu/swaps.rs]  (guess)
            SwapLayer.new  [src/gpu/swaps.rs]
          WeightSet.forget  [src/weights.rs]
            WeightFile.forget  [src/weights.rs]  (guess)
          Gpu.upload_vram  [src/gpu/mod.rs]
            ExpertGroup.record_bytes  [src/gpu/mod.rs]  ...
            write_records  [src/gpu/mod.rs]  ...
    Gpu.place_groups  [src/gpu/mod.rs]
      expert_budget  [src/gpu/mod.rs]
        free_vram_bytes  [src/gpu/mod.rs]
      Gpu.place_by_budget  [src/gpu/mod.rs]
        in_vram_by_group  [src/gpu/mod.rs]
          ExpertGroup.record_bytes  [src/gpu/mod.rs]  (guess)
        Gpu.place_each  [src/gpu/mod.rs]  ...
    Gpu.live_table  [src/gpu/mod.rs]
      Timer.take  [src/gpu/timer.rs]  (guess)

Gpu.host  [src/gpu/mod.rs]

Gpu.host_mut  [src/gpu/mod.rs]

TokenGraph.drop  [src/gpu/mod.rs]

Capture.drop  [src/gpu/mod.rs]

PrefixCheckpoint.has_kv  [src/gpu/model.rs]

PrefixCheckpoint.dummy_for_test  [src/gpu/model.rs]

PrefixCheckpoint.write_to  [src/gpu/model.rs]
  write_str  [src/gpu/model.rs]
    write_usize  [src/gpu/model.rs]
  write_u32_slice  [src/gpu/model.rs]
    write_usize  [src/gpu/model.rs]
  write_usize  [src/gpu/model.rs]
  write_f32_slice  [src/gpu/model.rs]
    write_usize  [src/gpu/model.rs]
  KvSlab.read_all  [src/gpu/kv.rs]  (guess)
  write_u8_slice  [src/gpu/model.rs]
    write_usize  [src/gpu/model.rs]

GpuModel.feed_round_eager  [src/gpu/model.rs]
  GpuModel.feed_round_with  [src/gpu/model.rs]
    check_round_limit  [src/gpu/model.rs]
    GpuModel.settle  [src/gpu/model.rs]
      GpuModel.commit_delta  [src/gpu/model.rs]
        GpuModel.delta_channels  [src/gpu/model.rs]
        launch_blocks  [src/gpu/mod.rs]
        Gpu.timer_on  [src/gpu/mod.rs]
    GpuModel.ensure_kv_pages  [src/gpu/model.rs]
      GpuModel.kv_bytes_for_tokens  [src/gpu/model.rs]
        key_value_width  [src/gpu/model.rs]
        KvFormat.slab_bytes  [src/gpu/kv.rs]  (guess)
        GpuModel.kv_format  [src/gpu/model.rs]
          key_value_width  [src/gpu/model.rs]
      Gpu.make_room_for_kv  [src/gpu/mod.rs]
        free_vram_bytes  [src/gpu/mod.rs]
        Gpu.finish_vram_frees  [src/gpu/mod.rs]
        Gpu.current_expert_vram_bytes  [src/gpu/mod.rs]
        Gpu.rebalance_expert_vram  [src/gpu/mod.rs]
          Gpu.finish_vram_frees  [src/gpu/mod.rs]
          free_vram_bytes  [src/gpu/mod.rs]
          Timer.take  [src/gpu/timer.rs]  (guess)
          Gpu.read_homes  [src/gpu/mod.rs]
          ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
          Gpu.live_table  [src/gpu/mod.rs]
            Timer.take  [src/gpu/timer.rs]  (guess)
      PagedAttentionLayer.ensure_positions  [src/gpu/kv.rs]  (guess)
    GpuModel.sync_graph_generation  [src/gpu/model.rs]
      Gpu.expert_vram_generation  [src/gpu/mod.rs]
      Gpu.expert_stage  [src/gpu/stage.rs]
        Gpu.read_homes  [src/gpu/mod.rs]
        Swaps.copy_stream  [src/gpu/swaps.rs]  (guess)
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
                      Gpu.launch_int8_matmul_columns  [src/gpu/mod.rs]
                    ple_name  [src/cpu/ngram.rs]
                    GpuModel.rms_norm  [src/gpu/model.rs]
                      GpuModel.rms_norm_with  [src/gpu/model.rs]
                        launch_blocks  [src/gpu/mod.rs]
                  GpuModel.ple_conv  [src/gpu/model.rs]
                    GpuModel.rms_norm  [src/gpu/model.rs]  ...
                    ple_name  [src/cpu/ngram.rs]
                    GpuModel.ple_conv_at_once  [src/gpu/model.rs]
                      GpuModel.streams_len  [src/gpu/model.rs]
                      GpuModel.ple_history_len  [src/gpu/model.rs]
                    GpuModel.column  [src/gpu/model.rs]
                      Gpu.view_of  [src/gpu/mod.rs]
                    GpuModel.copy_back  [src/gpu/model.rs]
                  GpuModel.add  [src/gpu/model.rs]
                GpuModel.copy_back  [src/gpu/model.rs]
                Gpu.mark  [src/gpu/mod.rs]  ...
                GpuModel.hyper_mix  [src/gpu/model.rs]
                  layer_prefix  [src/gpu/model.rs]
                  Gpu.is_dense  [src/gpu/dense.rs]
                    is_dense_matrix  [src/gpu/dense.rs]
                    Gpu.matrix  [src/gpu/mod.rs]
                  Gpu.rms_norm_quantize  [src/gpu/dense.rs]
                    checked_quantized  [src/gpu/dense.rs]
                      quantized_words  [src/gpu/dense.rs]
                    launch_blocks  [src/gpu/mod.rs]
                  Gpu.multiply_dense_pair  [src/gpu/dense.rs]
                    Gpu.matrix  [src/gpu/mod.rs]
                    checked_columns  [src/gpu/mod.rs]
                    checked_quantized  [src/gpu/dense.rs]  ...
                    Gpu.count_reads  [src/gpu/mod.rs]  ...
                    matrix_bytes  [src/gpu/mod.rs]
                    int8_parts  [src/gpu/dense.rs]
                    is_dense_matrix  [src/gpu/dense.rs]
                    launch_blocks  [src/gpu/mod.rs]
                    checked_dense  [src/gpu/dense.rs]
                  GpuModel.read_normed  [src/gpu/model.rs]
                    GpuModel.rms_norm  [src/gpu/model.rs]  ...
                    GpuModel.quantized_input  [src/gpu/model.rs]
                      Gpu.quantize  [src/gpu/dense.rs]
                        checked_quantized  [src/gpu/dense.rs]  ...
                        launch_blocks  [src/gpu/mod.rs]
                  GpuModel.when_dense  [src/gpu/model.rs]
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
                    Gpu.is_dense_for  [src/gpu/dense.rs]
                      Gpu.matrix  [src/gpu/mod.rs]
                      is_dense_matrix  [src/gpu/dense.rs]
                    Gpu.scaled_silu_quantize  [src/gpu/dense.rs]
                      checked_quantized  [src/gpu/dense.rs]  ...
                      launch_blocks  [src/gpu/mod.rs]
                    Gpu.multiply_dense  [src/gpu/dense.rs]
                      Gpu.matrix  [src/gpu/mod.rs]
                      checked_columns  [src/gpu/mod.rs]
                      checked_quantized  [src/gpu/dense.rs]  ...
                      Gpu.count_reads  [src/gpu/mod.rs]  ...
                      matrix_bytes  [src/gpu/mod.rs]
                      int8_parts  [src/gpu/dense.rs]
                      is_dense_matrix  [src/gpu/dense.rs]
                      launch_blocks  [src/gpu/mod.rs]
                      checked_dense  [src/gpu/dense.rs]
                    Gpu.is_dense_tiles  [src/gpu/dense.rs]
                      Gpu.matrix  [src/gpu/mod.rs]
                    GpuModel.quantized_input  [src/gpu/model.rs]  ...
                    Gpu.multiply  [src/gpu/mod.rs]  ...
                    Quantized.words_mut  [src/gpu/dense.rs]
                GpuModel.save_tap  [src/gpu/model.rs]
                  GpuModel.column  [src/gpu/model.rs]  ...
                  Gpu.view_of  [src/gpu/mod.rs]
                  GpuModel.copy_back  [src/gpu/model.rs]
                  Gpu.mark  [src/gpu/mod.rs]  ...
                GpuModel.when_dense  [src/gpu/model.rs]
                GpuModel.block_output  [src/gpu/model.rs]
                  GpuModel.layer_kind  [src/gpu/model.rs]
                  GpuModel.delta_net_pooled  [src/gpu/model.rs]
                    GpuModel.delta_logs  [src/gpu/model.rs]
                      GpuModel.delta_channels  [src/gpu/model.rs]
                      GpuModel.delta_heads_len  [src/gpu/model.rs]
                      Gpu.view_of  [src/gpu/mod.rs]
                    Gpu.multiply_read_pair  [src/gpu/dense.rs]
                      Gpu.matrix  [src/gpu/mod.rs]
                      Gpu.is_dense_for  [src/gpu/dense.rs]  ...
                      Gpu.multiply_dense_pair  [src/gpu/dense.rs]  ...
                      Gpu.multiply_read  [src/gpu/dense.rs]
                        Gpu.matrix  [src/gpu/mod.rs]
                        Gpu.is_dense_for  [src/gpu/dense.rs]  ...
                        Gpu.multiply_dense  [src/gpu/dense.rs]  ...
                        Gpu.multiply  [src/gpu/mod.rs]  ...
                    delta_name  [src/gpu/model.rs]
                      layer_prefix  [src/gpu/model.rs]
                    Gpu.view_of  [src/gpu/mod.rs]
                    Gpu.mark  [src/gpu/mod.rs]  ...
                    GpuModel.delta_conv_pooled  [src/gpu/model.rs]
                      delta_name  [src/gpu/model.rs]  ...
                      GpuModel.delta_channels  [src/gpu/model.rs]
                      launch_blocks  [src/gpu/mod.rs]
                      Gpu.mark  [src/gpu/mod.rs]  ...
                    GpuModel.delta_step_pooled  [src/gpu/model.rs]
                      Gpu.count_reads  [src/gpu/mod.rs]  ...
                      launch_blocks  [src/gpu/mod.rs]
                      Gpu.mark  [src/gpu/mod.rs]  ...
                    Gpu.is_dense_for  [src/gpu/dense.rs]  ...
                    Gpu.gated_rms_norm_quantize  [src/gpu/dense.rs]
                      checked_quantized  [src/gpu/dense.rs]  ...
                      launch_blocks  [src/gpu/mod.rs]
                    Gpu.multiply_dense  [src/gpu/dense.rs]  ...
                    GpuModel.delta_gated_norm  [src/gpu/model.rs]
                      delta_name  [src/gpu/model.rs]  ...
                    GpuModel.quantized_input  [src/gpu/model.rs]  ...
                    Gpu.multiply_read  [src/gpu/dense.rs]  ...
                  GpuModel.delta_net  [src/gpu/model.rs]
                    Gpu.multiply_read_pair  [src/gpu/dense.rs]  ...
                    delta_name  [src/gpu/model.rs]  ...
                    Gpu.mark  [src/gpu/mod.rs]  ...
                    GpuModel.delta_conv  [src/gpu/model.rs]
                      delta_name  [src/gpu/model.rs]  ...
                      GpuModel.column  [src/gpu/model.rs]  ...
                      GpuModel.copy_back  [src/gpu/model.rs]
                      Gpu.mark  [src/gpu/mod.rs]  ...
                    GpuModel.delta_step  [src/gpu/model.rs]
                      delta_name  [src/gpu/model.rs]  ...
                      Gpu.count_reads  [src/gpu/mod.rs]  ...
                      GpuModel.column  [src/gpu/model.rs]  ...
                      launch_blocks  [src/gpu/mod.rs]
                      Gpu.mark  [src/gpu/mod.rs]  ...
                      GpuModel.copy_back  [src/gpu/model.rs]
                    Gpu.is_dense_for  [src/gpu/dense.rs]  ...
                    Gpu.gated_rms_norm_quantize  [src/gpu/dense.rs]  ...
                    Gpu.multiply_dense  [src/gpu/dense.rs]  ...
                    GpuModel.delta_gated_norm  [src/gpu/model.rs]  ...
                    GpuModel.quantized_input  [src/gpu/model.rs]  ...
                    Gpu.multiply_read  [src/gpu/dense.rs]  ...
                  GpuModel.attention  [src/gpu/model.rs]
                    Gpu.multiply_read  [src/gpu/dense.rs]  ...
                    attention_name  [src/gpu/model.rs]
                      layer_prefix  [src/gpu/model.rs]
                    GpuModel.split_query_gate_rms_norm  [src/gpu/model.rs]
                      launch_blocks  [src/gpu/mod.rs]
                    Gpu.multiply_read_pair  [src/gpu/dense.rs]  ...
                    GpuModel.rms_norm  [src/gpu/model.rs]  ...
                    Gpu.mark  [src/gpu/mod.rs]  ...
                    GpuModel.attention_columns  [src/gpu/model.rs]
                      GpuModel.rotary_qk_columns  [src/gpu/model.rs]
                      PagedAttentionLayer.format  [src/gpu/kv.rs]
                      GpuModel.kv_append_paged_fp8_pair  [src/gpu/model.rs]
                        launch_blocks  [src/gpu/mod.rs]
                      GpuModel.kv_append_paged_columns  [src/gpu/model.rs]
                      GpuModel.attend_paged_columns  [src/gpu/model.rs]
                        GpuModel.attend_paged_gqa  [src/gpu/model.rs]
                          key_value_width  [src/gpu/model.rs]
                          attn_splits  [src/gpu/mod.rs]
                          PagedAttentionLayer.format  [src/gpu/kv.rs]
                          launch_blocks  [src/gpu/mod.rs]
                        launch_blocks  [src/gpu/mod.rs]
                        key_value_width  [src/gpu/model.rs]
                    GpuModel.attention_column  [src/gpu/model.rs]
                      GpuModel.column  [src/gpu/model.rs]  ...
                      GpuModel.rotary_qk_columns  [src/gpu/model.rs]
                      PagedAttentionLayer.format  [src/gpu/kv.rs]
                      GpuModel.kv_append_paged_fp8_pair  [src/gpu/model.rs]  ...
                      GpuModel.kv_append_paged  [src/gpu/model.rs]
                      Gpu.view_of  [src/gpu/mod.rs]
                      attn_splits  [src/gpu/mod.rs]
                      GpuModel.attend_paged  [src/gpu/model.rs]
                        GpuModel.attend_paged_gqa  [src/gpu/model.rs]  ...
                        launch_blocks  [src/gpu/mod.rs]
                        key_value_width  [src/gpu/model.rs]
                    GpuModel.mul_sigmoid  [src/gpu/model.rs]
                    GpuModel.quantized_input  [src/gpu/model.rs]  ...
                layer_prefix  [src/gpu/model.rs]
                GpuModel.inject_norm  [src/gpu/model.rs]
                  launch_blocks  [src/gpu/mod.rs]
                  Quantized.words_mut  [src/gpu/dense.rs]
                GpuModel.inject  [src/gpu/model.rs]
                GpuModel.moe  [src/gpu/model.rs]
                  GpuModel.router  [src/gpu/model.rs]
                    Gpu.multiply_read_pair  [src/gpu/dense.rs]  ...
                    mlp_name  [src/gpu/model.rs]
                      layer_prefix  [src/gpu/model.rs]
                  GpuModel.tensor  [src/gpu/model.rs]
                    WeightSet.tensor  [src/weights.rs]
                  mlp_name  [src/gpu/model.rs]  ...
                  Gpu.mark  [src/gpu/mod.rs]  ...
                  GpuModel.shared_expert  [src/gpu/model.rs]
                    Gpu.multiply_read_pair  [src/gpu/dense.rs]  ...
                    mlp_name  [src/gpu/model.rs]  ...
                    Gpu.is_dense_for  [src/gpu/dense.rs]  ...
                    Gpu.swiglu_quantize  [src/gpu/dense.rs]
                      checked_quantized  [src/gpu/dense.rs]  ...
                      launch_blocks  [src/gpu/mod.rs]
                    Gpu.multiply_dense  [src/gpu/dense.rs]  ...
                    GpuModel.swiglu  [src/gpu/model.rs]
                    GpuModel.quantized_input  [src/gpu/model.rs]  ...
                    Gpu.multiply_read  [src/gpu/dense.rs]  ...
                  GpuModel.moe_batched  [src/gpu/model.rs]
                    mlp_name  [src/gpu/model.rs]  ...
                    Gpu.host_fits  [src/gpu/mod.rs]
                    tiles_fit  [src/gpu/tiles.rs]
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
                        round_columns  [src/gpu/mod.rs]
                        launch_blocks  [src/gpu/mod.rs]
                      Gpu.pinned_view  [src/gpu/mod.rs]
                      HostExperts.mailbox  [src/gpu/host_experts.rs]  (guess)
                      launch_blocks  [src/gpu/mod.rs]
                    Gpu.choose_experts  [src/gpu/mod.rs]
                      Gpu.pick  [src/gpu/mod.rs]  ...
                    Gpu.multiply_expert_tiles  [src/gpu/tiles.rs]
                      tiles_fit  [src/gpu/tiles.rs]
                      round_columns  [src/gpu/mod.rs]
                      Gpu.gate_up_tiles  [src/gpu/tiles.rs]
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
                    Gpu.mark  [src/gpu/mod.rs]  ...
                  GpuModel.read_router  [src/gpu/model.rs]
                    GpuModel.copy_to_host  [src/gpu/model.rs]
                  pick_experts  [src/gpu/mod.rs]
                    rank_in_column  [src/gpu/mod.rs]
                    flags_below  [src/gpu/mod.rs]
                    ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
                    expert_slot  [src/gpu/mod.rs]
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
                GpuModel.kv_append_ring_columns  [src/gpu/model.rs]
                GpuModel.column  [src/gpu/model.rs]  ...
                GpuModel.rotary_with  [src/gpu/model.rs]
                GpuModel.kv_append_ring  [src/gpu/model.rs]
                Gpu.mark  [src/gpu/mod.rs]  ...
              GpuModel.run_check  [src/gpu/model.rs]
                GpuModel.copy_back  [src/gpu/model.rs]
                GpuModel.mix  [src/gpu/model.rs]
                  Gpu.is_dense_for  [src/gpu/dense.rs]  ...
                  Gpu.rms_norm_quantize  [src/gpu/dense.rs]  ...
                  Gpu.multiply_dense  [src/gpu/dense.rs]  ...
                  GpuModel.read_normed  [src/gpu/model.rs]  ...
                  GpuModel.when_dense  [src/gpu/model.rs]
                  Gpu.multiply_read  [src/gpu/dense.rs]  ...
                  GpuModel.finish_mix  [src/gpu/model.rs]  ...
                GpuModel.lm_head  [src/gpu/model.rs]
                  Gpu.multiply_read  [src/gpu/dense.rs]  ...
                  GpuModel.when_dense  [src/gpu/model.rs]
                GpuModel.copy_to_host  [src/gpu/model.rs]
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
                row_index  [src/cpu/ngram.rs]
                io_pool  [src/cpu/ngram.rs]
                NgramTable.row  [src/cpu/ngram.rs]
                  NgramTable.row_bytes  [src/cpu/ngram.rs]
                    Dtype.size  [src/weights.rs]  (guess)
                  WeightSet.span_bytes  [src/weights.rs]
                  bf16_bytes_to_f32  [src/formats.rs]  ...
                  f32_at  [src/cpu/ngram.rs]
                    Dtype.size  [src/weights.rs]  (guess)
                NgramTable.read_ahead  [src/cpu/ngram.rs]
                  NgramTable.row_bytes  [src/cpu/ngram.rs]  ...
                  WeightSet.read_ahead  [src/weights.rs]
            GpuModel.stage_rows_per_token  [src/gpu/model.rs]
              ple_embeddings  [src/cpu/ngram.rs]
                ngram_embeddings  [src/cpu/ngram.rs]
                  NgramTable.open  [src/cpu/ngram.rs]
                    WeightSet.tensor  [src/weights.rs]
                    shard_name  [src/cpu/ngram.rs]
                      ple_name  [src/cpu/ngram.rs]
                    open_shard  [src/cpu/ngram.rs]
                      WeightSet.tensor  [src/weights.rs]
                      WeightSet.span  [src/weights.rs]
                        WeightSet.bytes  [src/weights.rs]
                    from_fp8  [src/formats.rs]
                  read_hashing  [src/cpu/ngram.rs]  ...
                  row_ids  [src/cpu/ngram.rs]  ...
                  shifted_ids  [src/cpu/ngram.rs]  ...
                  NgramTable.row  [src/cpu/ngram.rs]  ...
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
          Gpu.note_homes_moved  [src/gpu/mod.rs]
      GpuModel.new_round  [src/gpu/model.rs]
        GpuModel.streams_len  [src/gpu/model.rs]
        GpuModel.tensor  [src/gpu/model.rs]  ...
        GpuModel.ple_scratch  [src/gpu/model.rs]
          GpuModel.tensor  [src/gpu/model.rs]  ...
          ple_name  [src/cpu/ngram.rs]
          GpuModel.streams_len  [src/gpu/model.rs]
          GpuModel.zeroed  [src/gpu/model.rs]
            GpuModel.lent_buffer  [src/gpu/model.rs]
              Gpu.view_of  [src/gpu/mod.rs]
          GpuModel.ple_history_len  [src/gpu/model.rs]
        GpuModel.new_fuse  [src/gpu/model.rs]
          GpuModel.streams_len  [src/gpu/model.rs]
          GpuModel.zeroed  [src/gpu/model.rs]  ...
          Gpu.quantized  [src/gpu/dense.rs]
            quantized_words  [src/gpu/dense.rs]
        GpuModel.new_check  [src/gpu/model.rs]
          GpuModel.zeroed  [src/gpu/model.rs]  ...
          GpuModel.streams_len  [src/gpu/model.rs]
        GpuModel.zeroed  [src/gpu/model.rs]  ...
        Gpu.quantized  [src/gpu/dense.rs]  ...
        GpuModel.delta_scratch  [src/gpu/model.rs]
          GpuModel.delta_channels  [src/gpu/model.rs]
          GpuModel.zeroed  [src/gpu/model.rs]  ...
          Gpu.quantized  [src/gpu/dense.rs]  ...
        GpuModel.attention_scratch  [src/gpu/model.rs]
          query_width  [src/gpu/model.rs]
          key_value_width  [src/gpu/model.rs]
          GpuModel.zeroed  [src/gpu/model.rs]  ...
          attn_splits  [src/gpu/mod.rs]
          Gpu.quantized  [src/gpu/dense.rs]  ...
        GpuModel.moe_scratch  [src/gpu/model.rs]
          GpuModel.experts_count  [src/gpu/model.rs]
            GpuModel.tensor  [src/gpu/model.rs]  ...
            mlp_name  [src/gpu/model.rs]  ...
          GpuModel.tensor  [src/gpu/model.rs]  ...
          mlp_name  [src/gpu/model.rs]  ...
          GpuModel.zeroed  [src/gpu/model.rs]  ...
          Gpu.quantized  [src/gpu/dense.rs]  ...
        GpuModel.new_dflash_round  [src/gpu/model.rs]
          dflash_key_value_width  [src/gpu/model.rs]
          GpuModel.zeroed  [src/gpu/model.rs]  ...
          Gpu.quantized  [src/gpu/dense.rs]  ...

GpuModel.check  [src/gpu/model.rs]
  GpuModel.score_rows  [src/gpu/model.rs]
  GpuModel.check_with  [src/gpu/model.rs]
    check_round_limit  [src/gpu/model.rs]
    GpuModel.settle  [src/gpu/model.rs]
      GpuModel.commit_delta  [src/gpu/model.rs]
        GpuModel.delta_channels  [src/gpu/model.rs]
        launch_blocks  [src/gpu/mod.rs]
        Gpu.timer_on  [src/gpu/mod.rs]
    GpuModel.ensure_kv_pages  [src/gpu/model.rs]
      GpuModel.kv_bytes_for_tokens  [src/gpu/model.rs]
        key_value_width  [src/gpu/model.rs]
        KvFormat.slab_bytes  [src/gpu/kv.rs]  (guess)
        GpuModel.kv_format  [src/gpu/model.rs]
          key_value_width  [src/gpu/model.rs]
      Gpu.make_room_for_kv  [src/gpu/mod.rs]
        free_vram_bytes  [src/gpu/mod.rs]
        Gpu.finish_vram_frees  [src/gpu/mod.rs]
        Gpu.current_expert_vram_bytes  [src/gpu/mod.rs]
        Gpu.rebalance_expert_vram  [src/gpu/mod.rs]
          Gpu.finish_vram_frees  [src/gpu/mod.rs]
          free_vram_bytes  [src/gpu/mod.rs]
          Timer.take  [src/gpu/timer.rs]  (guess)
          Gpu.read_homes  [src/gpu/mod.rs]
          ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
          Gpu.live_table  [src/gpu/mod.rs]
            Timer.take  [src/gpu/timer.rs]  (guess)
      PagedAttentionLayer.ensure_positions  [src/gpu/kv.rs]  (guess)
    GpuModel.sync_graph_generation  [src/gpu/model.rs]
      Gpu.expert_vram_generation  [src/gpu/mod.rs]
      Gpu.expert_stage  [src/gpu/stage.rs]
        Gpu.read_homes  [src/gpu/mod.rs]
        Swaps.copy_stream  [src/gpu/swaps.rs]  (guess)
    GpuModel.new_round  [src/gpu/model.rs]
      GpuModel.streams_len  [src/gpu/model.rs]
      GpuModel.tensor  [src/gpu/model.rs]
        WeightSet.tensor  [src/weights.rs]
      GpuModel.ple_scratch  [src/gpu/model.rs]
        GpuModel.tensor  [src/gpu/model.rs]  ...
        ple_name  [src/cpu/ngram.rs]
        GpuModel.streams_len  [src/gpu/model.rs]
        GpuModel.zeroed  [src/gpu/model.rs]
          GpuModel.lent_buffer  [src/gpu/model.rs]
            Gpu.view_of  [src/gpu/mod.rs]
        GpuModel.ple_history_len  [src/gpu/model.rs]
      GpuModel.new_fuse  [src/gpu/model.rs]
        GpuModel.streams_len  [src/gpu/model.rs]
        GpuModel.zeroed  [src/gpu/model.rs]  ...
        Gpu.quantized  [src/gpu/dense.rs]
          quantized_words  [src/gpu/dense.rs]
      GpuModel.new_check  [src/gpu/model.rs]
        GpuModel.zeroed  [src/gpu/model.rs]  ...
        GpuModel.streams_len  [src/gpu/model.rs]
      GpuModel.zeroed  [src/gpu/model.rs]  ...
      Gpu.quantized  [src/gpu/dense.rs]  ...
      GpuModel.delta_scratch  [src/gpu/model.rs]
        GpuModel.delta_channels  [src/gpu/model.rs]
        GpuModel.zeroed  [src/gpu/model.rs]  ...
        Gpu.quantized  [src/gpu/dense.rs]  ...
      GpuModel.attention_scratch  [src/gpu/model.rs]
        query_width  [src/gpu/model.rs]
        key_value_width  [src/gpu/model.rs]
        GpuModel.zeroed  [src/gpu/model.rs]  ...
        attn_splits  [src/gpu/mod.rs]
        Gpu.quantized  [src/gpu/dense.rs]  ...
      GpuModel.moe_scratch  [src/gpu/model.rs]
        GpuModel.experts_count  [src/gpu/model.rs]
          GpuModel.tensor  [src/gpu/model.rs]  ...
          mlp_name  [src/gpu/model.rs]
            layer_prefix  [src/gpu/model.rs]
        GpuModel.tensor  [src/gpu/model.rs]  ...
        mlp_name  [src/gpu/model.rs]  ...
        GpuModel.zeroed  [src/gpu/model.rs]  ...
        Gpu.quantized  [src/gpu/dense.rs]  ...
      GpuModel.new_dflash_round  [src/gpu/model.rs]
        dflash_key_value_width  [src/gpu/model.rs]
        GpuModel.zeroed  [src/gpu/model.rs]  ...
        Gpu.quantized  [src/gpu/dense.rs]  ...
    GpuModel.ensure_saved  [src/gpu/model.rs]
      GpuModel.zeroed  [src/gpu/model.rs]  ...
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
                    Gpu.launch_int8_matmul_columns  [src/gpu/mod.rs]
                  ple_name  [src/cpu/ngram.rs]
                  GpuModel.rms_norm  [src/gpu/model.rs]
                    GpuModel.rms_norm_with  [src/gpu/model.rs]
                      launch_blocks  [src/gpu/mod.rs]
                GpuModel.ple_conv  [src/gpu/model.rs]
                  GpuModel.rms_norm  [src/gpu/model.rs]  ...
                  ple_name  [src/cpu/ngram.rs]
                  GpuModel.ple_conv_at_once  [src/gpu/model.rs]
                    GpuModel.streams_len  [src/gpu/model.rs]
                    GpuModel.ple_history_len  [src/gpu/model.rs]
                  GpuModel.column  [src/gpu/model.rs]
                    Gpu.view_of  [src/gpu/mod.rs]
                  GpuModel.copy_back  [src/gpu/model.rs]
                GpuModel.add  [src/gpu/model.rs]
              GpuModel.copy_back  [src/gpu/model.rs]
              Gpu.mark  [src/gpu/mod.rs]  ...
              GpuModel.hyper_mix  [src/gpu/model.rs]
                layer_prefix  [src/gpu/model.rs]
                Gpu.is_dense  [src/gpu/dense.rs]
                  is_dense_matrix  [src/gpu/dense.rs]
                  Gpu.matrix  [src/gpu/mod.rs]
                Gpu.rms_norm_quantize  [src/gpu/dense.rs]
                  checked_quantized  [src/gpu/dense.rs]
                    quantized_words  [src/gpu/dense.rs]
                  launch_blocks  [src/gpu/mod.rs]
                Gpu.multiply_dense_pair  [src/gpu/dense.rs]
                  Gpu.matrix  [src/gpu/mod.rs]
                  checked_columns  [src/gpu/mod.rs]
                  checked_quantized  [src/gpu/dense.rs]  ...
                  Gpu.count_reads  [src/gpu/mod.rs]  ...
                  matrix_bytes  [src/gpu/mod.rs]
                  int8_parts  [src/gpu/dense.rs]
                  is_dense_matrix  [src/gpu/dense.rs]
                  launch_blocks  [src/gpu/mod.rs]
                  checked_dense  [src/gpu/dense.rs]
                GpuModel.read_normed  [src/gpu/model.rs]
                  GpuModel.rms_norm  [src/gpu/model.rs]  ...
                  GpuModel.quantized_input  [src/gpu/model.rs]
                    Gpu.quantize  [src/gpu/dense.rs]
                      checked_quantized  [src/gpu/dense.rs]  ...
                      launch_blocks  [src/gpu/mod.rs]
                GpuModel.when_dense  [src/gpu/model.rs]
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
                  Gpu.is_dense_for  [src/gpu/dense.rs]
                    Gpu.matrix  [src/gpu/mod.rs]
                    is_dense_matrix  [src/gpu/dense.rs]
                  Gpu.scaled_silu_quantize  [src/gpu/dense.rs]
                    checked_quantized  [src/gpu/dense.rs]  ...
                    launch_blocks  [src/gpu/mod.rs]
                  Gpu.multiply_dense  [src/gpu/dense.rs]
                    Gpu.matrix  [src/gpu/mod.rs]
                    checked_columns  [src/gpu/mod.rs]
                    checked_quantized  [src/gpu/dense.rs]  ...
                    Gpu.count_reads  [src/gpu/mod.rs]  ...
                    matrix_bytes  [src/gpu/mod.rs]
                    int8_parts  [src/gpu/dense.rs]
                    is_dense_matrix  [src/gpu/dense.rs]
                    launch_blocks  [src/gpu/mod.rs]
                    checked_dense  [src/gpu/dense.rs]
                  Gpu.is_dense_tiles  [src/gpu/dense.rs]
                    Gpu.matrix  [src/gpu/mod.rs]
                  GpuModel.quantized_input  [src/gpu/model.rs]  ...
                  Gpu.multiply  [src/gpu/mod.rs]  ...
                  Quantized.words_mut  [src/gpu/dense.rs]
              GpuModel.save_tap  [src/gpu/model.rs]
                GpuModel.column  [src/gpu/model.rs]  ...
                Gpu.view_of  [src/gpu/mod.rs]
                GpuModel.copy_back  [src/gpu/model.rs]
                Gpu.mark  [src/gpu/mod.rs]  ...
              GpuModel.when_dense  [src/gpu/model.rs]
              GpuModel.block_output  [src/gpu/model.rs]
                GpuModel.layer_kind  [src/gpu/model.rs]
                GpuModel.delta_net_pooled  [src/gpu/model.rs]
                  GpuModel.delta_logs  [src/gpu/model.rs]
                    GpuModel.delta_channels  [src/gpu/model.rs]
                    GpuModel.delta_heads_len  [src/gpu/model.rs]
                    Gpu.view_of  [src/gpu/mod.rs]
                  Gpu.multiply_read_pair  [src/gpu/dense.rs]
                    Gpu.matrix  [src/gpu/mod.rs]
                    Gpu.is_dense_for  [src/gpu/dense.rs]  ...
                    Gpu.multiply_dense_pair  [src/gpu/dense.rs]  ...
                    Gpu.multiply_read  [src/gpu/dense.rs]
                      Gpu.matrix  [src/gpu/mod.rs]
                      Gpu.is_dense_for  [src/gpu/dense.rs]  ...
                      Gpu.multiply_dense  [src/gpu/dense.rs]  ...
                      Gpu.multiply  [src/gpu/mod.rs]  ...
                  delta_name  [src/gpu/model.rs]
                    layer_prefix  [src/gpu/model.rs]
                  Gpu.view_of  [src/gpu/mod.rs]
                  Gpu.mark  [src/gpu/mod.rs]  ...
                  GpuModel.delta_conv_pooled  [src/gpu/model.rs]
                    delta_name  [src/gpu/model.rs]  ...
                    GpuModel.delta_channels  [src/gpu/model.rs]
                    launch_blocks  [src/gpu/mod.rs]
                    Gpu.mark  [src/gpu/mod.rs]  ...
                  GpuModel.delta_step_pooled  [src/gpu/model.rs]
                    Gpu.count_reads  [src/gpu/mod.rs]  ...
                    launch_blocks  [src/gpu/mod.rs]
                    Gpu.mark  [src/gpu/mod.rs]  ...
                  Gpu.is_dense_for  [src/gpu/dense.rs]  ...
                  Gpu.gated_rms_norm_quantize  [src/gpu/dense.rs]
                    checked_quantized  [src/gpu/dense.rs]  ...
                    launch_blocks  [src/gpu/mod.rs]
                  Gpu.multiply_dense  [src/gpu/dense.rs]  ...
                  GpuModel.delta_gated_norm  [src/gpu/model.rs]
                    delta_name  [src/gpu/model.rs]  ...
                  GpuModel.quantized_input  [src/gpu/model.rs]  ...
                  Gpu.multiply_read  [src/gpu/dense.rs]  ...
                GpuModel.delta_net  [src/gpu/model.rs]
                  Gpu.multiply_read_pair  [src/gpu/dense.rs]  ...
                  delta_name  [src/gpu/model.rs]  ...
                  Gpu.mark  [src/gpu/mod.rs]  ...
                  GpuModel.delta_conv  [src/gpu/model.rs]
                    delta_name  [src/gpu/model.rs]  ...
                    GpuModel.column  [src/gpu/model.rs]  ...
                    GpuModel.copy_back  [src/gpu/model.rs]
                    Gpu.mark  [src/gpu/mod.rs]  ...
                  GpuModel.delta_step  [src/gpu/model.rs]
                    delta_name  [src/gpu/model.rs]  ...
                    Gpu.count_reads  [src/gpu/mod.rs]  ...
                    GpuModel.column  [src/gpu/model.rs]  ...
                    launch_blocks  [src/gpu/mod.rs]
                    Gpu.mark  [src/gpu/mod.rs]  ...
                    GpuModel.copy_back  [src/gpu/model.rs]
                  Gpu.is_dense_for  [src/gpu/dense.rs]  ...
                  Gpu.gated_rms_norm_quantize  [src/gpu/dense.rs]  ...
                  Gpu.multiply_dense  [src/gpu/dense.rs]  ...
                  GpuModel.delta_gated_norm  [src/gpu/model.rs]  ...
                  GpuModel.quantized_input  [src/gpu/model.rs]  ...
                  Gpu.multiply_read  [src/gpu/dense.rs]  ...
                GpuModel.attention  [src/gpu/model.rs]
                  Gpu.multiply_read  [src/gpu/dense.rs]  ...
                  attention_name  [src/gpu/model.rs]
                    layer_prefix  [src/gpu/model.rs]
                  GpuModel.split_query_gate_rms_norm  [src/gpu/model.rs]
                    launch_blocks  [src/gpu/mod.rs]
                  Gpu.multiply_read_pair  [src/gpu/dense.rs]  ...
                  GpuModel.rms_norm  [src/gpu/model.rs]  ...
                  Gpu.mark  [src/gpu/mod.rs]  ...
                  GpuModel.attention_columns  [src/gpu/model.rs]
                    GpuModel.rotary_qk_columns  [src/gpu/model.rs]
                    PagedAttentionLayer.format  [src/gpu/kv.rs]
                    GpuModel.kv_append_paged_fp8_pair  [src/gpu/model.rs]
                      launch_blocks  [src/gpu/mod.rs]
                    GpuModel.kv_append_paged_columns  [src/gpu/model.rs]
                    GpuModel.attend_paged_columns  [src/gpu/model.rs]
                      GpuModel.attend_paged_gqa  [src/gpu/model.rs]
                        key_value_width  [src/gpu/model.rs]
                        attn_splits  [src/gpu/mod.rs]
                        PagedAttentionLayer.format  [src/gpu/kv.rs]
                        launch_blocks  [src/gpu/mod.rs]
                      launch_blocks  [src/gpu/mod.rs]
                      key_value_width  [src/gpu/model.rs]
                  GpuModel.attention_column  [src/gpu/model.rs]
                    GpuModel.column  [src/gpu/model.rs]  ...
                    GpuModel.rotary_qk_columns  [src/gpu/model.rs]
                    PagedAttentionLayer.format  [src/gpu/kv.rs]
                    GpuModel.kv_append_paged_fp8_pair  [src/gpu/model.rs]  ...
                    GpuModel.kv_append_paged  [src/gpu/model.rs]
                    Gpu.view_of  [src/gpu/mod.rs]
                    attn_splits  [src/gpu/mod.rs]
                    GpuModel.attend_paged  [src/gpu/model.rs]
                      GpuModel.attend_paged_gqa  [src/gpu/model.rs]  ...
                      launch_blocks  [src/gpu/mod.rs]
                      key_value_width  [src/gpu/model.rs]
                  GpuModel.mul_sigmoid  [src/gpu/model.rs]
                  GpuModel.quantized_input  [src/gpu/model.rs]  ...
              layer_prefix  [src/gpu/model.rs]
              GpuModel.inject_norm  [src/gpu/model.rs]
                launch_blocks  [src/gpu/mod.rs]
                Quantized.words_mut  [src/gpu/dense.rs]
              GpuModel.inject  [src/gpu/model.rs]
              GpuModel.moe  [src/gpu/model.rs]
                GpuModel.router  [src/gpu/model.rs]
                  Gpu.multiply_read_pair  [src/gpu/dense.rs]  ...
                  mlp_name  [src/gpu/model.rs]  ...
                GpuModel.tensor  [src/gpu/model.rs]  ...
                mlp_name  [src/gpu/model.rs]  ...
                Gpu.mark  [src/gpu/mod.rs]  ...
                GpuModel.shared_expert  [src/gpu/model.rs]
                  Gpu.multiply_read_pair  [src/gpu/dense.rs]  ...
                  mlp_name  [src/gpu/model.rs]  ...
                  Gpu.is_dense_for  [src/gpu/dense.rs]  ...
                  Gpu.swiglu_quantize  [src/gpu/dense.rs]
                    checked_quantized  [src/gpu/dense.rs]  ...
                    launch_blocks  [src/gpu/mod.rs]
                  Gpu.multiply_dense  [src/gpu/dense.rs]  ...
                  GpuModel.swiglu  [src/gpu/model.rs]
                  GpuModel.quantized_input  [src/gpu/model.rs]  ...
                  Gpu.multiply_read  [src/gpu/dense.rs]  ...
                GpuModel.moe_batched  [src/gpu/model.rs]
                  mlp_name  [src/gpu/model.rs]  ...
                  Gpu.host_fits  [src/gpu/mod.rs]
                  tiles_fit  [src/gpu/tiles.rs]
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
                      round_columns  [src/gpu/mod.rs]
                      launch_blocks  [src/gpu/mod.rs]
                    Gpu.pinned_view  [src/gpu/mod.rs]
                    HostExperts.mailbox  [src/gpu/host_experts.rs]  (guess)
                    launch_blocks  [src/gpu/mod.rs]
                  Gpu.choose_experts  [src/gpu/mod.rs]
                    Gpu.pick  [src/gpu/mod.rs]  ...
                  Gpu.multiply_expert_tiles  [src/gpu/tiles.rs]
                    tiles_fit  [src/gpu/tiles.rs]
                    round_columns  [src/gpu/mod.rs]
                    Gpu.gate_up_tiles  [src/gpu/tiles.rs]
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
                  Gpu.mark  [src/gpu/mod.rs]  ...
                GpuModel.read_router  [src/gpu/model.rs]
                  GpuModel.copy_to_host  [src/gpu/model.rs]
                pick_experts  [src/gpu/mod.rs]
                  rank_in_column  [src/gpu/mod.rs]
                  flags_below  [src/gpu/mod.rs]
                  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
                  expert_slot  [src/gpu/mod.rs]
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
              GpuModel.kv_append_ring_columns  [src/gpu/model.rs]
              GpuModel.column  [src/gpu/model.rs]  ...
              GpuModel.rotary_with  [src/gpu/model.rs]
              GpuModel.kv_append_ring  [src/gpu/model.rs]
              Gpu.mark  [src/gpu/mod.rs]  ...
            GpuModel.run_check  [src/gpu/model.rs]
              GpuModel.copy_back  [src/gpu/model.rs]
              GpuModel.mix  [src/gpu/model.rs]
                Gpu.is_dense_for  [src/gpu/dense.rs]  ...
                Gpu.rms_norm_quantize  [src/gpu/dense.rs]  ...
                Gpu.multiply_dense  [src/gpu/dense.rs]  ...
                GpuModel.read_normed  [src/gpu/model.rs]  ...
                GpuModel.when_dense  [src/gpu/model.rs]
                Gpu.multiply_read  [src/gpu/dense.rs]  ...
                GpuModel.finish_mix  [src/gpu/model.rs]  ...
              GpuModel.lm_head  [src/gpu/model.rs]
                Gpu.multiply_read  [src/gpu/dense.rs]  ...
                GpuModel.when_dense  [src/gpu/model.rs]
              GpuModel.copy_to_host  [src/gpu/model.rs]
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
              row_index  [src/cpu/ngram.rs]
              io_pool  [src/cpu/ngram.rs]
              NgramTable.row  [src/cpu/ngram.rs]
                NgramTable.row_bytes  [src/cpu/ngram.rs]
                  Dtype.size  [src/weights.rs]  (guess)
                WeightSet.span_bytes  [src/weights.rs]
                bf16_bytes_to_f32  [src/formats.rs]  ...
                f32_at  [src/cpu/ngram.rs]
                  Dtype.size  [src/weights.rs]  (guess)
              NgramTable.read_ahead  [src/cpu/ngram.rs]
                NgramTable.row_bytes  [src/cpu/ngram.rs]  ...
                WeightSet.read_ahead  [src/weights.rs]
          GpuModel.stage_rows_per_token  [src/gpu/model.rs]
            ple_embeddings  [src/cpu/ngram.rs]
              ngram_embeddings  [src/cpu/ngram.rs]
                NgramTable.open  [src/cpu/ngram.rs]
                  WeightSet.tensor  [src/weights.rs]
                  shard_name  [src/cpu/ngram.rs]
                    ple_name  [src/cpu/ngram.rs]
                  open_shard  [src/cpu/ngram.rs]
                    WeightSet.tensor  [src/weights.rs]
                    WeightSet.span  [src/weights.rs]
                      WeightSet.bytes  [src/weights.rs]
                  from_fp8  [src/formats.rs]
                read_hashing  [src/cpu/ngram.rs]  ...
                row_ids  [src/cpu/ngram.rs]  ...
                shifted_ids  [src/cpu/ngram.rs]  ...
                NgramTable.row  [src/cpu/ngram.rs]  ...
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
        Gpu.note_homes_moved  [src/gpu/mod.rs]

GpuModel.check_eager  [src/gpu/model.rs]
  GpuModel.score_rows  [src/gpu/model.rs]
  GpuModel.check_with  [src/gpu/model.rs]
    check_round_limit  [src/gpu/model.rs]
    GpuModel.settle  [src/gpu/model.rs]
      GpuModel.commit_delta  [src/gpu/model.rs]
        GpuModel.delta_channels  [src/gpu/model.rs]
        launch_blocks  [src/gpu/mod.rs]
        Gpu.timer_on  [src/gpu/mod.rs]
    GpuModel.ensure_kv_pages  [src/gpu/model.rs]
      GpuModel.kv_bytes_for_tokens  [src/gpu/model.rs]
        key_value_width  [src/gpu/model.rs]
        KvFormat.slab_bytes  [src/gpu/kv.rs]  (guess)
        GpuModel.kv_format  [src/gpu/model.rs]
          key_value_width  [src/gpu/model.rs]
      Gpu.make_room_for_kv  [src/gpu/mod.rs]
        free_vram_bytes  [src/gpu/mod.rs]
        Gpu.finish_vram_frees  [src/gpu/mod.rs]
        Gpu.current_expert_vram_bytes  [src/gpu/mod.rs]
        Gpu.rebalance_expert_vram  [src/gpu/mod.rs]
          Gpu.finish_vram_frees  [src/gpu/mod.rs]
          free_vram_bytes  [src/gpu/mod.rs]
          Timer.take  [src/gpu/timer.rs]  (guess)
          Gpu.read_homes  [src/gpu/mod.rs]
          ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
          Gpu.live_table  [src/gpu/mod.rs]
            Timer.take  [src/gpu/timer.rs]  (guess)
      PagedAttentionLayer.ensure_positions  [src/gpu/kv.rs]  (guess)
    GpuModel.sync_graph_generation  [src/gpu/model.rs]
      Gpu.expert_vram_generation  [src/gpu/mod.rs]
      Gpu.expert_stage  [src/gpu/stage.rs]
        Gpu.read_homes  [src/gpu/mod.rs]
        Swaps.copy_stream  [src/gpu/swaps.rs]  (guess)
    GpuModel.new_round  [src/gpu/model.rs]
      GpuModel.streams_len  [src/gpu/model.rs]
      GpuModel.tensor  [src/gpu/model.rs]
        WeightSet.tensor  [src/weights.rs]
      GpuModel.ple_scratch  [src/gpu/model.rs]
        GpuModel.tensor  [src/gpu/model.rs]  ...
        ple_name  [src/cpu/ngram.rs]
        GpuModel.streams_len  [src/gpu/model.rs]
        GpuModel.zeroed  [src/gpu/model.rs]
          GpuModel.lent_buffer  [src/gpu/model.rs]
            Gpu.view_of  [src/gpu/mod.rs]
        GpuModel.ple_history_len  [src/gpu/model.rs]
      GpuModel.new_fuse  [src/gpu/model.rs]
        GpuModel.streams_len  [src/gpu/model.rs]
        GpuModel.zeroed  [src/gpu/model.rs]  ...
        Gpu.quantized  [src/gpu/dense.rs]
          quantized_words  [src/gpu/dense.rs]
      GpuModel.new_check  [src/gpu/model.rs]
        GpuModel.zeroed  [src/gpu/model.rs]  ...
        GpuModel.streams_len  [src/gpu/model.rs]
      GpuModel.zeroed  [src/gpu/model.rs]  ...
      Gpu.quantized  [src/gpu/dense.rs]  ...
      GpuModel.delta_scratch  [src/gpu/model.rs]
        GpuModel.delta_channels  [src/gpu/model.rs]
        GpuModel.zeroed  [src/gpu/model.rs]  ...
        Gpu.quantized  [src/gpu/dense.rs]  ...
      GpuModel.attention_scratch  [src/gpu/model.rs]
        query_width  [src/gpu/model.rs]
        key_value_width  [src/gpu/model.rs]
        GpuModel.zeroed  [src/gpu/model.rs]  ...
        attn_splits  [src/gpu/mod.rs]
        Gpu.quantized  [src/gpu/dense.rs]  ...
      GpuModel.moe_scratch  [src/gpu/model.rs]
        GpuModel.experts_count  [src/gpu/model.rs]
          GpuModel.tensor  [src/gpu/model.rs]  ...
          mlp_name  [src/gpu/model.rs]
            layer_prefix  [src/gpu/model.rs]
        GpuModel.tensor  [src/gpu/model.rs]  ...
        mlp_name  [src/gpu/model.rs]  ...
        GpuModel.zeroed  [src/gpu/model.rs]  ...
        Gpu.quantized  [src/gpu/dense.rs]  ...
      GpuModel.new_dflash_round  [src/gpu/model.rs]
        dflash_key_value_width  [src/gpu/model.rs]
        GpuModel.zeroed  [src/gpu/model.rs]  ...
        Gpu.quantized  [src/gpu/dense.rs]  ...
    GpuModel.ensure_saved  [src/gpu/model.rs]
      GpuModel.zeroed  [src/gpu/model.rs]  ...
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
                    Gpu.launch_int8_matmul_columns  [src/gpu/mod.rs]
                  ple_name  [src/cpu/ngram.rs]
                  GpuModel.rms_norm  [src/gpu/model.rs]
                    GpuModel.rms_norm_with  [src/gpu/model.rs]
                      launch_blocks  [src/gpu/mod.rs]
                GpuModel.ple_conv  [src/gpu/model.rs]
                  GpuModel.rms_norm  [src/gpu/model.rs]  ...
                  ple_name  [src/cpu/ngram.rs]
                  GpuModel.ple_conv_at_once  [src/gpu/model.rs]
                    GpuModel.streams_len  [src/gpu/model.rs]
                    GpuModel.ple_history_len  [src/gpu/model.rs]
                  GpuModel.column  [src/gpu/model.rs]
                    Gpu.view_of  [src/gpu/mod.rs]
                  GpuModel.copy_back  [src/gpu/model.rs]
                GpuModel.add  [src/gpu/model.rs]
              GpuModel.copy_back  [src/gpu/model.rs]
              Gpu.mark  [src/gpu/mod.rs]  ...
              GpuModel.hyper_mix  [src/gpu/model.rs]
                layer_prefix  [src/gpu/model.rs]
                Gpu.is_dense  [src/gpu/dense.rs]
                  is_dense_matrix  [src/gpu/dense.rs]
                  Gpu.matrix  [src/gpu/mod.rs]
                Gpu.rms_norm_quantize  [src/gpu/dense.rs]
                  checked_quantized  [src/gpu/dense.rs]
                    quantized_words  [src/gpu/dense.rs]
                  launch_blocks  [src/gpu/mod.rs]
                Gpu.multiply_dense_pair  [src/gpu/dense.rs]
                  Gpu.matrix  [src/gpu/mod.rs]
                  checked_columns  [src/gpu/mod.rs]
                  checked_quantized  [src/gpu/dense.rs]  ...
                  Gpu.count_reads  [src/gpu/mod.rs]  ...
                  matrix_bytes  [src/gpu/mod.rs]
                  int8_parts  [src/gpu/dense.rs]
                  is_dense_matrix  [src/gpu/dense.rs]
                  launch_blocks  [src/gpu/mod.rs]
                  checked_dense  [src/gpu/dense.rs]
                GpuModel.read_normed  [src/gpu/model.rs]
                  GpuModel.rms_norm  [src/gpu/model.rs]  ...
                  GpuModel.quantized_input  [src/gpu/model.rs]
                    Gpu.quantize  [src/gpu/dense.rs]
                      checked_quantized  [src/gpu/dense.rs]  ...
                      launch_blocks  [src/gpu/mod.rs]
                GpuModel.when_dense  [src/gpu/model.rs]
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
                  Gpu.is_dense_for  [src/gpu/dense.rs]
                    Gpu.matrix  [src/gpu/mod.rs]
                    is_dense_matrix  [src/gpu/dense.rs]
                  Gpu.scaled_silu_quantize  [src/gpu/dense.rs]
                    checked_quantized  [src/gpu/dense.rs]  ...
                    launch_blocks  [src/gpu/mod.rs]
                  Gpu.multiply_dense  [src/gpu/dense.rs]
                    Gpu.matrix  [src/gpu/mod.rs]
                    checked_columns  [src/gpu/mod.rs]
                    checked_quantized  [src/gpu/dense.rs]  ...
                    Gpu.count_reads  [src/gpu/mod.rs]  ...
                    matrix_bytes  [src/gpu/mod.rs]
                    int8_parts  [src/gpu/dense.rs]
                    is_dense_matrix  [src/gpu/dense.rs]
                    launch_blocks  [src/gpu/mod.rs]
                    checked_dense  [src/gpu/dense.rs]
                  Gpu.is_dense_tiles  [src/gpu/dense.rs]
                    Gpu.matrix  [src/gpu/mod.rs]
                  GpuModel.quantized_input  [src/gpu/model.rs]  ...
                  Gpu.multiply  [src/gpu/mod.rs]  ...
                  Quantized.words_mut  [src/gpu/dense.rs]
              GpuModel.save_tap  [src/gpu/model.rs]
                GpuModel.column  [src/gpu/model.rs]  ...
                Gpu.view_of  [src/gpu/mod.rs]
                GpuModel.copy_back  [src/gpu/model.rs]
                Gpu.mark  [src/gpu/mod.rs]  ...
              GpuModel.when_dense  [src/gpu/model.rs]
              GpuModel.block_output  [src/gpu/model.rs]
                GpuModel.layer_kind  [src/gpu/model.rs]
                GpuModel.delta_net_pooled  [src/gpu/model.rs]
                  GpuModel.delta_logs  [src/gpu/model.rs]
                    GpuModel.delta_channels  [src/gpu/model.rs]
                    GpuModel.delta_heads_len  [src/gpu/model.rs]
                    Gpu.view_of  [src/gpu/mod.rs]
                  Gpu.multiply_read_pair  [src/gpu/dense.rs]
                    Gpu.matrix  [src/gpu/mod.rs]
                    Gpu.is_dense_for  [src/gpu/dense.rs]  ...
                    Gpu.multiply_dense_pair  [src/gpu/dense.rs]  ...
                    Gpu.multiply_read  [src/gpu/dense.rs]
                      Gpu.matrix  [src/gpu/mod.rs]
                      Gpu.is_dense_for  [src/gpu/dense.rs]  ...
                      Gpu.multiply_dense  [src/gpu/dense.rs]  ...
                      Gpu.multiply  [src/gpu/mod.rs]  ...
                  delta_name  [src/gpu/model.rs]
                    layer_prefix  [src/gpu/model.rs]
                  Gpu.view_of  [src/gpu/mod.rs]
                  Gpu.mark  [src/gpu/mod.rs]  ...
                  GpuModel.delta_conv_pooled  [src/gpu/model.rs]
                    delta_name  [src/gpu/model.rs]  ...
                    GpuModel.delta_channels  [src/gpu/model.rs]
                    launch_blocks  [src/gpu/mod.rs]
                    Gpu.mark  [src/gpu/mod.rs]  ...
                  GpuModel.delta_step_pooled  [src/gpu/model.rs]
                    Gpu.count_reads  [src/gpu/mod.rs]  ...
                    launch_blocks  [src/gpu/mod.rs]
                    Gpu.mark  [src/gpu/mod.rs]  ...
                  Gpu.is_dense_for  [src/gpu/dense.rs]  ...
                  Gpu.gated_rms_norm_quantize  [src/gpu/dense.rs]
                    checked_quantized  [src/gpu/dense.rs]  ...
                    launch_blocks  [src/gpu/mod.rs]
                  Gpu.multiply_dense  [src/gpu/dense.rs]  ...
                  GpuModel.delta_gated_norm  [src/gpu/model.rs]
                    delta_name  [src/gpu/model.rs]  ...
                  GpuModel.quantized_input  [src/gpu/model.rs]  ...
                  Gpu.multiply_read  [src/gpu/dense.rs]  ...
                GpuModel.delta_net  [src/gpu/model.rs]
                  Gpu.multiply_read_pair  [src/gpu/dense.rs]  ...
                  delta_name  [src/gpu/model.rs]  ...
                  Gpu.mark  [src/gpu/mod.rs]  ...
                  GpuModel.delta_conv  [src/gpu/model.rs]
                    delta_name  [src/gpu/model.rs]  ...
                    GpuModel.column  [src/gpu/model.rs]  ...
                    GpuModel.copy_back  [src/gpu/model.rs]
                    Gpu.mark  [src/gpu/mod.rs]  ...
                  GpuModel.delta_step  [src/gpu/model.rs]
                    delta_name  [src/gpu/model.rs]  ...
                    Gpu.count_reads  [src/gpu/mod.rs]  ...
                    GpuModel.column  [src/gpu/model.rs]  ...
                    launch_blocks  [src/gpu/mod.rs]
                    Gpu.mark  [src/gpu/mod.rs]  ...
                    GpuModel.copy_back  [src/gpu/model.rs]
                  Gpu.is_dense_for  [src/gpu/dense.rs]  ...
                  Gpu.gated_rms_norm_quantize  [src/gpu/dense.rs]  ...
                  Gpu.multiply_dense  [src/gpu/dense.rs]  ...
                  GpuModel.delta_gated_norm  [src/gpu/model.rs]  ...
                  GpuModel.quantized_input  [src/gpu/model.rs]  ...
                  Gpu.multiply_read  [src/gpu/dense.rs]  ...
                GpuModel.attention  [src/gpu/model.rs]
                  Gpu.multiply_read  [src/gpu/dense.rs]  ...
                  attention_name  [src/gpu/model.rs]
                    layer_prefix  [src/gpu/model.rs]
                  GpuModel.split_query_gate_rms_norm  [src/gpu/model.rs]
                    launch_blocks  [src/gpu/mod.rs]
                  Gpu.multiply_read_pair  [src/gpu/dense.rs]  ...
                  GpuModel.rms_norm  [src/gpu/model.rs]  ...
                  Gpu.mark  [src/gpu/mod.rs]  ...
                  GpuModel.attention_columns  [src/gpu/model.rs]
                    GpuModel.rotary_qk_columns  [src/gpu/model.rs]
                    PagedAttentionLayer.format  [src/gpu/kv.rs]
                    GpuModel.kv_append_paged_fp8_pair  [src/gpu/model.rs]
                      launch_blocks  [src/gpu/mod.rs]
                    GpuModel.kv_append_paged_columns  [src/gpu/model.rs]
                    GpuModel.attend_paged_columns  [src/gpu/model.rs]
                      GpuModel.attend_paged_gqa  [src/gpu/model.rs]
                        key_value_width  [src/gpu/model.rs]
                        attn_splits  [src/gpu/mod.rs]
                        PagedAttentionLayer.format  [src/gpu/kv.rs]
                        launch_blocks  [src/gpu/mod.rs]
                      launch_blocks  [src/gpu/mod.rs]
                      key_value_width  [src/gpu/model.rs]
                  GpuModel.attention_column  [src/gpu/model.rs]
                    GpuModel.column  [src/gpu/model.rs]  ...
                    GpuModel.rotary_qk_columns  [src/gpu/model.rs]
                    PagedAttentionLayer.format  [src/gpu/kv.rs]
                    GpuModel.kv_append_paged_fp8_pair  [src/gpu/model.rs]  ...
                    GpuModel.kv_append_paged  [src/gpu/model.rs]
                    Gpu.view_of  [src/gpu/mod.rs]
                    attn_splits  [src/gpu/mod.rs]
                    GpuModel.attend_paged  [src/gpu/model.rs]
                      GpuModel.attend_paged_gqa  [src/gpu/model.rs]  ...
                      launch_blocks  [src/gpu/mod.rs]
                      key_value_width  [src/gpu/model.rs]
                  GpuModel.mul_sigmoid  [src/gpu/model.rs]
                  GpuModel.quantized_input  [src/gpu/model.rs]  ...
              layer_prefix  [src/gpu/model.rs]
              GpuModel.inject_norm  [src/gpu/model.rs]
                launch_blocks  [src/gpu/mod.rs]
                Quantized.words_mut  [src/gpu/dense.rs]
              GpuModel.inject  [src/gpu/model.rs]
              GpuModel.moe  [src/gpu/model.rs]
                GpuModel.router  [src/gpu/model.rs]
                  Gpu.multiply_read_pair  [src/gpu/dense.rs]  ...
                  mlp_name  [src/gpu/model.rs]  ...
                GpuModel.tensor  [src/gpu/model.rs]  ...
                mlp_name  [src/gpu/model.rs]  ...
                Gpu.mark  [src/gpu/mod.rs]  ...
                GpuModel.shared_expert  [src/gpu/model.rs]
                  Gpu.multiply_read_pair  [src/gpu/dense.rs]  ...
                  mlp_name  [src/gpu/model.rs]  ...
                  Gpu.is_dense_for  [src/gpu/dense.rs]  ...
                  Gpu.swiglu_quantize  [src/gpu/dense.rs]
                    checked_quantized  [src/gpu/dense.rs]  ...
                    launch_blocks  [src/gpu/mod.rs]
                  Gpu.multiply_dense  [src/gpu/dense.rs]  ...
                  GpuModel.swiglu  [src/gpu/model.rs]
                  GpuModel.quantized_input  [src/gpu/model.rs]  ...
                  Gpu.multiply_read  [src/gpu/dense.rs]  ...
                GpuModel.moe_batched  [src/gpu/model.rs]
                  mlp_name  [src/gpu/model.rs]  ...
                  Gpu.host_fits  [src/gpu/mod.rs]
                  tiles_fit  [src/gpu/tiles.rs]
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
                      round_columns  [src/gpu/mod.rs]
                      launch_blocks  [src/gpu/mod.rs]
                    Gpu.pinned_view  [src/gpu/mod.rs]
                    HostExperts.mailbox  [src/gpu/host_experts.rs]  (guess)
                    launch_blocks  [src/gpu/mod.rs]
                  Gpu.choose_experts  [src/gpu/mod.rs]
                    Gpu.pick  [src/gpu/mod.rs]  ...
                  Gpu.multiply_expert_tiles  [src/gpu/tiles.rs]
                    tiles_fit  [src/gpu/tiles.rs]
                    round_columns  [src/gpu/mod.rs]
                    Gpu.gate_up_tiles  [src/gpu/tiles.rs]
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
                  Gpu.mark  [src/gpu/mod.rs]  ...
                GpuModel.read_router  [src/gpu/model.rs]
                  GpuModel.copy_to_host  [src/gpu/model.rs]
                pick_experts  [src/gpu/mod.rs]
                  rank_in_column  [src/gpu/mod.rs]
                  flags_below  [src/gpu/mod.rs]
                  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
                  expert_slot  [src/gpu/mod.rs]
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
              GpuModel.kv_append_ring_columns  [src/gpu/model.rs]
              GpuModel.column  [src/gpu/model.rs]  ...
              GpuModel.rotary_with  [src/gpu/model.rs]
              GpuModel.kv_append_ring  [src/gpu/model.rs]
              Gpu.mark  [src/gpu/mod.rs]  ...
            GpuModel.run_check  [src/gpu/model.rs]
              GpuModel.copy_back  [src/gpu/model.rs]
              GpuModel.mix  [src/gpu/model.rs]
                Gpu.is_dense_for  [src/gpu/dense.rs]  ...
                Gpu.rms_norm_quantize  [src/gpu/dense.rs]  ...
                Gpu.multiply_dense  [src/gpu/dense.rs]  ...
                GpuModel.read_normed  [src/gpu/model.rs]  ...
                GpuModel.when_dense  [src/gpu/model.rs]
                Gpu.multiply_read  [src/gpu/dense.rs]  ...
                GpuModel.finish_mix  [src/gpu/model.rs]  ...
              GpuModel.lm_head  [src/gpu/model.rs]
                Gpu.multiply_read  [src/gpu/dense.rs]  ...
                GpuModel.when_dense  [src/gpu/model.rs]
              GpuModel.copy_to_host  [src/gpu/model.rs]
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
              row_index  [src/cpu/ngram.rs]
              io_pool  [src/cpu/ngram.rs]
              NgramTable.row  [src/cpu/ngram.rs]
                NgramTable.row_bytes  [src/cpu/ngram.rs]
                  Dtype.size  [src/weights.rs]  (guess)
                WeightSet.span_bytes  [src/weights.rs]
                bf16_bytes_to_f32  [src/formats.rs]  ...
                f32_at  [src/cpu/ngram.rs]
                  Dtype.size  [src/weights.rs]  (guess)
              NgramTable.read_ahead  [src/cpu/ngram.rs]
                NgramTable.row_bytes  [src/cpu/ngram.rs]  ...
                WeightSet.read_ahead  [src/weights.rs]
          GpuModel.stage_rows_per_token  [src/gpu/model.rs]
            ple_embeddings  [src/cpu/ngram.rs]
              ngram_embeddings  [src/cpu/ngram.rs]
                NgramTable.open  [src/cpu/ngram.rs]
                  WeightSet.tensor  [src/weights.rs]
                  shard_name  [src/cpu/ngram.rs]
                    ple_name  [src/cpu/ngram.rs]
                  open_shard  [src/cpu/ngram.rs]
                    WeightSet.tensor  [src/weights.rs]
                    WeightSet.span  [src/weights.rs]
                      WeightSet.bytes  [src/weights.rs]
                  from_fp8  [src/formats.rs]
                read_hashing  [src/cpu/ngram.rs]  ...
                row_ids  [src/cpu/ngram.rs]  ...
                shifted_ids  [src/cpu/ngram.rs]  ...
                NgramTable.row  [src/cpu/ngram.rs]  ...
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
        Gpu.note_homes_moved  [src/gpu/mod.rs]

GpuModel.draft_eager  [src/gpu/model.rs]
  GpuModel.draft_with  [src/gpu/model.rs]
    GpuModel.has_drafter  [src/gpu/model.rs]
    GpuModel.ensure_kv_pages  [src/gpu/model.rs]
      GpuModel.kv_bytes_for_tokens  [src/gpu/model.rs]
        key_value_width  [src/gpu/model.rs]
        KvFormat.slab_bytes  [src/gpu/kv.rs]  (guess)
        GpuModel.kv_format  [src/gpu/model.rs]
          key_value_width  [src/gpu/model.rs]
      Gpu.make_room_for_kv  [src/gpu/mod.rs]
        free_vram_bytes  [src/gpu/mod.rs]
        Gpu.finish_vram_frees  [src/gpu/mod.rs]
        Gpu.current_expert_vram_bytes  [src/gpu/mod.rs]
        Gpu.rebalance_expert_vram  [src/gpu/mod.rs]
          Gpu.finish_vram_frees  [src/gpu/mod.rs]
          free_vram_bytes  [src/gpu/mod.rs]
          Timer.take  [src/gpu/timer.rs]  (guess)
          Gpu.read_homes  [src/gpu/mod.rs]
          ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
          Gpu.live_table  [src/gpu/mod.rs]
            Timer.take  [src/gpu/timer.rs]  (guess)
      PagedAttentionLayer.ensure_positions  [src/gpu/kv.rs]  (guess)
    GpuModel.sync_graph_generation  [src/gpu/model.rs]
      Gpu.expert_vram_generation  [src/gpu/mod.rs]
      Gpu.expert_stage  [src/gpu/stage.rs]
        Gpu.read_homes  [src/gpu/mod.rs]
        Swaps.copy_stream  [src/gpu/swaps.rs]  (guess)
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
              Gpu.matrix  [src/gpu/mod.rs]
              Gpu.is_dense_for  [src/gpu/dense.rs]
                Gpu.matrix  [src/gpu/mod.rs]
                is_dense_matrix  [src/gpu/dense.rs]
              Gpu.multiply_dense  [src/gpu/dense.rs]
                Gpu.matrix  [src/gpu/mod.rs]
                checked_columns  [src/gpu/mod.rs]
                checked_quantized  [src/gpu/dense.rs]  ...
                Gpu.count_reads  [src/gpu/mod.rs]
                  Gpu.timer_on  [src/gpu/mod.rs]
                  Gpu.is_capturing  [src/gpu/mod.rs]
                  Gpu.with_timer  [src/gpu/mod.rs]
                  Timer.count_reads  [src/gpu/timer.rs]  (guess)
                matrix_bytes  [src/gpu/mod.rs]
                int8_parts  [src/gpu/dense.rs]
                is_dense_matrix  [src/gpu/dense.rs]
                launch_blocks  [src/gpu/mod.rs]
                checked_dense  [src/gpu/dense.rs]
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
                Gpu.launch_int8_matmul_columns  [src/gpu/mod.rs]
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
                GpuModel.ple_conv_at_once  [src/gpu/model.rs]
                  GpuModel.streams_len  [src/gpu/model.rs]
                  GpuModel.ple_history_len  [src/gpu/model.rs]
                GpuModel.column  [src/gpu/model.rs]  ...
                GpuModel.copy_back  [src/gpu/model.rs]
              GpuModel.add  [src/gpu/model.rs]
            GpuModel.copy_back  [src/gpu/model.rs]
            Gpu.mark  [src/gpu/mod.rs]  ...
            GpuModel.hyper_mix  [src/gpu/model.rs]
              layer_prefix  [src/gpu/model.rs]
              Gpu.is_dense  [src/gpu/dense.rs]
                is_dense_matrix  [src/gpu/dense.rs]
                Gpu.matrix  [src/gpu/mod.rs]
              Gpu.rms_norm_quantize  [src/gpu/dense.rs]
                checked_quantized  [src/gpu/dense.rs]  ...
                launch_blocks  [src/gpu/mod.rs]
              Gpu.multiply_dense_pair  [src/gpu/dense.rs]
                Gpu.matrix  [src/gpu/mod.rs]
                checked_columns  [src/gpu/mod.rs]
                checked_quantized  [src/gpu/dense.rs]  ...
                Gpu.count_reads  [src/gpu/mod.rs]  ...
                matrix_bytes  [src/gpu/mod.rs]
                int8_parts  [src/gpu/dense.rs]
                is_dense_matrix  [src/gpu/dense.rs]
                launch_blocks  [src/gpu/mod.rs]
                checked_dense  [src/gpu/dense.rs]
              GpuModel.read_normed  [src/gpu/model.rs]
                GpuModel.rms_norm  [src/gpu/model.rs]  ...
                GpuModel.quantized_input  [src/gpu/model.rs]  ...
              GpuModel.when_dense  [src/gpu/model.rs]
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
                Gpu.is_dense_for  [src/gpu/dense.rs]  ...
                Gpu.scaled_silu_quantize  [src/gpu/dense.rs]
                  checked_quantized  [src/gpu/dense.rs]  ...
                  launch_blocks  [src/gpu/mod.rs]
                Gpu.multiply_dense  [src/gpu/dense.rs]  ...
                Gpu.is_dense_tiles  [src/gpu/dense.rs]
                  Gpu.matrix  [src/gpu/mod.rs]
                GpuModel.quantized_input  [src/gpu/model.rs]  ...
                Gpu.multiply  [src/gpu/mod.rs]  ...
                Quantized.words_mut  [src/gpu/dense.rs]
            GpuModel.save_tap  [src/gpu/model.rs]
              GpuModel.column  [src/gpu/model.rs]  ...
              Gpu.view_of  [src/gpu/mod.rs]
              GpuModel.copy_back  [src/gpu/model.rs]
              Gpu.mark  [src/gpu/mod.rs]  ...
            GpuModel.when_dense  [src/gpu/model.rs]
            GpuModel.block_output  [src/gpu/model.rs]
              GpuModel.layer_kind  [src/gpu/model.rs]
              GpuModel.delta_net_pooled  [src/gpu/model.rs]
                GpuModel.delta_logs  [src/gpu/model.rs]
                  GpuModel.delta_channels  [src/gpu/model.rs]
                  GpuModel.delta_heads_len  [src/gpu/model.rs]
                  Gpu.view_of  [src/gpu/mod.rs]
                Gpu.multiply_read_pair  [src/gpu/dense.rs]
                  Gpu.matrix  [src/gpu/mod.rs]
                  Gpu.is_dense_for  [src/gpu/dense.rs]  ...
                  Gpu.multiply_dense_pair  [src/gpu/dense.rs]  ...
                  Gpu.multiply_read  [src/gpu/dense.rs]  ...
                delta_name  [src/gpu/model.rs]
                  layer_prefix  [src/gpu/model.rs]
                Gpu.view_of  [src/gpu/mod.rs]
                Gpu.mark  [src/gpu/mod.rs]  ...
                GpuModel.delta_conv_pooled  [src/gpu/model.rs]
                  delta_name  [src/gpu/model.rs]  ...
                  GpuModel.delta_channels  [src/gpu/model.rs]
                  launch_blocks  [src/gpu/mod.rs]
                  Gpu.mark  [src/gpu/mod.rs]  ...
                GpuModel.delta_step_pooled  [src/gpu/model.rs]
                  Gpu.count_reads  [src/gpu/mod.rs]  ...
                  launch_blocks  [src/gpu/mod.rs]
                  Gpu.mark  [src/gpu/mod.rs]  ...
                Gpu.is_dense_for  [src/gpu/dense.rs]  ...
                Gpu.gated_rms_norm_quantize  [src/gpu/dense.rs]
                  checked_quantized  [src/gpu/dense.rs]  ...
                  launch_blocks  [src/gpu/mod.rs]
                Gpu.multiply_dense  [src/gpu/dense.rs]  ...
                GpuModel.delta_gated_norm  [src/gpu/model.rs]
                  delta_name  [src/gpu/model.rs]  ...
                GpuModel.quantized_input  [src/gpu/model.rs]  ...
                Gpu.multiply_read  [src/gpu/dense.rs]  ...
              GpuModel.delta_net  [src/gpu/model.rs]
                Gpu.multiply_read_pair  [src/gpu/dense.rs]  ...
                delta_name  [src/gpu/model.rs]  ...
                Gpu.mark  [src/gpu/mod.rs]  ...
                GpuModel.delta_conv  [src/gpu/model.rs]
                  delta_name  [src/gpu/model.rs]  ...
                  GpuModel.column  [src/gpu/model.rs]  ...
                  GpuModel.copy_back  [src/gpu/model.rs]
                  Gpu.mark  [src/gpu/mod.rs]  ...
                GpuModel.delta_step  [src/gpu/model.rs]
                  delta_name  [src/gpu/model.rs]  ...
                  Gpu.count_reads  [src/gpu/mod.rs]  ...
                  GpuModel.column  [src/gpu/model.rs]  ...
                  launch_blocks  [src/gpu/mod.rs]
                  Gpu.mark  [src/gpu/mod.rs]  ...
                  GpuModel.copy_back  [src/gpu/model.rs]
                Gpu.is_dense_for  [src/gpu/dense.rs]  ...
                Gpu.gated_rms_norm_quantize  [src/gpu/dense.rs]  ...
                Gpu.multiply_dense  [src/gpu/dense.rs]  ...
                GpuModel.delta_gated_norm  [src/gpu/model.rs]  ...
                GpuModel.quantized_input  [src/gpu/model.rs]  ...
                Gpu.multiply_read  [src/gpu/dense.rs]  ...
              GpuModel.attention  [src/gpu/model.rs]
                Gpu.multiply_read  [src/gpu/dense.rs]  ...
                attention_name  [src/gpu/model.rs]
                  layer_prefix  [src/gpu/model.rs]
                GpuModel.split_query_gate_rms_norm  [src/gpu/model.rs]
                  launch_blocks  [src/gpu/mod.rs]
                Gpu.multiply_read_pair  [src/gpu/dense.rs]  ...
                GpuModel.rms_norm  [src/gpu/model.rs]  ...
                Gpu.mark  [src/gpu/mod.rs]  ...
                GpuModel.attention_columns  [src/gpu/model.rs]
                  GpuModel.rotary_qk_columns  [src/gpu/model.rs]
                  PagedAttentionLayer.format  [src/gpu/kv.rs]
                  GpuModel.kv_append_paged_fp8_pair  [src/gpu/model.rs]
                    launch_blocks  [src/gpu/mod.rs]
                  GpuModel.kv_append_paged_columns  [src/gpu/model.rs]
                  GpuModel.attend_paged_columns  [src/gpu/model.rs]
                    GpuModel.attend_paged_gqa  [src/gpu/model.rs]
                      key_value_width  [src/gpu/model.rs]
                      attn_splits  [src/gpu/mod.rs]
                      PagedAttentionLayer.format  [src/gpu/kv.rs]
                      launch_blocks  [src/gpu/mod.rs]
                    launch_blocks  [src/gpu/mod.rs]
                    key_value_width  [src/gpu/model.rs]
                GpuModel.attention_column  [src/gpu/model.rs]
                  GpuModel.column  [src/gpu/model.rs]  ...
                  GpuModel.rotary_qk_columns  [src/gpu/model.rs]
                  PagedAttentionLayer.format  [src/gpu/kv.rs]
                  GpuModel.kv_append_paged_fp8_pair  [src/gpu/model.rs]  ...
                  GpuModel.kv_append_paged  [src/gpu/model.rs]
                  Gpu.view_of  [src/gpu/mod.rs]
                  attn_splits  [src/gpu/mod.rs]
                  GpuModel.attend_paged  [src/gpu/model.rs]
                    GpuModel.attend_paged_gqa  [src/gpu/model.rs]  ...
                    launch_blocks  [src/gpu/mod.rs]
                    key_value_width  [src/gpu/model.rs]
                GpuModel.mul_sigmoid  [src/gpu/model.rs]
                GpuModel.quantized_input  [src/gpu/model.rs]  ...
            layer_prefix  [src/gpu/model.rs]
            GpuModel.inject_norm  [src/gpu/model.rs]
              launch_blocks  [src/gpu/mod.rs]
              Quantized.words_mut  [src/gpu/dense.rs]
            GpuModel.inject  [src/gpu/model.rs]
            GpuModel.moe  [src/gpu/model.rs]
              GpuModel.router  [src/gpu/model.rs]
                Gpu.multiply_read_pair  [src/gpu/dense.rs]  ...
                mlp_name  [src/gpu/model.rs]
                  layer_prefix  [src/gpu/model.rs]
              GpuModel.tensor  [src/gpu/model.rs]
                WeightSet.tensor  [src/weights.rs]
              mlp_name  [src/gpu/model.rs]  ...
              Gpu.mark  [src/gpu/mod.rs]  ...
              GpuModel.shared_expert  [src/gpu/model.rs]
                Gpu.multiply_read_pair  [src/gpu/dense.rs]  ...
                mlp_name  [src/gpu/model.rs]  ...
                Gpu.is_dense_for  [src/gpu/dense.rs]  ...
                Gpu.swiglu_quantize  [src/gpu/dense.rs]
                  checked_quantized  [src/gpu/dense.rs]  ...
                  launch_blocks  [src/gpu/mod.rs]
                Gpu.multiply_dense  [src/gpu/dense.rs]  ...
                GpuModel.swiglu  [src/gpu/model.rs]
                GpuModel.quantized_input  [src/gpu/model.rs]  ...
                Gpu.multiply_read  [src/gpu/dense.rs]  ...
              GpuModel.moe_batched  [src/gpu/model.rs]
                mlp_name  [src/gpu/model.rs]  ...
                Gpu.host_fits  [src/gpu/mod.rs]
                tiles_fit  [src/gpu/tiles.rs]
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
                    round_columns  [src/gpu/mod.rs]
                    launch_blocks  [src/gpu/mod.rs]
                  Gpu.pinned_view  [src/gpu/mod.rs]
                  HostExperts.mailbox  [src/gpu/host_experts.rs]  (guess)
                  launch_blocks  [src/gpu/mod.rs]
                Gpu.choose_experts  [src/gpu/mod.rs]
                  Gpu.pick  [src/gpu/mod.rs]  ...
                Gpu.multiply_expert_tiles  [src/gpu/tiles.rs]
                  tiles_fit  [src/gpu/tiles.rs]
                  round_columns  [src/gpu/mod.rs]
                  Gpu.gate_up_tiles  [src/gpu/tiles.rs]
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
                Gpu.mark  [src/gpu/mod.rs]  ...
              GpuModel.read_router  [src/gpu/model.rs]
                GpuModel.copy_to_host  [src/gpu/model.rs]
              pick_experts  [src/gpu/mod.rs]
                rank_in_column  [src/gpu/mod.rs]
                flags_below  [src/gpu/mod.rs]
                ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
                expert_slot  [src/gpu/mod.rs]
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
          Gpu.is_dense_for  [src/gpu/dense.rs]  ...
          Gpu.rms_norm_quantize  [src/gpu/dense.rs]  ...
          Gpu.multiply_dense  [src/gpu/dense.rs]  ...
          GpuModel.read_normed  [src/gpu/model.rs]  ...
          GpuModel.when_dense  [src/gpu/model.rs]
          Gpu.multiply_read  [src/gpu/dense.rs]  ...
          GpuModel.finish_mix  [src/gpu/model.rs]  ...
        GpuModel.lm_head  [src/gpu/model.rs]
          Gpu.multiply_read  [src/gpu/dense.rs]  ...
          GpuModel.when_dense  [src/gpu/model.rs]
      Gpu.end_capture  [src/gpu/mod.rs]
        Gpu.take_marks  [src/gpu/mod.rs]
          Timer.take_plan  [src/gpu/timer.rs]  (guess)
    Gpu.launch_graph  [src/gpu/mod.rs]
      Gpu.launch  [src/gpu/mod.rs]
      Gpu.with_timer  [src/gpu/mod.rs]
      Timer.collect  [src/gpu/timer.rs]  (guess)
    GpuModel.run_draft  [src/gpu/model.rs]  ...
    top_index  [src/cpu/check.rs]
      largest  [src/cpu/check.rs]

GpuModel.draft_block_eager  [src/gpu/model.rs]
  GpuModel.draft_block_with  [src/gpu/model.rs]
    GpuModel.sync_graph_generation  [src/gpu/model.rs]
      Gpu.expert_vram_generation  [src/gpu/mod.rs]
      Gpu.expert_stage  [src/gpu/stage.rs]
        Gpu.read_homes  [src/gpu/mod.rs]
        Swaps.copy_stream  [src/gpu/swaps.rs]  (guess)
    GpuModel.new_block  [src/gpu/model.rs]
      dflash_key_value_width  [src/gpu/model.rs]
      GpuModel.zeroed  [src/gpu/model.rs]
        GpuModel.lent_buffer  [src/gpu/model.rs]
          Gpu.view_of  [src/gpu/mod.rs]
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
            Gpu.matrix  [src/gpu/mod.rs]
            Gpu.is_dense_for  [src/gpu/dense.rs]
              Gpu.matrix  [src/gpu/mod.rs]
              is_dense_matrix  [src/gpu/dense.rs]
            Gpu.multiply_dense  [src/gpu/dense.rs]
              Gpu.matrix  [src/gpu/mod.rs]
              checked_columns  [src/gpu/mod.rs]
              checked_quantized  [src/gpu/dense.rs]  ...
              Gpu.count_reads  [src/gpu/mod.rs]
                Gpu.timer_on  [src/gpu/mod.rs]
                Gpu.is_capturing  [src/gpu/mod.rs]
                Gpu.with_timer  [src/gpu/mod.rs]
                Timer.count_reads  [src/gpu/timer.rs]  (guess)
              matrix_bytes  [src/gpu/mod.rs]
              int8_parts  [src/gpu/dense.rs]
              is_dense_matrix  [src/gpu/dense.rs]
              launch_blocks  [src/gpu/mod.rs]
              checked_dense  [src/gpu/dense.rs]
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
              Gpu.launch_int8_matmul_columns  [src/gpu/mod.rs]
          GpuModel.grouped_conv  [src/gpu/model.rs]
          GpuModel.block_columns  [src/gpu/model.rs]
            GpuModel.rotary_columns  [src/gpu/model.rs]
            GpuModel.kv_append_ring_columns  [src/gpu/model.rs]
            GpuModel.attend_ring  [src/gpu/model.rs]
              launch_blocks  [src/gpu/mod.rs]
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
          GpuModel.copy_to_host  [src/gpu/model.rs]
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
      WeightSet.bytes  [src/weights.rs]
      Gpu.host_time  [src/gpu/mod.rs]  ...
      select_adaptive  [src/gpu/selector.rs]
        select_with_confidence  [src/gpu/selector.rs]
          top_candidates  [src/gpu/selector.rs]
            ranking  [src/gpu/selector.rs]
          codebook_row  [src/gpu/selector.rs]
            bf16_bytes_to_f32  [src/formats.rs]  ...
          best_candidate  [src/gpu/selector.rs]
            codebook_row  [src/gpu/selector.rs]  ...
            path_score  [src/gpu/selector.rs]
            ranking  [src/gpu/selector.rs]
          candidate_prob  [src/gpu/selector.rs]
      select  [src/gpu/selector.rs]
        select_with_confidence  [src/gpu/selector.rs]  ...

ExpertStage.homes  [src/gpu/stage.rs]
  ExpertStage.group  [src/gpu/stage.rs]

Swaps.copy_stream  [src/gpu/swaps.rs]

Swaps.add_layer  [src/gpu/swaps.rs]
  layer_number  [src/gpu/mod.rs]
    ExpertUse.parse  [src/gpu/expert_use.rs]  (guess)
  Usage.new  [src/gpu/swaps.rs]

Swaps.restart_counts  [src/gpu/swaps.rs]

experts_go_to_vram_in_order_while_the_budget_lasts  [src/gpu/tests.rs]
  group_tensors  [src/gpu/tests.rs]
  layer_group  [src/gpu/tests.rs]
  expert_folder  [src/gpu/tests.rs]
    quantize_experts  [src/gpu/tests.rs]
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
    expert_values  [src/gpu/tests.rs]
      fraction  [src/gpu/tests.rs]
    NewTensor.new  [src/weights.rs]
    write_folder  [src/gpu/tests.rs]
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
  placed  [src/gpu/tests.rs]
    layer_group  [src/gpu/tests.rs]
  Gpu.open_with_use  [src/gpu/mod.rs]
    Gpu.open_with_dflash  [src/gpu/mod.rs]
      Gpu.open_with_options  [src/gpu/mod.rs]
        Gpu.start  [src/gpu/mod.rs]
          Swaps.new  [src/gpu/swaps.rs]
            Usage.new  [src/gpu/swaps.rs]
        Gpu.load_weights  [src/gpu/mod.rs]  (guess)
  Gpu.placement  [src/gpu/mod.rs]

a_group_after_one_that_does_not_fit_goes_to_pinned_ram  [src/gpu/tests.rs]
  group_tensors  [src/gpu/tests.rs]
  layer_group  [src/gpu/tests.rs]
  expert_folder  [src/gpu/tests.rs]
    quantize_experts  [src/gpu/tests.rs]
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
    expert_values  [src/gpu/tests.rs]
      fraction  [src/gpu/tests.rs]
    NewTensor.new  [src/weights.rs]
    write_folder  [src/gpu/tests.rs]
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
  Gpu.open_with_use  [src/gpu/mod.rs]
    Gpu.open_with_dflash  [src/gpu/mod.rs]
      Gpu.open_with_options  [src/gpu/mod.rs]
        Gpu.start  [src/gpu/mod.rs]
          Swaps.new  [src/gpu/swaps.rs]
            Usage.new  [src/gpu/swaps.rs]
        Gpu.load_weights  [src/gpu/mod.rs]  (guess)
  Gpu.placement  [src/gpu/mod.rs]
  placed  [src/gpu/tests.rs]
    layer_group  [src/gpu/tests.rs]

a_group_without_its_down_tensor_is_refused  [src/gpu/tests.rs]
  layer_group  [src/gpu/tests.rs]
  expert_folder  [src/gpu/tests.rs]
    quantize_experts  [src/gpu/tests.rs]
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
    expert_values  [src/gpu/tests.rs]
      fraction  [src/gpu/tests.rs]
    NewTensor.new  [src/weights.rs]
    write_folder  [src/gpu/tests.rs]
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
  Gpu.open  [src/gpu/mod.rs]
    Gpu.open_with_use  [src/gpu/mod.rs]
      Gpu.open_with_dflash  [src/gpu/mod.rs]
        Gpu.open_with_options  [src/gpu/mod.rs]
          Gpu.start  [src/gpu/mod.rs]
            Swaps.new  [src/gpu/swaps.rs]
              Usage.new  [src/gpu/swaps.rs]
          Gpu.load_weights  [src/gpu/mod.rs]  (guess)

an_unknown_expert_name_panics  [src/gpu/tests.rs]
  Gpu.start  [src/gpu/mod.rs]
    Swaps.new  [src/gpu/swaps.rs]
      Usage.new  [src/gpu/swaps.rs]
  Gpu.expert_work  [src/gpu/mod.rs]
    Swaps.restart_counts  [src/gpu/swaps.rs]  (guess)
  run_experts  [src/gpu/tests.rs]
    Gpu.choose_experts  [src/gpu/mod.rs]
      Gpu.pick  [src/gpu/mod.rs]
        round_columns  [src/gpu/mod.rs]
        launch_blocks  [src/gpu/mod.rs]
    Gpu.multiply_experts  [src/gpu/mod.rs]
      Gpu.expert_layer  [src/gpu/mod.rs]
      round_columns  [src/gpu/mod.rs]
      Gpu.pinned_view  [src/gpu/mod.rs]
      launch_blocks  [src/gpu/mod.rs]
    Gpu.combine_experts  [src/gpu/mod.rs]

bf16_matvec_on_the_gpu_matches_the_cpu  [src/gpu/tests.rs]
  fraction  [src/gpu/tests.rs]
  bf16_bytes  [src/gpu/tests.rs]
    to_bf16  [src/formats.rs]
  matvec_bf16  [src/cpu/math.rs]
    from_bf16  [src/formats.rs]
  Gpu.start  [src/gpu/mod.rs]
    Swaps.new  [src/gpu/swaps.rs]
      Usage.new  [src/gpu/swaps.rs]
  Gpu.matvec_bf16  [src/gpu/mod.rs]
    Gpu.multiply_bf16_expert  [src/gpu/mod.rs]
  check  [src/bin/bench/cpu.rs]

a_matrix_in_vram_is_added_by_lane_and_then_by_warp  [src/gpu/tests.rs]
  bf16_bytes  [src/gpu/tests.rs]
    to_bf16  [src/formats.rs]
  bf16_folder  [src/gpu/tests.rs]
    NewTensor.new  [src/weights.rs]
    write_folder  [src/gpu/tests.rs]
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
  Gpu.open  [src/gpu/mod.rs]
    Gpu.open_with_use  [src/gpu/mod.rs]
      Gpu.open_with_dflash  [src/gpu/mod.rs]
        Gpu.open_with_options  [src/gpu/mod.rs]
          Gpu.start  [src/gpu/mod.rs]
            Swaps.new  [src/gpu/swaps.rs]
              Usage.new  [src/gpu/swaps.rs]
          Gpu.load_weights  [src/gpu/mod.rs]  (guess)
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
      Gpu.launch_int8_matmul_columns  [src/gpu/mod.rs]

a_matrix_in_vram_matches_the_cpu_for_every_shape  [src/gpu/tests.rs]
  fraction  [src/gpu/tests.rs]
  bf16_bytes  [src/gpu/tests.rs]
    to_bf16  [src/formats.rs]
  bf16_folder  [src/gpu/tests.rs]
    NewTensor.new  [src/weights.rs]
    write_folder  [src/gpu/tests.rs]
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
  Gpu.open  [src/gpu/mod.rs]
    Gpu.open_with_use  [src/gpu/mod.rs]
      Gpu.open_with_dflash  [src/gpu/mod.rs]
        Gpu.open_with_options  [src/gpu/mod.rs]
          Gpu.start  [src/gpu/mod.rs]
            Swaps.new  [src/gpu/swaps.rs]
              Usage.new  [src/gpu/swaps.rs]
          Gpu.load_weights  [src/gpu/mod.rs]  (guess)
  matvec_bf16  [src/cpu/math.rs]
    from_bf16  [src/formats.rs]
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
      Gpu.launch_int8_matmul_columns  [src/gpu/mod.rs]
  check  [src/bin/bench/cpu.rs]

the_wide_bf16_kernels_match_the_cpu_for_the_model_shapes  [src/gpu/tests.rs]
  fraction  [src/gpu/tests.rs]
  bf16_bytes  [src/gpu/tests.rs]
    to_bf16  [src/formats.rs]
  bf16_folder  [src/gpu/tests.rs]
    NewTensor.new  [src/weights.rs]
    write_folder  [src/gpu/tests.rs]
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
  Gpu.open  [src/gpu/mod.rs]
    Gpu.open_with_use  [src/gpu/mod.rs]
      Gpu.open_with_dflash  [src/gpu/mod.rs]
        Gpu.open_with_options  [src/gpu/mod.rs]
          Gpu.start  [src/gpu/mod.rs]
            Swaps.new  [src/gpu/swaps.rs]
              Usage.new  [src/gpu/swaps.rs]
          Gpu.load_weights  [src/gpu/mod.rs]  (guess)
  matvec_bf16  [src/cpu/math.rs]
    from_bf16  [src/formats.rs]
  Gpu.matvec_with  [src/gpu/mod.rs]
    Gpu.read_matvec  [src/gpu/mod.rs]
      Gpu.matrix  [src/gpu/mod.rs]
    Gpu.launch_bf16  [src/gpu/mod.rs]
      launch_blocks  [src/gpu/mod.rs]
    Gpu.matrix  [src/gpu/mod.rs]
  check  [src/bin/bench/cpu.rs]

the_block_kernel_gives_the_same_bits_twice  [src/gpu/tests.rs]
  fraction  [src/gpu/tests.rs]
  bf16_bytes  [src/gpu/tests.rs]
    to_bf16  [src/formats.rs]
  bf16_folder  [src/gpu/tests.rs]
    NewTensor.new  [src/weights.rs]
    write_folder  [src/gpu/tests.rs]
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
  Gpu.open  [src/gpu/mod.rs]
    Gpu.open_with_use  [src/gpu/mod.rs]
      Gpu.open_with_dflash  [src/gpu/mod.rs]
        Gpu.open_with_options  [src/gpu/mod.rs]
          Gpu.start  [src/gpu/mod.rs]
            Swaps.new  [src/gpu/swaps.rs]
              Usage.new  [src/gpu/swaps.rs]
          Gpu.load_weights  [src/gpu/mod.rs]  (guess)
  Gpu.matvec_with  [src/gpu/mod.rs]
    Gpu.read_matvec  [src/gpu/mod.rs]
      Gpu.matrix  [src/gpu/mod.rs]
    Gpu.launch_bf16  [src/gpu/mod.rs]
      launch_blocks  [src/gpu/mod.rs]
    Gpu.matrix  [src/gpu/mod.rs]

the_block_kernel_adds_the_warp_sums_in_warp_order  [src/gpu/tests.rs]
  bf16_bytes  [src/gpu/tests.rs]
    to_bf16  [src/formats.rs]
  bf16_folder  [src/gpu/tests.rs]
    NewTensor.new  [src/weights.rs]
    write_folder  [src/gpu/tests.rs]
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
  Gpu.open  [src/gpu/mod.rs]
    Gpu.open_with_use  [src/gpu/mod.rs]
      Gpu.open_with_dflash  [src/gpu/mod.rs]
        Gpu.open_with_options  [src/gpu/mod.rs]
          Gpu.start  [src/gpu/mod.rs]
            Swaps.new  [src/gpu/swaps.rs]
              Usage.new  [src/gpu/swaps.rs]
          Gpu.load_weights  [src/gpu/mod.rs]  (guess)
  Gpu.matvec_with  [src/gpu/mod.rs]
    Gpu.read_matvec  [src/gpu/mod.rs]
      Gpu.matrix  [src/gpu/mod.rs]
    Gpu.launch_bf16  [src/gpu/mod.rs]
      launch_blocks  [src/gpu/mod.rs]
    Gpu.matrix  [src/gpu/mod.rs]

the_int8_kernels_match_the_cpu_for_the_model_shapes  [src/gpu/tests.rs]
  int8_shape_matrices  [src/gpu/tests.rs]
    fraction  [src/gpu/tests.rs]
    bf16_bytes  [src/gpu/tests.rs]
      to_bf16  [src/formats.rs]
  bf16_folder  [src/gpu/tests.rs]
    NewTensor.new  [src/weights.rs]
    write_folder  [src/gpu/tests.rs]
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
  Gpu.start  [src/gpu/mod.rs]
    Swaps.new  [src/gpu/swaps.rs]
      Usage.new  [src/gpu/swaps.rs]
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
  fraction  [src/gpu/tests.rs]
  int8_matrix_times  [src/gpu/tests.rs]
    quantize_int8_rows  [src/formats.rs]  ...
    bf16_bytes_to_f32  [src/formats.rs]  ...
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
      Gpu.launch_int8_matmul_columns  [src/gpu/mod.rs]
  check  [src/bin/bench/cpu.rs]
  Gpu.matvec_int8_with  [src/gpu/mod.rs]
    Gpu.read_matvec  [src/gpu/mod.rs]  ...
    Gpu.launch_int8  [src/gpu/mod.rs]  ...
    Gpu.matrix  [src/gpu/mod.rs]

the_int8_kernels_give_the_same_bits_twice  [src/gpu/tests.rs]
  fraction  [src/gpu/tests.rs]
  bf16_bytes  [src/gpu/tests.rs]
    to_bf16  [src/formats.rs]
  bf16_folder  [src/gpu/tests.rs]
    NewTensor.new  [src/weights.rs]
    write_folder  [src/gpu/tests.rs]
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
  Gpu.start  [src/gpu/mod.rs]
    Swaps.new  [src/gpu/swaps.rs]
      Usage.new  [src/gpu/swaps.rs]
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
  bits_of  [src/gpu/tests.rs]
  Gpu.matvec_int8_with  [src/gpu/mod.rs]
    Gpu.read_matvec  [src/gpu/mod.rs]
      Gpu.matrix  [src/gpu/mod.rs]
    Gpu.launch_int8  [src/gpu/mod.rs]
      launch_blocks  [src/gpu/mod.rs]
    Gpu.matrix  [src/gpu/mod.rs]

the_int8_matmul_gives_the_bits_of_the_matvec  [src/gpu/tests.rs]
  int8_shape_matrices  [src/gpu/tests.rs]
    fraction  [src/gpu/tests.rs]
    bf16_bytes  [src/gpu/tests.rs]
      to_bf16  [src/formats.rs]
  bf16_folder  [src/gpu/tests.rs]
    NewTensor.new  [src/weights.rs]
    write_folder  [src/gpu/tests.rs]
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
  Gpu.start  [src/gpu/mod.rs]
    Swaps.new  [src/gpu/swaps.rs]
      Usage.new  [src/gpu/swaps.rs]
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
  fraction  [src/gpu/tests.rs]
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
      Gpu.launch_int8_matmul_columns  [src/gpu/mod.rs]
  int8_kernel_for  [src/gpu/mod.rs]
  Gpu.matrix  [src/gpu/mod.rs]
  Gpu.matmul_int8_with  [src/gpu/mod.rs]
    Gpu.read_matvec  [src/gpu/mod.rs]  ...
    Gpu.launch_int8_matmul  [src/gpu/mod.rs]  ...
    Gpu.matrix  [src/gpu/mod.rs]
  bits_of  [src/gpu/tests.rs]
  Gpu.matvec_int8_with  [src/gpu/mod.rs]
    Gpu.read_matvec  [src/gpu/mod.rs]  ...
    Gpu.launch_int8  [src/gpu/mod.rs]  ...
    Gpu.matrix  [src/gpu/mod.rs]

the_int8_matmul_writes_only_its_output  [src/gpu/tests.rs]
  fraction  [src/gpu/tests.rs]
  bf16_bytes  [src/gpu/tests.rs]
    to_bf16  [src/formats.rs]
  bf16_folder  [src/gpu/tests.rs]
    NewTensor.new  [src/weights.rs]
    write_folder  [src/gpu/tests.rs]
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
  Gpu.start  [src/gpu/mod.rs]
    Swaps.new  [src/gpu/swaps.rs]
      Usage.new  [src/gpu/swaps.rs]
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
  Gpu.view_of  [src/gpu/mod.rs]
  Gpu.launch_int8_matmul  [src/gpu/mod.rs]
    launch_blocks  [src/gpu/mod.rs]
  Gpu.matrix  [src/gpu/mod.rs]

a_multiply_of_the_wrong_shape_is_refused  [src/gpu/tests.rs]
  bf16_bytes  [src/gpu/tests.rs]
    to_bf16  [src/formats.rs]
  bf16_folder  [src/gpu/tests.rs]
    NewTensor.new  [src/weights.rs]
    write_folder  [src/gpu/tests.rs]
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
  Gpu.start  [src/gpu/mod.rs]
    Swaps.new  [src/gpu/swaps.rs]
      Usage.new  [src/gpu/swaps.rs]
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
  refusal_of  [src/gpu/tests.rs]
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
      Gpu.launch_int8_matmul_columns  [src/gpu/mod.rs]

int8_matmul_block_pair_gives_the_bits_of_two_multiplies  [src/gpu/tests.rs]
  fraction  [src/gpu/tests.rs]
  bf16_bytes  [src/gpu/tests.rs]
    to_bf16  [src/formats.rs]
  bf16_folder  [src/gpu/tests.rs]
    NewTensor.new  [src/weights.rs]
    write_folder  [src/gpu/tests.rs]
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
  Gpu.start  [src/gpu/mod.rs]
    Swaps.new  [src/gpu/swaps.rs]
      Usage.new  [src/gpu/swaps.rs]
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
    Gpu.launch_int8_matmul_columns  [src/gpu/mod.rs]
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
  bits_of  [src/gpu/tests.rs]

a_bf16_matrix_takes_one_column  [src/gpu/tests.rs]
  bf16_bytes  [src/gpu/tests.rs]
    to_bf16  [src/formats.rs]
  bf16_folder  [src/gpu/tests.rs]
    NewTensor.new  [src/weights.rs]
    write_folder  [src/gpu/tests.rs]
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
  Gpu.open  [src/gpu/mod.rs]
    Gpu.open_with_use  [src/gpu/mod.rs]
      Gpu.open_with_dflash  [src/gpu/mod.rs]
        Gpu.open_with_options  [src/gpu/mod.rs]
          Gpu.start  [src/gpu/mod.rs]
            Swaps.new  [src/gpu/swaps.rs]
              Usage.new  [src/gpu/swaps.rs]
          Gpu.load_weights  [src/gpu/mod.rs]  (guess)
  refusal_of  [src/gpu/tests.rs]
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
      Gpu.launch_int8_matmul_columns  [src/gpu/mod.rs]

a_matrix_whose_cols_are_not_a_multiple_of_16_is_refused_in_8_bits  [src/gpu/tests.rs]
  bf16_bytes  [src/gpu/tests.rs]
    to_bf16  [src/formats.rs]
  bf16_folder  [src/gpu/tests.rs]
    NewTensor.new  [src/weights.rs]
    write_folder  [src/gpu/tests.rs]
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
  Gpu.start  [src/gpu/mod.rs]
    Swaps.new  [src/gpu/swaps.rs]
      Usage.new  [src/gpu/swaps.rs]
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

an_indexer_matrix_is_not_uploaded  [src/gpu/tests.rs]
  bf16_bytes  [src/gpu/tests.rs]
    to_bf16  [src/formats.rs]
  bf16_folder  [src/gpu/tests.rs]
    NewTensor.new  [src/weights.rs]
    write_folder  [src/gpu/tests.rs]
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
  Gpu.open  [src/gpu/mod.rs]
    Gpu.open_with_use  [src/gpu/mod.rs]
      Gpu.open_with_dflash  [src/gpu/mod.rs]
        Gpu.open_with_options  [src/gpu/mod.rs]
          Gpu.start  [src/gpu/mod.rs]
            Swaps.new  [src/gpu/swaps.rs]
              Usage.new  [src/gpu/swaps.rs]
          Gpu.load_weights  [src/gpu/mod.rs]  (guess)

a_drafter_matrix_is_in_vram_and_an_embedding_or_indexer_is_not  [src/gpu/tests.rs]
  is_matrix_in_vram  [src/gpu/mod.rs]

a_bf16_expert_on_the_gpu_is_multiplied_by_the_gpu  [src/gpu/tests.rs]
  bf16_bytes  [src/gpu/tests.rs]
    to_bf16  [src/formats.rs]
  Gpu.start  [src/gpu/mod.rs]
    Swaps.new  [src/gpu/swaps.rs]
      Usage.new  [src/gpu/swaps.rs]
  matvec_bf16  [src/cpu/math.rs]
    from_bf16  [src/formats.rs]
  Gpu.matvec_bf16  [src/gpu/mod.rs]
    Gpu.multiply_bf16_expert  [src/gpu/mod.rs]

the_card_picks_the_experts_the_cpu_picks  [src/gpu/tests.rs]
  Gpu.start  [src/gpu/mod.rs]
    Swaps.new  [src/gpu/swaps.rs]
      Usage.new  [src/gpu/swaps.rs]
  pick_scales  [src/gpu/tests.rs]
  identity_homes  [src/gpu/tests.rs]
  split_homes  [src/gpu/tests.rs]
  pick_rows  [src/gpu/tests.rs]
    fraction  [src/gpu/tests.rs]
  pick_on_the_card  [src/gpu/tests.rs]
    launch_blocks  [src/gpu/mod.rs]
  assert_plan  [src/gpu/tests.rs]
    pick_experts  [src/gpu/mod.rs]
      rank_in_column  [src/gpu/mod.rs]
      flags_below  [src/gpu/mod.rs]
      ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
      expert_slot  [src/gpu/mod.rs]
    eight_per_token  [src/gpu/tests.rs]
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
    check  [src/bin/bench/cpu.rs]
  Timer.take  [src/gpu/timer.rs]  (guess)

the_card_counts_picks_and_reads  [src/gpu/tests.rs]
  Gpu.start  [src/gpu/mod.rs]
    Swaps.new  [src/gpu/swaps.rs]
      Usage.new  [src/gpu/swaps.rs]
  eight_per_token  [src/gpu/tests.rs]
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
  pick_scales  [src/gpu/tests.rs]
  pick_rows  [src/gpu/tests.rs]
    fraction  [src/gpu/tests.rs]
  pick_on_the_card  [src/gpu/tests.rs]
    launch_blocks  [src/gpu/mod.rs]
  identity_homes  [src/gpu/tests.rs]
  pick_experts  [src/gpu/mod.rs]
    rank_in_column  [src/gpu/mod.rs]
    flags_below  [src/gpu/mod.rs]
    ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
    expert_slot  [src/gpu/mod.rs]
  Timer.take  [src/gpu/timer.rs]  (guess)

experts_picked_by_several_columns_give_each_column_its_own_bits  [src/gpu/tests.rs]
  layer_group  [src/gpu/tests.rs]
  group_tensors  [src/gpu/tests.rs]
  expert_folder  [src/gpu/tests.rs]
    quantize_experts  [src/gpu/tests.rs]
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
    expert_values  [src/gpu/tests.rs]
      fraction  [src/gpu/tests.rs]
    NewTensor.new  [src/weights.rs]
    write_folder  [src/gpu/tests.rs]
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
  several_router  [src/gpu/tests.rs]
  several_x  [src/gpu/tests.rs]
    fraction  [src/gpu/tests.rs]
  Gpu.open_with_use  [src/gpu/mod.rs]
    Gpu.open_with_dflash  [src/gpu/mod.rs]
      Gpu.open_with_options  [src/gpu/mod.rs]
        Gpu.start  [src/gpu/mod.rs]
          Swaps.new  [src/gpu/swaps.rs]
            Usage.new  [src/gpu/swaps.rs]
        Gpu.load_weights  [src/gpu/mod.rs]  (guess)
  Gpu.expert_work  [src/gpu/mod.rs]
    Swaps.restart_counts  [src/gpu/swaps.rs]  (guess)
  run_experts  [src/gpu/tests.rs]
    Gpu.choose_experts  [src/gpu/mod.rs]
      Gpu.pick  [src/gpu/mod.rs]
        round_columns  [src/gpu/mod.rs]
        launch_blocks  [src/gpu/mod.rs]
    Gpu.multiply_experts  [src/gpu/mod.rs]
      Gpu.expert_layer  [src/gpu/mod.rs]
      round_columns  [src/gpu/mod.rs]
      Gpu.pinned_view  [src/gpu/mod.rs]
      launch_blocks  [src/gpu/mod.rs]
    Gpu.combine_experts  [src/gpu/mod.rs]
  bits_of  [src/gpu/tests.rs]

a_layer_split_between_vram_and_pinned_ram_gives_the_bits_of_a_layer_in_vram  [src/gpu/tests.rs]
  layer_group  [src/gpu/tests.rs]
  group_tensors  [src/gpu/tests.rs]
  expert_folder  [src/gpu/tests.rs]
    quantize_experts  [src/gpu/tests.rs]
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
    expert_values  [src/gpu/tests.rs]
      fraction  [src/gpu/tests.rs]
    NewTensor.new  [src/weights.rs]
    write_folder  [src/gpu/tests.rs]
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
  quantize_experts  [src/gpu/tests.rs]  ...
  expert_values  [src/gpu/tests.rs]  ...
  fraction  [src/gpu/tests.rs]
  wanted_experts  [src/gpu/tests.rs]
    matrix_times  [src/gpu/tests.rs]
    silu  [src/gpu/mod.rs]
      sigmoid  [src/gpu/mod.rs]
  pick_experts  [src/gpu/mod.rs]
    rank_in_column  [src/gpu/mod.rs]
    flags_below  [src/gpu/mod.rs]
    ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
    expert_slot  [src/gpu/mod.rs]
  eight_per_token  [src/gpu/tests.rs]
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
  Gpu.open_with_use  [src/gpu/mod.rs]
    Gpu.open_with_dflash  [src/gpu/mod.rs]
      Gpu.open_with_options  [src/gpu/mod.rs]
        Gpu.start  [src/gpu/mod.rs]
          Swaps.new  [src/gpu/swaps.rs]
            Usage.new  [src/gpu/swaps.rs]
        Gpu.load_weights  [src/gpu/mod.rs]  (guess)
  Gpu.placement  [src/gpu/mod.rs]
  Gpu.expert_work  [src/gpu/mod.rs]  (guess)
  run_experts  [src/gpu/tests.rs]
    Gpu.choose_experts  [src/gpu/mod.rs]
      Gpu.pick  [src/gpu/mod.rs]
        round_columns  [src/gpu/mod.rs]
        launch_blocks  [src/gpu/mod.rs]
    Gpu.multiply_experts  [src/gpu/mod.rs]
      Gpu.expert_layer  [src/gpu/mod.rs]
      round_columns  [src/gpu/mod.rs]
      Gpu.pinned_view  [src/gpu/mod.rs]
      launch_blocks  [src/gpu/mod.rs]
    Gpu.combine_experts  [src/gpu/mod.rs]
  check  [src/bin/bench/cpu.rs]

the_expert_kernels_match_the_dequantized_experts_at_the_real_widths  [src/gpu/tests.rs]
  layer_group  [src/gpu/tests.rs]
  group_tensors  [src/gpu/tests.rs]
  expert_folder  [src/gpu/tests.rs]
    quantize_experts  [src/gpu/tests.rs]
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
    expert_values  [src/gpu/tests.rs]
      fraction  [src/gpu/tests.rs]
    NewTensor.new  [src/weights.rs]
    write_folder  [src/gpu/tests.rs]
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
  quantize_experts  [src/gpu/tests.rs]  ...
  expert_values  [src/gpu/tests.rs]  ...
  real_router  [src/gpu/tests.rs]
  real_x  [src/gpu/tests.rs]
    fraction  [src/gpu/tests.rs]
  Gpu.open_with_use  [src/gpu/mod.rs]
    Gpu.open_with_dflash  [src/gpu/mod.rs]
      Gpu.open_with_options  [src/gpu/mod.rs]
        Gpu.start  [src/gpu/mod.rs]
          Swaps.new  [src/gpu/swaps.rs]
            Usage.new  [src/gpu/swaps.rs]
        Gpu.load_weights  [src/gpu/mod.rs]  (guess)
  Gpu.expert_work  [src/gpu/mod.rs]
    Swaps.restart_counts  [src/gpu/swaps.rs]  (guess)
  run_experts  [src/gpu/tests.rs]
    Gpu.choose_experts  [src/gpu/mod.rs]
      Gpu.pick  [src/gpu/mod.rs]
        round_columns  [src/gpu/mod.rs]
        launch_blocks  [src/gpu/mod.rs]
    Gpu.multiply_experts  [src/gpu/mod.rs]
      Gpu.expert_layer  [src/gpu/mod.rs]
      round_columns  [src/gpu/mod.rs]
      Gpu.pinned_view  [src/gpu/mod.rs]
      launch_blocks  [src/gpu/mod.rs]
    Gpu.combine_experts  [src/gpu/mod.rs]
  wanted_experts  [src/gpu/tests.rs]
    matrix_times  [src/gpu/tests.rs]
    silu  [src/gpu/mod.rs]
      sigmoid  [src/gpu/mod.rs]
  check  [src/bin/bench/cpu.rs]

every_positive_fp8_code_reaches_the_expert_kernels  [src/gpu/tests.rs]
  layer_group  [src/gpu/tests.rs]
  NewTensor.new  [src/weights.rs]
  write_folder  [src/gpu/tests.rs]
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
  Gpu.open_with_use  [src/gpu/mod.rs]
    Gpu.open_with_dflash  [src/gpu/mod.rs]
      Gpu.open_with_options  [src/gpu/mod.rs]
        Gpu.start  [src/gpu/mod.rs]
          Swaps.new  [src/gpu/swaps.rs]
            Usage.new  [src/gpu/swaps.rs]
        Gpu.load_weights  [src/gpu/mod.rs]  (guess)
  Gpu.expert_work  [src/gpu/mod.rs]
    Swaps.restart_counts  [src/gpu/swaps.rs]  (guess)
  run_experts  [src/gpu/tests.rs]
    Gpu.choose_experts  [src/gpu/mod.rs]
      Gpu.pick  [src/gpu/mod.rs]
        round_columns  [src/gpu/mod.rs]
        launch_blocks  [src/gpu/mod.rs]
    Gpu.multiply_experts  [src/gpu/mod.rs]
      Gpu.expert_layer  [src/gpu/mod.rs]
      round_columns  [src/gpu/mod.rs]
      Gpu.pinned_view  [src/gpu/mod.rs]
      launch_blocks  [src/gpu/mod.rs]
    Gpu.combine_experts  [src/gpu/mod.rs]
  from_fp8  [src/formats.rs]
  from_fp4  [src/formats.rs]
  silu  [src/gpu/mod.rs]
    sigmoid  [src/gpu/mod.rs]
  check  [src/bin/bench/cpu.rs]

moe_combine_adds_the_experts_in_order_then_the_shared  [src/gpu/tests.rs]
  Gpu.start  [src/gpu/mod.rs]
    Swaps.new  [src/gpu/swaps.rs]
      Usage.new  [src/gpu/swaps.rs]
  Gpu.expert_work  [src/gpu/mod.rs]
    Swaps.restart_counts  [src/gpu/swaps.rs]  (guess)
  Gpu.combine_experts  [src/gpu/mod.rs]
  check  [src/bin/bench/cpu.rs]

hyper_mix_sum_adds_the_streams_in_order  [src/gpu/tests.rs]
  Gpu.start  [src/gpu/mod.rs]
    Swaps.new  [src/gpu/swaps.rs]
      Usage.new  [src/gpu/swaps.rs]
  mix_sum_on_the_gpu  [src/gpu/tests.rs]
    Gpu.quantized  [src/gpu/dense.rs]
      quantized_words  [src/gpu/dense.rs]
    Quantized.words_mut  [src/gpu/dense.rs]
    assert_quantized  [src/gpu/tests.rs]
      Quantized.words_mut  [src/gpu/dense.rs]
      Gpu.quantized  [src/gpu/dense.rs]  ...
      Gpu.quantize  [src/gpu/dense.rs]
        checked_quantized  [src/gpu/dense.rs]
          quantized_words  [src/gpu/dense.rs]
        launch_blocks  [src/gpu/mod.rs]
  check  [src/bin/bench/cpu.rs]

the_column_kernels_give_the_bits_of_one_launch_a_column  [src/gpu/tests.rs]
  Gpu.start  [src/gpu/mod.rs]
    Swaps.new  [src/gpu/swaps.rs]
      Usage.new  [src/gpu/swaps.rs]
  check_hyper_mix_sum  [src/gpu/tests.rs]
    wave  [src/gpu/tests.rs]
      fraction  [src/gpu/tests.rs]
    mix_sum_on_the_gpu  [src/gpu/tests.rs]
      Gpu.quantized  [src/gpu/dense.rs]
        quantized_words  [src/gpu/dense.rs]
      Quantized.words_mut  [src/gpu/dense.rs]
      assert_quantized  [src/gpu/tests.rs]
        Quantized.words_mut  [src/gpu/dense.rs]
        Gpu.quantized  [src/gpu/dense.rs]  ...
        Gpu.quantize  [src/gpu/dense.rs]
          checked_quantized  [src/gpu/dense.rs]
            quantized_words  [src/gpu/dense.rs]
          launch_blocks  [src/gpu/mod.rs]
    columns_of  [src/gpu/tests.rs]
    bits_of  [src/gpu/tests.rs]
  check_hyper_inject  [src/gpu/tests.rs]
    wave  [src/gpu/tests.rs]  ...
    inject_on_the_gpu  [src/gpu/tests.rs]
    columns_of  [src/gpu/tests.rs]
    bits_of  [src/gpu/tests.rs]
  check_ple_gated_value  [src/gpu/tests.rs]
    wave  [src/gpu/tests.rs]  ...
    ple_on_the_gpu  [src/gpu/tests.rs]
    columns_of  [src/gpu/tests.rs]
    bits_of  [src/gpu/tests.rs]

a_view_is_a_window_on_its_buffer  [src/gpu/tests.rs]
  Gpu.start  [src/gpu/mod.rs]
    Swaps.new  [src/gpu/swaps.rs]
      Usage.new  [src/gpu/swaps.rs]
  Gpu.view_of  [src/gpu/mod.rs]
  ExpertUse.add  [src/gpu/expert_use.rs]  (guess)

a_view_past_its_buffer_panics  [src/gpu/tests.rs]
  Gpu.start  [src/gpu/mod.rs]
    Swaps.new  [src/gpu/swaps.rs]
      Usage.new  [src/gpu/swaps.rs]
  Gpu.view_of  [src/gpu/mod.rs]

scaled_silu_matches_the_cpu_silu  [src/gpu/tests.rs]
  silu  [src/gpu/mod.rs]
    sigmoid  [src/gpu/mod.rs]
  Gpu.start  [src/gpu/mod.rs]
    Swaps.new  [src/gpu/swaps.rs]
      Usage.new  [src/gpu/swaps.rs]
  check  [src/bin/bench/cpu.rs]

conv_silu_reads_the_dilated_history_as_the_cpu_does  [src/gpu/tests.rs]
  fraction  [src/gpu/tests.rs]
  silu  [src/gpu/mod.rs]
    sigmoid  [src/gpu/mod.rs]
  Gpu.start  [src/gpu/mod.rs]
    Swaps.new  [src/gpu/swaps.rs]
      Usage.new  [src/gpu/swaps.rs]
  check  [src/bin/bench/cpu.rs]

a_tiny_gate_is_floored_before_its_root  [src/gpu/tests.rs]
  Gpu.start  [src/gpu/mod.rs]
    Swaps.new  [src/gpu/swaps.rs]
      Usage.new  [src/gpu/swaps.rs]

attention_takes_the_largest_score_out_before_the_exponent  [src/gpu/tests.rs]
  Gpu.start  [src/gpu/mod.rs]
    Swaps.new  [src/gpu/swaps.rs]
      Usage.new  [src/gpu/swaps.rs]
  launch_blocks  [src/gpu/mod.rs]

delta_net_step_takes_the_large_branch_of_softplus  [src/gpu/tests.rs]
  one_delta_step  [src/gpu/tests.rs]
    Gpu.start  [src/gpu/mod.rs]
      Swaps.new  [src/gpu/swaps.rs]
        Usage.new  [src/gpu/swaps.rs]
    launch_blocks  [src/gpu/mod.rs]
  check  [src/bin/bench/cpu.rs]

delta_net_step_floors_a_tiny_key_before_its_root  [src/gpu/tests.rs]
  one_delta_step  [src/gpu/tests.rs]
    Gpu.start  [src/gpu/mod.rs]
      Swaps.new  [src/gpu/swaps.rs]
        Usage.new  [src/gpu/swaps.rs]
    launch_blocks  [src/gpu/mod.rs]
  check  [src/bin/bench/cpu.rs]

rms_norm_groups_matches_the_cpu_for_groups_of_8192_and_2048  [src/gpu/tests.rs]
  Gpu.start  [src/gpu/mod.rs]
    Swaps.new  [src/gpu/swaps.rs]
      Usage.new  [src/gpu/swaps.rs]
  fraction  [src/gpu/tests.rs]
  rms_norm  [src/cpu/math.rs]
  launch_blocks  [src/gpu/mod.rs]
  check  [src/bin/bench/cpu.rs]

hyper_inject_norm_gives_the_bits_of_inject_then_rms_norm  [src/gpu/tests.rs]
  Gpu.start  [src/gpu/mod.rs]
    Swaps.new  [src/gpu/swaps.rs]
      Usage.new  [src/gpu/swaps.rs]
  wave  [src/gpu/tests.rs]
    fraction  [src/gpu/tests.rs]
  inject_on_the_gpu  [src/gpu/tests.rs]
  rms_on_the_gpu  [src/gpu/tests.rs]
    launch_blocks  [src/gpu/mod.rs]
  inject_norm_on_the_gpu  [src/gpu/tests.rs]
    Gpu.quantized  [src/gpu/dense.rs]
      quantized_words  [src/gpu/dense.rs]
    launch_blocks  [src/gpu/mod.rs]
    Quantized.words_mut  [src/gpu/dense.rs]
    assert_quantized  [src/gpu/tests.rs]
      Quantized.words_mut  [src/gpu/dense.rs]
      Gpu.quantized  [src/gpu/dense.rs]  ...
      Gpu.quantize  [src/gpu/dense.rs]
        checked_quantized  [src/gpu/dense.rs]
          quantized_words  [src/gpu/dense.rs]
        launch_blocks  [src/gpu/mod.rs]
  bits_of  [src/gpu/tests.rs]

attend_over_700_positions_matches_the_cpu  [src/gpu/tests.rs]
  fraction  [src/gpu/tests.rs]
  Gpu.start  [src/gpu/mod.rs]
    Swaps.new  [src/gpu/swaps.rs]
      Usage.new  [src/gpu/swaps.rs]
  launch_blocks  [src/gpu/mod.rs]
  check  [src/bin/bench/cpu.rs]

rotary_and_attend_by_columns_give_the_bits_of_one_column_at_a_time  [src/gpu/tests.rs]
  Gpu.start  [src/gpu/mod.rs]
    Swaps.new  [src/gpu/swaps.rs]
      Usage.new  [src/gpu/swaps.rs]
  fraction  [src/gpu/tests.rs]
  launch_blocks  [src/gpu/mod.rs]
  bits_of  [src/gpu/tests.rs]

kv_append_writes_its_row_at_the_position_and_nothing_past_the_cache  [src/gpu/tests.rs]
  Gpu.start  [src/gpu/mod.rs]
    Swaps.new  [src/gpu/swaps.rs]
      Usage.new  [src/gpu/swaps.rs]

delta_net_step_with_the_real_head_size_matches_the_cpu  [src/gpu/tests.rs]
  check_delta_net_steps_on  [src/gpu/tests.rs]
    Gpu.start  [src/gpu/mod.rs]
      Swaps.new  [src/gpu/swaps.rs]
        Usage.new  [src/gpu/swaps.rs]
    fraction  [src/gpu/tests.rs]
    delta_net_by_hand  [src/gpu/tests.rs]
      unit_length  [src/gpu/tests.rs]
      sigmoid  [src/gpu/mod.rs]
      softplus_by_hand  [src/gpu/tests.rs]
      row  [src/bin/bench/cpu.rs]
    launch_blocks  [src/gpu/mod.rs]
    check  [src/bin/bench/cpu.rs]

delta_columns_give_the_bits_of_stepping_one_by_one  [src/gpu/tests.rs]
  Gpu.start  [src/gpu/mod.rs]
    Swaps.new  [src/gpu/swaps.rs]
      Usage.new  [src/gpu/swaps.rs]
  delta_layer  [src/gpu/tests.rs]
    fraction  [src/gpu/tests.rs]
  stepped_one_by_one  [src/gpu/tests.rs]
    launch_blocks  [src/gpu/mod.rs]
  check_delta_columns  [src/gpu/tests.rs]
    padded  [src/gpu/tests.rs]
    heads_block  [src/gpu/tests.rs]
      padded  [src/gpu/tests.rs]
    Gpu.view_of  [src/gpu/mod.rs]
    bits_of  [src/gpu/tests.rs]
    launch_blocks  [src/gpu/mod.rs]

the_one_thread_4_bit_kernel_gives_the_dequantized_row_dots  [src/gpu/tests.rs]
  Gpu.start  [src/gpu/mod.rs]
    Swaps.new  [src/gpu/swaps.rs]
      Usage.new  [src/gpu/swaps.rs]
  check_one_thread_4_bit_kernel  [src/gpu/tests.rs]
    fraction  [src/gpu/tests.rs]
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
    check  [src/bin/bench/cpu.rs]

dflash_open_keeps_the_reserve  [src/gpu/tests.rs]
  reserve_bytes  [src/gpu/mod.rs]

the_low_reserve_keeps_600_mib  [src/gpu/tests.rs]
  reserve_bytes  [src/gpu/mod.rs]

dflash_grouped_conv_matches_the_host  [src/gpu/tests.rs]
  Gpu.start  [src/gpu/mod.rs]
    Swaps.new  [src/gpu/swaps.rs]
      Usage.new  [src/gpu/swaps.rs]
  fraction  [src/gpu/tests.rs]
  grouped_conv_by_hand  [src/gpu/tests.rs]

timer_marks_in_a_capture_time_the_work_between_them  [src/gpu/tests.rs]
  fraction  [src/gpu/tests.rs]
  bf16_bytes  [src/gpu/tests.rs]
    to_bf16  [src/formats.rs]
  bf16_folder  [src/gpu/tests.rs]
    NewTensor.new  [src/weights.rs]
    write_folder  [src/gpu/tests.rs]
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
  Gpu.open  [src/gpu/mod.rs]
    Gpu.open_with_use  [src/gpu/mod.rs]
      Gpu.open_with_dflash  [src/gpu/mod.rs]
        Gpu.open_with_options  [src/gpu/mod.rs]
          Gpu.start  [src/gpu/mod.rs]
            Swaps.new  [src/gpu/swaps.rs]
              Usage.new  [src/gpu/swaps.rs]
          Gpu.load_weights  [src/gpu/mod.rs]  (guess)
  Gpu.start_timer  [src/gpu/mod.rs]
  Gpu.begin_capture  [src/gpu/mod.rs]
    Timer.clear_plan  [src/gpu/timer.rs]
    Gpu.with_timer  [src/gpu/mod.rs]
    Gpu.mark  [src/gpu/mod.rs]
      Gpu.timer_on  [src/gpu/mod.rs]
      Gpu.is_capturing  [src/gpu/mod.rs]
      Gpu.with_timer  [src/gpu/mod.rs]
      Timer.mark  [src/gpu/timer.rs]  (guess)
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
    Gpu.launch_int8_matmul_columns  [src/gpu/mod.rs]
  Gpu.mark  [src/gpu/mod.rs]  ...
  Gpu.end_capture  [src/gpu/mod.rs]
    Gpu.take_marks  [src/gpu/mod.rs]
      Timer.take_plan  [src/gpu/timer.rs]  (guess)
  Gpu.launch_graph  [src/gpu/mod.rs]
    Gpu.launch  [src/gpu/mod.rs]
    Gpu.with_timer  [src/gpu/mod.rs]
    Timer.collect  [src/gpu/timer.rs]  (guess)
  Gpu.take_timings  [src/gpu/mod.rs]
    Timer.take  [src/gpu/timer.rs]  (guess)
  Timings.ms  [src/gpu/timer.rs]

timer_marks_outside_a_capture_record_nothing  [src/gpu/tests.rs]
  bf16_bytes  [src/gpu/tests.rs]
    to_bf16  [src/formats.rs]
  bf16_folder  [src/gpu/tests.rs]
    NewTensor.new  [src/weights.rs]
    write_folder  [src/gpu/tests.rs]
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
  Gpu.open  [src/gpu/mod.rs]
    Gpu.open_with_use  [src/gpu/mod.rs]
      Gpu.open_with_dflash  [src/gpu/mod.rs]
        Gpu.open_with_options  [src/gpu/mod.rs]
          Gpu.start  [src/gpu/mod.rs]
            Swaps.new  [src/gpu/swaps.rs]
              Usage.new  [src/gpu/swaps.rs]
          Gpu.load_weights  [src/gpu/mod.rs]  (guess)
  Gpu.start_timer  [src/gpu/mod.rs]
  Gpu.mark  [src/gpu/mod.rs]
    Gpu.timer_on  [src/gpu/mod.rs]
    Gpu.is_capturing  [src/gpu/mod.rs]
    Gpu.with_timer  [src/gpu/mod.rs]
    Timer.mark  [src/gpu/timer.rs]  (guess)
  Gpu.begin_capture  [src/gpu/mod.rs]
    Timer.clear_plan  [src/gpu/timer.rs]
    Gpu.with_timer  [src/gpu/mod.rs]
    Gpu.mark  [src/gpu/mod.rs]  ...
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
    Gpu.launch_int8_matmul_columns  [src/gpu/mod.rs]
  Gpu.end_capture  [src/gpu/mod.rs]
    Gpu.take_marks  [src/gpu/mod.rs]
      Timer.take_plan  [src/gpu/timer.rs]  (guess)

timer_off_leaves_a_graph_without_marks  [src/gpu/tests.rs]
  bf16_bytes  [src/gpu/tests.rs]
    to_bf16  [src/formats.rs]
  bf16_folder  [src/gpu/tests.rs]
    NewTensor.new  [src/weights.rs]
    write_folder  [src/gpu/tests.rs]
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
  Gpu.open  [src/gpu/mod.rs]
    Gpu.open_with_use  [src/gpu/mod.rs]
      Gpu.open_with_dflash  [src/gpu/mod.rs]
        Gpu.open_with_options  [src/gpu/mod.rs]
          Gpu.start  [src/gpu/mod.rs]
            Swaps.new  [src/gpu/swaps.rs]
              Usage.new  [src/gpu/swaps.rs]
          Gpu.load_weights  [src/gpu/mod.rs]  (guess)
  Gpu.begin_capture  [src/gpu/mod.rs]
    Timer.clear_plan  [src/gpu/timer.rs]
    Gpu.with_timer  [src/gpu/mod.rs]
    Gpu.mark  [src/gpu/mod.rs]
      Gpu.timer_on  [src/gpu/mod.rs]
      Gpu.is_capturing  [src/gpu/mod.rs]
      Gpu.with_timer  [src/gpu/mod.rs]
      Timer.mark  [src/gpu/timer.rs]  (guess)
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
    Gpu.launch_int8_matmul_columns  [src/gpu/mod.rs]
  Gpu.mark  [src/gpu/mod.rs]  ...
  Gpu.end_capture  [src/gpu/mod.rs]
    Gpu.take_marks  [src/gpu/mod.rs]
      Timer.take_plan  [src/gpu/timer.rs]  (guess)
  Gpu.launch_graph  [src/gpu/mod.rs]
    Gpu.launch  [src/gpu/mod.rs]
    Gpu.with_timer  [src/gpu/mod.rs]
    Timer.collect  [src/gpu/timer.rs]  (guess)
  Gpu.timer_on  [src/gpu/mod.rs]
  Gpu.take_timings  [src/gpu/mod.rs]
    Timer.take  [src/gpu/timer.rs]  (guess)
  Timings.ms  [src/gpu/timer.rs]

timer_host_time_adds_the_wall_time_of_its_work  [src/gpu/tests.rs]
  Gpu.start  [src/gpu/mod.rs]
    Swaps.new  [src/gpu/swaps.rs]
      Usage.new  [src/gpu/swaps.rs]
  Gpu.host_time  [src/gpu/mod.rs]
    Gpu.timer_on  [src/gpu/mod.rs]
    Gpu.with_timer  [src/gpu/mod.rs]
    Timer.add_host  [src/gpu/timer.rs]  (guess)
  Gpu.take_timings  [src/gpu/mod.rs]
    Timer.take  [src/gpu/timer.rs]  (guess)
  Gpu.start_timer  [src/gpu/mod.rs]
  Timings.ms  [src/gpu/timer.rs]

rebalancing_experts_between_vram_and_pinned_keeps_the_same_outputs  [src/gpu/tests.rs]
  layer_group  [src/gpu/tests.rs]
  group_tensors  [src/gpu/tests.rs]
  expert_folder  [src/gpu/tests.rs]
    quantize_experts  [src/gpu/tests.rs]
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
    expert_values  [src/gpu/tests.rs]
      fraction  [src/gpu/tests.rs]
    NewTensor.new  [src/weights.rs]
    write_folder  [src/gpu/tests.rs]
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
  fraction  [src/gpu/tests.rs]
  Gpu.open_with_options  [src/gpu/mod.rs]
    Gpu.start  [src/gpu/mod.rs]
      Swaps.new  [src/gpu/swaps.rs]
        Usage.new  [src/gpu/swaps.rs]
    Gpu.load_weights  [src/gpu/mod.rs]  (guess)
  Gpu.current_expert_vram_bytes  [src/gpu/mod.rs]
  Gpu.expert_work  [src/gpu/mod.rs]
    Swaps.restart_counts  [src/gpu/swaps.rs]  (guess)
  run_experts  [src/gpu/tests.rs]
    Gpu.choose_experts  [src/gpu/mod.rs]
      Gpu.pick  [src/gpu/mod.rs]
        round_columns  [src/gpu/mod.rs]
        launch_blocks  [src/gpu/mod.rs]
    Gpu.multiply_experts  [src/gpu/mod.rs]
      Gpu.expert_layer  [src/gpu/mod.rs]
      round_columns  [src/gpu/mod.rs]
      Gpu.pinned_view  [src/gpu/mod.rs]
      launch_blocks  [src/gpu/mod.rs]
    Gpu.combine_experts  [src/gpu/mod.rs]
  Gpu.rebalance_expert_vram  [src/gpu/mod.rs]
    Gpu.finish_vram_frees  [src/gpu/mod.rs]
    free_vram_bytes  [src/gpu/mod.rs]
    Timer.take  [src/gpu/timer.rs]  (guess)
    Gpu.read_homes  [src/gpu/mod.rs]
    ExpertUse.add  [src/gpu/expert_use.rs]  (guess)
    Gpu.live_table  [src/gpu/mod.rs]
      Timer.take  [src/gpu/timer.rs]  (guess)
  Gpu.expert_layer  [src/gpu/mod.rs]
  bits_of  [src/gpu/tests.rs]
  Gpu.make_room_for_kv  [src/gpu/mod.rs]
    free_vram_bytes  [src/gpu/mod.rs]
    Gpu.finish_vram_frees  [src/gpu/mod.rs]
    Gpu.current_expert_vram_bytes  [src/gpu/mod.rs]
    Gpu.rebalance_expert_vram  [src/gpu/mod.rs]  ...
  Gpu.restore_expert_vram  [src/gpu/mod.rs]
    Gpu.finish_vram_frees  [src/gpu/mod.rs]
    free_vram_bytes  [src/gpu/mod.rs]
    Gpu.current_expert_vram_bytes  [src/gpu/mod.rs]
    Gpu.rebalance_expert_vram  [src/gpu/mod.rs]  ...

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

Session.checkpoints  [src/sessions.rs]

Session.is_same  [src/sessions.rs]

default_function_type  [src/tool_calls.rs]

WeightFile.advise_random  [src/weights.rs]
  WeightFile.tensor_named  [src/weights.rs]

WeightFile.read_ahead  [src/weights.rs]
  WeightFile.page_in_memory  [src/weights.rs]
    mincore  [src/weights.rs]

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
text_of(block)  [scripts/pi-session-text.py]
main()  [scripts/pi-session-text.py]
open_model() -> Result<GpuModel, String>  [src/answer.rs]
adaptive_drafts_from_env() -> bool  [src/answer.rs]
drafts_of(text: &str) -> Result<usize, String>  [src/answer.rs]
command_of(words: &[String]) -> Result<CommandLine<'_>, String>  [src/answer.rs]
Engine.feed(&mut self, id: u32)  [src/answer.rs]
Engine.feed_round(&mut self, ids: &[u32])  [src/answer.rs]
Engine.scores(&mut self) -> Vec<f32>  [src/answer.rs]
Engine.draft_width(&self) -> usize  [src/answer.rs]
Engine.draft(&mut self, id: u32) -> Vec<u32>  [src/answer.rs]
Engine.check(&mut self, ids: &[u32]) -> &mut [f32]  [src/answer.rs]
Engine.keep(&mut self, count: usize)  [src/answer.rs]
Engine.prefill_cached(&mut self, ids: &[u32], _static_prefix_len: Option<usize>, on: &mut dyn FnMut(Progress) -> bool) -> Option<usize>  [src/answer.rs]
GpuEngine.new(model: &'a GpuModel) -> GpuEngine<'a>  [src/answer.rs]
GpuEngine.with_drafts(model: &'a GpuModel, drafts: usize) -> GpuEngine<'a>  [src/answer.rs]
GpuEngine.expert_use(&self) -> ExpertUse  [src/answer.rs]
GpuEngine.pick_homes(&self) -> PickHomes  [src/answer.rs]
GpuEngine.attention_read_bytes(&self) -> u64  [src/answer.rs]
GpuEngine.push_ring_checkpoint(&mut self, ckpt: PrefixCheckpoint)  [src/answer.rs]
GpuEngine.park_live(&mut self) -> Option<Session>  [src/answer.rs]
GpuEngine.add_session(&mut self, session: Session)  [src/answer.rs]
GpuEngine.start_from_best(&mut self, ids: &[u32], live_common: usize) -> usize  [src/answer.rs]
GpuEngine.feed_range_chunked(&mut self, ids: &[u32], start: usize, end: usize, total: usize, need_final_logits: bool, save_strided: bool, on: &mut dyn FnMut(Progress) -> bool) -> bool  [src/answer.rs]
GpuEngine.checkpoint_stream(&self) -> Result<Arc<Stream>, String>  [src/answer.rs]
GpuEngine.static_checkpoint(&self) -> Option<&Arc<PrefixCheckpoint>>  [src/answer.rs]
GpuEngine.set_static_checkpoint(&mut self, ckpt: PrefixCheckpoint)  [src/answer.rs]
GpuEngine.feed(&mut self, id: u32)  [src/answer.rs]
GpuEngine.feed_round(&mut self, ids: &[u32])  [src/answer.rs]
GpuEngine.scores(&mut self) -> Vec<f32>  [src/answer.rs]
GpuEngine.draft_width(&self) -> usize  [src/answer.rs]
GpuEngine.draft(&mut self, id: u32) -> Vec<u32>  [src/answer.rs]
GpuEngine.check(&mut self, ids: &[u32]) -> &mut [f32]  [src/answer.rs]
GpuEngine.keep(&mut self, count: usize)  [src/answer.rs]
GpuEngine.prefill_cached(&mut self, ids: &[u32], static_prefix_len: Option<usize>, on: &mut dyn FnMut(Progress) -> bool) -> Option<usize>  [src/answer.rs]
should_save_static(existing: Option<&PrefixCheckpoint>, candidate: &[u32]) -> bool  [src/answer.rs]
SampleOptions.default() -> Self  [src/answer.rs]
GeneratedCounts.add(&mut self, token: u32)  [src/answer.rs]
GeneratedCounts.apply(&self, row: &mut [f32], options: &SampleOptions)  [src/answer.rs]
Run.choose(&mut self, full: &Tokenizer, on: &mut dyn FnMut(Progress) -> bool, token: u32, fed: usize) -> Step  [src/answer.rs]
Run.choose_all(&mut self, full: &Tokenizer, on: &mut dyn FnMut(Progress) -> bool, tokens: &[u32], fed: usize) -> Step  [src/answer.rs]
answer(full: &Tokenizer, ids: &[u32], max_tokens: Option<usize>, engine: &mut impl Engine, on: &mut dyn FnMut(Progress) -> bool) -> Option<Answer>  [src/answer.rs]
answer_with(full: &Tokenizer, ids: &[u32], max_tokens: Option<usize>, static_prefix_len: Option<usize>, options: &SampleOptions, engine: &mut impl Engine, on: &mut dyn FnMut(Progress) -> bool) -> Option<(Answer, usize)>  [src/answer.rs]
earliest_stop_index(haystack: &str, stops: &[String]) -> Option<usize>  [src/answer.rs]
next_u01(rng_state: &mut u64) -> f32  [src/answer.rs]
candidate_probs(scores: &[f32], options: &SampleOptions) -> Vec<(usize, f32)>  [src/answer.rs]
accept_stochastic_drafts(drafts: &[u32], rows: impl Iterator<Item = &'a mut [f32]>, options: &SampleOptions, rng_state: &mut u64, generated: &mut GeneratedCounts) -> usize  [src/answer.rs]
select_token(scores: &[f32], options: &SampleOptions, rng_state: &mut u64) -> u32  [src/answer.rs]
send_piece(on: &mut dyn FnMut(Progress) -> bool, piece: &str) -> bool  [src/answer.rs]
leading_matches(drafts: &[u32], rows: impl Iterator<Item = &'a mut [f32]>, options: &SampleOptions, generated: &mut GeneratedCounts) -> usize  [src/answer.rs]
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
Profiled.check(&mut self, ids: &[u32]) -> &mut [f32]  [src/bin/profile.rs]
Profiled.keep(&mut self, count: usize)  [src/bin/profile.rs]
Profiled.prefill_cached(&mut self, ids: &[u32], static_prefix_len: Option<usize>, on: &mut dyn FnMut(Progress) -> bool) -> Option<usize>  [src/bin/profile.rs]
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
record_file(model: &GpuModel, tokenizers: &Tokenizers, path: &str) -> ExpertUse  [src/bin/record_expert_use.rs]
held_out_uses(model: &GpuModel) -> Vec<ExpertUse>  [src/bin/record_expert_use.rs]
report_held_out(model: &GpuModel, profile: &ExpertUse)  [src/bin/record_expert_use.rs]
parse_request(body: Value) -> Result<Parsed, String>  [src/bin/serve.rs]
parsed_of(request: ChatRequest) -> Result<Parsed, String>  [src/bin/serve.rs]
thinking_limit_of(effort: &str) -> usize  [src/bin/serve.rs]
env_default(name: &str) -> Option<f32>  [src/bin/serve.rs]
penalty_of(name: &str, value: Option<f64>, env: &str) -> Result<f32, String>  [src/bin/serve.rs]
parse_tools(raw: Option<Vec<Value>>) -> Result<Vec<ToolDef>, String>  [src/bin/serve.rs]
messages_of(requests: Vec<RequestMessage>) -> Result<Vec<ChatTurn>, String>  [src/bin/serve.rs]
message_of(message: RequestMessage) -> Result<ChatTurn, String>  [src/bin/serve.rs]
parts_of(content: Option<Content>) -> Result<Vec<String>, String>  [src/bin/serve.rs]
texts_of(parts: Vec<Part>) -> Result<Vec<String>, String>  [src/bin/serve.rs]
text_of(part: Part) -> Result<String, String>  [src/bin/serve.rs]
limit_of(max_completion_tokens: Option<Number>, max_tokens: Option<Number>) -> Result<Option<usize>, String>  [src/bin/serve.rs]
whole_limit(name: &str, number: Number) -> Result<Option<usize>, String>  [src/bin/serve.rs]
router(app: Arc<App>) -> Router  [src/bin/serve.rs]
health() -> Json<Value>  [src/bin/serve.rs]
with_safety_headers(mut response: Response) -> Response  [src/bin/serve.rs]
models() -> Json<Value>  [src/bin/serve.rs]
completions(State(app): State<Arc<App>>, Json(body): Json<Value>) -> Response  [src/bin/serve.rs]
queue_and_answer(app: &App, id: u64, request: Parsed, ids: Vec<u32>, static_prefix_len: usize, starts_in_think: bool) -> Response  [src/bin/serve.rs]
whole_answer(reply: Reply, prompt_tokens: usize, starts_in_think: bool, tools: Vec<ToolDef>, mut received: UnboundedReceiver<Event>) -> Response  [src/bin/serve.rs]
streamed_answer(reply: Reply, prompt_tokens: usize, include_usage: bool, starts_in_think: bool, tools: Vec<ToolDef>, mut received: UnboundedReceiver<Event>) -> Response  [src/bin/serve.rs]
sse_data(chunk: Value) -> SseEvent  [src/bin/serve.rs]
stream_event_delta(event: StreamEvent) -> Value  [src/bin/serve.rs]
Reply.chat_id(self) -> String  [src/bin/serve.rs]
usage_json(prompt_tokens: usize, completion_tokens: usize, cached_tokens: usize) -> Value  [src/bin/serve.rs]
completion_json(reply: Reply, prompt_tokens: usize, cached_tokens: usize, raw_text: &str, starts_in_think: bool, tools: &[ToolDef], answer: &Answer) -> Value  [src/bin/serve.rs]
chunk_json(reply: Reply, delta: Value, finish_reason: Option<&str>) -> Value  [src/bin/serve.rs]
finish_name(finish: &Finish) -> &'static str  [src/bin/serve.rs]
error_response(status: StatusCode, kind: &str, message: &str) -> Response  [src/bin/serve.rs]
refuse(id: u64, message: String) -> Response  [src/bin/serve.rs]
model_stopped() -> Response  [src/bin/serve.rs]
now_seconds() -> u64  [src/bin/serve.rs]
on_progress(job_id: u64, events: &UnboundedSender<Event>, queued: &AtomicUsize, paused: &AtomicBool, progress: Progress) -> bool  [src/bin/serve.rs]
run_job(job: Job, respond: impl FnOnce(&Job) -> Option<Answer>) -> Option<Job>  [src/bin/serve.rs]
drafts_to_check(words: &[String]) -> Result<usize, String>  [src/bin/serve.rs]
answer_job(full: &Tokenizer, engine: &mut GpuEngine<'_>, job: &Job) -> Option<Answer>  [src/bin/serve.rs]
finish_job(job: Job, answer: Answer, started: Instant)  [src/bin/serve.rs]
serve(listener: TcpListener, app: Arc<App>)  [src/bin/serve.rs]
prefix_cache_path() -> Option<std::path::PathBuf>  [src/bin/serve.rs]
session_cache_path() -> Option<std::path::PathBuf>  [src/bin/serve.rs]
load_disk_checkpoints(path: &Option<std::path::PathBuf>, label: &str, tag: &str) -> Vec<PrefixCheckpoint>  [src/bin/serve.rs]
DiskWriter.start(stream: Arc<cuda_core::Stream>, tag: String) -> DiskWriter  [src/bin/serve.rs]
DiskWriter.queue(&self, job: SaveJob)  [src/bin/serve.rs]
DiskCaches.save_prefix(&mut self, engine: &GpuEngine)  [src/bin/serve.rs]
DiskCaches.save_session(&mut self, engine: &mut GpuEngine)  [src/bin/serve.rs]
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
largest(scores: &[f32]) -> f32  [src/cpu/check.rs]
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
NgramTable.open(weights: &WeightSet, layer: usize) -> NgramTable  [src/cpu/ngram.rs]
NgramTable.row_bytes(&self, row: usize) -> (&Span, Range<usize>)  [src/cpu/ngram.rs]
NgramTable.row(&self, weights: &WeightSet, row: usize) -> Vec<f32>  [src/cpu/ngram.rs]
NgramTable.read_ahead(&self, weights: &WeightSet, row: usize)  [src/cpu/ngram.rs]
open_shard(weights: &WeightSet, name: &str) -> Option<Shard>  [src/cpu/ngram.rs]
ple(config: &Config, weights: &WeightSet, layer: usize, state: &mut PleState, x: &[f32], token: u32) -> Vec<f32>  [src/cpu/ngram.rs]
ple_name(layer: usize, part: &str) -> String  [src/cpu/ngram.rs]
shard_name(layer: usize, shard: usize) -> String  [src/cpu/ngram.rs]
ple_norm(config: &Config, weights: &WeightSet, name: &str, x: &[f32]) -> Vec<f32>  [src/cpu/ngram.rs]
ple_rows_of_round(config: &Config, weights: &WeightSet, table: &NgramTable, recent_ids: &mut Vec<u32>, tokens: &[u32]) -> Vec<f32>  [src/cpu/ngram.rs]
io_pool() -> &'static ThreadPool  [src/cpu/ngram.rs]
ngram_embeddings(config: &Config, weights: &WeightSet, layer: usize, history: &[u32]) -> Vec<f32>  [src/cpu/ngram.rs]
shifted_ids(config: &Config, history: &[u32]) -> Vec<i64>  [src/cpu/ngram.rs]
row_index(id: i64) -> usize  [src/cpu/ngram.rs]
shifted_token(history: &[u32], shift: usize, eos: u32) -> u32  [src/cpu/ngram.rs]
read_hashing(weights: &WeightSet, layer: usize) -> NgramHashing  [src/cpu/ngram.rs]
i64_values(weights: &WeightSet, name: &str) -> Vec<i64>  [src/cpu/ngram.rs]
row_ids(config: &Config, hashing: &NgramHashing, shifted: &[i64]) -> Vec<i64>  [src/cpu/ngram.rs]
mixed_hash(multipliers: &[i64], shifted: &[i64], ngram: usize) -> i64  [src/cpu/ngram.rs]
f32_at(bytes: &[u8], index: usize) -> f32  [src/cpu/ngram.rs]
gated_value(config: &Config, key_normed: &[f32], query_normed: &[f32], value: &[f32]) -> Vec<f32>  [src/cpu/ngram.rs]
signed_root(gate: f32) -> f32  [src/cpu/ngram.rs]
sign(value: f32) -> f32  [src/cpu/ngram.rs]
dilated_conv_silu(config: &Config, kernel: &[f32], history: &mut [Vec<f32>], x: &[f32]) -> Vec<f32>  [src/cpu/ngram.rs]
route(config: &Config, weights: &WeightSet, layer: usize, x: &[f32]) -> Vec<(usize, f32)>  [src/cpu/router.rs]
pick_experts(config: &Config, logits: Vec<f32>) -> Vec<(usize, f32)>  [src/cpu/router.rs]
to_bf16(value: f32) -> u16  [src/formats.rs]
from_bf16(bits: u16) -> f32  [src/formats.rs]
to_f16(value: f32) -> u16  [src/formats.rs]
from_f16(bits: u16) -> f32  [src/formats.rs]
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
Quantized.words_mut(&mut self) -> &mut DeviceBuffer<u32>  [src/gpu/dense.rs]
quantized_words(values: usize) -> usize  [src/gpu/dense.rs]
checked_quantized(what: &str, q: &Quantized, values: usize)  [src/gpu/dense.rs]
is_dense_matrix(matrix: &Matrix) -> bool  [src/gpu/dense.rs]
checked_dense(name: &str, matrix: &Matrix)  [src/gpu/dense.rs]
int8_parts(name: &str, matrix: &'a Matrix) -> (&'a DeviceBuffer<u32>, &'a DeviceBuffer<f32>)  [src/gpu/dense.rs]
Gpu.quantized(&self, values: usize) -> Quantized  [src/gpu/dense.rs]
Gpu.quantize(&self, x: &DeviceBuffer<f32>, q: &mut Quantized)  [src/gpu/dense.rs]
Gpu.is_dense(&self, name: &str) -> bool  [src/gpu/dense.rs]
Gpu.is_dense_tiles(&self, name: &str) -> bool  [src/gpu/dense.rs]
Gpu.is_dense_for(&self, name: &str, columns: usize) -> bool  [src/gpu/dense.rs]
Gpu.multiply_dense(&self, name: &str, q: &Quantized, y: &mut DeviceBuffer<f32>)  [src/gpu/dense.rs]
Gpu.multiply_dense_pair(&self, a: &str, b: &str, q: &Quantized, y_a: &mut DeviceBuffer<f32>, y_b: &mut DeviceBuffer<f32>)  [src/gpu/dense.rs]
Gpu.multiply_read(&self, name: &str, x: &DeviceBuffer<f32>, quantized: Option<&Quantized>, y: &mut DeviceBuffer<f32>)  [src/gpu/dense.rs]
Gpu.multiply_read_pair(&self, a: &str, b: &str, x: &DeviceBuffer<f32>, quantized: Option<&Quantized>, y_a: &mut DeviceBuffer<f32>, y_b: &mut DeviceBuffer<f32>)  [src/gpu/dense.rs]
Gpu.scaled_silu_quantize(&self, x: &DeviceBuffer<f32>, divisor: f32, q: &mut Quantized)  [src/gpu/dense.rs]
Gpu.swiglu_quantize(&self, gate: &DeviceBuffer<f32>, up: &DeviceBuffer<f32>, act: &mut DeviceBuffer<f32>, q: &mut Quantized)  [src/gpu/dense.rs]
Gpu.rms_norm_quantize(&self, x: &DeviceBuffer<f32>, weight: &DeviceBuffer<f32>, group: usize, eps: f32, out: &mut DeviceBuffer<f32>, q: &mut Quantized)  [src/gpu/dense.rs]
Gpu.gated_rms_norm_quantize(&self, core: &DeviceBuffer<f32>, gate: &DeviceBuffer<f32>, weight: &DeviceBuffer<f32>, eps: f32, q: &mut Quantized)  [src/gpu/dense.rs]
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
KvFormat.slab_bytes(self, width: usize, head_dim: usize) -> usize  [src/gpu/kv.rs]
KvFormat.token_bytes(self, width: usize, head_dim: usize) -> usize  [src/gpu/kv.rs]
KvSlab.dev_ptr(&self) -> u64  [src/gpu/kv.rs]
KvSlab.is_vram(&self) -> bool  [src/gpu/kv.rs]
KvSlab.byte_len(&self) -> usize  [src/gpu/kv.rs]
KvSlab.read_all(&self, stream: &Stream) -> Vec<u8>  [src/gpu/kv.rs]
KvSlab.read_all_sync(&self) -> Vec<u8>  [src/gpu/kv.rs]
KvSlab.read_bytes(&self, stream: &Stream, start: usize, len: usize) -> Vec<u8>  [src/gpu/kv.rs]
KvSlab.cow_clone(&self, stream: &Stream, context: &Arc<CudaContext>, page_idx: usize) -> Self  [src/gpu/kv.rs]
PagePair.vram_bytes(&self) -> usize  [src/gpu/kv.rs]
PagedAttentionLayer.new(stream: &Stream, width: usize) -> Self  [src/gpu/kv.rs]
PagedAttentionLayer.with_format(stream: &Stream, width: usize, head_dim: usize, format: KvFormat) -> Self  [src/gpu/kv.rs]
PagedAttentionLayer.width(&self) -> usize  [src/gpu/kv.rs]
PagedAttentionLayer.head_dim(&self) -> usize  [src/gpu/kv.rs]
PagedAttentionLayer.format(&self) -> KvFormat  [src/gpu/kv.rs]
PagedAttentionLayer.allocated_pages(&self) -> usize  [src/gpu/kv.rs]
PagedAttentionLayer.vram_pages(&self) -> usize  [src/gpu/kv.rs]
PagedAttentionLayer.host_pages(&self) -> usize  [src/gpu/kv.rs]
PagedAttentionLayer.ensure_positions(&mut self, stream: &Stream, positions: &[u32])  [src/gpu/kv.rs]
PagedAttentionLayer.install_page(&mut self, stream: &Stream, page_idx: usize, pair: Arc<PagePair>)  [src/gpu/kv.rs]
PagedAttentionLayer.clear_pages(&mut self, stream: &Stream)  [src/gpu/kv.rs]
PagedAttentionLayer.promote_host_pages(&mut self, stream: &Stream) -> usize  [src/gpu/kv.rs]
PagedAttentionLayer.snapshot_shared_up_to(&self, stream: &Stream, token_count: usize) -> Vec<Option<Arc<PagePair>>>  [src/gpu/kv.rs]
PagedAttentionLayer.restore_shared_pages(&mut self, stream: &Stream, shared: &[Option<Arc<PagePair>>])  [src/gpu/kv.rs]
PagedAttentionLayer.snapshot_bytes_up_to(&self, stream: &Stream, token_count: usize, known: &[Arc<HostPage>]) -> Vec<Arc<HostPage>>  [src/gpu/kv.rs]
PagedAttentionLayer.restore_bytes_pages(&mut self, stream: &Stream, saved: &[Arc<HostPage>])  [src/gpu/kv.rs]
PagedAttentionLayer.read_keys_at(&self, stream: &Stream, pos: usize) -> Vec<f32>  [src/gpu/kv.rs]
PagedAttentionLayer.read_values_at(&self, stream: &Stream, pos: usize) -> Vec<f32>  [src/gpu/kv.rs]
PagedAttentionLayer.read_side_at(&self, stream: &Stream, pos: usize, is_key: bool) -> Vec<f32>  [src/gpu/kv.rs]
PagedAttentionLayer.write_keys_at_host(&mut self, stream: &Stream, pos: usize, values: &[f32])  [src/gpu/kv.rs]
PagedAttentionLayer.make_writable_page(&mut self, stream: &Stream, page_idx: usize) -> &mut Arc<PagePair>  [src/gpu/kv.rs]
PagedAttentionLayer.allocate_page(&self, stream: &Stream, page_idx: usize) -> PagePair  [src/gpu/kv.rs]
PagedAttentionLayer.write_ptr_entry(&mut self, stream: &Stream, page_idx: usize, k_ptr: u64, v_ptr: u64)  [src/gpu/kv.rs]
PagedAttentionLayer.sync_ptr_tables(&mut self, stream: &Stream)  [src/gpu/kv.rs]
free_vram_bytes() -> Option<usize>  [src/gpu/kv.rs]
write_slab_bytes(stream: &Stream, slab: &mut KvSlab, offset: usize, data: &[u8])  [src/gpu/kv.rs]
DflashCache.new(stream: &Stream, width: usize) -> Self  [src/gpu/kv.rs]
box_output(hidden: usize) -> usize  [src/gpu/mod.rs]
box_words(hidden: usize) -> usize  [src/gpu/mod.rs]
Placement.vram_experts(&self) -> usize  [src/gpu/mod.rs]
Placement.pinned_experts(&self) -> usize  [src/gpu/mod.rs]
attn_splits(columns: usize) -> usize  [src/gpu/mod.rs]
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
put_quantized(q: &mut DisjointSlice<u32>, words: usize, word: usize, quad: [f32; FLOATS_PER_QUAD], scale: f32)  [src/gpu/mod.rs]
code_byte(value: f32, scale: f32) -> u32  [src/gpu/mod.rs]
pack_word(quad: [f32; FLOATS_PER_QUAD], scale: f32) -> u32  [src/gpu/mod.rs]
quantize_block_amax(quad: [f32; FLOATS_PER_QUAD]) -> f32  [src/gpu/mod.rs]
quantize_activation(x: &[f32], mut q: DisjointSlice<u32>)  [src/gpu/mod.rs]
scaled_silu_quantize(x: &[f32], divisor: f32, mut q: DisjointSlice<u32>)  [src/gpu/mod.rs]
swiglu_quantize(gate: &[f32], up: &[f32], mut out: DisjointSlice<f32>, mut q: DisjointSlice<u32>)  [src/gpu/mod.rs]
rms_norm_groups_quantize(x: &[f32], weight: &[f32], group: u32, eps: f32, mut out: DisjointSlice<f32>, mut q: DisjointSlice<u32>)  [src/gpu/mod.rs]
gated_rms_norm_quantize(core: &[f32], gate: &[f32], weight: &[f32], eps: f32, mut q: DisjointSlice<u32>)  [src/gpu/mod.rs]
dense_dot(weight: [u32; WORDS_PER_VECTOR], code: [u32; WORDS_PER_VECTOR]) -> i32  [src/gpu/mod.rs]
dense_column_sums(weights: &[U32x4], codes: &[U32x4], scales: &[u32], cols: usize, columns: usize, lane: usize) -> [f32; ROUND_WIDTH]  [src/gpu/mod.rs]
parity_sum(value: f32) -> f32  [src/gpu/mod.rs]
dense_row_totals(row_weights: &[U32x4], codes: &[U32x4], scales: &[u32], cols: usize, columns: usize, lane: usize) -> [f32; ROUND_WIDTH]  [src/gpu/mod.rs]
write_dense_totals(totals: [f32; ROUND_WIDTH], columns: usize, row: usize, rows: usize, row_scale: f32, y: &mut DisjointSlice<f32>)  [src/gpu/mod.rs]
dense_matmul(w: &[u32], row_scales: &[f32], q: &[u32], mut y: DisjointSlice<f32>)  [src/gpu/mod.rs]
dense_matmul_pair(w_a: &[u32], scales_a: &[f32], w_b: &[u32], scales_b: &[f32], q: &[u32], mut y_a: DisjointSlice<f32>, mut y_b: DisjointSlice<f32>)  [src/gpu/mod.rs]
dense_matmul_pair_by_column(w_a: &[u32], scales_a: &[f32], w_b: &[u32], scales_b: &[f32], q: &[u32], mut y_a: DisjointSlice<f32>, mut y_b: DisjointSlice<f32>)  [src/gpu/mod.rs]
dense_matmul_split_tiles(w: &[u32], row_scales: &[f32], q: &[u32], mut y: DisjointSlice<f32>)  [src/gpu/mod.rs]
dense_matmul_pair_split_tiles(w_a: &[u32], scales_a: &[f32], w_b: &[u32], scales_b: &[f32], q: &[u32], mut y_a: DisjointSlice<f32>, mut y_b: DisjointSlice<f32>)  [src/gpu/mod.rs]
int8_matmul_columns(w: &[u32], row_scales: &[f32], x: &[f32], cols: u32, columns: u32, mut y: DisjointSlice<f32>)  [src/gpu/mod.rs]
int8_stride_sums(row_vectors: &[U32x4], quads: &[F32x4], columns: usize, first: usize, step: usize) -> [f32; ROUND_WIDTH]  [src/gpu/mod.rs]
add_word(sum: f32, word: u32, x_values: [f32; FLOATS_PER_QUAD]) -> f32  [src/gpu/mod.rs]
reduce_columns(sums: [f32; N], columns: usize) -> [f32; N]  [src/gpu/mod.rs]
reduce_half_columns(sums: [f32; N], columns: usize) -> [f32; N]  [src/gpu/mod.rs]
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
staged_or_home(home: u32, vram_records: &'a [u32], pinned_records: &'a [u32], staged_records: &'a [u32]) -> &'a [u32]  [src/gpu/mod.rs]
expert_slot(home: u32) -> usize  [src/gpu/mod.rs]
pack_halves(x: &[f32], mut halves: DisjointSlice<u32>)  [src/gpu/mod.rs]
half_fragment(halves: &[u32], start: Option<usize>, at: usize) -> [u32; 2]  [src/gpu/mod.rs]
put_half(halves: &mut DisjointSlice<u32>, index: usize, value: f32)  [src/gpu/mod.rs]
picked_ranks(plan: &[u32], distinct_expert: usize) -> [u32; ROUND_WIDTH]  [src/gpu/mod.rs]
experts_gate_up(vram_records: &[u32], pinned_records: &[u32], x: &[f32], plan: &[u32], factors: &[f32], record_bytes: u32, mut act: DisjointSlice<f32>)  [src/gpu/mod.rs]
experts_down(vram_records: &[u32], pinned_records: &[u32], act: &[f32], plan: &[u32], factors: &[f32], record_bytes: u32, mut out: DisjointSlice<f32>)  [src/gpu/mod.rs]
half_products(a: u32, b: u32) -> u32  [src/gpu/mod.rs]
fp8_halves(byte: u8) -> u32  [src/gpu/mod.rs]
fp4_halves(codes: u32) -> u32  [src/gpu/mod.rs]
tile_run(records: &[u32], matrix: TileMatrix, row: usize, group: usize, quad: usize) -> TileRun  [src/gpu/mod.rs]
run_pair(run: TileRun, byte: usize) -> u32  [src/gpu/mod.rs]
k16_product(lo: TileRun, hi: TileRun, byte: usize, b: [u32; 2]) -> [f32; 4]  [src/gpu/mod.rs]
group_sums(lo: TileRun, hi: TileRun, b: [[u32; 2]; 4]) -> [f32; 4]  [src/gpu/mod.rs]
add_group(total: [f32; 4], group: [f32; 4]) -> [f32; 4]  [src/gpu/mod.rs]
activation_fragment(x: &[F32x4], start: Option<usize>, at: usize) -> [u32; 2]  [src/gpu/mod.rs]
group_fragments(x: &[F32x4], start: Option<usize>, first: usize) -> [[u32; 2]; 4]  [src/gpu/mod.rs]
gated(gate: f32, up: f32, scale: f32) -> f32  [src/gpu/mod.rs]
store_element(target: &mut DisjointSlice<f32>, plan: &[u32], distinct_expert: usize, column: usize, row: usize, width: usize, value: f32)  [src/gpu/mod.rs]
is_fetched(home: u32) -> bool  [src/gpu/mod.rs]
fetch_records(pinned_records: &[u32], plan: &[u32], record_bytes: usize, vram_records: &mut DisjointSlice<u32>)  [src/gpu/mod.rs]
gate_up_tile(records: &[u32], x: &[f32], plan: &[u32], factors: &[f32], place: [usize; 2], parts: *mut [f32; 8], act: &mut DisjointSlice<f32>)  [src/gpu/mod.rs]
fetch_and_gate_up_tiles(pinned_records: &[u32], x: &[f32], plan: &[u32], factors: &[f32], record_bytes: u32, mut vram_records: DisjointSlice<u32>, mut act: DisjointSlice<f32>)  [src/gpu/mod.rs]
gate_up_fetched_tiles(vram_records: &[u32], pinned_records: &[u32], x: &[f32], plan: &[u32], factors: &[f32], record_bytes: u32, mut act: DisjointSlice<f32>)  [src/gpu/mod.rs]
experts_down_tiles(vram_records: &[u32], pinned_records: &[u32], act: &[f32], plan: &[u32], factors: &[f32], record_bytes: u32, mut out: DisjointSlice<f32>)  [src/gpu/mod.rs]
rank_in_column(logits: &[f32], experts: usize, column: usize, t: usize) -> u32  [src/gpu/mod.rs]
flags_below(flags: *const u32, end: usize) -> u32  [src/gpu/mod.rs]
pick_experts(logits: &[f32], gate_up_scales: &[f32], down_scales: &[f32], keeps_fetched: u32, mut homes: DisjointSlice<u32>, mut live: DisjointSlice<u32>, mut plan: DisjointSlice<u32>, mut factors: DisjointSlice<f32>, mut counts: DisjointSlice<u32>)  [src/gpu/mod.rs]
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
hyper_mix_sum(up: &[f32], normed: &[f32], hc_count: f32, columns: u32, mut mixed: DisjointSlice<f32>, mut q: DisjointSlice<u32>)  [src/gpu/mod.rs]
hyper_inject(x: &[f32], block: &[f32], logits: &[f32], hc_count: f32, columns: u32, mut out: DisjointSlice<f32>)  [src/gpu/mod.rs]
hyper_inject_norm(x: &[f32], block: &[f32], logits: &[f32], norm_weight: &[f32], eps: f32, mut out: DisjointSlice<f32>, mut normed: DisjointSlice<f32>, mut q: DisjointSlice<u32>)  [src/gpu/mod.rs]
add(a: &[f32], b: &[f32], mut out: DisjointSlice<f32>)  [src/gpu/mod.rs]
ple_gated_value(key_normed: &[f32], query_normed: &[f32], value: &[f32], columns: u32, mut out: DisjointSlice<f32>)  [src/gpu/mod.rs]
conv_silu(x: &[f32], taps: &[f32], kernel_size: u32, dilation: u32, history: &[f32], mut out: DisjointSlice<f32>)  [src/gpu/mod.rs]
shift_history(x: &[f32], history: &[f32], mut next: DisjointSlice<f32>)  [src/gpu/mod.rs]
softplus(x: f32) -> f32  [src/gpu/mod.rs]
delta_net_step(mixed: &[f32], b: &[f32], a: &[f32], a_log: &[f32], dt_bias: &[f32], mut memory: DisjointSlice<f32>, mut core: DisjointSlice<f32>)  [src/gpu/mod.rs]
conv_silu_columns(x: &[f32], taps: &[f32], kernel_size: u32, dilation: u32, history: &[f32], columns: u32, mut conv: DisjointSlice<f32>)  [src/gpu/mod.rs]
history_commit(x: &[f32], past: u32, channels: u32, count: u32, layers: u32, mut history: DisjointSlice<f32>)  [src/gpu/mod.rs]
delta_unit_heads(shape: &[u32], columns: u32, mut conv: DisjointSlice<f32>)  [src/gpu/mod.rs]
delta_net_columns(conv: &[f32], heads: &[f32], shape: &[u32], columns: u32, mode: u32, mut memory: DisjointSlice<f32>, mut core: DisjointSlice<f32>)  [src/gpu/mod.rs]
gated_rms_norm(core: &[f32], gate: &[f32], weight: &[f32], eps: f32, mut out: DisjointSlice<f32>)  [src/gpu/mod.rs]
split_query_gate(query_gate: &[f32], head_dim: u32, mut query: DisjointSlice<f32>, mut gate: DisjointSlice<f32>)  [src/gpu/mod.rs]
rotary(values: &[f32], inv_freq: &[f32], position: &[u32], head_dim: u32, mut out: DisjointSlice<f32>)  [src/gpu/mod.rs]
split_query_gate_rms_norm(query_gate: &[f32], weight: &[f32], eps: f32, mut query_normed: DisjointSlice<f32>, mut gate: DisjointSlice<f32>)  [src/gpu/mod.rs]
rotary_qk_columns(q_in: &[f32], k_in: &[f32], inv_freq: &[f32], positions: &[u32], head_dim: u32, mut q_out: DisjointSlice<f32>, mut k_out: DisjointSlice<f32>)  [src/gpu/mod.rs]
rotary_columns(values: &[f32], inv_freq: &[f32], positions: &[u32], head_dim: u32, mut out: DisjointSlice<f32>)  [src/gpu/mod.rs]
kv_append(src: &[f32], position: &[u32], mut cache: DisjointSlice<f32>)  [src/gpu/mod.rs]
kv_append_columns(src: &[f32], positions: &[u32], mut cache: DisjointSlice<f32>)  [src/gpu/mod.rs]
fill_score_tile(query_head: *const f32, scores: *mut f32, keys: &[f32], layout: [usize; 4], tile: [usize; 2], scale: f32)  [src/gpu/mod.rs]
attend_over_cache(query_head: *const f32, scores: *mut f32, keys: &[f32], values: &[f32], layout: [usize; 4], positions: usize) -> f32  [src/gpu/mod.rs]
attend(query: &[f32], keys: &[f32], values: &[f32], head_dim: u32, kv_width: u32, position: &[u32], mut out: DisjointSlice<f32>)  [src/gpu/mod.rs]
attend_columns(query: &[f32], keys: &[f32], values: &[f32], head_dim: u32, kv_width: u32, positions: &[u32], mut out: DisjointSlice<f32>)  [src/gpu/mod.rs]
pick_chunk_experts(router: &[f32], experts: u32, mut picks: DisjointSlice<u32>, mut weights: DisjointSlice<f32>)  [src/gpu/mod.rs]
rank_of(picks: &[u32], token: usize, expert: u32) -> usize  [src/gpu/mod.rs]
group_chunk_picks(picks: &[u32], gate_up_scales: &[f32], down_scales: &[f32], homes: &[u32], columns: u32, mut header: DisjointSlice<u32>, mut batch_tasks: DisjointSlice<u32>, mut slot_tokens: DisjointSlice<u32>, mut token_slots: DisjointSlice<u32>)  [src/gpu/mod.rs]
experts_gate_up_chunk(vram_records: &[u32], pinned_records: &[u32], x: &[f32], header: &[u32], batch_tasks: &[u32], slot_tokens: &[u32], record_bytes: u32, inner: u32, hidden: u32, mut act: DisjointSlice<f32>)  [src/gpu/mod.rs]
experts_down_chunk(vram_records: &[u32], pinned_records: &[u32], act: &[f32], header: &[u32], batch_tasks: &[u32], record_bytes: u32, inner: u32, hidden: u32, mut out: DisjointSlice<f32>)  [src/gpu/mod.rs]
tile_a(lo: TileRun, hi: TileRun, byte: usize) -> [u32; 4]  [src/gpu/mod.rs]
experts_gate_up_chunk_tiles(vram_records: &[u32], pinned_records: &[u32], staged_records: &[u32], x: &[u32], header: &[u32], batch_tasks: &[u32], slot_tokens: &[u32], record_bytes: u32, inner: u32, hidden: u32, mut act: DisjointSlice<u32>)  [src/gpu/mod.rs]
experts_down_chunk_tiles(vram_records: &[u32], pinned_records: &[u32], staged_records: &[u32], act: &[u32], header: &[u32], batch_tasks: &[u32], record_bytes: u32, inner: u32, hidden: u32, mut out: DisjointSlice<f32>)  [src/gpu/mod.rs]
moe_combine_chunk(expert_out: &[f32], token_slots: &[u32], token_weights: &[f32], shared: &[f32], gate_logit: &[f32], mut block: DisjointSlice<f32>)  [src/gpu/mod.rs]
kv_append_paged(src: &[f32], position: &[u32], ptrs: &[u64])  [src/gpu/mod.rs]
kv_append_paged_columns(src: &[f32], positions: &[u32], ptrs: &[u64])  [src/gpu/mod.rs]
fill_score_tile_paged(query_head: *const f32, scores: *mut f32, key_ptrs: &[u64], layout: [usize; 4], tile: [usize; 2], scale: f32)  [src/gpu/mod.rs]
attend_over_paged_cache_scalar(query_head: *const f32, scores: *mut f32, key_ptrs: &[u64], value_ptrs: &[u64], layout: [usize; 4], positions: usize, scale: f32) -> f32  [src/gpu/mod.rs]
attend_over_paged_cache(query_head: *const f32, scores: *mut f32, key_ptrs: &[u64], value_ptrs: &[u64], layout: [usize; 4], positions: usize) -> f32  [src/gpu/mod.rs]
attend_paged(query: &[f32], key_ptrs: &[u64], value_ptrs: &[u64], head_dim: u32, kv_width: u32, position: &[u32], mut out: DisjointSlice<f32>)  [src/gpu/mod.rs]
attend_paged_columns(query: &[f32], key_ptrs: &[u64], value_ptrs: &[u64], head_dim: u32, kv_width: u32, positions: &[u32], mut out: DisjointSlice<f32>)  [src/gpu/mod.rs]
attend_paged_gqa_prefill_split(query: &[f32], key_ptrs: &[u64], value_ptrs: &[u64], kv_width: u32, positions: &[u32], splits: u32, mut split_work: DisjointSlice<f32>)  [src/gpu/mod.rs]
prefill_q_pair(query: &[f32], layout: [usize; 6], row: usize, d: usize, scale: f32) -> u32  [src/gpu/mod.rs]
prefill_q_frag(query: &[f32], layout: [usize; 6], row0: usize, row1: usize, d_k: usize, quad: usize, scale: f32) -> [u32; 4]  [src/gpu/mod.rs]
prefill_pv_step(mut acc: [f32; 4], a: [u32; 4], kv_sh: *const u32, coords: [usize; 3], r_scales: [f32; 2], has_v: bool) -> [f32; 4]  [src/gpu/mod.rs]
attend_paged_gqa_split(query: &[f32], key_ptrs: &[u64], value_ptrs: &[u64], kv_width: u32, positions: &[u32], splits: u32, mut split_work: DisjointSlice<f32>)  [src/gpu/mod.rs]
joined_splits(split_work: &[f32], stride: usize, splits: usize, dim: usize) -> f32  [src/gpu/mod.rs]
attend_paged_gqa_reduce(split_work: &[f32], positions: &[u32], splits: u32, mut out: DisjointSlice<f32>)  [src/gpu/mod.rs]
kv_append_paged_fp8_columns(k_src: &[f32], v_src: &[f32], positions: &[u32], key_ptrs: &[u64], value_ptrs: &[u64], head_dim: u32)  [src/gpu/mod.rs]
issue_kv8_tile_async(kv_sh: *mut u32, stage: usize, base: u64, layout: [usize; 4], within: usize)  [src/gpu/mod.rs]
fp8_value_frag(kv_sh: *const u32, dim: usize, quad: usize) -> [u32; 2]  [src/gpu/mod.rs]
scaled_frag(acc: [f32; 4], scales: [f32; 2]) -> [f32; 4]  [src/gpu/mod.rs]
attend_paged_gqa_prefill_split_fp8(query: &[f32], key_ptrs: &[u64], value_ptrs: &[u64], kv_width: u32, positions: &[u32], splits: u32, mut split_work: DisjointSlice<f32>)  [src/gpu/mod.rs]
kv_append_ring(src: &[f32], position: &[u32], mut cache: DisjointSlice<f32>)  [src/gpu/mod.rs]
kv_append_ring_columns(src: &[f32], positions: &[u32], mut cache: DisjointSlice<f32>)  [src/gpu/mod.rs]
warp_sum(value: f32) -> f32  [src/gpu/mod.rs]
attend_ring_split(query: &[f32], keys: &[f32], values: &[f32], head_dim: u32, kv_width: u32, positions: &[u32], mut split_work: DisjointSlice<f32>)  [src/gpu/mod.rs]
join_ring_splits(split_work: &[f32], head_dim: u32, mut out: DisjointSlice<f32>)  [src/gpu/mod.rs]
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
Gpu.upload_vram_from_pinned(&self, group: &ExpertGroup, records: &PinnedHostBuffer<u8>, numbers: &[usize]) -> Result<Option<DeviceBuffer<u32>>, String>  [src/gpu/mod.rs]
Gpu.pin_records(&self, group: &ExpertGroup, numbers: &[usize], spare_slots: usize) -> Result<Option<PinnedHostBuffer<u8>>, String>  [src/gpu/mod.rs]
Gpu.insert_layer(&mut self, group: ExpertGroup, in_vram: &[bool], vram: Option<DeviceBuffer<u32>>, pinned: Option<PinnedHostBuffer<u8>>, spare_slots: usize)  [src/gpu/mod.rs]
Gpu.live_table(&self, group: &str, vram_numbers: &[usize]) -> DeviceBuffer<u32>  [src/gpu/mod.rs]
Gpu.read_homes(&self, layer: &ExpertLayer) -> Vec<u32>  [src/gpu/mod.rs]
Gpu.note_homes_moved(&self)  [src/gpu/mod.rs]
Gpu.take_homes_moved(&self) -> bool  [src/gpu/mod.rs]
Gpu.placement(&self) -> &Placement  [src/gpu/mod.rs]
Gpu.current_expert_vram_bytes(&self) -> usize  [src/gpu/mod.rs]
Gpu.rebalance_expert_vram(&self, budget_bytes: usize) -> usize  [src/gpu/mod.rs]
Gpu.finish_vram_frees(&self)  [src/gpu/mod.rs]
Gpu.expert_vram_generation(&self) -> u64  [src/gpu/mod.rs]
Gpu.make_room_for_kv(&self, needed_bytes: usize)  [src/gpu/mod.rs]
Gpu.restore_expert_vram(&self)  [src/gpu/mod.rs]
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
Gpu.launch_int8_matmul_columns(&self, matrix: &Matrix, x: &DeviceBuffer<f32>, y: &mut DeviceBuffer<f32>)  [src/gpu/mod.rs]
Gpu.launch_int8_pair(&self, a: &Matrix, b: &Matrix, x: &DeviceBuffer<f32>, y_a: &mut DeviceBuffer<f32>, y_b: &mut DeviceBuffer<f32>)  [src/gpu/mod.rs]
Gpu.matvec_bf16(&self, bytes: &[u8], rows: usize, cols: usize, x: &[f32]) -> Vec<f32>  [src/gpu/mod.rs]
Gpu.multiply_bf16_expert(&self, bytes: &[u8], rows: usize, cols: usize, x: &DeviceBuffer<f32>, y: &mut DeviceBuffer<f32>)  [src/gpu/mod.rs]
Gpu.expert_work(&self, inner: usize, hidden: usize) -> Result<ExpertWork, String>  [src/gpu/mod.rs]
Gpu.expert_layer(&self, group: &str) -> Ref<'_, ExpertLayer>  [src/gpu/mod.rs]
Gpu.choose_experts(&self, group: &str, router: &DeviceBuffer<f32>, keeps_fetched: bool, work: &mut ExpertWork)  [src/gpu/mod.rs]
Gpu.pick(&self, group: &str, router: &DeviceBuffer<f32>, keeps_fetched: bool, plan: &mut DeviceBuffer<u32>, factors: &mut DeviceBuffer<f32>, counts: &mut HashMap<String, DeviceBuffer<u32>>)  [src/gpu/mod.rs]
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
Gpu.expert_chunk_work(&self, inner: usize, hidden: usize) -> Result<ExpertChunkWork, String>  [src/gpu/mod.rs]
Gpu.choose_experts_chunk(&self, group: &str, router: &DeviceBuffer<f32>, columns: usize, work: &mut ExpertChunkWork)  [src/gpu/mod.rs]
Gpu.multiply_experts_chunk(&self, group: &str, x: &DeviceBuffer<f32>, work: &mut ExpertChunkWork)  [src/gpu/mod.rs]
Gpu.multiply_experts_chunk_tiles(&self, group: &str, x: &DeviceBuffer<f32>, work: &mut ExpertChunkWork)  [src/gpu/mod.rs]
Gpu.words_of(&self, buffer: &DeviceBuffer<f32>, first: usize, len: usize) -> DeviceBuffer<u32>  [src/gpu/mod.rs]
Gpu.combine_experts_chunk(&self, work: &ExpertChunkWork, shared: &DeviceBuffer<f32>, gate_logit: &DeviceBuffer<f32>, block: &mut DeviceBuffer<f32>)  [src/gpu/mod.rs]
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
homes_of_pinned_all(in_vram: &[bool]) -> Vec<u32>  [src/gpu/mod.rs]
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
PrefixCheckpoint.has_kv(&self) -> bool  [src/gpu/model.rs]
PrefixCheckpoint.bytes(&self) -> usize  [src/gpu/model.rs]
PrefixCheckpoint.kv_bytes(&self) -> usize  [src/gpu/model.rs]
PrefixCheckpoint.dummy_for_test(tokens: Vec<u32>, kv_bytes: usize) -> Self  [src/gpu/model.rs]
PrefixCheckpoint.write_to(&self, mut w: &mut impl std::io::Write, tag: &str, stream: &Stream) -> Result<(), String>  [src/gpu/model.rs]
PrefixCheckpoint.read_from(mut r: &mut impl std::io::Read, expected_tag: &str) -> Result<Self, String>  [src/gpu/model.rs]
save_checkpoints(path: &std::path::Path, checkpoints: &[Arc<PrefixCheckpoint>], tag: &str, stream: &Stream) -> Result<(), String>  [src/gpu/model.rs]
load_checkpoints(path: &std::path::Path, expected_tag: &str) -> Result<Vec<PrefixCheckpoint>, String>  [src/gpu/model.rs]
write_usize(w: &mut impl std::io::Write, v: usize) -> Result<(), String>  [src/gpu/model.rs]
read_usize(r: &mut impl std::io::Read) -> Result<usize, String>  [src/gpu/model.rs]
write_str(w: &mut impl std::io::Write, s: &str) -> Result<(), String>  [src/gpu/model.rs]
read_str(r: &mut impl std::io::Read) -> Result<String, String>  [src/gpu/model.rs]
write_u8_slice(w: &mut impl std::io::Write, s: &[u8]) -> Result<(), String>  [src/gpu/model.rs]
read_u8_vec(r: &mut impl std::io::Read) -> Result<Vec<u8>, String>  [src/gpu/model.rs]
write_u32_slice(w: &mut impl std::io::Write, s: &[u32]) -> Result<(), String>  [src/gpu/model.rs]
read_u32_vec(r: &mut impl std::io::Read) -> Result<Vec<u32>, String>  [src/gpu/model.rs]
write_f32_slice(w: &mut impl std::io::Write, s: &[f32]) -> Result<(), String>  [src/gpu/model.rs]
read_f32_vec(r: &mut impl std::io::Read) -> Result<Vec<f32>, String>  [src/gpu/model.rs]
GpuModel.open(dir: &str) -> Result<GpuModel, String>  [src/gpu/model.rs]
GpuModel.open_with_budget(dir: &str, budget: Option<usize>) -> Result<GpuModel, String>  [src/gpu/model.rs]
GpuModel.open_with_dflash(dir: &str, budget: Option<usize>, dflash_dir: Option<&str>) -> Result<GpuModel, String>  [src/gpu/model.rs]
GpuModel.new_state(&self) -> GpuState  [src/gpu/model.rs]
GpuModel.fed_tokens(&self, state: &'a GpuState) -> &'a [u32]  [src/gpu/model.rs]
GpuModel.reset_state(&self, state: &mut GpuState)  [src/gpu/model.rs]
GpuModel.checkpoint_stream(&self) -> Result<Arc<Stream>, String>  [src/gpu/model.rs]
GpuModel.cache_tag(&self) -> String  [src/gpu/model.rs]
GpuModel.checkpoint(&self, state: &GpuState, save_kv: bool) -> PrefixCheckpoint  [src/gpu/model.rs]
GpuModel.parked_checkpoint(&self, state: &GpuState, known: Option<&PrefixCheckpoint>) -> PrefixCheckpoint  [src/gpu/model.rs]
GpuModel.restore_checkpoint(&self, state: &mut GpuState, ckpt: &PrefixCheckpoint, kv: Option<&PrefixCheckpoint>)  [src/gpu/model.rs]
GpuModel.release_chunk_and_promote(&self, state: &mut GpuState) -> usize  [src/gpu/model.rs]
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
GpuModel.attention_layers(&self) -> HashMap<usize, PagedAttentionLayer>  [src/gpu/model.rs]
GpuModel.dflash_layers(&self) -> Vec<DflashCache>  [src/gpu/model.rs]
GpuModel.layer_kind(&self, layer: usize) -> LayerKind  [src/gpu/model.rs]
GpuModel.kv_format(&self) -> KvFormat  [src/gpu/model.rs]
GpuModel.kv_bytes_for_tokens(&self, tokens: usize) -> usize  [src/gpu/model.rs]
GpuModel.sync_graph_generation(&self, state: &mut GpuState)  [src/gpu/model.rs]
GpuModel.restage_moved_experts(&self, state: &mut GpuState)  [src/gpu/model.rs]
GpuModel.attention_layer(&self, width: usize) -> PagedAttentionLayer  [src/gpu/model.rs]
GpuModel.ensure_kv_pages(&self, kept: &mut Kept, count: usize)  [src/gpu/model.rs]
GpuModel.attention_scratch(&self, columns: usize) -> AttentionScratch  [src/gpu/model.rs]
GpuModel.ple_scratch(&self, layer: usize, columns: usize, saves: bool) -> PleScratch  [src/gpu/model.rs]
GpuModel.tensor(&self, name: &str) -> &Tensor  [src/gpu/model.rs]
GpuModel.zeroed(&self, len: usize) -> DeviceBuffer<f32>  [src/gpu/model.rs]
GpuModel.lent_buffer(&self, len: usize) -> Option<DeviceBuffer<f32>>  [src/gpu/model.rs]
GpuModel.new_batch_round(&self, work: &ExpertChunkWork, columns: usize) -> Round  [src/gpu/model.rs]
GpuModel.column(&self, buffer: &DeviceBuffer<T>, index: usize, columns: usize) -> DeviceBuffer<T>  [src/gpu/model.rs]
GpuModel.ple(&self, layer: usize, state: &mut PleState, scratch: &mut PleScratch, columns: usize, x: &DeviceBuffer<f32>, out: &mut DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.ple_gated(&self, layer: usize, x: &DeviceBuffer<f32>, scratch: &mut PleScratch, columns: usize)  [src/gpu/model.rs]
GpuModel.ple_conv(&self, layer: usize, state: &mut PleState, scratch: &mut PleScratch, columns: usize)  [src/gpu/model.rs]
GpuModel.ple_conv_at_once(&self, taps: &DeviceBuffer<f32>, state: &mut PleState, scratch: &mut PleScratch, columns: usize)  [src/gpu/model.rs]
GpuModel.rms_norm(&self, x: &DeviceBuffer<f32>, weight: &str, group: usize, out: &mut DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.rms_norm_with(&self, x: &DeviceBuffer<f32>, weight: &DeviceBuffer<f32>, group: usize, out: &mut DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.add(&self, a: &DeviceBuffer<f32>, b: &DeviceBuffer<f32>, out: &mut DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.hyper_mix(&self, mix: &mut Mix, columns: usize, layer: usize, name: &str, x: &DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.final_mix(&self, state: &mut GpuState)  [src/gpu/model.rs]
GpuModel.scores(&self, state: &mut GpuState) -> Vec<f32>  [src/gpu/model.rs]
GpuModel.lm_head(&self, mix: &Mix, logits: &mut DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.mix(&self, mix: &mut Mix, columns: usize, prefix: &str, x: &DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.read_normed(&self, mix: &mut Mix, prefix: &str, x: &DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.finish_mix(&self, mix: &mut Mix, columns: usize, prefix: &str)  [src/gpu/model.rs]
GpuModel.when_dense(&self, quantized: &'a Quantized) -> Option<&'a Quantized>  [src/gpu/model.rs]
GpuModel.inject(&self, x: &DeviceBuffer<f32>, block: &DeviceBuffer<f32>, logits: &DeviceBuffer<f32>, columns: usize, out: &mut DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.run_layer(&self, kept: &mut Kept, round: &mut Round, layer: usize)  [src/gpu/model.rs]
GpuModel.inject_norm(&self, mix: &mut Mix, x: &DeviceBuffer<f32>, block: &DeviceBuffer<f32>, out: &mut DeviceBuffer<f32>, norm: &str)  [src/gpu/model.rs]
GpuModel.next_read_norm(&self, layer: usize, check: Option<&Check>) -> Option<String>  [src/gpu/model.rs]
GpuModel.save_tap(&self, dflash: &mut Option<DflashRound>, layer: usize, columns: usize, mixed: &DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.block_output(&self, layer: usize, kept: &mut Kept, delta: &'a mut DeltaNetScratch, attention: &'a mut AttentionScratch, columns: usize, x: &DeviceBuffer<f32>, quantized: Option<&Quantized>) -> &'a DeviceBuffer<f32>  [src/gpu/model.rs]
GpuModel.delta_net(&self, layer: usize, state: &mut DeltaNetLayer, delta: &mut DeltaNetScratch, columns: usize, x: &DeviceBuffer<f32>, quantized: Option<&Quantized>)  [src/gpu/model.rs]
GpuModel.delta_net_pooled(&self, layer: usize, state: &mut DeltaNetLayer, pool: &DeltaPool, delta: &mut DeltaNetScratch, columns: usize, x: &DeviceBuffer<f32>, quantized: Option<&Quantized>)  [src/gpu/model.rs]
GpuModel.delta_logs(&self, pool: &DeltaPool, delta: &DeltaNetScratch, index: usize, columns: usize) -> DeltaLogs  [src/gpu/model.rs]
GpuModel.delta_conv_pooled(&self, layer: usize, state: &mut DeltaNetLayer, pool: &DeltaPool, logs: &mut DeltaLogs, delta: &DeltaNetScratch, columns: usize)  [src/gpu/model.rs]
GpuModel.delta_step_pooled(&self, state: &mut DeltaNetLayer, pool: &DeltaPool, logs: &DeltaLogs, delta: &mut DeltaNetScratch, columns: usize)  [src/gpu/model.rs]
GpuModel.delta_conv(&self, layer: usize, state: &mut DeltaNetLayer, delta: &mut DeltaNetScratch, columns: usize)  [src/gpu/model.rs]
GpuModel.delta_step(&self, layer: usize, state: &mut DeltaNetLayer, delta: &mut DeltaNetScratch, columns: usize)  [src/gpu/model.rs]
GpuModel.delta_gated_norm(&self, layer: usize, delta: &mut DeltaNetScratch)  [src/gpu/model.rs]
GpuModel.attention(&self, layer: usize, cache: &mut PagedAttentionLayer, scratch: &mut AttentionScratch, columns: usize, x: &DeviceBuffer<f32>, quantized: Option<&Quantized>)  [src/gpu/model.rs]
GpuModel.attention_column(&self, cache: &mut PagedAttentionLayer, scratch: &mut AttentionScratch, index: usize, columns: usize)  [src/gpu/model.rs]
GpuModel.attention_columns(&self, cache: &mut PagedAttentionLayer, scratch: &mut AttentionScratch)  [src/gpu/model.rs]
GpuModel.split_query_gate_rms_norm(&self, weight_name: &str, scratch: &mut AttentionScratch)  [src/gpu/model.rs]
GpuModel.rotary_qk_columns(&self, q_in: &DeviceBuffer<f32>, k_in: &DeviceBuffer<f32>, head_dim: usize, positions: &DeviceBuffer<u32>, q_out: &mut DeviceBuffer<f32>, k_out: &mut DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.rotary_with(&self, values: &DeviceBuffer<f32>, inv_freq: &DeviceBuffer<f32>, head_dim: usize, position: &DeviceBuffer<u32>, out: &mut DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.kv_append_paged(&self, src: &DeviceBuffer<f32>, position: &DeviceBuffer<u32>, ptrs: &DeviceBuffer<u64>)  [src/gpu/model.rs]
GpuModel.kv_append_paged_fp8_pair(&self, keys: &DeviceBuffer<f32>, values: &DeviceBuffer<f32>, positions: &DeviceBuffer<u32>, cache: &PagedAttentionLayer)  [src/gpu/model.rs]
GpuModel.kv_append_paged_columns(&self, src: &DeviceBuffer<f32>, positions: &DeviceBuffer<u32>, ptrs: &DeviceBuffer<u64>)  [src/gpu/model.rs]
GpuModel.attend_paged_gqa(&self, query: &DeviceBuffer<f32>, cache: &PagedAttentionLayer, positions: &DeviceBuffer<u32>, columns: usize, core: &mut DeviceBuffer<f32>, split_work: &mut DeviceBuffer<f32>) -> bool  [src/gpu/model.rs]
GpuModel.attend_paged(&self, query: &DeviceBuffer<f32>, cache: &PagedAttentionLayer, position: &DeviceBuffer<u32>, core: &mut DeviceBuffer<f32>, split_work: &mut DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.attend_paged_columns(&self, query: &DeviceBuffer<f32>, cache: &PagedAttentionLayer, positions: &DeviceBuffer<u32>, columns: usize, core: &mut DeviceBuffer<f32>, split_work: &mut DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.kv_append_ring(&self, src: &DeviceBuffer<f32>, position: &DeviceBuffer<u32>, cache: &mut DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.attend_ring(&self, config: &DflashConfig, cache: &DflashCache, block: &mut Block)  [src/gpu/model.rs]
GpuModel.rotary_columns(&self, values: &DeviceBuffer<f32>, inv_freq: &DeviceBuffer<f32>, head_dim: usize, positions: &DeviceBuffer<u32>, out: &mut DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.kv_append_ring_columns(&self, src: &DeviceBuffer<f32>, positions: &DeviceBuffer<u32>, cache: &mut DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.mul_sigmoid(&self, scratch: &mut AttentionScratch)  [src/gpu/model.rs]
GpuModel.moe(&self, kept: &mut Kept, scratch: &mut MoeScratch, layer: usize, x: &DeviceBuffer<f32>, quantized: Option<&Quantized>)  [src/gpu/model.rs]
GpuModel.copy_to_host(&self, from: &DeviceBuffer<f32>, host: &mut PinnedHostBuffer<f32>)  [src/gpu/model.rs]
GpuModel.read_router(&self, host: &mut PinnedHostBuffer<f32>, router: &DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.moe_batched(&self, experts: &mut ExpertWork, scratch: &mut MoeScratch, layer: usize, x: &DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.moe_one_by_one(&self, scratch: &mut MoeScratch, layer: usize, chosen: &[(usize, f32)], x: &DeviceBuffer<f32>, quantized: Option<&Quantized>)  [src/gpu/model.rs]
GpuModel.routed_expert(&self, scratch: &mut MoeScratch, layer: usize, number: usize, x: &DeviceBuffer<f32>)  [src/gpu/model.rs]
GpuModel.router(&self, scratch: &mut MoeScratch, layer: usize, x: &DeviceBuffer<f32>, quantized: Option<&Quantized>)  [src/gpu/model.rs]
GpuModel.shared_expert(&self, scratch: &mut MoeScratch, layer: usize, x: &DeviceBuffer<f32>, quantized: Option<&Quantized>)  [src/gpu/model.rs]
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
GpuModel.stage_layer(&self, work: &ExpertChunkWork, layer: usize)  [src/gpu/model.rs]
GpuModel.run_chunk_layers(&self, state: &mut GpuState, chunk: &mut ChunkScratch, round_tail: &mut Option<Round>, tokens_len: usize, run_dflash: bool, profile: bool)  [src/gpu/model.rs]
GpuModel.chunk_rows(&self, kept: &Kept, tokens: &[u32]) -> ChunkRows  [src/gpu/model.rs]
GpuModel.rows_fit(rows: &ChunkRows, kept: &Kept, tokens: &[u32]) -> bool  [src/gpu/model.rs]
GpuModel.feed_chunk(&self, state: &mut GpuState, tokens: &[u32], next: &[u32], need_logits: bool, run_dflash: bool)  [src/gpu/model.rs]
GpuModel.chunk_tiles(&self) -> bool  [src/gpu/model.rs]
GpuModel.new_chunk_scratch(&self) -> ChunkScratch  [src/gpu/model.rs]
GpuModel.new_chunk_micro(&self, columns: usize) -> ChunkMicro  [src/gpu/model.rs]
GpuModel.feed_round_eager(&self, state: &mut GpuState, tokens: &[u32])  [src/gpu/model.rs]
GpuModel.check_scores(&self, state: &'a mut GpuState, tokens: &[u32]) -> &'a mut [f32]  [src/gpu/model.rs]
GpuModel.check(&self, state: &mut GpuState, tokens: &[u32]) -> Vec<Vec<f32>>  [src/gpu/model.rs]
GpuModel.check_eager(&self, state: &mut GpuState, tokens: &[u32]) -> Vec<Vec<f32>>  [src/gpu/model.rs]
GpuModel.score_rows(&self, scores: &[f32]) -> Vec<Vec<f32>>  [src/gpu/model.rs]
GpuModel.check_with(&self, state: &'a mut GpuState, tokens: &[u32], capture: bool) -> &'a mut [f32]  [src/gpu/model.rs]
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
GpuModel.block_columns(&self, drafter: &Dflash, cache: &mut DflashCache, block: &mut Block)  [src/gpu/model.rs]
GpuModel.block_attention(&self, drafter: &Dflash, layer: usize, cache: &mut DflashCache, block: &mut Block)  [src/gpu/model.rs]
GpuModel.block_mlp(&self, drafter: &Dflash, layer: usize, block: &mut Block)  [src/gpu/model.rs]
GpuModel.block_scores(&self, drafter: &Dflash, block: &mut Block)  [src/gpu/model.rs]
GpuModel.run_block(&self, drafter: &Dflash, kept: &mut Kept, block: &mut Block)  [src/gpu/model.rs]
GpuModel.capture_block(&self, drafter: &Dflash, kept: &mut Kept, block: &mut Block) -> TokenGraph  [src/gpu/model.rs]
GpuModel.pick_block(&self, drafter: &Dflash, token: u32, block: &Block, adaptive: bool) -> Vec<u32>  [src/gpu/model.rs]
GpuModel.draft_block_with(&self, state: &mut GpuState, token: u32, capture: bool, adaptive: bool) -> Vec<u32>  [src/gpu/model.rs]
GpuModel.draft_block(&self, state: &mut GpuState, token: u32) -> Vec<u32>  [src/gpu/model.rs]
GpuModel.draft_block_adaptive(&self, state: &mut GpuState, token: u32) -> Vec<u32>  [src/gpu/model.rs]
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
select_adaptive(anchor: u32, logits: &[&[f32]], projected: &[&[f32]], top_k: usize, predecessor: &[u8], successor: &[u8]) -> Vec<u32>  [src/gpu/selector.rs]
select_with_confidence(anchor: u32, logits: &[&[f32]], projected: &[&[f32]], top_k: usize, predecessor: &[u8], successor: &[u8], adaptive: bool) -> Vec<u32>  [src/gpu/selector.rs]
candidate_prob(options: &[(u32, f32)], target: u32) -> f32  [src/gpu/selector.rs]
top_candidates(row: &[f32], top_k: usize) -> Vec<(u32, f32)>  [src/gpu/selector.rs]
ranking(a: &(u32, f32), b: &(u32, f32)) -> Ordering  [src/gpu/selector.rs]
best_candidate(options: &[(u32, f32)], before: &[f32], projected: &[f32], successor: &[u8]) -> (u32, f32)  [src/gpu/selector.rs]
path_score(before: &[f32], projected: &[f32], after: &[f32]) -> f32  [src/gpu/selector.rs]
codebook_row(codebook: &[u8], id: u32, rank: usize) -> Vec<f32>  [src/gpu/selector.rs]
ExpertStage.homes(&self, group: &str) -> &DeviceBuffer<u32>  [src/gpu/stage.rs]
ExpertStage.group(&self, group: &str) -> &StagedGroup  [src/gpu/stage.rs]
Gpu.expert_stage(&self) -> ExpertStage  [src/gpu/stage.rs]
Gpu.start_stage(&self, stage: &ExpertStage, group: &str)  [src/gpu/stage.rs]
Gpu.wait_stage(&self, stage: &ExpertStage)  [src/gpu/stage.rs]
Usage.new(layers: usize, experts: usize) -> Usage  [src/gpu/swaps.rs]
Usage.add_round(&mut self, picks: &[Vec<u32>])  [src/gpu/swaps.rs]
Usage.choose(&self, in_vram: &[Vec<bool>], spares: &[usize], most: usize) -> Vec<Swap>  [src/gpu/swaps.rs]
layer_swaps(layer: usize, usage: &[f32], in_vram: &[bool], spares: usize) -> Vec<Found>  [src/gpu/swaps.rs]
SwapLayer.new(group: String, homes: Vec<u32>, spare: Vec<usize>) -> SwapLayer  [src/gpu/swaps.rs]
Swaps.new(copy: Arc<Stream>) -> Swaps  [src/gpu/swaps.rs]
Swaps.copy_stream(&self) -> Arc<Stream>  [src/gpu/swaps.rs]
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
fraction(index: usize) -> f32  [src/gpu/tests.rs]
layer_group(layer: usize) -> String  [src/gpu/tests.rs]
write_folder(dir_name: &str, config: &str, named: &[NewTensor], data: Vec<u8>) -> (WeightSet, PathBuf)  [src/gpu/tests.rs]
expert_values(tensor: usize, experts: usize, rows: usize, cols: usize) -> Vec<f32>  [src/gpu/tests.rs]
quantize_experts(values: &[f32], experts: usize) -> Quantized  [src/gpu/tests.rs]
group_tensors(group: &str, inner: usize, hidden: usize) -> [(String, usize, usize); 2]  [src/gpu/tests.rs]
expert_folder(dir_name: &str, experts: usize, tensors: &[(String, usize, usize)]) -> (WeightSet, PathBuf)  [src/gpu/tests.rs]
matrix_times(matrix: &[f32], cols: usize, x: &[f32]) -> Vec<f32>  [src/gpu/tests.rs]
wanted_experts(gate_up: &[f32], down: &[f32], number: usize, x: &[f32], inner: usize, hidden: usize) -> (Vec<f32>, Vec<f32>)  [src/gpu/tests.rs]
run_experts(gpu: &Gpu, work: &mut ExpertWork, group: &str, router: &[f32], x: &[f32]) -> (Vec<f32>, Vec<f32>, Vec<f32>)  [src/gpu/tests.rs]
bf16_bytes(values: &[f32]) -> Vec<u8>  [src/gpu/tests.rs]
bf16_folder(dir_name: &str, matrices: &[(String, [usize; 2], Vec<u8>)]) -> (WeightSet, PathBuf)  [src/gpu/tests.rs]
placed(layer: usize, in_vram: usize, in_pinned: usize) -> LayerPlacement  [src/gpu/tests.rs]
experts_go_to_vram_in_order_while_the_budget_lasts()  [src/gpu/tests.rs]
a_group_after_one_that_does_not_fit_goes_to_pinned_ram()  [src/gpu/tests.rs]
a_group_without_its_down_tensor_is_refused()  [src/gpu/tests.rs]
an_unknown_expert_name_panics()  [src/gpu/tests.rs]
bf16_matvec_on_the_gpu_matches_the_cpu()  [src/gpu/tests.rs]
a_matrix_in_vram_is_added_by_lane_and_then_by_warp()  [src/gpu/tests.rs]
a_matrix_in_vram_matches_the_cpu_for_every_shape()  [src/gpu/tests.rs]
the_wide_bf16_kernels_match_the_cpu_for_the_model_shapes()  [src/gpu/tests.rs]
the_block_kernel_gives_the_same_bits_twice()  [src/gpu/tests.rs]
the_block_kernel_adds_the_warp_sums_in_warp_order()  [src/gpu/tests.rs]
int8_matrix_times(bytes: &[u8], cols: usize, x: &[f32]) -> Vec<f32>  [src/gpu/tests.rs]
bits_of(values: &[f32]) -> Vec<u32>  [src/gpu/tests.rs]
int8_shape_matrices() -> Vec<(String, [usize; 2], Vec<u8>)>  [src/gpu/tests.rs]
the_int8_kernels_match_the_cpu_for_the_model_shapes()  [src/gpu/tests.rs]
the_int8_kernels_give_the_same_bits_twice()  [src/gpu/tests.rs]
the_int8_matmul_gives_the_bits_of_the_matvec()  [src/gpu/tests.rs]
the_int8_matmul_writes_only_its_output()  [src/gpu/tests.rs]
refusal_of(gpu: &Gpu, name: &str, x_len: usize, y_len: usize) -> String  [src/gpu/tests.rs]
a_multiply_of_the_wrong_shape_is_refused()  [src/gpu/tests.rs]
int8_matmul_block_pair_gives_the_bits_of_two_multiplies()  [src/gpu/tests.rs]
a_bf16_matrix_takes_one_column()  [src/gpu/tests.rs]
a_matrix_whose_cols_are_not_a_multiple_of_16_is_refused_in_8_bits()  [src/gpu/tests.rs]
an_indexer_matrix_is_not_uploaded()  [src/gpu/tests.rs]
a_drafter_matrix_is_in_vram_and_an_embedding_or_indexer_is_not()  [src/gpu/tests.rs]
a_bf16_expert_on_the_gpu_is_multiplied_by_the_gpu()  [src/gpu/tests.rs]
eight_per_token() -> Config  [src/gpu/tests.rs]
pick_on_the_card(gpu: &Gpu, logits: &[f32], gate_up: &[f32], down: &[f32], homes: &[u32], counts: &mut DeviceBuffer<u32>) -> (Vec<u32>, Vec<f32>)  [src/gpu/tests.rs]
pick_scales() -> (Vec<f32>, Vec<f32>)  [src/gpu/tests.rs]
pick_rows() -> [(&'static str, Vec<f32>); 6]  [src/gpu/tests.rs]
identity_homes() -> Vec<u32>  [src/gpu/tests.rs]
split_homes() -> Vec<u32>  [src/gpu/tests.rs]
assert_plan(label: &str, plan: &[u32], factors: &[f32], rows: &[Vec<f32>], homes: &[u32], gate_up: &[f32], down: &[f32])  [src/gpu/tests.rs]
the_card_picks_the_experts_the_cpu_picks()  [src/gpu/tests.rs]
the_card_counts_picks_and_reads()  [src/gpu/tests.rs]
several_router(column: usize) -> Vec<f32>  [src/gpu/tests.rs]
several_x(column: usize) -> Vec<f32>  [src/gpu/tests.rs]
experts_picked_by_several_columns_give_each_column_its_own_bits()  [src/gpu/tests.rs]
a_layer_split_between_vram_and_pinned_ram_gives_the_bits_of_a_layer_in_vram()  [src/gpu/tests.rs]
real_router(column: usize) -> Vec<f32>  [src/gpu/tests.rs]
real_x(column: usize) -> Vec<f32>  [src/gpu/tests.rs]
the_expert_kernels_match_the_dequantized_experts_at_the_real_widths()  [src/gpu/tests.rs]
every_positive_fp8_code_reaches_the_expert_kernels()  [src/gpu/tests.rs]
moe_combine_adds_the_experts_in_order_then_the_shared()  [src/gpu/tests.rs]
hyper_mix_sum_adds_the_streams_in_order()  [src/gpu/tests.rs]
wave(len: usize, phase: usize) -> Vec<f32>  [src/gpu/tests.rs]
columns_of(values: &[f32]) -> Vec<&[f32]>  [src/gpu/tests.rs]
assert_quantized(gpu: &Gpu, values: &DeviceBuffer<f32>, quantized: &mut super::dense::Quantized)  [src/gpu/tests.rs]
mix_sum_on_the_gpu(gpu: &Gpu, up: &[f32], normed: &[f32], columns: u32) -> Vec<f32>  [src/gpu/tests.rs]
check_hyper_mix_sum(gpu: &Gpu, hidden: usize)  [src/gpu/tests.rs]
inject_on_the_gpu(gpu: &Gpu, x: &[f32], block: &[f32], logits: &[f32], columns: u32) -> Vec<f32>  [src/gpu/tests.rs]
check_hyper_inject(gpu: &Gpu, hidden: usize)  [src/gpu/tests.rs]
ple_on_the_gpu(gpu: &Gpu, key: &[f32], query: &[f32], value: &[f32], columns: u32) -> Vec<f32>  [src/gpu/tests.rs]
check_ple_gated_value(gpu: &Gpu, hidden: usize)  [src/gpu/tests.rs]
the_column_kernels_give_the_bits_of_one_launch_a_column()  [src/gpu/tests.rs]
a_view_is_a_window_on_its_buffer()  [src/gpu/tests.rs]
a_view_past_its_buffer_panics()  [src/gpu/tests.rs]
scaled_silu_matches_the_cpu_silu()  [src/gpu/tests.rs]
conv_silu_reads_the_dilated_history_as_the_cpu_does()  [src/gpu/tests.rs]
a_tiny_gate_is_floored_before_its_root()  [src/gpu/tests.rs]
attention_takes_the_largest_score_out_before_the_exponent()  [src/gpu/tests.rs]
one_delta_step(key: f32, a_value: f32, memory_value: f32) -> f32  [src/gpu/tests.rs]
delta_net_step_takes_the_large_branch_of_softplus()  [src/gpu/tests.rs]
delta_net_step_floors_a_tiny_key_before_its_root()  [src/gpu/tests.rs]
rms_norm_groups_matches_the_cpu_for_groups_of_8192_and_2048()  [src/gpu/tests.rs]
rms_on_the_gpu(gpu: &Gpu, x: &[f32], weight: &DeviceBuffer<f32>, hidden: usize) -> Vec<f32>  [src/gpu/tests.rs]
inject_norm_on_the_gpu(gpu: &Gpu, x: &[f32], block: &[f32], logits: &[f32], weight: &DeviceBuffer<f32>) -> (Vec<f32>, Vec<f32>)  [src/gpu/tests.rs]
hyper_inject_norm_gives_the_bits_of_inject_then_rms_norm()  [src/gpu/tests.rs]
attend_over_700_positions_matches_the_cpu()  [src/gpu/tests.rs]
rotary_and_attend_by_columns_give_the_bits_of_one_column_at_a_time()  [src/gpu/tests.rs]
kv_append_writes_its_row_at_the_position_and_nothing_past_the_cache()  [src/gpu/tests.rs]
unit_length(values: &[f32]) -> Vec<f32>  [src/gpu/tests.rs]
softplus_by_hand(x: f32) -> f32  [src/gpu/tests.rs]
delta_net_by_hand(inputs: &DeltaInputs, memory: &mut [f32]) -> Vec<f32>  [src/gpu/tests.rs]
delta_net_step_with_the_real_head_size_matches_the_cpu()  [src/gpu/tests.rs]
check_delta_net_steps_on(blocks: usize)  [src/gpu/tests.rs]
delta_layer(layer: usize, columns: usize) -> DeltaLayer  [src/gpu/tests.rs]
stepped_one_by_one(gpu: &Gpu, layer: &DeltaLayer, columns: usize) -> Stepped  [src/gpu/tests.rs]
padded(values: &[f32], len: usize) -> Vec<f32>  [src/gpu/tests.rs]
heads_block(layer: &DeltaLayer) -> Vec<f32>  [src/gpu/tests.rs]
check_delta_columns(gpu: &Gpu, layers: &[DeltaLayer], stepped: &[Stepped], columns: usize)  [src/gpu/tests.rs]
delta_columns_give_the_bits_of_stepping_one_by_one()  [src/gpu/tests.rs]
the_one_thread_4_bit_kernel_gives_the_dequantized_row_dots()  [src/gpu/tests.rs]
check_one_thread_4_bit_kernel(gpu: &Gpu, cols: usize)  [src/gpu/tests.rs]
dflash_open_keeps_the_reserve()  [src/gpu/tests.rs]
the_low_reserve_keeps_600_mib()  [src/gpu/tests.rs]
grouped_conv_by_hand(x: &[f32], dynamic: &[f32], base: &[f32], stage: usize, shape: (usize, usize, usize)) -> Vec<f32>  [src/gpu/tests.rs]
dflash_grouped_conv_matches_the_host()  [src/gpu/tests.rs]
timer_marks_in_a_capture_time_the_work_between_them()  [src/gpu/tests.rs]
timer_marks_outside_a_capture_record_nothing()  [src/gpu/tests.rs]
timer_off_leaves_a_graph_without_marks()  [src/gpu/tests.rs]
timer_host_time_adds_the_wall_time_of_its_work()  [src/gpu/tests.rs]
rebalancing_experts_between_vram_and_pinned_keeps_the_same_outputs()  [src/gpu/tests.rs]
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
Session.new(live: PrefixCheckpoint, states: impl Iterator<Item = &'a Arc<PrefixCheckpoint>>) -> Session  [src/sessions.rs]
Session.from_checkpoints(checkpoints: Vec<PrefixCheckpoint>) -> Option<Session>  [src/sessions.rs]
Session.checkpoints(&self) -> Vec<Arc<PrefixCheckpoint>>  [src/sessions.rs]
Session.is_same(&self, other: &Session) -> bool  [src/sessions.rs]
Session.bytes(&self) -> usize  [src/sessions.rs]
Sessions.park(&mut self, session: Session)  [src/sessions.rs]
Sessions.park_within(&mut self, session: Session, most_bytes: usize)  [src/sessions.rs]
Sessions.covering(&self, tokens: &[u32]) -> Option<&Session>  [src/sessions.rs]
Sessions.closest(&self, tokens: &[u32]) -> Option<&Arc<PrefixCheckpoint>>  [src/sessions.rs]
Sessions.best_start(&'a self, others: impl Iterator<Item = &'a Arc<PrefixCheckpoint>>, ids: &[u32], live_common: usize) -> Option<Start>  [src/sessions.rs]
common_prefix_len(a: &[u32], b: &[u32]) -> usize  [src/sessions.rs]
normalize_reasoning_effort(enable_thinking: Option<bool>, reasoning_effort: Option<&str>) -> Result<&'static str, String>  [src/tool_calls.rs]
thinking_tokens(effort: &str) -> usize  [src/tool_calls.rs]
closing_thought(plain: &Tokenizer) -> Vec<u32>  [src/tool_calls.rs]
encode_openai_prompt(plain: &Tokenizer, messages: &[ChatTurn], tools: &[ToolDef], effort: &str) -> Result<EncodedPrompt, String>  [src/tool_calls.rs]
extend_plain(ids: &mut Vec<u32>, plain: &Tokenizer, text: &str)  [src/tool_calls.rs]
trim_outer_blanks(text: &str) -> &str  [src/tool_calls.rs]
append_tools_block(ids: &mut Vec<u32>, plain: &Tokenizer, tools: &[ToolDef])  [src/tool_calls.rs]
append_tool_call(ids: &mut Vec<u32>, plain: &Tokenizer, tc: &ToolCall)  [src/tool_calls.rs]
reorder_tool_results(messages: &[ChatTurn]) -> Vec<ChatTurn>  [src/tool_calls.rs]
default_function_type() -> String  [src/tool_calls.rs]
Qwen4StreamParser.new(starts_in_think: bool, tools: Vec<ToolDef>, call_prefix: String) -> Self  [src/tool_calls.rs]
Qwen4StreamParser.push(&mut self, piece: &str) -> Vec<StreamEvent>  [src/tool_calls.rs]
Qwen4StreamParser.finish(&mut self) -> Vec<StreamEvent>  [src/tool_calls.rs]
Qwen4StreamParser.drain(&mut self, eof: bool, events: &mut Vec<StreamEvent>)  [src/tool_calls.rs]
pick_earliest_tag(tool: Option<usize>, think: Option<usize>) -> Option<(usize, bool)>  [src/tool_calls.rs]
safe_prefix_len(text: &str, tags: &[&str]) -> usize  [src/tool_calls.rs]
decode_xml_call(raw_body: &str, tools: &[ToolDef]) -> Option<(String, String)>  [src/tool_calls.rs]
decode_partial_or_complete_call(raw_body: &str, tools: &[ToolDef]) -> Option<(String, String)>  [src/tool_calls.rs]
parse_parameters(body: &str, schemas: &HashMap<String, Value>) -> Map<String, Value>  [src/tool_calls.rs]
function_properties(name: &str, tools: &[ToolDef]) -> HashMap<String, Value>  [src/tool_calls.rs]
schema_type(schema: Option<&Value>) -> Option<String>  [src/tool_calls.rs]
decode_value(raw: &str, schema: Option<&Value>) -> Value  [src/tool_calls.rs]
parse_full_response(raw: &str, starts_in_think: bool, tools: &[ToolDef], call_prefix: &str) -> (Option<String>, Option<String>, Vec<ToolCall>)  [src/tool_calls.rs]
mincore(addr: *mut u8, length: usize, resident: *mut u8) -> i32  [src/weights.rs]
posix_fadvise(fd: i32, offset: i64, length: i64, advice: i32) -> i32  [src/weights.rs]
Dtype.name(self) -> &'static str  [src/weights.rs]
Dtype.size(self) -> usize  [src/weights.rs]
Tensor.numbers(&self) -> usize  [src/weights.rs]
WeightFile.open(path: &str) -> Result<WeightFile, String>  [src/weights.rs]
WeightFile.tensor_named(&self, name: &str) -> Option<&Tensor>  [src/weights.rs]
WeightFile.bytes(&self, name: &str) -> Result<&[u8], String>  [src/weights.rs]
WeightFile.advise_random(&self, name: &str) -> Result<(), String>  [src/weights.rs]
WeightFile.page_in_memory(&self, page: usize) -> bool  [src/weights.rs]
WeightFile.read_ahead(&self, start: usize, length: usize) -> Result<(), String>  [src/weights.rs]
WeightFile.read_through(&self, name: &str) -> Result<(), String>  [src/weights.rs]
WeightFile.forget(&self) -> Result<(), String>  [src/weights.rs]
WeightSet.open_dir(dir: &str) -> Result<WeightSet, String>  [src/weights.rs]
WeightSet.tensor(&self, name: &str) -> Result<&Tensor, String>  [src/weights.rs]
WeightSet.bytes(&self, name: &str) -> Result<&[u8], String>  [src/weights.rs]
WeightSet.span(&self, name: &str) -> Result<Span, String>  [src/weights.rs]
WeightSet.span_bytes(&self, span: &Span) -> &[u8]  [src/weights.rs]
WeightSet.read_ahead(&self, span: &Span, part: Range<usize>) -> Result<(), String>  [src/weights.rs]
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
