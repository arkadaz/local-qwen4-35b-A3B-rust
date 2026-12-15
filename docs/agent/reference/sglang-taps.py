# Excerpts of SGLang (sglang/srt/models/qwen4_exp.py and qwen3_vl.py) that say which hidden states the DFlash drafter reads. Not runnable.

# --- qwen3_vl.py set_dflash_layers_to_capture: the layer ids of the drafter's config are shifted by one
    def set_dflash_layers_to_capture(self, layer_ids: List[int]):
        if not self.pp_group.is_last_rank:
            return
        if layer_ids is None:
            raise ValueError(
                "DFLASH requires explicit layer_ids for aux hidden capture."
            )
        self.capture_aux_hidden_states = True
        self.model.set_dflash_layers_to_capture([val + 1 for val in layer_ids])


# --- qwen4_exp.py the layer loop: a layer marked _is_layer_to_capture gets the aux list
        aux_hidden_states = AuxHiddenStateList()
        prepared_norm = None
        try:
            for i in range(self.start_layer, self.end_layer):
                layer = self.layers[i]
                if i + 1 < self.end_layer:
                    next_ple = self.layers[i + 1].ple
                    if next_ple is not None:
                        if breakable_ple:
                            _breakable_ple_prefetch(ple=next_ple, batch=ple_batch)
                        else:
                            next_ple.start_prefetch(
                                batch=ple_batch, forward_batch=forward_batch
                            )
                next_norm = None
                if i + 1 < self.end_layer:
                    next_layer = self.layers[i + 1]
                    if next_layer.ple is None:
                        next_norm = next_layer.attn_hyper_connection.hc_norm
                elif self.pp_group.is_last_rank:
                    next_norm = self.hyper_connection_mixer.hc_norm
                with (
                    get_global_expert_distribution_recorder().with_current_layer(i),
                    layer.hc_norms(prepared_norm, next_norm) as norms,
                ):
                    hidden_states = layer(
                        positions=positions,
                        hidden_states=hidden_states,
                        forward_batch=forward_batch,
                        ple_batch=ple_batch,
                        captured_last_layer_outputs=(
                            aux_hidden_states
                            if getattr(layer, "_is_layer_to_capture", False)
                            else None
                        ),
                    )

                prepared_norm = norms.output
        except Exception:

# --- qwen4_exp.py _prepare_attn_stage: the capture is the output of attn_boundary.prepare, the attention hyper connection's mixed row, before the attention block
    def _prepare_attn_stage(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        ple_batch: Optional[Union[_PLEBatch, _BreakablePLEBatch]],
        captured: Optional[AuxHiddenStateList] = None,
    ) -> torch.Tensor:
        # The read runs inside prepare and reaches the PLE batch through the
        # layer for the duration of that call.
        self._ple_forward_batch, self._ple_batch = forward_batch, ple_batch
        try:
            hidden_states = self.attn_boundary.prepare(hidden_states, forward_batch)
        finally:
            self._ple_forward_batch = self._ple_batch = None
        if captured is not None:
            captured.capture(hidden_states)
        return hidden_states

# --- qwen3_5.py (Qwen4ExpModel inherits it): the layers whose ids are in the list get the flag
    def set_dflash_layers_to_capture(self, layers_to_capture: list[int]):
        self.layers_to_capture = layers_to_capture
        for layer_id in self.layers_to_capture:
            setattr(self.layers[layer_id], "_is_layer_to_capture", True)
