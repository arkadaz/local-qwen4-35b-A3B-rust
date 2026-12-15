import os
from pathlib import Path
from typing import Any, NamedTuple

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn
from torch.utils.hooks import RemovableHandle
from transformers import Qwen4MoeTextConfig
from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextDecoderLayer,
    Qwen4MoeTextGatedResidual,
    Qwen4MoeTextRotaryEmbedding,
)

PREFIX = "model.language_model"
SHARD_MARK = ".ngram_embedding.shard_"


class LayerInputs(NamedTuple):
    position_embeddings: tuple[torch.Tensor, torch.Tensor]
    attention_mask: torch.Tensor
    conv_mask: torch.Tensor | None
    token_ids: torch.Tensor


class ShardedRows(nn.Module):
    def __init__(self, files: dict[str, str], table: str, shard_count: int) -> None:
        super().__init__()
        self.files = files
        self.keys = [f"{table}.shard_{number}.weight" for number in range(shard_count)]
        with safe_open(files[self.keys[0]], framework="pt") as file:
            self.rows_per_shard, self.width = file.get_slice(self.keys[0]).get_shape()

    @property
    def weight(self) -> torch.Tensor:
        return torch.empty(len(self.keys) * self.rows_per_shard, self.width, device="meta")

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        rows = [self.row(number) for number in ids.reshape(-1).tolist()]
        return torch.stack(rows).reshape(*ids.shape, self.width)

    def row(self, number: int) -> torch.Tensor:
        shard, local = divmod(number, self.rows_per_shard)
        key = self.keys[shard]
        with safe_open(self.files[key], framework="pt") as file:
            return file.get_slice(key)[local].float()


def tensor_files(model_dir: str) -> dict[str, str]:
    files: dict[str, str] = {}
    for path in sorted(Path(model_dir).glob("*.safetensors")):
        with safe_open(str(path), framework="pt") as file:
            for key in file.keys():
                files[key] = str(path)
    return files


def read_tensor(files: dict[str, str], key: str) -> torch.Tensor:
    with safe_open(files[key], framework="pt") as file:
        tensor = file.get_tensor(key)
    if tensor.is_floating_point():
        return tensor.float()
    return tensor


def read_state(files: dict[str, str], prefix: str) -> dict[str, torch.Tensor]:
    start = len(prefix) + 1
    return {
        key[start:]: read_tensor(files, key)
        for key in files
        if key.startswith(prefix + ".") and SHARD_MARK not in key
    }


def build_layer(config: Qwen4MoeTextConfig, files: dict[str, str], index: int) -> Qwen4MoeTextDecoderLayer:
    prefix = f"{PREFIX}.layers.{index}"
    with torch.device("meta"):
        layer = Qwen4MoeTextDecoderLayer(config, index)
    if layer.ple is not None:
        table = f"{prefix}.ple.ple_embedding.ngram_embedding"
        layer.ple.ple_embedding.ngram_embedding = ShardedRows(files, table, config.split_ngram_parts)
    layer.load_state_dict(read_state(files, prefix), assign=True)
    return layer


def build_mixer(config: Qwen4MoeTextConfig, files: dict[str, str]) -> Qwen4MoeTextGatedResidual:
    with torch.device("meta"):
        mixer = Qwen4MoeTextGatedResidual(config, use_combine=False)
    mixer.load_state_dict(read_state(files, f"{PREFIX}.hyper_connection_mixer"), assign=True)
    return mixer


def as_rows(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.reshape(-1, tensor.shape[-1]).clone()


def tap_output(module: nn.Module, name: str, steps: dict[str, torch.Tensor]) -> RemovableHandle:
    def hook(_module: nn.Module, _args: tuple, output: Any) -> None:
        steps[name] = as_rows(output)

    return module.register_forward_hook(hook)


def tap_part(module: nn.Module, name: str, steps: dict[str, torch.Tensor], part: int) -> RemovableHandle:
    def hook(_module: nn.Module, _args: tuple, output: Any) -> None:
        steps[name] = as_rows(output[part])

    return module.register_forward_hook(hook)


def tap_input(module: nn.Module, name: str, steps: dict[str, torch.Tensor]) -> RemovableHandle:
    def hook(_module: nn.Module, args: tuple) -> None:
        steps[name] = as_rows(args[0])

    return module.register_forward_pre_hook(hook)


def block_projection(layer: Qwen4MoeTextDecoderLayer) -> nn.Module:
    if layer.layer_type == "linear_attention":
        return layer.linear_attn.out_proj
    return layer.self_attn.o_proj


def tap_layer(layer: Qwen4MoeTextDecoderLayer, name: str, steps: dict[str, torch.Tensor]) -> list[RemovableHandle]:
    taps = [
        tap_input(layer.attn_hyper_connection, f"{name}.attn_hc.in", steps),
        tap_part(layer.attn_hyper_connection, f"{name}.attn_hc.mixed", steps, 0),
        tap_part(layer.attn_hyper_connection, f"{name}.attn_hc.inject", steps, 2),
        tap_output(block_projection(layer), f"{name}.block", steps),
        tap_input(layer.mlp_hyper_connection, f"{name}.mlp_hc.in", steps),
        tap_part(layer.mlp_hyper_connection, f"{name}.mlp_hc.mixed", steps, 0),
        tap_part(layer.mlp_hyper_connection, f"{name}.mlp_hc.inject", steps, 2),
        tap_part(layer.mlp.gate, f"{name}.router.weight", steps, 1),
        tap_part(layer.mlp.gate, f"{name}.router.index", steps, 2),
        tap_output(layer.mlp, f"{name}.moe", steps),
    ]
    if layer.ple is not None:
        taps.append(tap_output(layer.ple, f"{name}.ple", steps))
    return taps


def make_inputs(
    config: Qwen4MoeTextConfig,
    rotary: Qwen4MoeTextRotaryEmbedding,
    embedded: torch.Tensor,
    token_ids: torch.Tensor,
) -> LayerInputs:
    position_ids = torch.arange(embedded.shape[1]).view(1, 1, -1)
    return LayerInputs(
        position_embeddings=rotary(embedded, position_ids),
        attention_mask=create_compression_mask(config=config, inputs_embeds=embedded, attention_mask=None),
        conv_mask=create_recurrent_attention_mask(config=config, inputs_embeds=embedded, attention_mask=None),
        token_ids=token_ids,
    )


def run_layer(
    layer: Qwen4MoeTextDecoderLayer,
    index: int,
    streams: torch.Tensor,
    inputs: LayerInputs,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    name = f"L{index}"
    recorded = {f"{name}.in": as_rows(streams)}
    taps = tap_layer(layer, name, recorded)
    out = layer(
        streams,
        position_embeddings=inputs.position_embeddings,
        attention_mask=inputs.attention_mask,
        conv_mask=inputs.conv_mask,
        ple_input_ids=inputs.token_ids,
    )
    for tap in taps:
        tap.remove()
    recorded[f"{name}.out"] = as_rows(out)
    return out, recorded


def forget(files: dict[str, str]) -> None:
    for path in set(files.values()):
        with open(path, "rb") as file:
            os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


@torch.no_grad()
def replay(model_dir: str, prompts: list[list[int]]) -> list[dict[str, torch.Tensor]]:
    config = Qwen4MoeTextConfig.from_pretrained(model_dir)
    files = tensor_files(model_dir)
    rotary = Qwen4MoeTextRotaryEmbedding(config=config)
    token_ids = [torch.tensor([prompt], dtype=torch.long) for prompt in prompts]
    steps: list[dict[str, torch.Tensor]] = [{} for _ in prompts]

    embed_table = read_tensor(files, f"{PREFIX}.embed_tokens.weight")
    embedded = [F.embedding(ids, embed_table) for ids in token_ids]
    del embed_table
    for step, values in zip(steps, embedded):
        step["embed"] = as_rows(values)
    streams = [values.repeat(1, 1, config.hc_count) for values in embedded]
    inputs = [make_inputs(config, rotary, values, ids) for values, ids in zip(embedded, token_ids)]

    for index in range(config.num_hidden_layers):
        layer = build_layer(config, files, index)
        for prompt in range(len(prompts)):
            streams[prompt], recorded = run_layer(layer, index, streams[prompt], inputs[prompt])
            steps[prompt].update(recorded)
        del layer
        forget(files)

    mixer = build_mixer(config, files)
    lm_head = read_tensor(files, "lm_head.weight")
    for prompt in range(len(prompts)):
        final = mixer(streams[prompt])
        steps[prompt]["final_mix"] = as_rows(final)
        steps[prompt]["logits"] = as_rows(F.linear(final, lm_head))
    return steps
