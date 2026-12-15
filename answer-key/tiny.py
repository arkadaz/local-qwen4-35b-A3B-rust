from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import Qwen4MoeConfig, Qwen4MoeForCausalLM, Qwen4MoeTextConfig

from layerwise import PREFIX, replay

FOLDER = "/home/user/golden/tiny"
MODEL_DIR = f"{FOLDER}/model"
STEPS_FILE = f"{FOLDER}/steps.safetensors"
SEED = 1234
INPUT_IDS = [5, 17, 0, 42, 8, 0, 99, 3, 250, 11, 7, 120]
TOLERANCE = 1e-5
NGRAM_TABLE = ".ngram_embedding.weight"


def tiny_text_config() -> Qwen4MoeTextConfig:
    return Qwen4MoeTextConfig(
        vocab_size=300,
        hidden_size=64,
        num_hidden_layers=2,
        layer_types=["linear_attention", "indexed_attention"],
        hc_count=4,
        hc_lowrank=16,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10_000_000,
            "partial_rotary_factor": 0.25,
            "mrope_section": [11, 11, 10],
            "mrope_interleaved": True,
        },
        output_gate_type="sigmoid",
        ple_layer_ids=[1],
        ple_embed_dim=64,
        ngram_vocab_size_base=50,
        split_ngram_parts=4,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=2048,
        indexer_compress_ratio=4,
        eos_token_id=0,
    )


def randomize(model: Qwen4MoeForCausalLM) -> None:
    with torch.no_grad():
        for parameter in model.parameters():
            fan_in = parameter.shape[-1]
            fresh = torch.randn(parameter.shape) / fan_in**0.5
            parameter.copy_(fresh.bfloat16().float())


def checkpoint_tensors(model: Qwen4MoeForCausalLM, shard_count: int) -> dict[str, torch.Tensor]:
    tensors: dict[str, torch.Tensor] = {}
    for key, value in model.state_dict().items():
        if key.startswith("model."):
            name = f"{PREFIX}.{key.removeprefix('model.')}"
        else:
            name = key
        if name.endswith(NGRAM_TABLE):
            table = name.removesuffix(".weight")
            for number, shard in enumerate(value.to(torch.bfloat16).chunk(shard_count)):
                tensors[f"{table}.shard_{number}.weight"] = shard.clone()
        elif value.is_floating_point():
            tensors[name] = value.to(torch.bfloat16)
        else:
            tensors[name] = value
    return tensors


def write_model(model: Qwen4MoeForCausalLM, config: Qwen4MoeTextConfig) -> None:
    Path(MODEL_DIR).mkdir(parents=True, exist_ok=True)
    Qwen4MoeConfig(text_config=config).save_pretrained(MODEL_DIR)
    save_file(checkpoint_tensors(model, config.split_ngram_parts), f"{MODEL_DIR}/model.safetensors")


def check_logits(replayed: torch.Tensor, whole: torch.Tensor) -> None:
    largest = whole.abs().max().item()
    worst = (replayed - whole).abs().max().item()
    if worst > TOLERANCE * largest:
        raise SystemExit(f"replay logits differ from the whole model by {worst}, the limit is {TOLERANCE * largest}")


def main() -> None:
    torch.manual_seed(SEED)
    config = tiny_text_config()
    model = Qwen4MoeForCausalLM(config)
    randomize(model)
    write_model(model, config)
    steps = replay(MODEL_DIR, [INPUT_IDS])[0]
    save_file({"input_ids": torch.tensor(INPUT_IDS), **steps}, STEPS_FILE)
    with torch.no_grad():
        whole = model(input_ids=torch.tensor([INPUT_IDS]), use_cache=False).logits[0]
    check_logits(steps["logits"], whole)
    print("tiny key ok")


if __name__ == "__main__":
    main()
