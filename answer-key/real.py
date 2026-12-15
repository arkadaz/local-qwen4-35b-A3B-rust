import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from layerwise import replay

MODEL_DIR = "/home/user/models/qwen4-original"
TOKENIZER_DIR = f"{MODEL_DIR}/tokenizer-compat"
FOLDER = "/home/user/golden/real"
PROMPTS_FILE = f"{FOLDER}/prompts.json"
PROMPTS = [
    ("Reply with one word: what is the capital of France?", False),
    ("Write one sentence about the sea.", True),
    ("สวัสดี ช่วยแนะนำตัวหน่อย", False),
]
LAYER_COUNT = 40
TOP_COUNT = 5
EXPECTED_WORD = "Paris"


@dataclass(frozen=True)
class Prompt:
    text: str
    think: bool
    ids: list[int]


def make_prompt(tokenizer: PreTrainedTokenizerBase, text: str, think: bool) -> Prompt:
    encoded = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=True,
        add_generation_prompt=True,
        reasoning_effort="high" if think else "off",
        return_dict=True,
    )
    return Prompt(text=text, think=think, ids=encoded["input_ids"])


def write_prompts(prompts: list[Prompt]) -> None:
    text = json.dumps([asdict(prompt) for prompt in prompts], ensure_ascii=False, indent=2)
    Path(PROMPTS_FILE).write_text(text, encoding="utf-8")


def key_tensors(steps: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    tensors = {f"layer{index}": steps[f"L{index}.out"] for index in range(LAYER_COUNT)}
    tensors["logits"] = steps["logits"]
    return tensors


def likeliest_words(tokenizer: PreTrainedTokenizerBase, logits: torch.Tensor) -> list[str]:
    token_ids = torch.topk(logits, TOP_COUNT).indices.tolist()
    return [tokenizer.decode([token_id]) for token_id in token_ids]


def check_expected_word(words: list[str]) -> None:
    if not any(word.strip() == EXPECTED_WORD for word in words):
        raise SystemExit(f"{EXPECTED_WORD} is not among the {TOP_COUNT} likeliest tokens of p1: {words}")


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR)
    prompts = [make_prompt(tokenizer, text, think) for text, think in PROMPTS]
    Path(FOLDER).mkdir(parents=True, exist_ok=True)
    write_prompts(prompts)
    steps = replay(MODEL_DIR, [prompt.ids for prompt in prompts])
    for number, prompt_steps in enumerate(steps, start=1):
        save_file(key_tensors(prompt_steps), f"{FOLDER}/p{number}.safetensors")
    likeliest = [likeliest_words(tokenizer, prompt_steps["logits"][-1]) for prompt_steps in steps]
    for number, (prompt, words) in enumerate(zip(prompts, likeliest), start=1):
        print(f"p{number}: {len(prompt.ids)} tokens, likeliest after the last: {words}")
    check_expected_word(likeliest[0])
    print("real key ok")


if __name__ == "__main__":
    main()
