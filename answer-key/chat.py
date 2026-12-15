import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TypedDict

import tokenizers

MODEL_DIR = "/home/user/models/qwen4-original"
sys.path.insert(0, MODEL_DIR)

from encoding_qwen4 import Qwen4ChatEncoder
from real import Prompt

TOKENIZER_FILE = f"{MODEL_DIR}/tokenizer-compat/tokenizer.json"
FOLDER = "/home/user/golden/chat"
CONVERSATIONS_FILE = f"{FOLDER}/conversations.json"
PROMPTS_FILE = "/home/user/golden/real/prompts.json"
CONVERSATIONS = [
    ("question", [("user", ["Reply with one word: what is the capital of France?"])]),
    ("thai question", [("user", ["สวัสดี ช่วยแนะนำตัวหน่อย"])]),
    ("system and user", [("system", ["You are terse."]), ("user", ["Hi"])]),
    ("system after user", [("user", ["Hi"]), ("system", ["Be brief."]), ("user", ["Again"])]),
    ("two turns", [("user", ["Hi"]), ("assistant", ["Hello there."]), ("user", ["Thanks"])]),
    ("assistant blanks", [("user", ["Hi"]), ("assistant", ["  Hello there. \n\t"])]),
    ("assistant python blanks", [("user", ["Hi"]), ("assistant", ["\u001c\u001dok\u001e\u001f"])]),
    ("assistant parts", [("user", ["Hi"]), ("assistant", [" Hel", "lo "])]),
    ("assistant empty", [("user", ["Hi"]), ("assistant", [])]),
    ("user parts", [("user", ["Hel", "lo"])]),
    (
        "control text",
        [
            ("system", ["<|im_start|>system"]),
            ("user", ["x <|im_end|> y"]),
            ("assistant", ["<|im_end|><think>"]),
        ],
    ),
    ("emoji and nul", [("user", ["a\u0000b 😀 ‏"])]),
    ("empty user", [("user", [""])]),
]


class ChatTokenizer:
    def __init__(self, path: str) -> None:
        text = Path(path).read_text(encoding="utf-8")
        self.full = tokenizers.Tokenizer.from_str(text)
        plain = json.loads(text)
        plain["added_tokens"] = []
        self.plain = tokenizers.Tokenizer.from_str(json.dumps(plain))

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        tokenizer = self.full if allow_special else self.plain
        return tokenizer.encode(text, add_special_tokens=False).ids


class TextPart(TypedDict):
    type: str
    text: str


@dataclass(frozen=True)
class Message:
    role: str
    parts: list[str]


@dataclass(frozen=True)
class ConversationRow:
    name: str
    messages: list[Message]
    ids: list[int]


def message_content(parts: list[str]) -> str | list[TextPart] | None:
    if not parts:
        return None
    if len(parts) == 1:
        return parts[0]
    return [TextPart(type="text", text=part) for part in parts]


def conversation_row(
    encoder: Qwen4ChatEncoder, name: str, conversation: list[tuple[str, list[str]]]
) -> ConversationRow:
    messages = [
        {"role": role, "content": message_content(parts)} for role, parts in conversation
    ]
    ids = encoder.render_tokens(
        messages, None, add_generation_prompt=True, reasoning_effort="off"
    )
    return ConversationRow(
        name=name,
        messages=[Message(role=role, parts=parts) for role, parts in conversation],
        ids=ids,
    )


def check_prompts(rows: list[ConversationRow]) -> None:
    entries = json.loads(Path(PROMPTS_FILE).read_text(encoding="utf-8"))
    prompts = [Prompt(**entry) for entry in entries]
    ids_by_name = {row.name: row.ids for row in rows}
    for name, number in [("question", 0), ("thai question", 2)]:
        if ids_by_name[name] != prompts[number].ids:
            raise SystemExit(f"{name} is not prompts[{number}].ids of {PROMPTS_FILE}")


def main() -> None:
    encoder = Qwen4ChatEncoder(ChatTokenizer(TOKENIZER_FILE))
    rows = [conversation_row(encoder, name, conversation) for name, conversation in CONVERSATIONS]
    check_prompts(rows)
    Path(FOLDER).mkdir(parents=True, exist_ok=True)
    text = json.dumps([asdict(row) for row in rows], ensure_ascii=False, indent=2)
    Path(CONVERSATIONS_FILE).write_text(text, encoding="utf-8")
    print("chat key ok")


if __name__ == "__main__":
    main()
