"""Write the text of a saved Pi session, for record_expert_use to count which experts real work uses.

usage: python scripts/pi-session-text.py <session.jsonl> <out.txt>
"""
import json
import sys

MOST_CHARS_PER_BLOCK = 6000


def text_of(block):
    if block.get("type") == "toolCall":
        parameters = "".join(
            f"<parameter={name}>\n{value}\n</parameter>\n" for name, value in block["arguments"].items()
        )
        return f"<tool_call>\n<function={block['name']}>\n{parameters}</function>\n</tool_call>"
    return block.get("thinking") or block.get("text") or ""


def main():
    session, out = sys.argv[1:]
    texts = []
    with open(session, encoding="utf-8") as lines:
        for line in lines:
            entry = json.loads(line)
            if entry.get("type") != "message":
                continue
            content = entry["message"]["content"]
            blocks = [{"text": content}] if isinstance(content, str) else content
            texts.extend(text_of(block)[:MOST_CHARS_PER_BLOCK] for block in blocks)
    with open(out, "w", encoding="utf-8", newline="\n") as file:
        file.write("\n".join(texts))


main()
