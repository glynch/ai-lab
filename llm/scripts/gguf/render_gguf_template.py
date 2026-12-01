"""Read the chat template from a GGUF file and render it with Jinja2.

Usage:
    uv run scripts/gguf/render_gguf_template.py /path/to/blob
"""

import sys
from typing import Any

from gguf import GGUFReader
from jinja2 import Environment


def raise_exception(message: str) -> None:
    """Templates call this to reject invalid input."""
    raise ValueError(message)


path: str = sys.argv[1]
reader: GGUFReader = GGUFReader(path)

template_src: str = str(reader.fields["tokenizer.chat_template"].contents())
print(f"Template is {len(template_src)} characters\n")

env: Environment = Environment(trim_blocks=True, lstrip_blocks=True)
env.globals["raise_exception"] = raise_exception
template = env.from_string(template_src)

messages: list[dict[str, str]] = [
    {"role": "user", "content": "What is 2+2?"},
    {
        "role": "assistant",
        "content": "<think>\nSimple addition.\n</think>\n\nThe answer is 4.",
    },
    {"role": "user", "content": "And 3+3?"},
]

# bos_token is part of some templates; Qwen's GGUF has add_bos_token False.
context: dict[str, Any] = {"messages": messages, "add_generation_prompt": True}

print("--- default ---")
print(template.render(**context))

print("--- enable_thinking=False ---")
print(template.render(**context, enable_thinking=False))