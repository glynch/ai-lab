"""Show the exact text a chat model receives for a list of messages.

Usage:
    uv run scripts/hf/show_template.py
"""

from typing import cast

from transformers import AutoTokenizer, PreTrainedTokenizerBase

repo_id: str = "Qwen/Qwen2.5-0.5B-Instruct"
tok: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(repo_id)

messages: list[dict[str, str]] = [
    {"role": "user", "content": "What is a token?"},
    {"role": "assistant", "content": "A chunk of text."},
    {"role": "user", "content": "Give an example."},
]

prompt: str = cast(
    str,
    tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True),
)
print(prompt)
ids: list[int] = tok.encode(prompt)
print(len(prompt), "characters ->", len(ids), "tokens")
print("<|im_start|> id:", tok.convert_tokens_to_ids("<|im_start|>"))
print("<|im_end|> id:  ", tok.convert_tokens_to_ids("<|im_end|>"))