from typing import cast

from transformers import AutoTokenizer, PreTrainedTokenizerBase

repo_id: str = "Qwen/Qwen2.5-0.5B-Instruct"
tok: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(repo_id)

text: str = "Hello, I love local LLMs!"
ids: list[int] = tok.encode(text)

pieces: list[str] = []
i: int
for i in ids:
    pieces.append(cast(str, tok.decode([i])))

print("IDs:   ", ids)
print("Tokens:", pieces)
print("Back to text:", cast(str, tok.decode(ids)))