import json
from typing import Any

from huggingface_hub import hf_hub_download

repo_id: str = "Qwen/Qwen2.5-0.5B-Instruct"
path: str = hf_hub_download(repo_id, "config.json")

config: dict[str, Any]
with open(path) as f:
    config = json.load(f)

keys: list[str] = [
    "architectures",
    "num_hidden_layers",
    "hidden_size",
    "num_attention_heads",
    "vocab_size",
    "max_position_embeddings",
]

key: str
for key in keys:
    print(f"{key}: {config[key]}")