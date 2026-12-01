"""A simplified `ollama show` built from a GGUF file alone.

Reads the GGUF metadata and tensor list, then prints the architecture
settings, parameter count, quantization, and the KV cache cost per token
and at full context.

Usage:
    uv run scripts/gguf/show_gguf.py /path/to/blob
"""

import sys
from typing import Any

from gguf import GGUFReader, ReaderField, ReaderTensor

# general.file_type -> quantization name (llama.cpp's LLAMA_FTYPE values,
# listed from memory; unknown values are printed as numbers).
FILE_TYPES: dict[int, str] = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0",
    9: "Q5_1", 10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L",
    14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K",
}

KV_BYTES_PER_VALUE: int = 2  # FP16 cache, the usual default


def meta(reader: GGUFReader, key: str, default: Any = None) -> Any:
    """Return the value of a metadata key, or `default` if it is absent."""
    field: ReaderField | None = reader.fields.get(key)
    if field is None:
        return default
    return field.contents()


path: str = sys.argv[1]
reader: GGUFReader = GGUFReader(path)

# --- Metadata: the same fields `ollama show` prints ---
arch: str = meta(reader, "general.architecture")
n_layers: int = int(meta(reader, f"{arch}.block_count"))
ctx_len: int = int(meta(reader, f"{arch}.context_length"))
n_embd: int = int(meta(reader, f"{arch}.embedding_length"))
n_heads: int = int(meta(reader, f"{arch}.attention.head_count"))
n_kv_heads: int = int(meta(reader, f"{arch}.attention.head_count_kv", n_heads))
head_dim: int = int(meta(reader, f"{arch}.attention.key_length", n_embd // n_heads))

file_type: int = int(meta(reader, "general.file_type", -1))
quant: str = FILE_TYPES.get(file_type, f"unknown ({file_type})")

# --- Tensors: parameter count and average bits per weight ---
total_weights: int = 0
total_bytes: int = 0
t: ReaderTensor
for t in reader.tensors:
    total_weights += int(t.n_elements)
    total_bytes += int(t.n_bytes)

bits_per_weight: float = total_bytes * 8 / total_weights

# --- KV cache: 2 (K and V) x layers x kv_heads x head_dim x bytes ---
kv_per_token: int = 2 * n_layers * n_kv_heads * head_dim * KV_BYTES_PER_VALUE
kv_at_8k: float = kv_per_token * 8192 / 1e9
kv_at_full: float = kv_per_token * ctx_len / 1e9

print("Model")
print(f"  architecture      {arch}")
print(f"  parameters        {total_weights / 1e6:.2f}M")
print(f"  context length    {ctx_len:,}")
print(f"  embedding length  {n_embd}")
print(f"  quantization      {quant}")
print(f"  bits per weight   {bits_per_weight:.2f}")
print(f"  weights on disk   {total_bytes / 1e9:.2f} GB")
print()
print("Attention")
print(f"  layers            {n_layers}")
print(f"  query heads       {n_heads}")
print(f"  KV heads          {n_kv_heads}")
print(f"  head dimension    {head_dim}")
print()
print("KV cache (FP16)")
print(f"  per token         {kv_per_token / 1024:.0f} KB")
print(f"  at 8,192 tokens   {kv_at_8k:.2f} GB")
print(f"  at {ctx_len:,} tokens  {kv_at_full:.2f} GB")