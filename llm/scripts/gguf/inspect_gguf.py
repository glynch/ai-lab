"""Summarise the tensors in a GGUF file by quantization type.

Usage:
    uv run scripts/gguf/inspect_gguf.py /path/to/blob
"""

import sys
from collections import Counter

from gguf import GGUFReader, ReaderTensor
from gguf.constants import GGMLQuantizationType

path: str = sys.argv[1]
reader: GGUFReader = GGUFReader(path)

bytes_by_type: Counter[str] = Counter()
elems_by_type: Counter[str] = Counter()

t: ReaderTensor
for t in reader.tensors:
    qt: GGMLQuantizationType = t.tensor_type
    bytes_by_type[qt.name] += int(t.n_bytes)
    elems_by_type[qt.name] += int(t.n_elements)

print(f"{len(reader.tensors)} tensors\n")
print(f"{'type':8} {'tensors':>10} {'weights':>14} {'bytes':>14} {'bits/weight':>12}")

name: str
for name in bytes_by_type:
    bits: float = bytes_by_type[name] * 8 / elems_by_type[name]
    print(f"{name:8} {'':>10} {elems_by_type[name]:>14,} "
          f"{bytes_by_type[name]:>14,} {bits:>12.2f}")

print("\nFirst 5 tensors:")
for t in reader.tensors[:5]:
    print(t.name, tuple(int(d) for d in t.shape), t.tensor_type.name)