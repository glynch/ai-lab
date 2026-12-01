"""List the metadata keys in a GGUF file with a short preview of each value.

Usage:
    uv run scripts/gguf/inspect_gguf_meta.py /path/to/blob
"""

import sys

from gguf import GGUFReader, ReaderField

path: str = sys.argv[1]
reader: GGUFReader = GGUFReader(path)

key: str
field: ReaderField
for key, field in reader.fields.items():
    preview: str = repr(field.contents())
    if len(preview) > 70:
        preview = preview[:70] + "..."
    print(f"{key:45} {preview}")