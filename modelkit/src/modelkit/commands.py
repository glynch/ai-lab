from abc import ABC, abstractmethod
from collections import Counter
from itertools import islice
from typing import TextIO

from modelkit.formats.gguf_parse import MetadataValue
from modelkit.model import Model

PREVIEW_CHARS = 70
PREVIEW_ITEMS = 3
GIGABYTE = 1e9


def preview(value: MetadataValue) -> str:
    """Return a short single-line description of a metadata value."""
    if isinstance(value, list):
        head = ", ".join(repr(item) for item in value[:PREVIEW_ITEMS])
        more = ", ..." if len(value) > PREVIEW_ITEMS else ""
        text = f"[{len(value):,} items] [{head}{more}]"
    else:
        text = repr(value)
    return text if len(text) <= PREVIEW_CHARS else text[:PREVIEW_CHARS] + "..."


class Command(ABC):
    """An action on a model that writes a report to a text stream."""

    @abstractmethod
    def run(self, model: Model, out: TextIO) -> None:
        """Write the report for model to out."""


class Show(Command):
    """Prints each tensor's name, shape and dtype as stored, up to an optional limit."""

    def __init__(self, limit: int | None = None) -> None:
        self._limit = limit

    def run(self, model: Model, out: TextIO) -> None:
        for tensor in islice(model.tensors(), self._limit):
            out.write(f"{tensor.name} {tensor.shape} {tensor.dtype}\n")


class CountParams(Command):
    """Prints the parameter count, the bytes used and the bits per weight, by dtype."""

    def run(self, model: Model, out: TextIO) -> None:
        elements: Counter[str] = Counter()
        sizes: Counter[str] = Counter()
        unknown_size: set[str] = set()
        tensor_count = 0
        for tensor in model.logical_tensors():
            tensor_count += 1
            elements[tensor.dtype] += tensor.element_count
            if tensor.byte_size is None:
                unknown_size.add(tensor.dtype)
            else:
                sizes[tensor.dtype] += tensor.byte_size
        total = sum(elements.values())
        out.write(f"{tensor_count:,} tensors\n")
        out.write(f"{total:,} parameters ({total / 1e6:,.2f}M)\n")
        if not unknown_size:
            total_bytes = sum(sizes.values())
            out.write(f"{total_bytes:,} bytes ({total_bytes / GIGABYTE:.3f} GB), ")
            out.write(f"{total_bytes * 8 / total:.2f} bits per weight on average\n")
        out.write(f"  {'dtype':<8} {'parameters':>16} {'share':>7} {'bytes':>16} {'bits/weight':>12}\n")
        for dtype, count in elements.most_common():
            if dtype in unknown_size:
                size_text, bits_text = f"{'unknown':>16}", f"{'':>12}"
            else:
                size_text = f"{sizes[dtype]:>16,}"
                bits_text = f"{sizes[dtype] * 8 / count:>12.2f}"
            out.write(f"  {dtype:<8} {count:>16,} {count / total:7.1%} {size_text} {bits_text}\n")
        if model.is_packed():
            out.write("quantised weights are counted at their logical size, not as stored\n")


class Meta(Command):
    """Prints each file's metadata keys with a short preview of each value."""

    def run(self, model: Model, out: TextIO) -> None:
        for filename, entries in model.metadata().items():
            out.write(f"== {filename}\n")
            if not entries:
                out.write("  (no metadata)\n")
            for key, value in entries.items():
                out.write(f"  {key:<45} {preview(value)}\n")