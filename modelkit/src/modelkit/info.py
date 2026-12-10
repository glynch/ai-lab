"""The info command: a summary of a model's settings, size and KV cache cost."""

from collections import Counter
from typing import TextIO

from modelkit.commands import Command
from modelkit.kvcache import KvCacheEstimate, kv_cache_bytes
from modelkit.layers import AttentionLayer, Layer
from modelkit.model import Model

MIB = 1024**2
GIB = 1024**3
CONTEXTS = (8192, 131072)
LABEL_WIDTH = 24
MIN_SHARE = 0.001  # weight types holding less than this fraction of the parameters are left out


def _size(byte_count: int) -> str:
    """Format a byte count as MiB or GiB."""
    if byte_count >= GIB:
        return f"{byte_count / GIB:.2f} GiB"
    return f"{byte_count / MIB:.1f} MiB"


def _spread(values: tuple[int, ...] | None) -> str:
    """Show one number if every layer agrees, otherwise the lowest-highest range."""
    if not values:
        return "unknown"
    low, high = min(values), max(values)
    return str(low) if low == high else f"{low}-{high}"


def _value(value: int | str | None) -> str:
    """Format a setting, with thousands separators for numbers and 'unknown' for None."""
    if value is None:
        return "unknown"
    return f"{value:,}" if isinstance(value, int) else value


def _field(out: TextIO, label: str, value: str) -> None:
    """Write one indented label and value line."""
    out.write(f"  {label:<{LABEL_WIDTH}}{value}\n")


def _count_labels(layers: tuple[Layer, ...]) -> dict[str, int]:
    """Count layers by label, keeping the order in which each label first appears."""
    counts: dict[str, int] = {}
    for layer in layers:
        counts[layer.label] = counts.get(layer.label, 0) + 1
    return counts


def _parameters_by_dtype(model: Model) -> Counter[str]:
    """Count the parameters of each dtype, with quantised weights at their logical size."""
    counts: Counter[str] = Counter()
    for tensor in model.logical_tensors():
        counts[tensor.dtype] += tensor.element_count
    return counts


def _weight_types(counts: Counter[str]) -> str:
    """Describe the share of parameters held in each dtype, largest first.

    Dtypes holding a negligible share, such as a few small norm tensors, are left out.
    """
    total = sum(counts.values())
    if total == 0:
        return "unknown"
    shares = [(dtype, count / total) for dtype, count in counts.most_common()]
    return ", ".join(f"{dtype} {share:.1%}" for dtype, share in shares if share >= MIN_SHARE)


def _write_notes(out: TextIO, estimate: KvCacheEstimate) -> None:
    """Write what the KV cache estimate leaves out or counts specially."""
    if estimate.sliding_layers:
        out.write("  sliding-window layers counted at their window size\n")
    if estimate.fixed_state_layers:
        out.write(f"  fixed-size state in {estimate.fixed_state_layers} layer(s) is not included\n")
    if estimate.unknown_layers:
        out.write(f"  {estimate.unknown_layers} layer(s) of unknown type are not included\n")


class Info(Command):
    """Prints a summary of the model's settings, size and KV cache cost."""

    def run(self, model: Model, out: TextIO) -> None:
        """Write the summary for model to out."""
        config = model.config()
        if config.architecture is None:
            out.write(f"{model.name}: no architecture settings found in the model's files\n")
            return
        counts = _parameters_by_dtype(model)
        total = sum(counts.values())

        out.write(f"Model {model.name}\n")
        _field(out, "architecture", config.architecture)
        _field(out, "parameters", f"{total / 1e6:,.2f}M (all files)")
        _field(out, "weight types", _weight_types(counts))
        if config.quantization is not None:
            _field(out, "quantization", config.quantization)
        _field(out, "context length", _value(config.context_length))
        _field(out, "embedding length", _value(config.embedding_length))

        out.write("Layers\n")
        layers = config.layers
        if layers is None:
            _field(out, "layers", "unknown")
        else:
            _field(out, "layers", str(len(layers)))
            for label, count in _count_labels(layers).items():
                out.write(f"    {count} x {label}\n")
        attention = [layer for layer in layers or () if isinstance(layer, AttentionLayer)]
        _field(out, "query heads", _spread(config.attention_heads))
        _field(out, "KV heads", _spread(tuple(layer.kv_heads for layer in attention)))
        _field(out, "head dimension", _value(attention[0].head_dim if attention else None))

        out.write("KV cache (FP16)\n")
        limit = config.context_length
        tokens = {size for size in CONTEXTS if limit is None or size <= limit}
        if limit is not None:
            tokens.add(limit)
        last: KvCacheEstimate | None = None
        for count in sorted(tokens):
            estimate = kv_cache_bytes(config, count)
            if estimate is None:
                _field(out, "", "not enough data to estimate")
                break
            last = estimate
            _field(out, f"at {count:,} tokens", _size(estimate.total_bytes))
        if last is not None:
            _write_notes(out, last)