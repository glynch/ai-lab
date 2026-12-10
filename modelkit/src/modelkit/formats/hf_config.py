"""Build a ModelConfig from a Hugging Face style config.json.

The same settings appear under different key names depending on the model, so this
module reads the common spellings. Each layer is described by how its cache behaves:
full attention grows with the whole context, sliding-window attention stops growing
at its window, and linear attention or Mamba layers keep a fixed-size state instead.
"""

from dataclasses import dataclass
from typing import Any

from modelkit.config import ModelConfig
from modelkit.layers import (
    FixedStateLayer,
    FullAttention,
    Layer,
    NoCacheLayer,
    SlidingAttention,
    UnknownLayer,
)

ATTENTION = "attention"
NO_CACHE = "no cache"
UNKNOWN_PREFIX = "?"

# Values of `layer_types` in config.json, mapped to the kind of layer they describe.
LAYER_TYPES: dict[str, str] = {
    "full_attention": ATTENTION,
    "linear_attention": "linear attention",
}

# Letters of `hybrid_override_pattern`. This mapping is a reading of the letters, not
# something the config states, so any other letter becomes an UnknownLayer.
PATTERN_LETTERS: dict[str, str] = {
    "*": ATTENTION,
    "M": "mamba",
    "E": NO_CACHE,
}


@dataclass(frozen=True)
class _Sizes:
    """The KV head count and head dimension of one kind of attention layer."""

    kv_heads: int | None
    head_dim: int | None


@dataclass(frozen=True)
class _Window:
    """A sliding window: its size in tokens, which layers use it, and how big they are."""

    size: int
    layer_ids: frozenset[int]
    sizes: _Sizes


def _int(value: object) -> int | None:
    """Return value if it is a real integer (not a bool), otherwise None."""
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _layer_ids(value: object) -> frozenset[int] | None:
    """Return a list of layer numbers as a set, or None if it is not a list of integers."""
    if isinstance(value, list) and all(_int(item) is not None for item in value):
        return frozenset(item for item in value if isinstance(item, int))
    return None


def _kinds(text: dict[str, Any], num_layers: int) -> list[str]:
    """Name the kind of each layer.

    The kinds come from `layer_types` if it exists, otherwise from the hybrid pattern
    string, otherwise every layer is assumed to be attention.
    """
    layer_types = text.get("layer_types")
    if isinstance(layer_types, list):
        return [LAYER_TYPES.get(str(item), UNKNOWN_PREFIX + str(item)) for item in layer_types]
    pattern = text.get("hybrid_override_pattern")
    if isinstance(pattern, str):
        return [PATTERN_LETTERS.get(letter, UNKNOWN_PREFIX + letter) for letter in pattern]
    return [ATTENTION] * num_layers


def _window(
    text: dict[str, Any],
    context: int | None,
    num_layers: int,
    full: _Sizes,
) -> _Window | None:
    """Find the sliding window the config describes, if it has an effect.

    Two spellings are read. `sliding_window_size` with `local_layer_ids` names exactly
    which layers use the window, and `swa_*` keys may give those layers their own sizes.
    A plain `sliding_window` applies to every layer. A window as large as the context
    can never be reached, and a config that says it is unused is respected, so both
    give None.
    """
    local_ids = _layer_ids(text.get("local_layer_ids"))
    local_size = _int(text.get("sliding_window_size"))
    window: _Window
    if local_ids is not None and local_size is not None:
        sizes = _Sizes(
            _int(text.get("swa_num_key_value_heads")) or full.kv_heads,
            _int(text.get("swa_head_dim")) or full.head_dim,
        )
        window = _Window(local_size, local_ids, sizes)
    else:
        plain_size = _int(text.get("sliding_window"))
        if plain_size is None or text.get("use_sliding_window") is False:
            return None
        window = _Window(plain_size, frozenset(range(num_layers)), full)
    if context is not None and window.size >= context:
        return None
    return window


def _attention_layer(index: int, full: _Sizes, window: _Window | None) -> Layer | None:
    """Build the attention layer at a position, or None if its sizes are not known."""
    if window is not None and index in window.layer_ids:
        sizes = window.sizes
        if sizes.kv_heads is None or sizes.head_dim is None:
            return None
        return SlidingAttention(sizes.kv_heads, sizes.head_dim, window.size)
    if full.kv_heads is None or full.head_dim is None:
        return None
    return FullAttention(full.kv_heads, full.head_dim)


def _build_layers(
    kinds: list[str],
    full: _Sizes,
    window: _Window | None,
) -> tuple[Layer, ...] | None:
    """Turn layer kinds into layer objects, or None if attention layers lack their sizes."""
    layers: list[Layer] = []
    for index, kind in enumerate(kinds):
        if kind == ATTENTION:
            attention = _attention_layer(index, full, window)
            if attention is None:
                return None
            layers.append(attention)
        elif kind == NO_CACHE:
            layers.append(NoCacheLayer())
        elif kind.startswith(UNKNOWN_PREFIX):
            layers.append(UnknownLayer(kind[len(UNKNOWN_PREFIX) :]))
        else:
            layers.append(FixedStateLayer(kind))
    return tuple(layers)


def _quantization(config: dict[str, Any], text: dict[str, Any]) -> str | None:
    """Describe the quantization the config states, or None if it states none.

    The stored data type is not reported here, because a dtype such as bfloat16 says
    how some tensors are stored, not whether the model is quantised. The tensors
    themselves show that.
    """
    for source in (config, text):
        block = source.get("quantization")
        if isinstance(block, dict):
            bits = _int(block.get("bits"))
            if bits is not None:
                description = f"{bits}-bit"
                mode = block.get("mode")
                if isinstance(mode, str):
                    description += f" {mode}"
                group = _int(block.get("group_size"))
                if group is not None:
                    description += f", group {group}"
                return description
    return None


def hf_config(config: dict[str, Any]) -> ModelConfig:
    """Build a ModelConfig from a Hugging Face config.json, leaving unstated values as None.

    Settings are read from a nested `text_config` when there is one, which is how
    multimodal models keep their language model's settings.
    """
    nested = config.get("text_config")
    text: dict[str, Any] = nested if isinstance(nested, dict) else config
    architecture = config.get("model_type") or text.get("model_type")
    if not isinstance(architecture, str):
        return ModelConfig()

    context = _int(text.get("max_position_embeddings"))
    hidden = _int(text.get("hidden_size"))
    num_layers = _int(text.get("num_hidden_layers"))
    heads = _int(text.get("num_attention_heads"))
    kv_heads = _int(text.get("num_key_value_heads")) or heads
    head_dim = _int(text.get("head_dim"))
    if head_dim is None and hidden is not None and heads:
        head_dim = hidden // heads
    full = _Sizes(kv_heads, head_dim)

    layers: tuple[Layer, ...] | None = None
    if num_layers is not None:
        kinds = _kinds(text, num_layers)
        if len(kinds) == num_layers:
            layers = _build_layers(kinds, full, _window(text, context, num_layers, full))
        else:
            problem = f"layer list has {len(kinds)} entries for {num_layers} layers"
            layers = tuple(UnknownLayer(problem) for _ in range(num_layers))

    return ModelConfig(
        architecture=architecture,
        context_length=context,
        embedding_length=hidden,
        attention_heads=(heads,) * num_layers if heads is not None and num_layers else None,
        layers=layers,
        quantization=_quantization(config, text),
    )