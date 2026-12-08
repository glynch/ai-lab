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


def _int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _kinds(text: dict[str, Any], num_layers: int) -> list[str]:
    """Name the kind of each layer, from layer_types, from the hybrid pattern, or all attention."""
    layer_types = text.get("layer_types")
    if isinstance(layer_types, list):
        return [LAYER_TYPES.get(str(item), UNKNOWN_PREFIX + str(item)) for item in layer_types]
    pattern = text.get("hybrid_override_pattern")
    if isinstance(pattern, str):
        return [PATTERN_LETTERS.get(letter, UNKNOWN_PREFIX + letter) for letter in pattern]
    return [ATTENTION] * num_layers


def _build_layers(
    kinds: list[str],
    kv_heads: int | None,
    head_dim: int | None,
    window: int | None,
) -> tuple[Layer, ...] | None:
    """Turn layer kinds into layer objects, or None if attention layers lack their sizes."""
    layers: list[Layer] = []
    for kind in kinds:
        if kind == ATTENTION:
            if kv_heads is None or head_dim is None:
                return None
            if window is None:
                layers.append(FullAttention(kv_heads, head_dim))
            else:
                layers.append(SlidingAttention(kv_heads, head_dim, window))
        elif kind == NO_CACHE:
            layers.append(NoCacheLayer())
        elif kind.startswith(UNKNOWN_PREFIX):
            layers.append(UnknownLayer(kind[len(UNKNOWN_PREFIX) :]))
        else:
            layers.append(FixedStateLayer(kind))
    return tuple(layers)


def _window(text: dict[str, Any], context: int | None) -> int | None:
    """The sliding window, if the config states one that is smaller than the context."""
    window = _int(text.get("sliding_window"))
    if window is None or text.get("use_sliding_window") is False:
        return None
    if context is not None and window >= context:
        return None
    return window


def _quantization(config: dict[str, Any], text: dict[str, Any]) -> str | None:
    """Describe the quantization, or fall back to the stored data type."""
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
    for source in (text, config):
        for key in ("torch_dtype", "dtype"):
            value = source.get(key)
            if isinstance(value, str):
                return value
    return None


def hf_config(config: dict[str, Any]) -> ModelConfig:
    """Build a ModelConfig from a Hugging Face config.json, leaving unstated values as None."""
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

    layers: tuple[Layer, ...] | None = None
    if num_layers is not None:
        kinds = _kinds(text, num_layers)
        if len(kinds) == num_layers:
            layers = _build_layers(kinds, kv_heads, head_dim, _window(text, context))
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