from dataclasses import dataclass

from modelkit.config import ModelConfig
from modelkit.layers import FixedStateLayer, SlidingAttention, UnknownLayer


@dataclass(frozen=True)
class KvCacheEstimate:
    """The growing KV cache needed for a number of tokens, plus what the estimate leaves out."""

    tokens: int
    total_bytes: int
    sliding_layers: int
    """Layers counted at their window size rather than the full context."""
    fixed_state_layers: int
    """Layers that hold a fixed-size state, which is not included in total_bytes."""
    unknown_layers: int
    """Layers of an unrecognised type, which are not included in total_bytes."""


def kv_cache_bytes(config: ModelConfig, tokens: int) -> KvCacheEstimate | None:
    """Estimate the FP16 KV cache for tokens of context, or None if the layers are unknown."""
    if config.layers is None:
        return None
    return KvCacheEstimate(
        tokens=tokens,
        total_bytes=sum(layer.growing_cache_bytes(tokens) for layer in config.layers),
        sliding_layers=sum(isinstance(layer, SlidingAttention) for layer in config.layers),
        fixed_state_layers=sum(isinstance(layer, FixedStateLayer) for layer in config.layers),
        unknown_layers=sum(isinstance(layer, UnknownLayer) for layer in config.layers),
    )