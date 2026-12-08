from dataclasses import dataclass

from modelkit.layers import Layer


@dataclass(frozen=True)
class ModelConfig:
    """The architecture settings of a model. Any value the file doesn't state is None."""

    architecture: str | None = None
    context_length: int | None = None
    embedding_length: int | None = None
    attention_heads: tuple[int, ...] | None = None
    """Query heads, one entry per layer."""
    layers: tuple[Layer, ...] | None = None
    """One object per layer, in order. None if the file doesn't say enough to build them."""
    quantization: str | None = None