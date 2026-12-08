from abc import ABC, abstractmethod
from dataclasses import dataclass

BYTES_PER_VALUE = 2  # an FP16 cache, the usual default


class Layer(ABC):
    """One layer of a model, described by how much cache it grows as the context grows."""

    @property
    @abstractmethod
    def label(self) -> str:
        """A short human-readable name for this kind of layer."""

    @abstractmethod
    def growing_cache_bytes(self, tokens: int) -> int:
        """Return the bytes of KV cache this layer needs for tokens of context."""


@dataclass(frozen=True)
class AttentionLayer(Layer):
    """A layer whose cache holds a key and a value per token."""

    kv_heads: int
    head_dim: int

    def _bytes_for(self, tokens: int) -> int:
        return 2 * self.kv_heads * self.head_dim * BYTES_PER_VALUE * tokens


@dataclass(frozen=True)
class FullAttention(AttentionLayer):
    """Attends to every earlier token, so its cache grows with the whole context."""

    @property
    def label(self) -> str:
        return "full attention"

    def growing_cache_bytes(self, tokens: int) -> int:
        return self._bytes_for(tokens)


@dataclass(frozen=True)
class SlidingAttention(AttentionLayer):
    """Attends to the last `window` tokens only, so its cache stops growing there."""

    window: int

    @property
    def label(self) -> str:
        return f"sliding window attention ({self.window:,} tokens)"

    def growing_cache_bytes(self, tokens: int) -> int:
        return self._bytes_for(min(tokens, self.window))


@dataclass(frozen=True)
class FixedStateLayer(Layer):
    """A layer that keeps a fixed-size state, such as linear attention or Mamba.

    The state does not grow with the context. Its size is not estimated here.
    """

    kind: str

    @property
    def label(self) -> str:
        return self.kind

    def growing_cache_bytes(self, tokens: int) -> int:
        return 0


@dataclass(frozen=True)
class NoCacheLayer(Layer):
    """A layer that needs no cache at all, such as a feed-forward layer."""

    @property
    def label(self) -> str:
        return "no cache"

    def growing_cache_bytes(self, tokens: int) -> int:
        return 0


@dataclass(frozen=True)
class UnknownLayer(Layer):
    """A layer whose type was not recognised. It is counted but not estimated."""

    description: str

    @property
    def label(self) -> str:
        return f"unknown ({self.description})"

    def growing_cache_bytes(self, tokens: int) -> int:
        return 0