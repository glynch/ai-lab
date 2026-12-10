from dataclasses import dataclass, field
from math import prod


@dataclass(frozen=True)
class TensorInfo:
    """The name, shape and storage type of one tensor, without its data."""

    name: str
    shape: tuple[int, ...]
    dtype: str
    byte_size: int | None = field(default=None, compare=False)
    """Bytes the tensor occupies in the file, or None if unknown. Ignored when comparing."""

    @property
    def element_count(self) -> int:
        """The number of values in the tensor."""
        return prod(self.shape)