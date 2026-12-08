from dataclasses import dataclass
from math import prod


@dataclass(frozen=True)
class TensorInfo:
    """The name, shape and storage type of one tensor, without its data."""

    name: str
    shape: tuple[int, ...]
    dtype: str

    @property
    def element_count(self) -> int:
        """The number of values in the tensor."""
        return prod(self.shape)