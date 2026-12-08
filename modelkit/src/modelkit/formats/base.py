from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path

from modelkit.config import ModelConfig
from modelkit.formats.gguf_parse import MetadataValue
from modelkit.tensors import TensorInfo


class FormatReader(ABC):
    """Reads tensor descriptions, metadata and settings from one weight file format."""

    @abstractmethod
    def matches(self, path: Path) -> bool:
        """Return True if the file's contents are in this format."""

    @abstractmethod
    def tensors(self, path: Path) -> Iterator[TensorInfo]:
        """Yield a description of every tensor in the file, without loading its data."""

    @abstractmethod
    def metadata(self, path: Path) -> dict[str, MetadataValue]:
        """Return the metadata stored in the file itself, which may be empty."""

    @abstractmethod
    def config(self, path: Path) -> ModelConfig:
        """Return the architecture settings the file states, with None for anything missing."""