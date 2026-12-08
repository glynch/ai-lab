import json
from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path

from modelkit.config import ModelConfig
from modelkit.formats.detect import detect_reader
from modelkit.formats.gguf_parse import MetadataValue
from modelkit.providers.base import ModelRef
from modelkit.quantization import parse_quantization, unpack
from modelkit.tensors import TensorInfo

CONFIG_FILE = "config.json"


class Model(ABC):
    """A resolved model that commands can inspect."""

    name: str

    @abstractmethod
    def tensors(self) -> Iterator[TensorInfo]:
        """Yield every tensor description across all of the model's files, as stored."""

    def logical_tensors(self) -> Iterator[TensorInfo]:
        """Yield the tensors with quantised weights at their logical size.

        The default is the stored tensors, which is right for formats that store
        logical shapes already.
        """
        yield from self.tensors()

    @abstractmethod
    def metadata(self) -> dict[str, dict[str, MetadataValue]]:
        """Return each file's own metadata, keyed by file name."""

    def config(self) -> ModelConfig:
        """Return the model's architecture settings. The default is an empty config."""
        return ModelConfig()

    def is_packed(self) -> bool:
        """True if logical_tensors differs from tensors because weights are packed."""
        return False


class FileModel(Model):
    """A model stored in one or more weight files, each detected by its contents."""

    def __init__(self, ref: ModelRef) -> None:
        self.name = ref.name
        self._ref = ref

    def tensors(self) -> Iterator[TensorInfo]:
        for path in self._ref.files:
            yield from detect_reader(path).tensors(path)

    def _quantization_config(self) -> dict[str, object] | None:
        """Read the config.json beside the weights, if there is one."""
        if not self._ref.files:
            return None
        config_path: Path = self._ref.files[0].parent / CONFIG_FILE
        if not config_path.is_file():
            return None
        parsed = json.loads(config_path.read_text(encoding="utf-8"))
        return parsed if isinstance(parsed, dict) else None

    def logical_tensors(self) -> Iterator[TensorInfo]:
        config = self._quantization_config()
        scheme = parse_quantization(config) if config is not None else None
        if scheme is None:
            yield from self.tensors()
        else:
            yield from unpack(self.tensors(), scheme)

    def is_packed(self) -> bool:
        return any(
            logical != stored
            for logical, stored in zip(self.logical_tensors(), self.tensors(), strict=False)
        ) or sum(1 for _ in self.logical_tensors()) != sum(1 for _ in self.tensors())

    def metadata(self) -> dict[str, dict[str, MetadataValue]]:
        return {path.name: detect_reader(path).metadata(path) for path in self._ref.files}

    def config(self) -> ModelConfig:
        """Read the settings from the largest file, which is the model and not a projector."""
        if not self._ref.files:
            return ModelConfig()
        main = max(self._ref.files, key=lambda path: path.stat().st_size)
        return detect_reader(main).config(main)