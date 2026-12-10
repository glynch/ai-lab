"""Models as commands see them: the tensors, metadata and settings of one or more files."""

import json
from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from modelkit.config import ModelConfig
from modelkit.formats.detect import detect_reader
from modelkit.formats.gguf_parse import MetadataValue
from modelkit.formats.hf_config import hf_config
from modelkit.providers.base import ModelRef
from modelkit.quantization import QuantScheme, parse_quantization, unpack
from modelkit.tensors import TensorInfo

CONFIG_FILE = "config.json"


def _read_json_object(path: Path) -> dict[str, Any] | None:
    """Read a JSON file that holds an object, or return None if it is anything else.

    A file that is missing, unreadable or not valid JSON also gives None, because a
    model's description is allowed to be spread over files that don't all apply.
    """
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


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
        """Wrap the files a provider found for one model."""
        self.name = ref.name
        self._ref = ref

    def tensors(self) -> Iterator[TensorInfo]:
        """Yield every tensor of every weight file, in file order, as stored."""
        for path in self._ref.files:
            yield from detect_reader(path).tensors(path)

    def _candidate_configs(self) -> list[Path]:
        """List the JSON files that may describe the model.

        The provider's own config files come first, then the config.json that sits
        beside the weights, which is where Hugging Face style folders keep it.
        """
        candidates = list(self._ref.config_files)
        if self._ref.files:
            candidates.append(self._ref.files[0].parent / CONFIG_FILE)
        return candidates

    def _quantization(self) -> QuantScheme | None:
        """Return the quantization scheme from the first candidate config that states one."""
        for path in self._candidate_configs():
            config = _read_json_object(path)
            scheme = parse_quantization(config) if config is not None else None
            if scheme is not None:
                return scheme
        return None

    def logical_tensors(self) -> Iterator[TensorInfo]:
        """Yield the tensors with quantised weights at their logical size, if the config says so."""
        scheme = self._quantization()
        if scheme is None:
            yield from self.tensors()
        else:
            yield from unpack(self.tensors(), scheme)

    def is_packed(self) -> bool:
        """True if any weight was unpacked, which shows as a different list or dtype."""
        stored = list(self.tensors())
        logical = list(self.logical_tensors())
        return logical != stored or any(
            after.dtype != before.dtype for after, before in zip(logical, stored, strict=False)
        )

    def metadata(self) -> dict[str, dict[str, MetadataValue]]:
        """Return each file's own metadata, keyed by file name."""
        return {path.name: detect_reader(path).metadata(path) for path in self._ref.files}

    def _config_from_files(self) -> ModelConfig:
        """Return the settings found in the provider's config files, or an empty config.

        Each file is tried in order and the first that states an architecture wins.
        """
        for path in self._candidate_configs():
            parsed = _read_json_object(path)
            config = hf_config(parsed) if parsed is not None else ModelConfig()
            if config.architecture is not None:
                return config
        return ModelConfig()

    def config(self) -> ModelConfig:
        """Return the model's settings.

        A weight file that states its own settings, such as GGUF, is trusted first.
        The largest file is read, since it is the model and not a vision projector.
        Otherwise the settings come from the config files.
        """
        if not self._ref.files:
            return ModelConfig()
        main = max(self._ref.files, key=lambda path: path.stat().st_size)
        own = detect_reader(main).config(main)
        return own if own.architecture is not None else self._config_from_files()