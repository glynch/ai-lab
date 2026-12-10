import json
import struct
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from modelkit.config import ModelConfig
from modelkit.formats.base import FormatReader
from modelkit.formats.gguf_parse import MetadataValue
from modelkit.formats.hf_config import hf_config
from modelkit.tensors import TensorInfo

LENGTH_BYTES = 8
MAX_HEADER_BYTES = 100 * 1024 * 1024  # sanity limit; real headers are far smaller
METADATA_KEY = "__metadata__"
CONFIG_FILE = "config.json"
OFFSET_COUNT = 2  # data_offsets is [start, end]


def _size(entry: dict[str, Any]) -> int | None:
    """The tensor's byte size from its data_offsets, or None if they are missing."""
    offsets = entry.get("data_offsets")
    if isinstance(offsets, list) and len(offsets) == OFFSET_COUNT:
        return int(offsets[1]) - int(offsets[0])
    return None


class SafetensorsReader(FormatReader):
    """Reads the JSON header at the start of a safetensors file."""

    def matches(self, path: Path) -> bool:
        with path.open("rb") as stream:
            prefix = stream.read(LENGTH_BYTES + 1)
        if len(prefix) <= LENGTH_BYTES or prefix[LENGTH_BYTES:] != b"{":
            return False
        header_length: int = struct.unpack("<Q", prefix[:LENGTH_BYTES])[0]
        return header_length <= min(path.stat().st_size - LENGTH_BYTES, MAX_HEADER_BYTES)

    @staticmethod
    def _header(path: Path) -> dict[str, Any]:
        with path.open("rb") as stream:
            header_length: int = struct.unpack("<Q", stream.read(LENGTH_BYTES))[0]
            header: dict[str, Any] = json.loads(stream.read(header_length))
        return header

    def tensors(self, path: Path) -> Iterator[TensorInfo]:
        for name, entry in self._header(path).items():
            if name == METADATA_KEY:
                continue
            yield TensorInfo(name, tuple(entry["shape"]), entry["dtype"], _size(entry))

    def metadata(self, path: Path) -> dict[str, MetadataValue]:
        extra: dict[str, MetadataValue] = self._header(path).get(METADATA_KEY, {})
        return dict(extra)

    def config(self, path: Path) -> ModelConfig:
        """Read the settings from the config.json that sits beside the weights."""
        config_path = path.parent / CONFIG_FILE
        if not config_path.is_file():
            return ModelConfig()
        parsed = json.loads(config_path.read_text(encoding="utf-8"))
        if not isinstance(parsed, dict):
            return ModelConfig()
        return hf_config(parsed)