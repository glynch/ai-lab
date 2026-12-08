from pathlib import Path

from modelkit.formats.base import FormatReader
from modelkit.formats.gguf_format import GgufReader
from modelkit.formats.safetensors_format import SafetensorsReader

READERS: tuple[FormatReader, ...] = (GgufReader(), SafetensorsReader())


def detect_reader(path: Path) -> FormatReader:
    """Return the reader for a weight file by inspecting its contents, not its name."""
    for reader in READERS:
        if reader.matches(path):
            return reader
    raise ValueError(f"{path} is not in a supported weight format (GGUF or safetensors)")