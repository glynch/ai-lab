import json
import struct
from pathlib import Path

import pytest

from modelkit.formats.detect import detect_reader
from modelkit.formats.gguf_format import GgufReader
from modelkit.formats.safetensors_format import SafetensorsReader


def test_detects_gguf_by_content_even_without_an_extension(tmp_path: Path) -> None:
    path = tmp_path / "sha256-abc123"
    path.write_bytes(b"GGUF" + bytes(64))

    assert isinstance(detect_reader(path), GgufReader)


def test_detects_safetensors_by_content_even_with_a_misleading_extension(tmp_path: Path) -> None:
    body = json.dumps({"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
    path = tmp_path / "model.bin"
    path.write_bytes(struct.pack("<Q", len(body)) + body + bytes(4))

    assert isinstance(detect_reader(path), SafetensorsReader)


def test_rejects_a_file_in_neither_format(tmp_path: Path) -> None:
    path = tmp_path / "notes.txt"
    path.write_text("hello world", encoding="utf-8")

    with pytest.raises(ValueError, match="not in a supported weight format"):
        detect_reader(path)