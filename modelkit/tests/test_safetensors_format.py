import json
import struct
from pathlib import Path

from modelkit.formats.safetensors_format import SafetensorsReader
from modelkit.tensors import TensorInfo


def write_safetensors(path: Path, header: dict[str, object]) -> None:
    body = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(body)) + body + bytes(24))


def sample_header() -> dict[str, object]:
    return {
        "__metadata__": {"format": "pt"},
        "w": {"dtype": "BF16", "shape": [2, 3], "data_offsets": [0, 12]},
        "b": {"dtype": "F32", "shape": [3], "data_offsets": [12, 24]},
    }


def test_tensors_lists_every_tensor_and_skips_the_metadata_entry(tmp_path: Path) -> None:
    path = tmp_path / "model.safetensors"
    write_safetensors(path, sample_header())

    assert list(SafetensorsReader().tensors(path)) == [
        TensorInfo("w", (2, 3), "BF16"),
        TensorInfo("b", (3,), "F32"),
    ]


def test_matches_a_valid_safetensors_file(tmp_path: Path) -> None:
    path = tmp_path / "model.safetensors"
    write_safetensors(path, sample_header())

    assert SafetensorsReader().matches(path)


def test_does_not_match_a_gguf_file(tmp_path: Path) -> None:
    path = tmp_path / "model.gguf"
    path.write_bytes(b"GGUF" + bytes(64))

    assert not SafetensorsReader().matches(path)


def test_does_not_match_a_file_that_is_too_short(tmp_path: Path) -> None:
    path = tmp_path / "tiny"
    path.write_bytes(b"{")

    assert not SafetensorsReader().matches(path)


def test_does_not_match_a_header_length_larger_than_the_file(tmp_path: Path) -> None:
    path = tmp_path / "bad"
    path.write_bytes(struct.pack("<Q", 10**12) + b"{" + bytes(16))

    assert not SafetensorsReader().matches(path)