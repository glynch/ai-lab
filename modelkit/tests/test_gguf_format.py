import struct
from pathlib import Path

from modelkit.formats.gguf_format import GgufReader
from modelkit.formats.safetensors_format import SafetensorsReader
from modelkit.tensors import TensorInfo

STRING_TYPE = 8
UINT32_TYPE = 4


def gguf_string(text: str) -> bytes:
    encoded = text.encode()
    return struct.pack("<Q", len(encoded)) + encoded


def tensor_bytes(name: str, dimensions: list[int], type_code: int) -> bytes:
    return (
        gguf_string(name)
        + struct.pack("<I", len(dimensions))
        + b"".join(struct.pack("<Q", dimension) for dimension in dimensions)
        + struct.pack("<IQ", type_code, 0)
    )


def write_gguf(path: Path) -> None:
    metadata = (
        gguf_string("general.architecture")
        + struct.pack("<I", STRING_TYPE)
        + gguf_string("qwen2")
        + gguf_string("qwen2.block_count")
        + struct.pack("<I", UINT32_TYPE)
        + struct.pack("<I", 24)
    )
    tensors = tensor_bytes("token_embd.weight", [896, 1000], 1) + tensor_bytes(
        "output_norm.weight", [896], 0
    )
    header = struct.pack("<4sIQQ", b"GGUF", 3, 2, 2)
    path.write_bytes(header + metadata + tensors)


def test_tensors_reads_every_description_after_the_metadata(tmp_path: Path) -> None:
    path = tmp_path / "model.gguf"
    write_gguf(path)

    assert list(GgufReader().tensors(path)) == [
        TensorInfo("token_embd.weight", (896, 1000), "F16"),
        TensorInfo("output_norm.weight", (896,), "F32"),
    ]


def test_metadata_returns_the_key_value_pairs(tmp_path: Path) -> None:
    path = tmp_path / "model.gguf"
    write_gguf(path)

    assert GgufReader().metadata(path) == {
        "general.architecture": "qwen2",
        "qwen2.block_count": 24,
    }


def test_matches_a_gguf_file_and_the_safetensors_reader_does_not(tmp_path: Path) -> None:
    path = tmp_path / "model.gguf"
    write_gguf(path)

    assert GgufReader().matches(path)
    assert not SafetensorsReader().matches(path)


def test_does_not_match_a_file_without_the_gguf_magic(tmp_path: Path) -> None:
    path = tmp_path / "other"
    path.write_bytes(b"not gguf at all")

    assert not GgufReader().matches(path)


def test_does_not_match_an_empty_file(tmp_path: Path) -> None:
    path = tmp_path / "empty"
    path.write_bytes(b"")

    assert not GgufReader().matches(path)