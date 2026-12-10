import io
import json
import struct
from pathlib import Path

from modelkit.formats.binary import ByteReader
from modelkit.formats.gguf_tensors import byte_size, read_tensor_info
from modelkit.formats.safetensors_format import SafetensorsReader
from modelkit.tensors import TensorInfo


def gguf_tensor(dimensions: list[int], type_code: int) -> TensorInfo:
    data = (
        struct.pack("<Q", 1)
        + b"t"
        + struct.pack("<I", len(dimensions))
        + b"".join(struct.pack("<Q", dimension) for dimension in dimensions)
        + struct.pack("<IQ", type_code, 0)
    )
    return read_tensor_info(ByteReader(io.BytesIO(data)))


def test_byte_size_does_not_affect_equality() -> None:
    assert TensorInfo("a", (1,), "F32", 4) == TensorInfo("a", (1,), "F32")


def test_byte_size_defaults_to_none() -> None:
    assert TensorInfo("a", (1,), "F32").byte_size is None


def test_gguf_f16_tensor_takes_two_bytes_per_value() -> None:
    assert gguf_tensor([896, 896], 1).byte_size == 896 * 896 * 2


def test_gguf_q4_k_tensor_takes_one_block_per_256_values() -> None:
    assert gguf_tensor([256], 12).byte_size == 144
    assert gguf_tensor([256, 3], 12).byte_size == 3 * 144


def test_byte_size_is_none_when_values_do_not_fill_whole_blocks() -> None:
    assert byte_size("Q4_K", 100) is None


def test_byte_size_is_none_for_an_unknown_type() -> None:
    assert byte_size("TYPE_99", 10) is None


def test_safetensors_byte_sizes_come_from_the_data_offsets(tmp_path: Path) -> None:
    header = {
        "a": {"dtype": "F16", "shape": [2, 3], "data_offsets": [0, 12]},
        "b": {"dtype": "F32", "shape": [3], "data_offsets": [12, 24]},
        "c": {"dtype": "F32", "shape": [1]},
    }
    body = json.dumps(header).encode()
    path = tmp_path / "model.safetensors"
    path.write_bytes(struct.pack("<Q", len(body)) + body + bytes(24))

    assert [t.byte_size for t in SafetensorsReader().tensors(path)] == [12, 12, None]