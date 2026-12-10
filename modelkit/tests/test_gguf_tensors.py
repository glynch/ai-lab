import io
import struct

import pytest

from modelkit.formats.binary import ByteReader
from modelkit.formats.gguf_tensors import read_tensor_info, read_tensor_infos, type_name
from modelkit.tensors import TensorInfo


def reader_for(data: bytes) -> ByteReader:
    return ByteReader(io.BytesIO(data))


def tensor_bytes(name: str, dimensions: list[int], type_code: int, offset: int = 0) -> bytes:
    encoded = name.encode()
    return (
        struct.pack("<Q", len(encoded))
        + encoded
        + struct.pack("<I", len(dimensions))
        + b"".join(struct.pack("<Q", dimension) for dimension in dimensions)
        + struct.pack("<IQ", type_code, offset)
    )


def test_read_tensor_info_returns_name_shape_and_type() -> None:
    reader = reader_for(tensor_bytes("blk.0.attn_q.weight", [896, 896], 1))

    assert read_tensor_info(reader) == TensorInfo("blk.0.attn_q.weight", (896, 896), "F16")


def test_read_tensor_info_names_quantised_and_bf16_types() -> None:
    reader = reader_for(tensor_bytes("a", [32], 12) + tensor_bytes("b", [32], 30))

    assert [info.dtype for info in read_tensor_infos(reader, 2)] == ["Q4_K", "BF16"]


def test_type_code_39_is_mxfp4() -> None:
    assert type_name(39) == "MXFP4"


def test_mxfp4_takes_17_bytes_per_block_of_32_values() -> None:
    reader = reader_for(tensor_bytes("blk.0.ffn_down_exps.weight", [64], 39))

    assert read_tensor_info(reader).byte_size == 34


def test_an_unknown_type_code_is_reported_by_number() -> None:
    assert type_name(99) == "TYPE_99"


def test_read_tensor_infos_reads_each_tensor_in_order() -> None:
    reader = reader_for(
        tensor_bytes("token_embd.weight", [896, 151936], 1)
        + tensor_bytes("output_norm.weight", [896], 0, offset=4096)
    )

    assert read_tensor_infos(reader, 2) == [
        TensorInfo("token_embd.weight", (896, 151936), "F16"),
        TensorInfo("output_norm.weight", (896,), "F32"),
    ]


def test_read_tensor_info_rejects_an_implausible_dimension_count() -> None:
    reader = reader_for(tensor_bytes("bad", list(range(1, 10)), 0))

    with pytest.raises(ValueError, match="dimensions"):
        read_tensor_info(reader)