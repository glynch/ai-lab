import io
import struct

import pytest

from modelkit.formats.binary import ByteReader
from modelkit.formats.gguf_parse import (
    GgufHeader,
    MetadataValue,
    ValueType,
    read_header,
    read_metadata,
    read_value,
)


def reader_for(data: bytes) -> ByteReader:
    return ByteReader(io.BytesIO(data))


def gguf_string(text: str) -> bytes:
    encoded = text.encode()
    return struct.pack("<Q", len(encoded)) + encoded


def test_read_header_returns_the_version_and_counts() -> None:
    reader = reader_for(struct.pack("<4sIQQ", b"GGUF", 3, 291, 25))

    assert read_header(reader) == GgufHeader(version=3, tensor_count=291, metadata_count=25)


def test_read_header_rejects_a_file_with_the_wrong_magic() -> None:
    reader = reader_for(struct.pack("<4sIQQ", b"GGML", 3, 1, 1))

    with pytest.raises(ValueError, match="not a GGUF file"):
        read_header(reader)


def test_read_header_rejects_an_unsupported_version() -> None:
    reader = reader_for(struct.pack("<4sIII", b"GGUF", 1, 1, 1))

    with pytest.raises(ValueError, match="unsupported GGUF version"):
        read_header(reader)


@pytest.mark.parametrize(
    ("value_type", "data", "expected"),
    [
        (ValueType.UINT8, struct.pack("<B", 200), 200),
        (ValueType.INT8, struct.pack("<b", -5), -5),
        (ValueType.UINT16, struct.pack("<H", 60000), 60000),
        (ValueType.INT16, struct.pack("<h", -300), -300),
        (ValueType.UINT32, struct.pack("<I", 7), 7),
        (ValueType.INT32, struct.pack("<i", -7), -7),
        (ValueType.FLOAT32, struct.pack("<f", 1.5), 1.5),
        (ValueType.BOOL, struct.pack("<B", 1), True),
        (ValueType.STRING, gguf_string("qwen2"), "qwen2"),
        (ValueType.UINT64, struct.pack("<Q", 2**40), 2**40),
        (ValueType.INT64, struct.pack("<q", -(2**40)), -(2**40)),
        (ValueType.FLOAT64, struct.pack("<d", 2.25), 2.25),
    ],
)
def test_read_value_reads_each_scalar_type(
    value_type: ValueType, data: bytes, expected: MetadataValue
) -> None:
    assert read_value(reader_for(data), value_type) == expected


def test_read_value_reads_an_array_of_integers() -> None:
    data = struct.pack("<IQ", ValueType.UINT32, 3) + struct.pack("<3I", 1, 2, 3)

    assert read_value(reader_for(data), ValueType.ARRAY) == [1, 2, 3]


def test_read_value_reads_an_array_of_strings() -> None:
    data = struct.pack("<IQ", ValueType.STRING, 2) + gguf_string("a") + gguf_string("bc")

    assert read_value(reader_for(data), ValueType.ARRAY) == ["a", "bc"]


def test_read_metadata_reads_every_key_value_pair() -> None:
    data = (
        gguf_string("general.architecture")
        + struct.pack("<I", ValueType.STRING)
        + gguf_string("qwen2")
        + gguf_string("qwen2.block_count")
        + struct.pack("<I", ValueType.UINT32)
        + struct.pack("<I", 24)
    )

    assert read_metadata(reader_for(data), 2) == {
        "general.architecture": "qwen2",
        "qwen2.block_count": 24,
    }


def test_read_metadata_rejects_an_unknown_value_type() -> None:
    data = gguf_string("key") + struct.pack("<I", 99)

    with pytest.raises(ValueError):
        read_metadata(reader_for(data), 1)