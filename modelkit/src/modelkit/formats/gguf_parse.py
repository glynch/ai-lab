from dataclasses import dataclass
from enum import IntEnum

from modelkit.formats.binary import ByteReader

MAGIC = b"GGUF"
SUPPORTED_VERSIONS = (2, 3)

type MetadataValue = int | float | bool | str | list[MetadataValue]


class ValueType(IntEnum):
    """The type codes GGUF uses for metadata values."""

    UINT8 = 0
    INT8 = 1
    UINT16 = 2
    INT16 = 3
    UINT32 = 4
    INT32 = 5
    FLOAT32 = 6
    BOOL = 7
    STRING = 8
    ARRAY = 9
    UINT64 = 10
    INT64 = 11
    FLOAT64 = 12


@dataclass(frozen=True)
class GgufHeader:
    """The fixed-size start of a GGUF file."""

    version: int
    tensor_count: int
    metadata_count: int


def read_header(reader: ByteReader) -> GgufHeader:
    """Read and validate the magic text, the version and the two entry counts."""
    magic = reader.read_exact(len(MAGIC))
    if magic != MAGIC:
        raise ValueError(f"not a GGUF file: starts with {magic!r}")
    version = reader.u32()
    if version not in SUPPORTED_VERSIONS:
        raise ValueError(f"unsupported GGUF version {version}")
    return GgufHeader(version, reader.u64(), reader.u64())


def read_value(reader: ByteReader, value_type: ValueType) -> MetadataValue:
    """Read one metadata value of the given type; arrays read recursively."""
    match value_type:
        case ValueType.UINT8:
            return reader.u8()
        case ValueType.INT8:
            return reader.i8()
        case ValueType.UINT16:
            return reader.u16()
        case ValueType.INT16:
            return reader.i16()
        case ValueType.UINT32:
            return reader.u32()
        case ValueType.INT32:
            return reader.i32()
        case ValueType.FLOAT32:
            return reader.f32()
        case ValueType.BOOL:
            return reader.boolean()
        case ValueType.STRING:
            return reader.string()
        case ValueType.UINT64:
            return reader.u64()
        case ValueType.INT64:
            return reader.i64()
        case ValueType.FLOAT64:
            return reader.f64()
        case ValueType.ARRAY:
            element_type = ValueType(reader.u32())
            length = reader.u64()
            return [read_value(reader, element_type) for _ in range(length)]
        case _:
            raise ValueError(f"unknown metadata value type {value_type}")


def read_metadata(reader: ByteReader, count: int) -> dict[str, MetadataValue]:
    """Read count key/value entries: a string key, a type code, then the value."""
    metadata: dict[str, MetadataValue] = {}
    for _ in range(count):
        key = reader.string()
        value_type = ValueType(reader.u32())
        metadata[key] = read_value(reader, value_type)
    return metadata