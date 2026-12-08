from modelkit.formats.binary import ByteReader
from modelkit.tensors import TensorInfo

MAX_DIMENSIONS = 8  # sanity limit; GGUF tensors have at most 4 dimensions

GGML_TYPE_NAMES: dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    16: "IQ2_XXS",
    17: "IQ2_XS",
    18: "IQ3_XXS",
    19: "IQ1_S",
    20: "IQ4_NL",
    21: "IQ3_S",
    22: "IQ2_S",
    23: "IQ4_XS",
    24: "I8",
    25: "I16",
    26: "I32",
    27: "I64",
    28: "F64",
    29: "IQ1_M",
    30: "BF16",
}


def type_name(code: int) -> str:
    """Return the name of a GGML tensor type code, or TYPE_<code> if it is not known."""
    return GGML_TYPE_NAMES.get(code, f"TYPE_{code}")


def read_tensor_info(reader: ByteReader) -> TensorInfo:
    """Read one tensor description: name, dimensions, type code and data offset."""
    name = reader.string()
    dimension_count = reader.u32()
    if dimension_count > MAX_DIMENSIONS:
        raise ValueError(f"tensor {name!r} claims {dimension_count} dimensions")
    shape = tuple(reader.u64() for _ in range(dimension_count))
    type_code = reader.u32()
    reader.u64()  # offset of the tensor's data; not needed to describe it
    return TensorInfo(name, shape, type_name(type_code))


def read_tensor_infos(reader: ByteReader, count: int) -> list[TensorInfo]:
    """Read count tensor descriptions in file order."""
    return [read_tensor_info(reader) for _ in range(count)]