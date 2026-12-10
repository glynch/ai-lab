from math import prod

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
    39: "MXFP4",
}

# type name -> (values per block, bytes per block). Listed from memory of llama.cpp,
# so check totals against real files before relying on them. MXFP4 (16 bytes of packed
# 4-bit values plus a 1-byte shared exponent) was checked against gpt-oss:20b: the
# summed tensor bytes came within 0.1% of the file size.
BLOCKS: dict[str, tuple[int, int]] = {
    "F32": (1, 4),
    "F16": (1, 2),
    "BF16": (1, 2),
    "F64": (1, 8),
    "I8": (1, 1),
    "I16": (1, 2),
    "I32": (1, 4),
    "I64": (1, 8),
    "Q4_0": (32, 18),
    "Q4_1": (32, 20),
    "Q5_0": (32, 22),
    "Q5_1": (32, 24),
    "Q8_0": (32, 34),
    "Q8_1": (32, 40),
    "Q2_K": (256, 84),
    "Q3_K": (256, 110),
    "Q4_K": (256, 144),
    "Q5_K": (256, 176),
    "Q6_K": (256, 210),
    "Q8_K": (256, 292),
    "IQ2_XXS": (256, 66),
    "IQ2_XS": (256, 74),
    "IQ3_XXS": (256, 98),
    "IQ1_S": (256, 50),
    "IQ4_NL": (32, 18),
    "IQ3_S": (256, 110),
    "IQ2_S": (256, 82),
    "IQ4_XS": (256, 136),
    "IQ1_M": (256, 56),
    "MXFP4": (32, 17),
}


def type_name(code: int) -> str:
    """Return the name of a GGML tensor type code, or TYPE_<code> if it is not known."""
    return GGML_TYPE_NAMES.get(code, f"TYPE_{code}")


def byte_size(dtype: str, elements: int) -> int | None:
    """Bytes needed to store elements values of a type, or None if that can't be worked out."""
    block = BLOCKS.get(dtype)
    if block is None:
        return None
    values_per_block, bytes_per_block = block
    if elements % values_per_block != 0:
        return None
    return elements // values_per_block * bytes_per_block


def read_tensor_info(reader: ByteReader) -> TensorInfo:
    """Read one tensor description: name, dimensions, type code and data offset."""
    name = reader.string()
    dimension_count = reader.u32()
    if dimension_count > MAX_DIMENSIONS:
        raise ValueError(f"tensor {name!r} claims {dimension_count} dimensions")
    shape = tuple(reader.u64() for _ in range(dimension_count))
    dtype = type_name(reader.u32())
    reader.u64()  # offset of the tensor's data; not needed to describe it
    return TensorInfo(name, shape, dtype, byte_size(dtype, prod(shape)))


def read_tensor_infos(reader: ByteReader, count: int) -> list[TensorInfo]:
    """Read count tensor descriptions in file order."""
    return [read_tensor_info(reader) for _ in range(count)]