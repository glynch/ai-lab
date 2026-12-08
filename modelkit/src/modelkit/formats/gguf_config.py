from modelkit.config import ModelConfig
from modelkit.formats.gguf_parse import MetadataValue
from modelkit.layers import FullAttention, Layer, SlidingAttention

# general.file_type -> quantization name (llama.cpp's LLAMA_FTYPE values,
# listed from memory; unknown values are reported as numbers).
FILE_TYPES: dict[int, str] = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0",
    9: "Q5_1", 10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L",
    14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K",
}


def _int(value: MetadataValue | None) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _int_list(value: MetadataValue | None) -> tuple[int, ...] | None:
    if isinstance(value, list) and value and all(
        isinstance(item, int) and not isinstance(item, bool) for item in value
    ):
        return tuple(item for item in value if isinstance(item, int))
    return None


def _bool_list(value: MetadataValue | None) -> tuple[bool, ...] | None:
    if isinstance(value, list) and value and all(isinstance(item, bool) for item in value):
        return tuple(item for item in value if isinstance(item, bool))
    return None


def _per_layer(value: MetadataValue | None, layers: int | None) -> tuple[int, ...] | None:
    """Return one value per layer from a list, or a single number repeated for every layer."""
    listed = _int_list(value)
    if listed is not None:
        return listed
    single = _int(value)
    if single is not None and layers is not None:
        return (single,) * layers
    return None


def _build_layers(
    kv_heads: tuple[int, ...] | None,
    head_dim: int | None,
    window: int | None,
    pattern: tuple[bool, ...] | None,
) -> tuple[Layer, ...] | None:
    """One attention layer per entry of kv_heads; sliding where the pattern says so."""
    if kv_heads is None or head_dim is None:
        return None
    flags: tuple[bool, ...] = pattern if pattern is not None and len(pattern) == len(kv_heads) else ()
    layers: list[Layer] = []
    for index, heads in enumerate(kv_heads):
        if window is not None and flags and flags[index]:
            layers.append(SlidingAttention(heads, head_dim, window))
        else:
            layers.append(FullAttention(heads, head_dim))
    return tuple(layers)


def gguf_config(metadata: dict[str, MetadataValue]) -> ModelConfig:
    """Build a ModelConfig from GGUF metadata, leaving unstated values as None."""
    architecture = metadata.get("general.architecture")
    if not isinstance(architecture, str):
        return ModelConfig()

    def key(name: str) -> MetadataValue | None:
        return metadata.get(f"{architecture}.{name}")

    block_count = _int(key("block_count"))
    embedding = _int(key("embedding_length"))
    heads = _per_layer(key("attention.head_count"), block_count)
    kv_heads = _per_layer(key("attention.head_count_kv"), block_count) or heads

    head_dim = _int(key("attention.key_length"))
    if head_dim is None and embedding is not None and heads:
        head_dim = embedding // heads[0]

    file_type = _int(metadata.get("general.file_type"))
    quantization = None if file_type is None else FILE_TYPES.get(file_type, f"unknown ({file_type})")

    return ModelConfig(
        architecture=architecture,
        context_length=_int(key("context_length")),
        embedding_length=embedding,
        attention_heads=heads,
        layers=_build_layers(
            kv_heads,
            head_dim,
            _int(key("attention.sliding_window")),
            _bool_list(key("attention.sliding_window_pattern")),
        ),
        quantization=quantization,
    )