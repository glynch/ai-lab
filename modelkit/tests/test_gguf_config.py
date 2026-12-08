from modelkit.config import ModelConfig
from modelkit.formats.gguf_config import gguf_config
from modelkit.formats.gguf_parse import MetadataValue
from modelkit.layers import FullAttention, SlidingAttention


def qwen_like() -> dict[str, MetadataValue]:
    return {
        "general.architecture": "qwen2",
        "general.file_type": 15,
        "qwen2.block_count": 4,
        "qwen2.context_length": 32768,
        "qwen2.embedding_length": 896,
        "qwen2.attention.head_count": 14,
        "qwen2.attention.head_count_kv": 2,
    }


def test_reads_the_basic_settings() -> None:
    config = gguf_config(qwen_like())

    assert config.architecture == "qwen2"
    assert config.context_length == 32768
    assert config.embedding_length == 896
    assert config.quantization == "Q4_K_M"


def test_a_single_head_count_is_repeated_for_every_layer() -> None:
    config = gguf_config(qwen_like())

    assert config.attention_heads == (14, 14, 14, 14)
    assert config.layers == (FullAttention(2, 64),) * 4


def test_per_layer_head_lists_are_kept_as_they_are() -> None:
    metadata = qwen_like()
    metadata["qwen2.attention.head_count"] = [8, 8, 16, 16]
    metadata["qwen2.attention.head_count_kv"] = [2, 2, 4, 4]
    metadata["qwen2.attention.key_length"] = 64
    config = gguf_config(metadata)

    assert config.attention_heads == (8, 8, 16, 16)
    assert config.layers == (
        FullAttention(2, 64),
        FullAttention(2, 64),
        FullAttention(4, 64),
        FullAttention(4, 64),
    )


def test_missing_kv_heads_fall_back_to_the_attention_heads() -> None:
    metadata = qwen_like()
    del metadata["qwen2.attention.head_count_kv"]

    assert gguf_config(metadata).layers == (FullAttention(14, 64),) * 4


def test_head_dim_is_derived_from_embedding_and_heads_when_not_stated() -> None:
    config = gguf_config(qwen_like())

    assert config.layers is not None
    assert config.layers[0] == FullAttention(2, 64)


def test_a_stated_key_length_wins_over_the_derived_head_dim() -> None:
    metadata = qwen_like()
    metadata["qwen2.attention.key_length"] = 128

    assert gguf_config(metadata).layers == (FullAttention(2, 128),) * 4


def test_the_sliding_pattern_marks_which_layers_use_the_window() -> None:
    metadata = qwen_like()
    metadata["qwen2.attention.sliding_window"] = 1024
    metadata["qwen2.attention.sliding_window_pattern"] = [True, True, True, False]

    assert gguf_config(metadata).layers == (
        SlidingAttention(2, 64, 1024),
        SlidingAttention(2, 64, 1024),
        SlidingAttention(2, 64, 1024),
        FullAttention(2, 64),
    )


def test_a_sliding_pattern_of_the_wrong_length_is_ignored() -> None:
    metadata = qwen_like()
    metadata["qwen2.attention.sliding_window"] = 1024
    metadata["qwen2.attention.sliding_window_pattern"] = [True]

    assert gguf_config(metadata).layers == (FullAttention(2, 64),) * 4


def test_without_sliding_window_settings_every_layer_is_full_attention() -> None:
    assert gguf_config(qwen_like()).layers == (FullAttention(2, 64),) * 4


def test_an_unknown_file_type_is_reported_by_number() -> None:
    metadata = qwen_like()
    metadata["general.file_type"] = 99

    assert gguf_config(metadata).quantization == "unknown (99)"


def test_absent_values_are_none() -> None:
    config = gguf_config({"general.architecture": "mystery"})

    assert config.architecture == "mystery"
    assert config.attention_heads is None
    assert config.layers is None
    assert config.quantization is None


def test_metadata_without_an_architecture_gives_an_empty_config() -> None:
    assert gguf_config({"something.else": 1}) == ModelConfig()