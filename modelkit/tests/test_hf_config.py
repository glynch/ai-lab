"""Tests for reading a Hugging Face config.json into a ModelConfig."""

from typing import Any

from modelkit.config import ModelConfig
from modelkit.formats.hf_config import hf_config
from modelkit.layers import (
    FixedStateLayer,
    FullAttention,
    NoCacheLayer,
    SlidingAttention,
    UnknownLayer,
)


def plain() -> dict[str, Any]:
    return {
        "model_type": "qwen2",
        "num_hidden_layers": 4,
        "hidden_size": 896,
        "num_attention_heads": 14,
        "num_key_value_heads": 2,
        "max_position_embeddings": 32768,
        "torch_dtype": "bfloat16",
    }


def local_window() -> dict[str, Any]:
    config = plain()
    config["sliding_window_size"] = 4096
    config["local_layer_ids"] = [0, 1, 3]
    return config


def test_reads_the_basic_settings() -> None:
    config = hf_config(plain())

    assert config.architecture == "qwen2"
    assert config.context_length == 32768
    assert config.embedding_length == 896
    assert config.attention_heads == (14, 14, 14, 14)


def test_head_dim_is_derived_from_hidden_size_and_heads_when_not_stated() -> None:
    assert hf_config(plain()).layers == (FullAttention(2, 64),) * 4


def test_a_stated_head_dim_wins_over_the_derived_one() -> None:
    config = plain()
    config["head_dim"] = 256

    assert hf_config(config).layers == (FullAttention(2, 256),) * 4


def test_missing_kv_heads_fall_back_to_the_attention_heads() -> None:
    config = plain()
    del config["num_key_value_heads"]

    assert hf_config(config).layers == (FullAttention(14, 64),) * 4


def test_settings_are_read_from_a_nested_text_config() -> None:
    config: dict[str, Any] = {
        "model_type": "multimodal",
        "text_config": {
            "num_hidden_layers": 2,
            "hidden_size": 256,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "max_position_embeddings": 1000,
        },
    }
    result = hf_config(config)

    assert result.architecture == "multimodal"
    assert result.context_length == 1000
    assert result.layers == (FullAttention(2, 64),) * 2


def test_a_window_smaller_than_the_context_makes_every_layer_sliding() -> None:
    config = plain()
    config["sliding_window"] = 4096

    assert hf_config(config).layers == (SlidingAttention(2, 64, 4096),) * 4


def test_a_window_as_large_as_the_context_is_ignored() -> None:
    config = plain()
    config["sliding_window"] = 32768

    assert hf_config(config).layers == (FullAttention(2, 64),) * 4


def test_a_window_the_config_says_is_unused_is_ignored() -> None:
    config = plain()
    config["sliding_window"] = 4096
    config["use_sliding_window"] = False

    assert hf_config(config).layers == (FullAttention(2, 64),) * 4


def test_local_layer_ids_mark_exactly_the_listed_layers_as_sliding() -> None:
    assert hf_config(local_window()).layers == (
        SlidingAttention(2, 64, 4096),
        SlidingAttention(2, 64, 4096),
        FullAttention(2, 64),
        SlidingAttention(2, 64, 4096),
    )


def test_sliding_layers_use_their_own_swa_sizes_when_the_config_gives_them() -> None:
    config = local_window()
    config["swa_num_key_value_heads"] = 1
    config["swa_head_dim"] = 32

    assert hf_config(config).layers == (
        SlidingAttention(1, 32, 4096),
        SlidingAttention(1, 32, 4096),
        FullAttention(2, 64),
        SlidingAttention(1, 32, 4096),
    )


def test_local_layer_ids_without_a_window_size_leave_every_layer_full() -> None:
    config = plain()
    config["local_layer_ids"] = [0, 1]

    assert hf_config(config).layers == (FullAttention(2, 64),) * 4


def test_local_layer_ids_that_are_not_integers_are_ignored() -> None:
    config = plain()
    config["sliding_window_size"] = 4096
    config["local_layer_ids"] = ["a", "b"]

    assert hf_config(config).layers == (FullAttention(2, 64),) * 4


def test_a_local_window_as_large_as_the_context_is_ignored() -> None:
    config = local_window()
    config["sliding_window_size"] = 32768

    assert hf_config(config).layers == (FullAttention(2, 64),) * 4


def test_a_local_layer_id_on_a_non_attention_layer_is_ignored() -> None:
    config = local_window()
    config["layer_types"] = ["linear_attention"] * 3 + ["full_attention"]

    assert hf_config(config).layers == (
        FixedStateLayer("linear attention"),
        FixedStateLayer("linear attention"),
        FixedStateLayer("linear attention"),
        SlidingAttention(2, 64, 4096),
    )


def test_layer_types_separate_full_and_linear_attention() -> None:
    config = plain()
    config["layer_types"] = ["linear_attention"] * 3 + ["full_attention"]

    assert hf_config(config).layers == (
        FixedStateLayer("linear attention"),
        FixedStateLayer("linear attention"),
        FixedStateLayer("linear attention"),
        FullAttention(2, 64),
    )


def test_an_unrecognised_layer_type_becomes_an_unknown_layer() -> None:
    config = plain()
    config["layer_types"] = ["full_attention", "weird", "full_attention", "full_attention"]
    layers = hf_config(config).layers

    assert layers is not None
    assert layers[1] == UnknownLayer("weird")
    assert layers[0] == FullAttention(2, 64)


def test_the_hybrid_pattern_separates_attention_mamba_and_feed_forward_layers() -> None:
    config = plain()
    config["hybrid_override_pattern"] = "ME*M"

    assert hf_config(config).layers == (
        FixedStateLayer("mamba"),
        NoCacheLayer(),
        FullAttention(2, 64),
        FixedStateLayer("mamba"),
    )


def test_an_unrecognised_pattern_letter_becomes_an_unknown_layer() -> None:
    config = plain()
    config["hybrid_override_pattern"] = "ME*X"
    layers = hf_config(config).layers

    assert layers is not None
    assert layers[3] == UnknownLayer("X")


def test_a_layer_list_of_the_wrong_length_marks_every_layer_unknown() -> None:
    config = plain()
    config["layer_types"] = ["full_attention"] * 3
    layers = hf_config(config).layers

    assert layers is not None
    assert len(layers) == 4
    assert all(isinstance(layer, UnknownLayer) for layer in layers)
    first = layers[0]
    assert isinstance(first, UnknownLayer)
    assert "3 entries for 4 layers" in first.description


def test_quantization_is_described_with_its_bits_mode_and_group_size() -> None:
    config = plain()
    config["quantization"] = {"group_size": 64, "bits": 4, "mode": "affine"}

    assert hf_config(config).quantization == "4-bit affine, group 64"


def test_quantization_without_a_mode_leaves_it_out() -> None:
    config = plain()
    config["quantization"] = {"group_size": 64, "bits": 6}

    assert hf_config(config).quantization == "6-bit, group 64"


def test_per_layer_quantization_overrides_are_ignored() -> None:
    config = plain()
    config["quantization"] = {
        "group_size": 64,
        "bits": 4,
        "mode": "affine",
        "language_model.model.layers.0.mlp.gate": {"group_size": 64, "bits": 8},
    }

    assert hf_config(config).quantization == "4-bit affine, group 64"


def test_a_stored_dtype_is_not_reported_as_a_quantization() -> None:
    config = plain()
    config["dtype"] = "float16"

    assert hf_config(config).quantization is None


def test_without_a_quantization_block_the_value_is_none() -> None:
    config = plain()
    del config["torch_dtype"]

    assert hf_config(config).quantization is None


def test_a_missing_layer_count_gives_no_layers() -> None:
    config = plain()
    del config["num_hidden_layers"]
    result = hf_config(config)

    assert result.layers is None
    assert result.attention_heads is None


def test_attention_layers_without_head_sizes_give_no_layers() -> None:
    assert hf_config({"model_type": "x", "num_hidden_layers": 2}).layers is None


def test_a_config_without_a_model_type_gives_an_empty_config() -> None:
    config = plain()
    del config["model_type"]

    assert hf_config(config) == ModelConfig()