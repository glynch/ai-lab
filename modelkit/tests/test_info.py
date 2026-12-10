"""Tests for the info command's report."""

import io
from collections.abc import Iterator

from modelkit.config import ModelConfig
from modelkit.formats.gguf_parse import MetadataValue
from modelkit.info import LABEL_WIDTH, Info
from modelkit.layers import (
    FixedStateLayer,
    FullAttention,
    SlidingAttention,
    UnknownLayer,
)
from modelkit.model import Model
from modelkit.tensors import TensorInfo


class FakeModel(Model):
    def __init__(self, config: ModelConfig, tensors: list[TensorInfo] | None = None) -> None:
        self.name = "demo-model"
        self._config = config
        self._tensors = tensors or []

    def tensors(self) -> Iterator[TensorInfo]:
        yield from self._tensors

    def metadata(self) -> dict[str, dict[str, MetadataValue]]:
        return {}

    def config(self) -> ModelConfig:
        return self._config


def run_info(config: ModelConfig, tensors: list[TensorInfo] | None = None) -> str:
    out = io.StringIO()
    Info().run(FakeModel(config, tensors), out)
    return out.getvalue()


def plain_config() -> ModelConfig:
    return ModelConfig(
        architecture="demo",
        context_length=16384,
        embedding_length=128,
        attention_heads=(4, 4),
        layers=(FullAttention(2, 64), FullAttention(2, 64)),
        quantization="Q4_K_M",
    )


def test_info_reports_the_main_settings() -> None:
    text = run_info(plain_config(), [TensorInfo("w", (1000, 1000), "F16")])

    assert "Model demo-model" in text
    assert "demo" in text
    assert "1.00M (all files)" in text
    assert "Q4_K_M" in text
    assert "16,384" in text


def test_info_reports_the_share_of_parameters_in_each_weight_type() -> None:
    tensors = [TensorInfo("a", (900,), "4-bit"), TensorInfo("b", (100,), "BF16")]
    text = run_info(plain_config(), tensors)

    assert f"  {'weight types':<{LABEL_WIDTH}}4-bit 90.0%, BF16 10.0%" in text


def test_info_leaves_out_weight_types_with_a_negligible_share() -> None:
    tensors = [TensorInfo("a", (100_000,), "4-bit"), TensorInfo("b", (10,), "F32")]
    text = run_info(plain_config(), tensors)

    assert "4-bit 100.0%" in text
    assert "F32" not in text


def test_info_says_the_weight_types_are_unknown_when_there_are_no_tensors() -> None:
    text = run_info(plain_config())

    assert f"  {'weight types':<{LABEL_WIDTH}}unknown" in text


def test_info_leaves_out_the_quantization_line_when_the_config_states_none() -> None:
    config = ModelConfig(architecture="demo", context_length=8192)

    assert "quantization" not in run_info(config, [TensorInfo("a", (10,), "BF16")])


def test_info_counts_the_layers_of_each_type() -> None:
    text = run_info(plain_config())

    assert "2 x full attention" in text


def test_info_reports_the_kv_cache_at_each_context_size_up_to_the_limit() -> None:
    text = run_info(plain_config())

    assert "at 8,192 tokens" in text
    assert "8.0 MiB" in text
    assert "at 16,384 tokens" in text
    assert "16.0 MiB" in text
    assert "131,072" not in text


def test_info_shows_a_range_when_layers_differ() -> None:
    config = ModelConfig(
        architecture="demo",
        attention_heads=(4, 8),
        layers=(FullAttention(2, 64), FullAttention(4, 64)),
    )
    text = run_info(config)

    assert "4-8" in text
    assert "2-4" in text


def test_info_describes_sliding_window_layers() -> None:
    config = ModelConfig(
        architecture="demo",
        context_length=8192,
        layers=(SlidingAttention(2, 64, 4), FullAttention(2, 64)),
    )
    text = run_info(config)

    assert "1 x sliding window attention (4 tokens)" in text
    assert "1 x full attention" in text
    assert "counted at their window size" in text


def test_info_says_which_layers_are_left_out_of_the_estimate() -> None:
    config = ModelConfig(
        architecture="demo",
        context_length=8192,
        layers=(
            FullAttention(2, 64),
            FixedStateLayer("linear attention"),
            UnknownLayer("X"),
        ),
    )
    text = run_info(config)

    assert "1 x linear attention" in text
    assert "fixed-size state in 1 layer(s) is not included" in text
    assert "1 layer(s) of unknown type are not included" in text


def test_info_says_so_when_there_is_not_enough_data_for_the_kv_cache() -> None:
    text = run_info(ModelConfig(architecture="demo", context_length=8192))

    assert "not enough data" in text


def test_info_says_so_when_the_model_states_no_settings() -> None:
    assert "no architecture settings found" in run_info(ModelConfig())


def test_info_keeps_a_space_between_a_long_label_and_its_value() -> None:
    config = ModelConfig(
        architecture="demo",
        context_length=1_048_576,
        layers=(FullAttention(2, 64),) * 2,
    )

    assert "at 1,048,576 tokens  " in run_info(config)