from typing import Any

from modelkit.quantization import (
    MlxQuantization,
    ParameterGroupQuantization,
    QuantSetting,
    parse_quantization,
    unpack,
)
from modelkit.tensors import TensorInfo

FOUR_BIT = MlxQuantization(QuantSetting(bits=4, group_size=64))
SIX_BIT = MlxQuantization(QuantSetting(bits=6, group_size=64))
GROUPS = ParameterGroupQuantization(
    {
        "e.w13_weight": QuantSetting(4, 16, "nvfp4"),
        "f.w13_weight": QuantSetting(8, 32, "mxfp8"),
    }
)


def quantised(prefix: str, rows: tuple[int, ...], packed_columns: int, groups: int) -> list[TensorInfo]:
    return [
        TensorInfo(f"{prefix}.weight", (*rows, packed_columns), "U32"),
        TensorInfo(f"{prefix}.scales", (*rows, groups), "BF16"),
        TensorInfo(f"{prefix}.biases", (*rows, groups), "BF16"),
    ]


def grouped(
    name: str,
    rows: tuple[int, ...],
    packed: int,
    scales: int,
    extras: tuple[str, ...] = (),
) -> list[TensorInfo]:
    tensors = [
        TensorInfo(name, (*rows, packed), "U32"),
        TensorInfo(name + "_scale", (*rows, scales), "U8"),
    ]
    tensors.extend(TensorInfo(name + suffix, (rows[0],), "F32") for suffix in extras)
    return tensors


def parameter_group_config() -> dict[str, Any]:
    return {
        "quant_method": "demo",
        "model": {
            "parameter_groups": [
                {"compute_dtype": "float32", "weight_block_shape": [], "tensors": ["a"]},
                {
                    "compute_dtype": "nvfp4",
                    "weight_block_shape": [1, 16],
                    "tensors": ["e.w13_weight", "e.w2_weight"],
                },
                {
                    "compute_dtype": "mxfp8",
                    "weight_block_shape": [32, 32],
                    "tensors": ["f.w13_weight"],
                },
            ]
        },
    }


def test_a_setting_is_labelled_by_its_bits_unless_it_has_a_format_name() -> None:
    assert QuantSetting(4, 64).label == "4-bit"
    assert QuantSetting(4, 16, "nvfp4").label == "nvfp4"


def test_a_four_bit_weight_gets_its_logical_shape_and_loses_its_scales_and_biases() -> None:
    assert unpack(quantised("a", (4,), 16, 2), FOUR_BIT) == [TensorInfo("a.weight", (4, 128), "4-bit")]


def test_a_six_bit_weight_is_unpacked_with_the_six_bit_layout() -> None:
    assert unpack(quantised("a", (4,), 24, 2), SIX_BIT) == [TensorInfo("a.weight", (4, 128), "6-bit")]


def test_a_stack_of_expert_weights_keeps_its_leading_dimensions() -> None:
    assert unpack(quantised("e", (8, 4), 16, 2), FOUR_BIT) == [TensorInfo("e.weight", (8, 4, 128), "4-bit")]


def test_the_logical_element_count_is_the_number_of_scales_times_the_group_size() -> None:
    (weight,) = unpack(quantised("a", (4,), 24, 2), SIX_BIT)

    assert weight.element_count == 4 * 2 * 64


def test_a_layer_can_override_the_default_bit_width() -> None:
    scheme = MlxQuantization(QuantSetting(4, 64), {"m.gate": QuantSetting(8, 64)})
    tensors = quantised("m.gate", (4,), 32, 2) + quantised("m.up", (4,), 16, 2)

    assert unpack(tensors, scheme) == [
        TensorInfo("m.gate.weight", (4, 128), "8-bit"),
        TensorInfo("m.up.weight", (4, 128), "4-bit"),
    ]


def test_tensors_without_scales_are_left_as_they_are_and_order_is_kept() -> None:
    norm = TensorInfo("norm.weight", (128,), "BF16")
    tensors = [norm, *quantised("a", (4,), 16, 2)]

    assert unpack(tensors, FOUR_BIT) == [norm, TensorInfo("a.weight", (4, 128), "4-bit")]


def test_a_weight_whose_sizes_do_not_fit_the_rule_is_left_as_stored() -> None:
    tensors = quantised("bad", (4,), 17, 2)

    assert unpack(tensors, FOUR_BIT) == tensors


def test_a_weight_with_mismatched_row_counts_is_left_as_stored() -> None:
    tensors = [
        TensorInfo("w.weight", (4, 16), "U32"),
        TensorInfo("w.scales", (5, 2), "BF16"),
    ]

    assert unpack(tensors, FOUR_BIT) == tensors


def test_a_weight_that_is_not_packed_is_left_alone_even_with_a_scales_tensor() -> None:
    tensors = [
        TensorInfo("w.weight", (4, 128), "BF16"),
        TensorInfo("w.scales", (4, 2), "BF16"),
    ]

    assert unpack(tensors, FOUR_BIT) == tensors


def test_a_scales_tensor_with_no_weight_beside_it_is_kept() -> None:
    tensors = [TensorInfo("x.scales", (2,), "BF16")]

    assert unpack(tensors, FOUR_BIT) == tensors


def test_a_logical_tensor_carries_the_bytes_of_its_weight_scales_and_biases() -> None:
    tensors = [
        TensorInfo("a.weight", (4, 16), "U32", 256),
        TensorInfo("a.scales", (4, 2), "BF16", 16),
        TensorInfo("a.biases", (4, 2), "BF16", 16),
    ]

    assert unpack(tensors, FOUR_BIT)[0].byte_size == 288


def test_a_logical_tensor_has_no_byte_size_when_a_part_is_unknown() -> None:
    tensors = [
        TensorInfo("a.weight", (4, 16), "U32", 256),
        TensorInfo("a.scales", (4, 2), "BF16"),
        TensorInfo("a.biases", (4, 2), "BF16", 16),
    ]

    assert unpack(tensors, FOUR_BIT)[0].byte_size is None


def test_a_four_bit_float_weight_gets_its_format_name_and_logical_shape() -> None:
    assert unpack(grouped("e.w13_weight", (2, 4), 6, 3), GROUPS) == [
        TensorInfo("e.w13_weight", (2, 4, 48), "nvfp4")
    ]


def test_an_eight_bit_float_weight_is_unpacked_with_its_own_group_size() -> None:
    assert unpack(grouped("f.w13_weight", (2, 4), 16, 2), GROUPS) == [
        TensorInfo("f.w13_weight", (2, 4, 64), "mxfp8")
    ]


def test_the_extra_tensors_of_a_group_weight_are_dropped() -> None:
    tensors = grouped(
        "e.w13_weight",
        (2, 4),
        6,
        3,
        extras=("_amax", "_outer_scale_denominator"),
    )

    assert unpack(tensors, GROUPS) == [TensorInfo("e.w13_weight", (2, 4, 48), "nvfp4")]


def test_a_group_quantised_tensor_carries_the_bytes_of_its_scales_and_extras() -> None:
    tensors = [
        TensorInfo("e.w13_weight", (2, 4, 6), "U32", 192),
        TensorInfo("e.w13_weight_scale", (2, 4, 3), "U8", 24),
        TensorInfo("e.w13_weight_amax", (2,), "F32", 8),
        TensorInfo("e.w13_weight_outer_scale_denominator", (1,), "F32", 4),
    ]

    assert unpack(tensors, GROUPS)[0].byte_size == 228


def test_a_tensor_the_config_does_not_list_is_left_alone() -> None:
    tensors = grouped("other_weight", (2, 4), 6, 3)

    assert unpack(tensors, GROUPS) == tensors


def test_a_group_weight_whose_sizes_do_not_fit_is_left_as_stored() -> None:
    tensors = grouped("e.w13_weight", (2, 4), 7, 3)

    assert unpack(tensors, GROUPS) == tensors


def test_parse_reads_the_default_setting() -> None:
    config = {"quantization": {"group_size": 64, "bits": 4, "mode": "affine"}}

    assert parse_quantization(config) == MlxQuantization(QuantSetting(4, 64))


def test_parse_reads_per_layer_overrides() -> None:
    scheme = parse_quantization(
        {
            "quantization": {
                "group_size": 64,
                "bits": 4,
                "mode": "affine",
                "model.layers.0.mlp.gate": {"group_size": 64, "bits": 8},
            }
        }
    )

    assert isinstance(scheme, MlxQuantization)
    assert scheme.setting_for("model.layers.0.mlp.gate") == QuantSetting(8, 64)
    assert scheme.setting_for("model.layers.0.other") == QuantSetting(4, 64)


def test_parse_looks_inside_a_nested_text_config() -> None:
    scheme = parse_quantization({"text_config": {"quantization": {"group_size": 32, "bits": 8}}})

    assert scheme == MlxQuantization(QuantSetting(8, 32))


def test_parse_returns_none_without_a_quantization_block() -> None:
    assert parse_quantization({"model_type": "x"}) is None


def test_parse_returns_none_when_the_block_lacks_bits_or_group_size() -> None:
    assert parse_quantization({"quantization": {"bits": 4}}) is None


def test_parse_reads_the_tensor_lists_of_the_parameter_groups() -> None:
    assert parse_quantization(parameter_group_config()) == ParameterGroupQuantization(
        {
            "e.w13_weight": QuantSetting(4, 16, "nvfp4"),
            "e.w2_weight": QuantSetting(4, 16, "nvfp4"),
            "f.w13_weight": QuantSetting(8, 32, "mxfp8"),
        }
    )


def test_parse_skips_groups_that_are_plain_casts() -> None:
    config = {
        "model": {
            "parameter_groups": [
                {"compute_dtype": "bfloat16", "weight_block_shape": [], "tensors": ["a"]}
            ]
        }
    }

    assert parse_quantization(config) is None


def test_parse_skips_a_group_whose_format_name_has_no_bit_width() -> None:
    config = {
        "model": {
            "parameter_groups": [
                {"compute_dtype": "weird", "weight_block_shape": [1, 16], "tensors": ["a"]}
            ]
        }
    }

    assert parse_quantization(config) is None