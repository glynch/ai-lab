from modelkit.quantization import (
    PackedQuantization,
    QuantSetting,
    parse_quantization,
    unpack,
)
from modelkit.tensors import TensorInfo

FOUR_BIT = PackedQuantization(QuantSetting(bits=4, group_size=64))
SIX_BIT = PackedQuantization(QuantSetting(bits=6, group_size=64))


def quantised(prefix: str, rows: tuple[int, ...], packed_columns: int, groups: int) -> list[TensorInfo]:
    return [
        TensorInfo(f"{prefix}.weight", (*rows, packed_columns), "U32"),
        TensorInfo(f"{prefix}.scales", (*rows, groups), "BF16"),
        TensorInfo(f"{prefix}.biases", (*rows, groups), "BF16"),
    ]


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
    scheme = PackedQuantization(QuantSetting(4, 64), {"m.gate": QuantSetting(8, 64)})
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


def test_parse_reads_the_default_setting() -> None:
    scheme = parse_quantization({"quantization": {"group_size": 64, "bits": 4, "mode": "affine"}})

    assert scheme == PackedQuantization(QuantSetting(4, 64))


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

    assert scheme is not None
    assert scheme.setting_for("model.layers.0.mlp.gate") == QuantSetting(8, 64)
    assert scheme.setting_for("model.layers.0.other") == QuantSetting(4, 64)


def test_parse_looks_inside_a_nested_text_config() -> None:
    scheme = parse_quantization({"text_config": {"quantization": {"group_size": 32, "bits": 8}}})

    assert scheme == PackedQuantization(QuantSetting(8, 32))


def test_parse_returns_none_without_a_quantization_block() -> None:
    assert parse_quantization({"model_type": "x"}) is None


def test_parse_returns_none_when_the_block_lacks_bits_or_group_size() -> None:
    assert parse_quantization({"quantization": {"bits": 4}}) is None