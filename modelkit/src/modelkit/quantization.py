from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from modelkit.tensors import TensorInfo

WORD_BITS = 32  # quantised values are packed into 32-bit words
PACKED_DTYPE = "U32"
WEIGHT_SUFFIX = ".weight"
SCALES_SUFFIX = ".scales"
BIASES_SUFFIX = ".biases"


@dataclass(frozen=True)
class QuantSetting:
    """How one tensor is quantised: bits per value, and values per scale."""

    bits: int
    group_size: int


@dataclass(frozen=True)
class PackedQuantization:
    """MLX-style quantization: a default setting, plus overrides for named layers."""

    default: QuantSetting
    overrides: dict[str, QuantSetting] = field(default_factory=dict)

    def setting_for(self, prefix: str) -> QuantSetting:
        """Return the setting for the layer whose tensors are named prefix.weight etc."""
        return self.overrides.get(prefix, self.default)


def _int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def parse_quantization(config: dict[str, Any]) -> PackedQuantization | None:
    """Read the quantization block of a config.json, or return None if it has none."""
    nested = config.get("text_config")
    sources: list[dict[str, Any]] = [config]
    if isinstance(nested, dict):
        sources.append(nested)
    for source in sources:
        block = source.get("quantization")
        if not isinstance(block, dict):
            continue
        bits = _int(block.get("bits"))
        group_size = _int(block.get("group_size"))
        if bits is None or group_size is None:
            continue
        overrides = {
            key: QuantSetting(
                _int(value.get("bits")) or bits,
                _int(value.get("group_size")) or group_size,
            )
            for key, value in block.items()
            if isinstance(value, dict)
        }
        return PackedQuantization(QuantSetting(bits, group_size), overrides)
    return None


def _logical(weight: TensorInfo, scales: TensorInfo, setting: QuantSetting) -> TensorInfo | None:
    """Return the weight with its logical shape, or None if the sizes don't fit the rule."""
    if weight.dtype != PACKED_DTYPE or not weight.shape or not scales.shape:
        return None
    if weight.shape[:-1] != scales.shape[:-1]:
        return None
    columns = scales.shape[-1] * setting.group_size
    if columns * setting.bits != weight.shape[-1] * WORD_BITS:
        return None
    return TensorInfo(weight.name, (*weight.shape[:-1], columns), f"{setting.bits}-bit")


def unpack(tensors: Iterable[TensorInfo], scheme: PackedQuantization) -> list[TensorInfo]:
    """Replace each packed weight by its logical tensor and drop its scales and biases.

    The logical element count of a weight is the number of its scales times the group
    size. A weight whose sizes don't fit that rule is left exactly as stored, together
    with its scales and biases, so it stays visible instead of being silently corrected.
    """
    tensor_list = list(tensors)
    by_name = {tensor.name: tensor for tensor in tensor_list}
    unpacked: dict[str, TensorInfo] = {}
    metadata: set[str] = set()
    for tensor in tensor_list:
        if not tensor.name.endswith(WEIGHT_SUFFIX):
            continue
        prefix = tensor.name.removesuffix(WEIGHT_SUFFIX)
        scales = by_name.get(prefix + SCALES_SUFFIX)
        if scales is None:
            continue
        logical = _logical(tensor, scales, scheme.setting_for(prefix))
        if logical is None:
            continue
        unpacked[tensor.name] = logical
        metadata.update((prefix + SCALES_SUFFIX, prefix + BIASES_SUFFIX))
    return [unpacked.get(tensor.name, tensor) for tensor in tensor_list if tensor.name not in metadata]