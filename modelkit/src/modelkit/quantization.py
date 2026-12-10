import re
from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from modelkit.tensors import TensorInfo

WORD_BITS = 32  # quantised values are packed into 32-bit words
PACKED_DTYPE = "U32"
WEIGHT_SUFFIX = ".weight"
SCALES_SUFFIX = ".scales"
BIASES_SUFFIX = ".biases"
GROUP_SCALE_SUFFIX = "_scale"
GROUP_COMPANION_SUFFIXES = ("_amax", "_outer_scale_denominator")
TRAILING_DIGITS = re.compile(r"(\d+)$")


@dataclass(frozen=True)
class QuantSetting:
    """How one tensor is quantised: bits per value, values per scale, and a format name."""

    bits: int
    group_size: int
    format_name: str | None = None

    @property
    def label(self) -> str:
        """The dtype label for the unpacked tensor, such as 4-bit or nvfp4."""
        return self.format_name or f"{self.bits}-bit"


@dataclass(frozen=True)
class PackedWeight:
    """Where a packed weight's scales are, how it is packed, and what belongs to it."""

    scales: str
    setting: QuantSetting
    companions: tuple[str, ...] = ()
    """Further tensors that belong to the weight, such as biases. They are dropped."""


class QuantScheme(ABC):
    """A way of storing quantised weights: which tensors are packed and how."""

    @abstractmethod
    def describe(self, tensor: TensorInfo) -> PackedWeight | None:
        """If tensor is a packed quantised weight, say how; otherwise return None."""


@dataclass(frozen=True)
class MlxQuantization(QuantScheme):
    """MLX-style quantization: a default setting, plus overrides for named layers."""

    default: QuantSetting
    overrides: dict[str, QuantSetting] = field(default_factory=dict)

    def setting_for(self, prefix: str) -> QuantSetting:
        """Return the setting for the layer whose tensors are named prefix.weight etc."""
        return self.overrides.get(prefix, self.default)

    def describe(self, tensor: TensorInfo) -> PackedWeight | None:
        if not tensor.name.endswith(WEIGHT_SUFFIX):
            return None
        prefix = tensor.name.removesuffix(WEIGHT_SUFFIX)
        return PackedWeight(
            prefix + SCALES_SUFFIX,
            self.setting_for(prefix),
            (prefix + BIASES_SUFFIX,),
        )


@dataclass(frozen=True)
class ParameterGroupQuantization(QuantScheme):
    """A scheme where the config lists, for each format, the tensors stored in it."""

    settings: dict[str, QuantSetting]

    def describe(self, tensor: TensorInfo) -> PackedWeight | None:
        setting = self.settings.get(tensor.name)
        if setting is None:
            return None
        return PackedWeight(
            tensor.name + GROUP_SCALE_SUFFIX,
            setting,
            tuple(tensor.name + suffix for suffix in GROUP_COMPANION_SUFFIXES),
        )


def _int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _parse_mlx(config: dict[str, Any]) -> MlxQuantization | None:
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
        return MlxQuantization(QuantSetting(bits, group_size), overrides)
    return None


def _parse_parameter_groups(config: dict[str, Any]) -> ParameterGroupQuantization | None:
    model = config.get("model")
    groups = model.get("parameter_groups") if isinstance(model, dict) else None
    if not isinstance(groups, list):
        return None
    settings: dict[str, QuantSetting] = {}
    for group in groups:
        if not isinstance(group, dict):
            continue
        block = group.get("weight_block_shape")
        format_name = group.get("compute_dtype")
        names = group.get("tensors")
        if not (
            isinstance(block, list)
            and block
            and isinstance(format_name, str)
            and isinstance(names, list)
        ):
            continue
        digits = TRAILING_DIGITS.search(format_name)
        group_size = _int(block[-1])
        if digits is None or group_size is None:
            continue
        setting = QuantSetting(int(digits.group(1)), group_size, format_name)
        settings.update({name: setting for name in names if isinstance(name, str)})
    return ParameterGroupQuantization(settings) if settings else None


def parse_quantization(config: dict[str, Any]) -> QuantScheme | None:
    """Read the quantization settings of a config, or return None if it has none."""
    return _parse_mlx(config) or _parse_parameter_groups(config)


def _total_bytes(tensors: Iterable[TensorInfo]) -> int | None:
    """Add up the byte sizes, or return None if any tensor's size is unknown."""
    sizes = [tensor.byte_size for tensor in tensors]
    if any(size is None for size in sizes):
        return None
    return sum(size for size in sizes if size is not None)


def _logical(
    weight: TensorInfo,
    scales: TensorInfo,
    parts: list[TensorInfo],
    setting: QuantSetting,
) -> TensorInfo | None:
    """Return the weight with its logical shape, or None if the sizes don't fit the rule."""
    if weight.dtype != PACKED_DTYPE or not weight.shape or not scales.shape:
        return None
    if weight.shape[:-1] != scales.shape[:-1]:
        return None
    columns = scales.shape[-1] * setting.group_size
    if columns * setting.bits != weight.shape[-1] * WORD_BITS:
        return None
    return TensorInfo(
        weight.name,
        (*weight.shape[:-1], columns),
        setting.label,
        _total_bytes(parts),
    )


def unpack(tensors: Iterable[TensorInfo], scheme: QuantScheme) -> list[TensorInfo]:
    """Replace each packed weight by its logical tensor and drop its scales and companions.

    The logical element count of a weight is the number of its scales times the group
    size. The logical tensor's byte size covers the weight, scales and companions
    together. A weight whose sizes don't fit that rule is left exactly as stored,
    together with its scales and companions, so it stays visible instead of being
    silently corrected.
    """
    tensor_list = list(tensors)
    by_name = {tensor.name: tensor for tensor in tensor_list}
    unpacked: dict[str, TensorInfo] = {}
    dropped: set[str] = set()
    for tensor in tensor_list:
        packed = scheme.describe(tensor)
        if packed is None:
            continue
        scales = by_name.get(packed.scales)
        if scales is None:
            continue
        companions = [by_name[name] for name in packed.companions if name in by_name]
        logical = _logical(tensor, scales, [tensor, scales, *companions], packed.setting)
        if logical is None:
            continue
        unpacked[tensor.name] = logical
        dropped.update(part.name for part in (scales, *companions))
    return [unpacked.get(tensor.name, tensor) for tensor in tensor_list if tensor.name not in dropped]