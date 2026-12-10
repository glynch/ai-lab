"""Tests for FileModel: tensors, metadata, quantization and settings across files."""

import json
import struct
from pathlib import Path

import pytest

from modelkit.model import FileModel
from modelkit.providers.base import ModelRef
from modelkit.tensors import TensorInfo

STRING_TYPE = 8
UINT32_TYPE = 4
MLX_CONFIG: dict[str, object] = {"quantization": {"group_size": 64, "bits": 4, "mode": "affine"}}
GROUP_CONFIG: dict[str, object] = {
    "model": {
        "parameter_groups": [
            {
                "compute_dtype": "nvfp4",
                "weight_block_shape": [1, 16],
                "tensors": ["e.w13_weight"],
            }
        ]
    }
}
SETTINGS_CONFIG: dict[str, object] = {
    "model_type": "demo",
    "text_config": {
        "num_hidden_layers": 4,
        "hidden_size": 256,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "max_position_embeddings": 1000,
    },
}


def gguf_string(text: str) -> bytes:
    encoded = text.encode()
    return struct.pack("<Q", len(encoded)) + encoded


def write_gguf(path: Path, architecture: str = "llama") -> None:
    metadata = (
        gguf_string("general.architecture")
        + struct.pack("<I", STRING_TYPE)
        + gguf_string(architecture)
    )
    tensor = (
        gguf_string("g")
        + struct.pack("<I", 1)
        + struct.pack("<Q", 4)
        + struct.pack("<IQ", 0, 0)
    )
    path.write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, 1, 1) + metadata + tensor)


def write_safetensors(
    path: Path,
    metadata: dict[str, str] | None = None,
    tensors: dict[str, tuple[str, list[int]]] | None = None,
) -> None:
    entries = tensors or {"s": ("F16", [2, 3])}
    header: dict[str, object] = {
        name: {"dtype": dtype, "shape": shape, "data_offsets": [0, 0]}
        for name, (dtype, shape) in entries.items()
    }
    if metadata is not None:
        header["__metadata__"] = metadata
    body = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(body)) + body)


def write_quantised(folder: Path, config: dict[str, object] | None) -> FileModel:
    weights = folder / "model.safetensors"
    write_safetensors(
        weights,
        tensors={
            "a.weight": ("U32", [4, 16]),
            "a.scales": ("BF16", [4, 2]),
            "a.biases": ("BF16", [4, 2]),
            "norm.weight": ("BF16", [128]),
        },
    )
    if config is not None:
        (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return FileModel(ModelRef("quantised", (weights,)))


def write_grouped(folder: Path, config_files: tuple[Path, ...]) -> FileModel:
    weights = folder / "blob"
    write_safetensors(
        weights,
        tensors={
            "e.w13_weight": ("U32", [2, 6]),
            "e.w13_weight_scale": ("U8", [2, 3]),
            "e.w13_weight_amax": ("F32", [2]),
        },
    )
    return FileModel(ModelRef("grouped", (weights,), config_files))


def write_json(path: Path, content: object) -> Path:
    path.write_text(json.dumps(content), encoding="utf-8")
    return path


def test_tensors_chains_every_file_and_detects_each_format(tmp_path: Path) -> None:
    gguf = tmp_path / "blob"
    safetensors = tmp_path / "model.safetensors"
    write_gguf(gguf)
    write_safetensors(safetensors)
    model = FileModel(ModelRef("mixed", (gguf, safetensors)))

    assert list(model.tensors()) == [
        TensorInfo("g", (4,), "F32"),
        TensorInfo("s", (2, 3), "F16"),
    ]


def test_the_model_takes_its_name_from_the_reference() -> None:
    assert FileModel(ModelRef("llama3:latest", ())).name == "llama3:latest"


def test_an_unsupported_file_raises_when_its_tensors_are_read(tmp_path: Path) -> None:
    path = tmp_path / "notes.txt"
    path.write_text("hello", encoding="utf-8")

    with pytest.raises(ValueError, match="not in a supported weight format"):
        list(FileModel(ModelRef("bad", (path,))).tensors())


def test_metadata_is_kept_separate_for_each_file(tmp_path: Path) -> None:
    model_file = tmp_path / "model.gguf"
    projector_file = tmp_path / "mmproj.gguf"
    write_gguf(model_file, "inkling")
    write_gguf(projector_file, "clip")
    model = FileModel(ModelRef("vision", (model_file, projector_file)))

    assert model.metadata() == {
        "model.gguf": {"general.architecture": "inkling"},
        "mmproj.gguf": {"general.architecture": "clip"},
    }


def test_metadata_reads_the_safetensors_metadata_block(tmp_path: Path) -> None:
    path = tmp_path / "model.safetensors"
    write_safetensors(path, {"format": "mlx"})

    assert FileModel(ModelRef("m", (path,))).metadata() == {"model.safetensors": {"format": "mlx"}}


def test_a_safetensors_file_without_a_metadata_block_has_empty_metadata(tmp_path: Path) -> None:
    path = tmp_path / "model.safetensors"
    write_safetensors(path)

    assert FileModel(ModelRef("m", (path,))).metadata() == {"model.safetensors": {}}


def test_logical_tensors_unpack_quantised_weights_using_the_config_json(tmp_path: Path) -> None:
    model = write_quantised(tmp_path, MLX_CONFIG)

    assert list(model.logical_tensors()) == [
        TensorInfo("a.weight", (4, 128), "4-bit"),
        TensorInfo("norm.weight", (128,), "BF16"),
    ]


def test_tensors_still_report_the_stored_shapes_for_a_quantised_model(tmp_path: Path) -> None:
    model = write_quantised(tmp_path, MLX_CONFIG)

    assert [tensor.name for tensor in model.tensors()] == [
        "a.weight",
        "a.scales",
        "a.biases",
        "norm.weight",
    ]


def test_a_quantised_model_reports_that_it_is_packed(tmp_path: Path) -> None:
    assert write_quantised(tmp_path, MLX_CONFIG).is_packed()


def test_without_a_quantization_block_logical_tensors_equal_the_stored_ones(tmp_path: Path) -> None:
    model = write_quantised(tmp_path, {"model_type": "demo"})

    assert list(model.logical_tensors()) == list(model.tensors())
    assert not model.is_packed()


def test_without_a_config_json_logical_tensors_equal_the_stored_ones(tmp_path: Path) -> None:
    model = write_quantised(tmp_path, None)

    assert list(model.logical_tensors()) == list(model.tensors())
    assert not model.is_packed()


def test_a_gguf_model_is_never_packed(tmp_path: Path) -> None:
    path = tmp_path / "model.gguf"
    write_gguf(path)

    assert not FileModel(ModelRef("g", (path,))).is_packed()


def test_a_config_file_from_the_provider_is_used_to_unpack(tmp_path: Path) -> None:
    config = write_json(tmp_path / "quant.json", GROUP_CONFIG)
    model = write_grouped(tmp_path, (config,))

    assert list(model.logical_tensors()) == [TensorInfo("e.w13_weight", (2, 48), "nvfp4")]
    assert model.is_packed()


def test_provider_config_files_without_quantization_are_skipped_until_one_has_it(
    tmp_path: Path,
) -> None:
    plain = write_json(tmp_path / "plain.json", {"model_type": "demo"})
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    quant = write_json(tmp_path / "quant.json", GROUP_CONFIG)
    model = write_grouped(tmp_path, (plain, broken, quant))

    assert list(model.logical_tensors()) == [TensorInfo("e.w13_weight", (2, 48), "nvfp4")]


def test_a_missing_provider_config_file_is_ignored(tmp_path: Path) -> None:
    model = write_grouped(tmp_path, (tmp_path / "missing.json",))

    assert list(model.logical_tensors()) == list(model.tensors())
    assert not model.is_packed()


def test_the_config_json_beside_the_weights_is_still_used_when_the_provider_gives_none(
    tmp_path: Path,
) -> None:
    model = write_quantised(tmp_path, MLX_CONFIG)

    assert model.is_packed()


def test_the_settings_come_from_a_provider_config_file(tmp_path: Path) -> None:
    config = write_json(tmp_path / "settings.json", SETTINGS_CONFIG)
    model = write_grouped(tmp_path, (config,))
    settings = model.config()

    assert settings.architecture == "demo"
    assert settings.context_length == 1000
    assert settings.layers is not None
    assert len(settings.layers) == 4


def test_the_first_config_file_that_states_an_architecture_wins(tmp_path: Path) -> None:
    unrelated = write_json(tmp_path / "other.json", {"do_sample": True})
    settings_file = write_json(tmp_path / "settings.json", SETTINGS_CONFIG)
    model = write_grouped(tmp_path, (unrelated, settings_file))

    assert model.config().architecture == "demo"


def test_a_model_without_any_settings_has_an_empty_config(tmp_path: Path) -> None:
    other = write_json(tmp_path / "other.json", {"do_sample": True})

    assert write_grouped(tmp_path, (other,)).config().architecture is None


def test_a_gguf_models_own_settings_win_over_a_config_json_beside_it(tmp_path: Path) -> None:
    path = tmp_path / "model.gguf"
    write_gguf(path, "llama")
    write_json(tmp_path / "config.json", SETTINGS_CONFIG)

    assert FileModel(ModelRef("g", (path,))).config().architecture == "llama"


def test_a_safetensors_model_reads_its_settings_from_the_config_json_beside_it(
    tmp_path: Path,
) -> None:
    model = write_quantised(tmp_path, SETTINGS_CONFIG)

    assert model.config().architecture == "demo"