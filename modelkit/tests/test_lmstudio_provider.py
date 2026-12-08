from pathlib import Path

import pytest

from modelkit.providers.base import ModelNotFoundError
from modelkit.providers.lmstudio import LmStudioProvider


def add_model(root: Path, publisher: str, model: str, filenames: list[str]) -> None:
    folder = root / publisher / model
    folder.mkdir(parents=True)
    for filename in filenames:
        (folder / filename).write_bytes(b"x")


def test_list_models_uses_publisher_and_model_names(tmp_path: Path) -> None:
    add_model(tmp_path, "lmstudio-community", "Qwen-MLX", ["model.safetensors"])
    add_model(tmp_path, "other", "Thing-GGUF", ["thing.gguf"])

    assert LmStudioProvider(tmp_path).list_models() == [
        "lmstudio-community/Qwen-MLX",
        "other/Thing-GGUF",
    ]


def test_list_models_skips_folders_without_weight_files(tmp_path: Path) -> None:
    add_model(tmp_path, "pub", "empty", ["config.json"])

    assert LmStudioProvider(tmp_path).list_models() == []


def test_list_models_is_empty_when_the_root_does_not_exist(tmp_path: Path) -> None:
    assert LmStudioProvider(tmp_path / "missing").list_models() == []


def test_resolve_returns_every_shard_but_no_support_files(tmp_path: Path) -> None:
    add_model(
        tmp_path,
        "pub",
        "Big-MLX",
        [
            "model-00002-of-00002.safetensors",
            "model-00001-of-00002.safetensors",
            "model.safetensors.index.json",
            "config.json",
            "tokenizer.json",
        ],
    )
    ref = LmStudioProvider(tmp_path).resolve("pub/Big-MLX")
    folder = tmp_path / "pub" / "Big-MLX"

    assert ref.files == (
        folder / "model-00001-of-00002.safetensors",
        folder / "model-00002-of-00002.safetensors",
    )


def test_resolve_includes_a_projector_gguf_beside_the_model(tmp_path: Path) -> None:
    add_model(tmp_path, "pub", "Vision-GGUF", ["Vision-Q4.gguf", "mmproj-Vision-BF16.gguf"])
    ref = LmStudioProvider(tmp_path).resolve("pub/Vision-GGUF")

    assert [path.name for path in ref.files] == ["Vision-Q4.gguf", "mmproj-Vision-BF16.gguf"]


def test_resolve_ignores_hidden_files(tmp_path: Path) -> None:
    add_model(tmp_path, "pub", "m", ["model.safetensors", ".hidden.safetensors"])

    assert [p.name for p in LmStudioProvider(tmp_path).resolve("pub/m").files] == ["model.safetensors"]


def test_resolve_suggests_close_names_for_an_unknown_model(tmp_path: Path) -> None:
    add_model(tmp_path, "pub", "Qwen-MLX", ["model.safetensors"])

    with pytest.raises(ModelNotFoundError, match="Did you mean: pub/Qwen-MLX"):
        LmStudioProvider(tmp_path).resolve("pub/Qwen-MLX-4")