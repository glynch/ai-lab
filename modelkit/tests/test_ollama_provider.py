import json
from pathlib import Path

import pytest

from modelkit.providers.base import ModelNotFoundError
from modelkit.providers.ollama import OllamaProvider

MODEL_LAYER = "application/vnd.ollama.image.model"
TENSOR_LAYER = "application/vnd.ollama.image.tensor"
TEMPLATE_LAYER = "application/vnd.ollama.image.template"
JSON_LAYER = "application/vnd.ollama.image.json"


def add_model(
    root: Path,
    reference: tuple[str, str, str, str],
    layers: list[tuple[str, str]],
    create_blobs: bool = True,
) -> None:
    manifest_path = root.joinpath("manifests", *reference)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "layers": [
            {"mediaType": media_type, "digest": f"sha256:{digest}", "size": 1}
            for media_type, digest in layers
        ]
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    if create_blobs:
        blobs = root / "blobs"
        blobs.mkdir(exist_ok=True)
        for _, digest in layers:
            (blobs / f"sha256-{digest}").write_bytes(b"x")


def test_list_models_names_models_the_way_ollama_does(tmp_path: Path) -> None:
    add_model(tmp_path, ("registry.ollama.ai", "library", "llama3", "latest"), [(MODEL_LAYER, "a")])
    add_model(tmp_path, ("registry.ollama.ai", "someone", "tool", "1b"), [(MODEL_LAYER, "b")])
    add_model(tmp_path, ("hf.co", "user", "repo", "Q4"), [(MODEL_LAYER, "c")])

    assert OllamaProvider(tmp_path).list_models() == [
        "hf.co/user/repo:Q4",
        "llama3:latest",
        "someone/tool:1b",
    ]


def test_list_models_is_empty_when_there_is_no_manifest_directory(tmp_path: Path) -> None:
    assert OllamaProvider(tmp_path).list_models() == []


def test_list_models_ignores_hidden_files(tmp_path: Path) -> None:
    add_model(tmp_path, ("registry.ollama.ai", "library", "llama3", "latest"), [(MODEL_LAYER, "a")])
    hidden = tmp_path / "manifests" / "registry.ollama.ai" / "library" / "llama3" / ".DS_Store"
    hidden.write_bytes(b"")

    assert OllamaProvider(tmp_path).list_models() == ["llama3:latest"]


def test_resolve_returns_only_the_model_layer_blob(tmp_path: Path) -> None:
    add_model(
        tmp_path,
        ("registry.ollama.ai", "library", "llama3", "latest"),
        [(MODEL_LAYER, "weights"), (TEMPLATE_LAYER, "template")],
    )
    ref = OllamaProvider(tmp_path).resolve("llama3:latest")

    assert ref.name == "llama3:latest"
    assert ref.files == (tmp_path / "blobs" / "sha256-weights",)


def test_resolve_falls_back_to_every_tensor_layer_in_manifest_order(tmp_path: Path) -> None:
    add_model(
        tmp_path,
        ("registry.ollama.ai", "library", "split", "latest"),
        [(TENSOR_LAYER, "t2"), (TEMPLATE_LAYER, "template"), (TENSOR_LAYER, "t1")],
    )
    ref = OllamaProvider(tmp_path).resolve("split:latest")

    assert ref.files == (tmp_path / "blobs" / "sha256-t2", tmp_path / "blobs" / "sha256-t1")


def test_resolve_prefers_a_model_layer_over_tensor_layers(tmp_path: Path) -> None:
    add_model(
        tmp_path,
        ("registry.ollama.ai", "library", "both", "latest"),
        [(TENSOR_LAYER, "t1"), (MODEL_LAYER, "weights")],
    )

    assert OllamaProvider(tmp_path).resolve("both:latest").files == (
        tmp_path / "blobs" / "sha256-weights",
    )


def test_resolve_returns_the_json_layers_as_config_files(tmp_path: Path) -> None:
    add_model(
        tmp_path,
        ("registry.ollama.ai", "library", "split", "latest"),
        [(TENSOR_LAYER, "t1"), (JSON_LAYER, "j1"), (TEMPLATE_LAYER, "template"), (JSON_LAYER, "j2")],
    )

    assert OllamaProvider(tmp_path).resolve("split:latest").config_files == (
        tmp_path / "blobs" / "sha256-j1",
        tmp_path / "blobs" / "sha256-j2",
    )


def test_a_model_without_json_layers_has_no_config_files(tmp_path: Path) -> None:
    add_model(tmp_path, ("registry.ollama.ai", "library", "llama3", "latest"), [(MODEL_LAYER, "a")])

    assert OllamaProvider(tmp_path).resolve("llama3:latest").config_files == ()


def test_resolve_suggests_close_names_for_an_unknown_model(tmp_path: Path) -> None:
    add_model(tmp_path, ("registry.ollama.ai", "library", "llama3", "latest"), [(MODEL_LAYER, "a")])

    with pytest.raises(ModelNotFoundError, match="Did you mean: llama3:latest"):
        OllamaProvider(tmp_path).resolve("llama3:lates")


def test_resolve_reports_a_missing_weight_file(tmp_path: Path) -> None:
    add_model(
        tmp_path,
        ("registry.ollama.ai", "library", "llama3", "latest"),
        [(MODEL_LAYER, "a")],
        create_blobs=False,
    )

    with pytest.raises(FileNotFoundError, match="weight file"):
        OllamaProvider(tmp_path).resolve("llama3:latest")


def test_resolve_reports_a_missing_tensor_file(tmp_path: Path) -> None:
    add_model(
        tmp_path,
        ("registry.ollama.ai", "library", "split", "latest"),
        [(TENSOR_LAYER, "t1")],
        create_blobs=False,
    )

    with pytest.raises(FileNotFoundError, match="weight file"):
        OllamaProvider(tmp_path).resolve("split:latest")


def test_resolve_names_the_layer_types_when_there_are_no_weights(tmp_path: Path) -> None:
    add_model(
        tmp_path,
        ("registry.ollama.ai", "library", "empty", "latest"),
        [(TEMPLATE_LAYER, "t")],
    )

    with pytest.raises(ValueError, match="no model or tensor layer.*image.template"):
        OllamaProvider(tmp_path).resolve("empty:latest")