import os
from pathlib import Path

import pytest

from modelkit.providers.base import ModelNotFoundError
from modelkit.providers.huggingface import HuggingFaceProvider


def add_snapshot(root: Path, folder: str, commit: str, files: list[str]) -> Path:
    snapshot = root / folder / "snapshots" / commit
    snapshot.mkdir(parents=True)
    for filename in files:
        (snapshot / filename).write_bytes(b"x")
    return snapshot


def add_ref(root: Path, folder: str, commit: str) -> None:
    refs = root / folder / "refs"
    refs.mkdir(parents=True, exist_ok=True)
    (refs / "main").write_text(commit, encoding="utf-8")


def test_list_models_turns_folder_names_into_repo_ids(tmp_path: Path) -> None:
    add_snapshot(tmp_path, "models--Qwen--Qwen2.5-0.5B-Instruct", "c1", ["model.safetensors"])
    add_snapshot(tmp_path, "models--gpt2", "c2", ["model.safetensors"])

    assert HuggingFaceProvider(tmp_path).list_models() == ["Qwen/Qwen2.5-0.5B-Instruct", "gpt2"]


def test_list_models_skips_datasets_and_other_entries(tmp_path: Path) -> None:
    add_snapshot(tmp_path, "datasets--glue", "c1", ["train.safetensors"])
    (tmp_path / "blobs").mkdir()
    (tmp_path / "version.txt").write_text("1", encoding="utf-8")

    assert HuggingFaceProvider(tmp_path).list_models() == []


def test_list_models_skips_repos_with_only_config_and_tokenizer_files(tmp_path: Path) -> None:
    add_snapshot(tmp_path, "models--org--tokenizer-only", "c1", ["config.json", "tokenizer.json"])

    assert HuggingFaceProvider(tmp_path).list_models() == []


def test_list_models_is_empty_when_the_cache_does_not_exist(tmp_path: Path) -> None:
    assert HuggingFaceProvider(tmp_path / "missing").list_models() == []


def test_resolve_uses_the_snapshot_that_refs_main_points_at(tmp_path: Path) -> None:
    folder = "models--org--model"
    add_snapshot(tmp_path, folder, "old", ["old.safetensors"])
    current = add_snapshot(tmp_path, folder, "new", ["model.safetensors"])
    add_ref(tmp_path, folder, "new")

    assert HuggingFaceProvider(tmp_path).resolve("org/model").files == (current / "model.safetensors",)


def test_resolve_falls_back_to_the_newest_snapshot_without_a_ref(tmp_path: Path) -> None:
    folder = "models--org--model"
    older = add_snapshot(tmp_path, folder, "older", ["a.safetensors"])
    newer = add_snapshot(tmp_path, folder, "newer", ["b.safetensors"])
    os.utime(older, (1_000, 1_000))
    os.utime(newer, (2_000, 2_000))

    assert HuggingFaceProvider(tmp_path).resolve("org/model").files == (newer / "b.safetensors",)


def test_resolve_returns_every_shard_but_no_support_files(tmp_path: Path) -> None:
    snapshot = add_snapshot(
        tmp_path,
        "models--org--big",
        "c1",
        [
            "model-00002-of-00002.safetensors",
            "model-00001-of-00002.safetensors",
            "model.safetensors.index.json",
            "config.json",
        ],
    )
    add_ref(tmp_path, "models--org--big", "c1")

    assert HuggingFaceProvider(tmp_path).resolve("org/big").files == (
        snapshot / "model-00001-of-00002.safetensors",
        snapshot / "model-00002-of-00002.safetensors",
    )


def test_resolve_follows_symlinks_into_the_blob_store_and_ignores_broken_ones(
    tmp_path: Path,
) -> None:
    folder = "models--org--linked"
    snapshot = add_snapshot(tmp_path, folder, "c1", [])
    add_ref(tmp_path, folder, "c1")
    blob = tmp_path / folder / "blobs" / "abc123"
    blob.parent.mkdir(parents=True)
    blob.write_bytes(b"x")
    (snapshot / "model.safetensors").symlink_to(blob)
    (snapshot / "gone.safetensors").symlink_to(tmp_path / "does-not-exist")

    assert HuggingFaceProvider(tmp_path).resolve("org/linked").files == (snapshot / "model.safetensors",)


def test_resolve_explains_a_repo_that_is_cached_without_weights(tmp_path: Path) -> None:
    add_snapshot(tmp_path, "models--org--tokenizer-only", "c1", ["config.json"])
    add_ref(tmp_path, "models--org--tokenizer-only", "c1")

    with pytest.raises(FileNotFoundError, match="no weight files"):
        HuggingFaceProvider(tmp_path).resolve("org/tokenizer-only")


def test_resolve_suggests_close_names_for_an_unknown_model(tmp_path: Path) -> None:
    add_snapshot(tmp_path, "models--Qwen--Qwen2.5-0.5B-Instruct", "c1", ["model.safetensors"])

    with pytest.raises(ModelNotFoundError, match="Did you mean: Qwen/Qwen2.5-0.5B-Instruct"):
        HuggingFaceProvider(tmp_path).resolve("Qwen/Qwen2.5-0.5B-Instruc")