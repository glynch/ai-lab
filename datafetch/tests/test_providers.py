import importlib
from pathlib import Path

import numpy as np
import pytest
from sklearn.utils import Bunch

from kaggle.api.kaggle_api_extended import KaggleApi

from datafetch.providers import (
    HuggingFaceProvider,
    KaggleProvider,
    SklearnProvider,
    create_provider,
)
from datafetch.specs import DatasetSpec

HOUSING = DatasetSpec("housing", "sklearn", {"loader": "fetch_california_housing"})


def fake_bunch() -> Bunch:
    return Bunch(
        feature_names=["a", "b"],
        target_names=["y"],
        data=np.array([[1.0, 2.0], [3.0, 4.0]]),
        target=np.array([5.0, 6.0]),
    )


def test_the_sklearn_provider_writes_features_then_target_as_csv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_fetch(data_home: str, download_if_missing: bool) -> Bunch:
        return fake_bunch()

    monkeypatch.setattr("sklearn.datasets.fetch_california_housing", fake_fetch)

    SklearnProvider().download(HOUSING, tmp_path)

    lines = (tmp_path / "housing.csv").read_text(encoding="utf-8").splitlines()
    assert lines == ["a,b,y", "1.0,2.0,5.0", "3.0,4.0,6.0"]


def test_the_sklearn_provider_does_not_fetch_again_when_the_csv_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []

    def fake_fetch(data_home: str, download_if_missing: bool) -> Bunch:
        calls.append(1)
        return fake_bunch()

    monkeypatch.setattr("sklearn.datasets.fetch_california_housing", fake_fetch)

    SklearnProvider().download(HOUSING, tmp_path)
    SklearnProvider().download(HOUSING, tmp_path)

    assert len(calls) == 1


def test_an_unknown_sklearn_loader_is_rejected(tmp_path: Path) -> None:
    spec = DatasetSpec("x", "sklearn", {"loader": "nope"})

    with pytest.raises(ValueError, match="Unknown sklearn loader"):
        SklearnProvider().download(spec, tmp_path)


def test_the_huggingface_provider_downloads_the_repo_into_the_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[tuple[str, str, Path]] = []

    def fake_download(repo_id: str, repo_type: str, local_dir: Path) -> None:
        seen.append((repo_id, repo_type, local_dir))

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_download)

    HuggingFaceProvider().download(DatasetSpec("d", "huggingface", {"repo_id": "org/name"}), tmp_path)

    assert seen == [("org/name", "dataset", tmp_path)]


def test_a_spec_missing_its_repo_id_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="repo_id"):
        HuggingFaceProvider().download(DatasetSpec("d", "huggingface", {}), tmp_path)


def test_a_kaggle_spec_missing_its_dataset_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="dataset"):
        KaggleProvider().download(DatasetSpec("d", "kaggle", {}), tmp_path)


def test_create_provider_returns_the_matching_class() -> None:
    assert isinstance(create_provider("sklearn"), SklearnProvider)
    assert isinstance(create_provider("huggingface"), HuggingFaceProvider)
    assert isinstance(create_provider("kaggle"), KaggleProvider)


def test_create_provider_rejects_an_unknown_key() -> None:
    with pytest.raises(ValueError, match="choose from"):
        create_provider("ftp")

def test_the_kaggle_library_can_be_imported() -> None:
    importlib.import_module("kaggle.api.kaggle_api_extended")

def test_missing_kaggle_credentials_give_a_clear_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_credentials(self: object) -> None:
        raise SystemExit(1)

    monkeypatch.setattr(KaggleApi, "authenticate", no_credentials)

    with pytest.raises(RuntimeError, match="credentials"):
        KaggleProvider().download(DatasetSpec("d", "kaggle", {"dataset": "o/s"}), tmp_path)