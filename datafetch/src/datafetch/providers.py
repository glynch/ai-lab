"""Providers: one class per place a dataset can come from.

A provider knows how to fetch from one source and leaves the dataset's files in the
folder it is given. Which provider handles a dataset is decided by its spec, so the
script only needs the dataset's name.

Each provider imports its own library inside `download`, not at the top of the file.
That way a missing or broken library only breaks the datasets that need it. It also
matters for Kaggle, whose library can complain about missing credentials as soon as it
is loaded.
"""

import csv
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path

from datafetch.specs import DatasetSpec


class Provider(ABC):
    """Fetches a dataset from one source into a folder.

    Python note: `ABC` marks an abstract base class. A subclass that does not implement
    every `@abstractmethod` cannot be instantiated, like a Java abstract class.
    """

    @abstractmethod
    def download(self, spec: DatasetSpec, target: Path) -> Path:
        """Leave the dataset's files in target, which already exists, and return a path.

        The path is the dataset's main file when it has one, such as the CSV of a
        tabular dataset, and target itself when the dataset is a folder of many files.
        Calling it again for a dataset that is already there should do no harm.
        """


def _california_housing(target: Path, name: str) -> Path:
    """Write the California housing data as a CSV and return its path.

    The CSV has one column per feature followed by the target, `MedHouseVal`. If the
    file already exists it is returned untouched. scikit-learn keeps its own download
    under `raw/`, so a rerun never downloads again.
    """
    from sklearn.datasets import fetch_california_housing
    from sklearn.utils import Bunch

    csv_path = target / f"{name}.csv"
    if csv_path.exists():
        return csv_path
    bunch = fetch_california_housing(data_home=str(target / "raw"), download_if_missing=True)
    # A `Bunch` is scikit-learn's dictionary-like result object. The check narrows the
    # type for mypy and fails clearly if the library ever returns something else.
    if not isinstance(bunch, Bunch):
        raise TypeError(f"Expected a Bunch from scikit-learn, got {type(bunch).__name__}")
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow([*bunch.feature_names, *bunch.target_names])
        for features, price in zip(bunch.data.tolist(), bunch.target.tolist(), strict=True):
            writer.writerow([*features, price])
    return csv_path


# The scikit-learn datasets we know how to write as CSV. Each one has its own fetch
# function and its own columns, so the spec's `loader` key selects a function here.
# This is the one place where a new scikit-learn dataset needs a little code.
SKLEARN_LOADERS: dict[str, Callable[[Path, str], Path]] = {
    "fetch_california_housing": _california_housing,
}


class SklearnProvider(Provider):
    """Datasets bundled with or downloaded by scikit-learn, written as CSV."""

    def download(self, spec: DatasetSpec, target: Path) -> Path:
        """Fetch the dataset named by the spec's `loader`, write it as a CSV and return it."""
        loader = spec.require("loader")
        function = SKLEARN_LOADERS.get(loader)
        if function is None:
            raise ValueError(f"Unknown sklearn loader {loader!r}. Known: {sorted(SKLEARN_LOADERS)}")
        return function(target, spec.name)


class HuggingFaceProvider(Provider):
    """Datasets hosted on the Hugging Face Hub, downloaded as they are.

    Gated datasets need a login. The library reads a token from the `HF_TOKEN`
    environment variable, which can come from `.env`.
    """

    def download(self, spec: DatasetSpec, target: Path) -> Path:
        """Download every file of the dataset repo named by the spec's `repo_id`.

        A repo is a folder of files with no single main one, so target is returned.
        """
        from huggingface_hub import snapshot_download

        snapshot_download(repo_id=spec.require("repo_id"), repo_type="dataset", local_dir=target)
        return target


class KaggleProvider(Provider):
    """Datasets hosted on Kaggle, downloaded and unzipped.

    Kaggle needs an API token. The library reads it from the `KAGGLE_API_TOKEN`
    environment variable, which can come from `.env`, or from `~/.kaggle/access_token`.
    """

    def download(self, spec: DatasetSpec, target: Path) -> Path:
        """Download and unzip the dataset named by the spec's `dataset` ("owner/slug").

        The zip can hold any number of files, so target is returned.
        """
        dataset = spec.require("dataset")

        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        try:
            api.authenticate()
        except SystemExit as error:
            # Python note: `SystemExit` is what `exit()` raises. It is not an `Exception`,
            # so a plain `except Exception` would miss it. Kaggle's library calls `exit(1)`
            # when it finds no credentials, so we catch it and report a clear error instead.
            raise RuntimeError(
                "Kaggle credentials not found. Set KAGGLE_API_TOKEN in .env "
                "(copy .env.example), or run `kaggle auth login`."
            ) from error
        api.dataset_download_files(dataset, path=str(target), unzip=True)
        return target


# Provider key (the `provider` entry in the specs file) -> a function that builds one.
# Adding a source means writing a class above and adding one line here.
PROVIDERS: dict[str, Callable[[], Provider]] = {
    "sklearn": SklearnProvider,
    "huggingface": HuggingFaceProvider,
    "kaggle": KaggleProvider,
}


def create_provider(key: str) -> Provider:
    """Return a new provider for the given key, or raise an error listing the valid keys."""
    factory = PROVIDERS.get(key)
    if factory is None:
        raise ValueError(f"Unknown provider {key!r}; choose from {sorted(PROVIDERS)}")
    return factory()