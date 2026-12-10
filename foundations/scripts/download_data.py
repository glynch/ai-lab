"""Download datasets into the untracked data directory and write them as CSV.

The training scripts read plain CSV files, so the rest of the library never depends on
scikit-learn. This script is the only place that uses it, and it is installed as the
optional `data` dependency group. Each dataset has its own downloader class, so adding
a dataset means adding one class and registering it.
"""

import argparse
import csv
from abc import ABC, abstractmethod
from pathlib import Path

from sklearn.datasets import fetch_california_housing
from sklearn.utils import Bunch

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"


class DatasetDownloader(ABC):
    """Fetches one dataset and leaves it as a CSV file in the data directory."""

    name: str

    @abstractmethod
    def download(self, data_dir: Path) -> Path:
        """Ensure the dataset exists as a CSV in data_dir and return its path."""


class CaliforniaHousing(DatasetDownloader):
    """Median house value from 1990 census block groups, with 8 numeric features."""

    name = "california_housing"

    def download(self, data_dir: Path) -> Path:
        """Write the dataset as `california_housing.csv` and return its path.

        The CSV has one column per feature followed by the target, `MedHouseVal`. If the
        file already exists it is returned untouched, so repeated runs do nothing.
        """
        csv_path = data_dir / f"{self.name}.csv"
        if csv_path.exists():
            return csv_path
        # scikit-learn caches its own copy under raw/, so reruns never re-download.
        bunch = fetch_california_housing(
            data_home=str(data_dir / "raw"),
            download_if_missing=True,
        )
        # A `Bunch` is scikit-learn's dictionary-like result object. The check narrows
        # the type for mypy and fails clearly if the library ever returns something else.
        if not isinstance(bunch, Bunch):
            raise TypeError(f"Expected a Bunch from scikit-learn, got {type(bunch).__name__}")
        with csv_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow([*bunch.feature_names, *bunch.target_names])
            for features, price in zip(bunch.data.tolist(), bunch.target.tolist(), strict=True):
                writer.writerow([*features, price])
        return csv_path


# Registry of available datasets, keyed by name. The dict comprehension builds it from
# the downloader objects, so each class's `name` is written only once.
DOWNLOADERS: dict[str, DatasetDownloader] = {
    downloader.name: downloader for downloader in (CaliforniaHousing(),)
}


def select_downloaders(requested: list[str] | None) -> list[DatasetDownloader]:
    """Return the requested downloaders, or all of them if none were named.

    Each `--dataset` value may itself be comma-separated, so the names are flattened
    into one list first. `SystemExit` with a message stops the program with that text
    and a non-zero exit code, which is the usual way for a script to report bad input.
    """
    if not requested:
        return list(DOWNLOADERS.values())
    names = [part.strip() for value in requested for part in value.split(",") if part.strip()]
    unknown = [name for name in names if name not in DOWNLOADERS]
    if unknown:
        raise SystemExit(f"Unknown dataset(s): {unknown}. Available: {sorted(DOWNLOADERS)}")
    return [DOWNLOADERS[name] for name in names]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line.

    `action="append"` collects each repeated `--dataset` into a list, which is why
    `select_downloaders` accepts a list of strings.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets",
        "--dataset",
        action="append",
        metavar="NAME[,NAME...]",
        help=f"Dataset(s) to download; repeatable or comma-separated. "
        f"Default: all ({', '.join(sorted(DOWNLOADERS))}).",
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Download each selected dataset, skipping any that already exist."""
    args = parse_args(argv)
    data_dir: Path = args.data_dir
    data_dir.mkdir(parents=True, exist_ok=True)
    for downloader in select_downloaders(args.datasets):
        print(f"{downloader.name}: {downloader.download(data_dir)}")


if __name__ == "__main__":
    main()