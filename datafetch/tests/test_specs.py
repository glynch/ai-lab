from pathlib import Path

import pytest

from datafetch.specs import DEFAULT_SPECS_PATH, find_spec, load_specs


def write_specs(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "datasets.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_load_specs_reads_the_provider_and_the_other_options(tmp_path: Path) -> None:
    path = write_specs(tmp_path, '[mine]\nprovider = "kaggle"\ndataset = "owner/slug"\n')

    spec = load_specs(path)["mine"]

    assert spec.name == "mine"
    assert spec.provider == "kaggle"
    assert spec.options == {"dataset": "owner/slug"}


def test_a_table_without_a_provider_is_rejected(tmp_path: Path) -> None:
    path = write_specs(tmp_path, '[mine]\ndataset = "owner/slug"\n')

    with pytest.raises(ValueError, match="provider"):
        load_specs(path)


def test_find_spec_lists_the_known_names_when_the_name_is_unknown(tmp_path: Path) -> None:
    specs = load_specs(write_specs(tmp_path, '[a]\nprovider = "sklearn"\n'))

    with pytest.raises(ValueError, match="Available"):
        find_spec(specs, "missing")


def test_require_reports_a_missing_option(tmp_path: Path) -> None:
    spec = load_specs(write_specs(tmp_path, '[a]\nprovider = "kaggle"\n'))["a"]

    with pytest.raises(ValueError, match="dataset"):
        spec.require("dataset")


def test_the_shipped_specs_file_describes_california_housing() -> None:
    spec = load_specs(DEFAULT_SPECS_PATH)["california_housing"]

    assert spec.provider == "sklearn"
    assert spec.require("loader") == "fetch_california_housing"
    assert spec.target == "MedHouseVal"
    assert spec.description


def test_description_and_target_are_read_and_kept_out_of_the_options(tmp_path: Path) -> None:
    path = write_specs(
        tmp_path,
        '[mine]\nprovider = "sklearn"\nloader = "x"\ndescription = "Some data."\ntarget = "y"\n',
    )

    spec = load_specs(path)["mine"]

    assert spec.description == "Some data."
    assert spec.target == "y"
    assert spec.options == {"loader": "x"}


def test_description_and_target_are_optional(tmp_path: Path) -> None:
    spec = load_specs(write_specs(tmp_path, '[mine]\nprovider = "kaggle"\n'))["mine"]

    assert spec.description == ""
    assert spec.target is None