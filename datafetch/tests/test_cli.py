from pathlib import Path

import pytest

from datafetch import cli
from datafetch.providers import Provider
from datafetch.specs import DatasetSpec

SPECS = '[alpha]\nprovider = "sklearn"\n\n[beta]\nprovider = "kaggle"\n'


class WritingProvider(Provider):
    """Stands in for a real provider and writes one file, so no network is needed."""

    def download(self, spec: DatasetSpec, target: Path) -> None:
        (target / "file.txt").write_text(spec.name, encoding="utf-8")


def write_specs(tmp_path: Path) -> Path:
    path = tmp_path / "datasets.toml"
    path.write_text(SPECS, encoding="utf-8")
    return path


def test_list_prints_each_dataset_with_its_provider(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cli.main(["--list", "--specs", str(write_specs(tmp_path))])

    assert capsys.readouterr().out.splitlines() == ["alpha  (sklearn)", "beta  (kaggle)"]


def test_a_name_is_downloaded_into_its_own_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "create_provider", lambda key: WritingProvider())
    data_dir = tmp_path / "data"

    cli.main(["alpha", "--specs", str(write_specs(tmp_path)), "--data-dir", str(data_dir)])

    assert (data_dir / "alpha" / "file.txt").read_text(encoding="utf-8") == "alpha"
    assert "alpha: 1 files" in capsys.readouterr().out


def test_an_unknown_name_stops_with_a_message(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="Unknown dataset"):
        cli.main(["missing", "--specs", str(write_specs(tmp_path))])


def test_no_name_and_no_list_stops_with_a_message(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="--list"):
        cli.main(["--specs", str(write_specs(tmp_path))])