from pathlib import Path

import pytest

from datafetch import cli
from datafetch.providers import Provider
from datafetch.specs import DatasetSpec

SPECS = '[alpha]\nprovider = "sklearn"\n\n[beta]\nprovider = "kaggle"\n'


class WritingProvider(Provider):
    """Stands in for a real provider and writes one file, so no network is needed."""

    def download(self, spec: DatasetSpec, target: Path) -> Path:
        path = target / "file.txt"
        path.write_text(spec.name, encoding="utf-8")
        return path


def write_specs(tmp_path: Path) -> Path:
    path = tmp_path / "datasets.toml"
    path.write_text(SPECS, encoding="utf-8")
    return path


def test_list_prints_each_dataset_with_its_provider(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cli.main(["--list", "--specs", str(write_specs(tmp_path))])

    assert capsys.readouterr().out.splitlines() == ["alpha  (sklearn)", "beta  (kaggle)"]


def test_a_name_is_downloaded_into_its_own_folder_and_its_path_is_printed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "create_provider", lambda key: WritingProvider())
    data_dir = tmp_path / "data"

    cli.main(["alpha", "--specs", str(write_specs(tmp_path)), "--data-dir", str(data_dir)])

    written = data_dir / "alpha" / "file.txt"
    assert written.read_text(encoding="utf-8") == "alpha"
    assert capsys.readouterr().out.splitlines() == [f"alpha: {written}"]


def test_several_names_are_each_downloaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, "create_provider", lambda key: WritingProvider())
    data_dir = tmp_path / "data"

    cli.main(["alpha", "beta", "--specs", str(write_specs(tmp_path)), "--data-dir", str(data_dir)])

    assert (data_dir / "alpha" / "file.txt").exists()
    assert (data_dir / "beta" / "file.txt").exists()


def test_an_unknown_name_among_several_downloads_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, "create_provider", lambda key: WritingProvider())
    data_dir = tmp_path / "data"

    with pytest.raises(SystemExit, match="Unknown dataset"):
        cli.main(["alpha", "missing", "--specs", str(write_specs(tmp_path)), "--data-dir", str(data_dir)])

    assert not data_dir.exists()


def test_list_shows_the_description_and_a_download_shows_the_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "described.toml"
    path.write_text(
        '[gamma]\nprovider = "sklearn"\ndescription = "Some data."\ntarget = "y"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(cli, "create_provider", lambda key: WritingProvider())

    cli.main(["--list", "--specs", str(path)])
    cli.main(["gamma", "--specs", str(path), "--data-dir", str(tmp_path / "data")])

    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "gamma  (sklearn)  Some data."
    assert lines[-1] == "  target column: y"


def test_an_unknown_name_stops_with_a_message(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="Unknown dataset"):
        cli.main(["missing", "--specs", str(write_specs(tmp_path))])


def test_no_name_and_no_list_stops_with_a_message(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="--list"):
        cli.main(["--specs", str(write_specs(tmp_path))])