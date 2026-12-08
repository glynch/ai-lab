import io
import json
import struct
from pathlib import Path

import pytest

from modelkit.cli import run
from modelkit.providers.base import ModelNotFoundError, ModelRef, Provider


class FakeProvider(Provider):
    name = "fake"

    def __init__(self, root: Path, broken: bool = False) -> None:
        self._file = root / "model.safetensors"
        if broken:
            self._file.write_text("not a weight file", encoding="utf-8")
        else:
            header = {
                "__metadata__": {"format": "mlx"},
                "w": {"dtype": "F16", "shape": [2, 3], "data_offsets": [0, 12]},
                "b": {"dtype": "F32", "shape": [3], "data_offsets": [12, 24]},
            }
            body = json.dumps(header).encode()
            self._file.write_bytes(struct.pack("<Q", len(body)) + body + bytes(24))

    def list_models(self) -> list[str]:
        return ["demo:latest"]

    def resolve(self, model: str) -> ModelRef:
        if model != "demo:latest":
            raise ModelNotFoundError(self.name, model, ["demo:latest"])
        return ModelRef(model, (self._file,))


def invoke(tmp_path: Path, *argv: str, broken: bool = False) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    providers = {"fake": lambda: FakeProvider(tmp_path, broken)}
    code = run(list(argv), providers, out, err)
    return code, out.getvalue(), err.getvalue()


def test_list_prints_the_provider_models(tmp_path: Path) -> None:
    assert invoke(tmp_path, "--provider", "fake", "list") == (0, "demo:latest\n", "")


def test_show_prints_each_tensor(tmp_path: Path) -> None:
    code, out, _ = invoke(tmp_path, "--provider", "fake", "show", "demo:latest")

    assert code == 0
    assert out.splitlines() == ["w (2, 3) F16", "b (3,) F32"]


def test_show_honours_the_limit(tmp_path: Path) -> None:
    _, out, _ = invoke(tmp_path, "--provider", "fake", "show", "--limit", "1", "demo:latest")

    assert out.splitlines() == ["w (2, 3) F16"]


def test_count_params_reports_the_total(tmp_path: Path) -> None:
    _, out, _ = invoke(tmp_path, "--provider", "fake", "count-params", "demo:latest")

    assert "9 parameters" in out


def test_meta_prints_the_file_metadata(tmp_path: Path) -> None:
    _, out, _ = invoke(tmp_path, "--provider", "fake", "meta", "demo:latest")

    assert "== model.safetensors" in out
    assert "'mlx'" in out


def test_info_says_when_a_model_states_no_settings(tmp_path: Path) -> None:
    _, out, _ = invoke(tmp_path, "--provider", "fake", "info", "demo:latest")

    assert "no architecture settings found" in out


def test_an_unknown_model_fails_with_a_suggestion(tmp_path: Path) -> None:
    code, out, err = invoke(tmp_path, "--provider", "fake", "show", "demo:lates")

    assert code == 1
    assert out == ""
    assert "Did you mean: demo:latest" in err


def test_an_unsupported_file_fails_with_a_clear_error(tmp_path: Path) -> None:
    code, _, err = invoke(
        tmp_path, "--provider", "fake", "show", "demo:latest", broken=True
    )

    assert code == 1
    assert "not in a supported weight format" in err


def test_an_unknown_provider_is_rejected_by_the_parser(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exit_info:
        invoke(tmp_path, "--provider", "nope", "list")

    assert exit_info.value.code == 2


def test_the_provider_option_is_required(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exit_info:
        invoke(tmp_path, "list")

    assert exit_info.value.code == 2