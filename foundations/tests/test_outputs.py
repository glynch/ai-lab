from pathlib import Path

import pytest

from foundations.engine import Value
from foundations.outputs import to_file, to_stdout, to_string
from foundations.viz import DotRenderer


def test_to_string_returns_the_rendered_text() -> None:
    assert to_string(DotRenderer(), Value(1.0)).startswith("digraph {")


def test_to_file_writes_the_rendered_text(tmp_path: Path) -> None:
    target = tmp_path / "graph.dot"
    to_file(DotRenderer(), Value(1.0), target)

    assert target.read_text(encoding="utf-8").startswith("digraph {")


def test_to_stdout_writes_the_rendered_text(capsysbinary: pytest.CaptureFixture[bytes]) -> None:
    to_stdout(DotRenderer(), Value(1.0))

    assert capsysbinary.readouterr().out.startswith(b"digraph {")