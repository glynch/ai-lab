import io
import sys
from pathlib import Path

from foundations.engine import Value
from foundations.viz import GraphRenderer


def to_string(renderer: GraphRenderer, root: Value) -> str:
    """Render to an in-memory string. Intended for tests and small graphs."""
    buffer = io.BytesIO()
    renderer.render(root, buffer)
    return buffer.getvalue().decode("utf-8")


def to_file(renderer: GraphRenderer, root: Value, path: Path) -> None:
    """Render to a file, opening it here and closing it when done."""
    with path.open("wb") as stream:
        renderer.render(root, stream)


def to_stdout(renderer: GraphRenderer, root: Value) -> None:
    """Render to standard output through its binary buffer, which stays open."""
    renderer.render(root, sys.stdout.buffer)
    sys.stdout.buffer.flush()