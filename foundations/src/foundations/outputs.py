"""Helpers that send a rendered graph to a destination.

A `GraphRenderer` writes to any binary stream and never opens or closes one itself.
These helpers supply the stream: an in-memory buffer, a file, or standard output. The
renderers stay free of file handling, and each destination is a few lines here.
"""

import io
import sys
from pathlib import Path

from foundations.engine import Value
from foundations.viz import GraphRenderer


def to_string(renderer: GraphRenderer, root: Value) -> str:
    """Render to an in-memory string. Intended for tests and small graphs.

    Python note: `io.BytesIO` is a binary stream that lives in memory instead of on
    disk, so it can stand in for a file. Its contents are read back with `getvalue()`
    and decoded from bytes to text. A binary format such as PNG cannot be decoded, so
    this only suits the text formats (DOT and Mermaid).
    """
    buffer = io.BytesIO()
    renderer.render(root, buffer)
    return buffer.getvalue().decode("utf-8")


def to_file(renderer: GraphRenderer, root: Value, path: Path) -> None:
    """Render to a file, opening it here and closing it when done.

    The file is opened in binary mode (`"wb"`) because a renderer may produce bytes,
    such as a PNG. The `with` block closes the file even if rendering fails, like
    try-with-resources in Java.
    """
    with path.open("wb") as stream:
        renderer.render(root, stream)


def to_stdout(renderer: GraphRenderer, root: Value) -> None:
    """Render to standard output through its binary buffer, which stays open.

    Python note: `sys.stdout` is a text stream, but renderers write bytes. Its
    `.buffer` attribute is the binary stream underneath, which is the one to use. It
    is flushed so the output appears before the program exits, and never closed,
    because the process still needs standard output afterwards.
    """
    renderer.render(root, sys.stdout.buffer)
    sys.stdout.buffer.flush()