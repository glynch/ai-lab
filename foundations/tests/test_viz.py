import io
import shutil

import pytest

from foundations.engine import Value
from foundations.outputs import to_string
from foundations.viz import (
    DotRenderer,
    GraphvizRenderer,
    MermaidRenderer,
    create_renderer,
    trace,
)

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def test_trace_collects_every_node_and_edge_once() -> None:
    a = Value(2.0)
    b = Value(3.0)
    out = a * b + a
    nodes, edges = trace(out)

    assert len(nodes) == 4
    assert len(edges) == 4


def test_dot_renderer_draws_values_and_operators() -> None:
    a = Value(2.0)
    b = Value(3.0)
    out = a * b
    out.backward()
    dot = to_string(DotRenderer(), out)

    assert dot.startswith("digraph {")
    assert 'label="*"' in dot
    assert "data 6.0000 | grad 1.0000" in dot


def test_mermaid_renderer_draws_values_and_operators() -> None:
    a = Value(2.0)
    b = Value(3.0)
    out = a * b
    out.backward()
    mermaid = to_string(MermaidRenderer(), out)

    assert mermaid.startswith("flowchart LR")
    assert '(("*"))' in mermaid
    assert "data 6.0000 | grad 1.0000" in mermaid


def test_renderer_leaves_the_callers_stream_open() -> None:
    buffer = io.BytesIO()
    DotRenderer().render(Value(1.0), buffer)

    assert not buffer.closed


@pytest.mark.parametrize(
    ("fmt", "extension"),
    [("dot", ".dot"), ("mermaid", ".mmd"), ("svg", ".svg"), ("png", ".png")],
)
def test_create_renderer_returns_a_renderer_with_the_matching_extension(
    fmt: str, extension: str
) -> None:
    assert create_renderer(fmt).extension == extension


def test_create_renderer_returns_the_text_renderers_for_dot_and_mermaid() -> None:
    assert isinstance(create_renderer("dot"), DotRenderer)
    assert isinstance(create_renderer("mermaid"), MermaidRenderer)


def test_create_renderer_rejects_an_unknown_format() -> None:
    with pytest.raises(ValueError, match="Unknown format"):
        create_renderer("gif")


@pytest.mark.skipif(shutil.which("dot") is None, reason="Graphviz is not installed")
def test_graphviz_renderer_produces_svg_markup() -> None:
    buffer = io.BytesIO()
    GraphvizRenderer("svg").render(Value(1.0), buffer)

    assert b"<svg" in buffer.getvalue()


@pytest.mark.skipif(shutil.which("dot") is None, reason="Graphviz is not installed")
def test_graphviz_renderer_produces_a_png_image() -> None:
    buffer = io.BytesIO()
    GraphvizRenderer("png").render(Value(1.0), buffer)

    assert buffer.getvalue().startswith(PNG_SIGNATURE)