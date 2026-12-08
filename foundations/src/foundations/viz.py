import io
import subprocess
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial
from typing import BinaryIO, TextIO

from foundations.engine import Value


def trace(root: Value) -> tuple[set[Value], set[tuple[Value, Value]]]:
    """Collect every node and every (input, output) edge reachable from root."""
    nodes: set[Value] = set()
    edges: set[tuple[Value, Value]] = set()

    def build(node: Value) -> None:
        if node not in nodes:
            nodes.add(node)
            for parent in node._prev:
                edges.add((parent, node))
                build(parent)

    build(root)
    return nodes, edges


@contextmanager
def text_writer(out: BinaryIO) -> Iterator[TextIO]:
    """Give a text view of a binary stream without taking ownership of it.

    The wrapper is flushed and detached on exit, never closed, so the
    caller's stream stays open.
    """
    writer = io.TextIOWrapper(out, encoding="utf-8", newline="\n")
    try:
        yield writer
    finally:
        writer.flush()
        writer.detach()


class GraphRenderer(ABC):
    """Writes the graph behind a Value to a binary stream.

    The caller owns the stream: renderers never open or close it.
    """

    extension: str
    """The file extension for this renderer's output, including the dot."""

    @abstractmethod
    def render(self, root: Value, out: BinaryIO) -> None:
        """Write a drawing of the graph that produced root to out."""


class DotRenderer(GraphRenderer):
    """Renders the graph as Graphviz DOT text."""

    extension = ".dot"

    def render(self, root: Value, out: BinaryIO) -> None:
        nodes, edges = trace(root)
        with text_writer(out) as w:
            w.write("digraph {\n  rankdir=LR;\n")
            for node in nodes:
                uid = str(id(node))
                label = f"{{ data {node.data:.4f} | grad {node.grad:.4f} }}"
                w.write(f'  "{uid}" [label="{label}", shape=record];\n')
                if node._op:
                    w.write(f'  "{uid}_op" [label="{node._op}"];\n')
                    w.write(f'  "{uid}_op" -> "{uid}";\n')
            for parent, child in edges:
                w.write(f'  "{id(parent)}" -> "{id(child)}_op";\n')
            w.write("}\n")


class MermaidRenderer(GraphRenderer):
    """Renders the graph as a Mermaid flowchart."""

    extension = ".mmd"

    def render(self, root: Value, out: BinaryIO) -> None:
        nodes, edges = trace(root)
        with text_writer(out) as w:
            w.write("flowchart LR\n")
            for node in nodes:
                uid = f"n{id(node)}"
                w.write(f'  {uid}["data {node.data:.4f} | grad {node.grad:.4f}"]\n')
                if node._op:
                    w.write(f'  {uid}_op(("{node._op}"))\n')
                    w.write(f"  {uid}_op --> {uid}\n")
            for parent, child in edges:
                w.write(f"  n{id(parent)} --> n{id(child)}_op\n")


class GraphvizRenderer(GraphRenderer):
    """Renders the graph with Graphviz in any format it supports, such as svg or png."""

    def __init__(self, output_format: str) -> None:
        self.output_format = output_format
        self.extension = f".{output_format}"

    def render(self, root: Value, out: BinaryIO) -> None:
        dot = io.BytesIO()
        DotRenderer().render(root, dot)
        result = subprocess.run(
            ["dot", f"-T{self.output_format}"],
            input=dot.getvalue(),
            capture_output=True,
            check=True,
        )
        out.write(result.stdout)


RENDERERS: dict[str, Callable[[], GraphRenderer]] = {
    "dot": DotRenderer,
    "mermaid": MermaidRenderer,
    "svg": partial(GraphvizRenderer, "svg"),
    "png": partial(GraphvizRenderer, "png"),
}


def create_renderer(fmt: str) -> GraphRenderer:
    """Return a new renderer for the named format."""
    factory = RENDERERS.get(fmt)
    if factory is None:
        raise ValueError(f"Unknown format {fmt!r}; choose from {sorted(RENDERERS)}")
    return factory()