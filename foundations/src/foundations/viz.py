"""Drawing the computation graph behind a `Value`.

Seeing the graph makes backpropagation concrete: each box shows a node's `data` and
`grad`, and each operation sits between its inputs and its output. The drawing is built
in two steps. `trace` collects the nodes and edges, then a renderer writes them in one
output format. Renderers share one interface, so the scripts can pick a format by name.
"""

import io
import subprocess
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial
from typing import BinaryIO, TextIO

from foundations.engine import Value


def trace(root: Value) -> tuple[set[Value], set[tuple[Value, Value]]]:
    """Collect every node and every (input, output) edge reachable from root.

    This walks the same graph as `Value.topological_order`, but returns the edges too,
    because a drawing needs the connections and backpropagation only needs the order.
    """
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

    Python note: a binary stream takes bytes, a text stream takes strings.
    `TextIOWrapper` converts between them. Closing the wrapper would also close the
    stream underneath, which is why we `detach()` it instead. `@contextmanager` turns
    this generator into something usable in a `with` block: the code before `yield`
    runs on entry and the `finally` block runs on exit, like try-with-resources in Java.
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
    """Renders the graph as Graphviz DOT text.

    DOT is Graphviz's plain-text graph language, and the other Graphviz formats are
    produced from it. Each `Value` becomes a record box showing data and grad. Each
    operation becomes its own small node between its inputs and its output, so `a + b`
    is drawn as a -> (+) -> result.
    """

    extension = ".dot"

    def render(self, root: Value, out: BinaryIO) -> None:
        """Write DOT text for the graph that produced root.

        Nodes are identified by `id(node)`, the object's unique identity in Python,
        because two different nodes can hold the same numbers. A leaf has no operation,
        so it gets no operation node. `rankdir=LR` lays the graph out left to right.
        """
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
    """Renders the graph as a Mermaid flowchart.

    Mermaid is a text diagram format that many Markdown viewers draw directly, so this
    needs no Graphviz install. The structure matches the DOT output: a box per value
    and a round node per operation.
    """

    extension = ".mmd"

    def render(self, root: Value, out: BinaryIO) -> None:
        """Write a Mermaid flowchart for the graph that produced root."""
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
    """Renders the graph with Graphviz in any format it supports, such as svg or png.

    It builds the DOT text first, then hands it to the `dot` program, which does the
    layout and drawing. Graphviz must be installed on the machine for this to work.
    """

    def __init__(self, output_format: str) -> None:
        """Choose the Graphviz output format, for example "svg" or "png".

        The extension is set per instance here, because it depends on the format chosen.
        """
        self.output_format = output_format
        self.extension = f".{output_format}"

    def render(self, root: Value, out: BinaryIO) -> None:
        """Write the drawn graph to out, as bytes in the chosen format.

        The DOT text is piped to `dot` on its standard input and the drawing is read
        back from its standard output. `check=True` raises an error if `dot` fails
        instead of silently writing nothing.
        """
        dot = io.BytesIO()
        DotRenderer().render(root, dot)
        result = subprocess.run(
            ["dot", f"-T{self.output_format}"],
            input=dot.getvalue(),
            capture_output=True,
            check=True,
        )
        out.write(result.stdout)


# Format name -> a function that builds a renderer. `partial(GraphvizRenderer, "svg")`
# is that class with its first argument already filled in, so every entry can be called
# with no arguments. Adding a format means adding one line here.
RENDERERS: dict[str, Callable[[], GraphRenderer]] = {
    "dot": DotRenderer,
    "mermaid": MermaidRenderer,
    "svg": partial(GraphvizRenderer, "svg"),
    "png": partial(GraphvizRenderer, "png"),
}


def create_renderer(fmt: str) -> GraphRenderer:
    """Return a new renderer for the named format.

    Raises ValueError listing the valid names, so a typo in a command-line option gives
    a useful message.
    """
    factory = RENDERERS.get(fmt)
    if factory is None:
        raise ValueError(f"Unknown format {fmt!r}; choose from {sorted(RENDERERS)}")
    return factory()