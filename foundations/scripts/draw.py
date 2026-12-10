"""Draw the computation graph of a Value expression.

Run it to see what the engine records. It builds `(a + b) * a`, runs backpropagation,
and draws every node with its `data` and `grad`. This is the example worked by hand in
the engine's docstring, so the printed gradients can be checked against it.

Examples:
    uv run python scripts/draw.py --format svg --output graph.svg
    uv run python scripts/draw.py --format mermaid
"""

import argparse
from pathlib import Path

from foundations.engine import Value
from foundations.outputs import to_file, to_stdout
from foundations.viz import RENDERERS, create_renderer


def build_graph() -> Value:
    """Build the expression to draw and run backpropagation on it.

    Calling `backward()` before drawing fills in every `grad`, so the picture shows
    the gradients as well as the values. Here `a` feeds two operations (the sum and
    the product), which is why its gradient is the sum of two contributions.
    """
    a = Value(2.0)
    b = Value(3.0)
    c = a + b
    out = c * a
    out.backward()
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line.

    Python note: `argparse` is the standard library's command-line parser. The module
    docstring is reused as the `--help` description, and `choices` rejects any format
    that is not in the renderer registry. Passing `argv` explicitly, instead of always
    reading `sys.argv`, makes the function easy to call from tests.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=sorted(RENDERERS), default="svg")
    parser.add_argument(
        "--output",
        type=Path,
        help="Output file. Writes to standard output if omitted.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Render the graph in the chosen format to a file or standard output."""
    args = parse_args(argv)
    renderer = create_renderer(args.format)
    root = build_graph()
    if args.output is None:
        to_stdout(renderer, root)
    else:
        to_file(renderer, root, args.output)


# Python note: this block runs only when the file is executed as a script, not when it
# is imported, so tests can import `main` without starting the program. It is Python's
# equivalent of Java's `public static void main`.
if __name__ == "__main__":
    main()