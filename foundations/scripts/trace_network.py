"""Step through backpropagation on a small regression network, one closure at a time.

`Value.backward()` runs every closure in a single call, so the individual steps are
invisible. This script does the same job by hand. It builds a tiny network, seeds the
loss gradient with 1, then fires each node's `_backward` closure in reverse order and
prints which gradients changed. Reading the output top to bottom shows the chain rule
being applied, one operation at a time.

The network is built from raw `Value` operations rather than the `MLP` class, so every
weight and intermediate result has a name you can follow:

    2 inputs -> 2 hidden ReLU neurons -> 1 output -> squared error against a target

Example:
    uv run python scripts/trace_network.py
    uv run python scripts/trace_network.py --graphs graphs --format svg
"""

import argparse
from pathlib import Path

from foundations.engine import Value
from foundations.outputs import to_file
from foundations.viz import RENDERERS, create_renderer


def build_loss() -> tuple[Value, dict[Value, str]]:
    """Build the network and return the loss plus a name for each important node.

    The expressions create more nodes than we name. For example `h1_w1 * x1 + h1_w2 * x2
    + h1_b` makes two products and two sums, and only the final sum is named `h1_sum`.
    The unnamed ones are labelled by their operation when printed (see `describe`).

    Python note: `names` is a dictionary keyed by `Value` objects. That works because
    `Value` does not define `__eq__`, so Python uses object identity for hashing, and
    two different nodes holding the same number are still different keys.
    """
    names: dict[Value, str] = {}

    def named(name: str, value: Value) -> Value:
        """Record a name for value and return it, so a name can be added inline.

        Python note: this nested function writes into `names` from the enclosing
        scope. Changing the contents of a dictionary needs no special keyword.
        """
        names[value] = name
        return value

    x1 = named("x1", Value(1.0))
    x2 = named("x2", Value(2.0))
    target = 3.0

    h1_w1 = named("h1_w1", Value(1.0))
    h1_w2 = named("h1_w2", Value(1.0))
    h1_b = named("h1_b", Value(0.0))
    h2_w1 = named("h2_w1", Value(1.0))
    h2_w2 = named("h2_w2", Value(0.5))
    h2_b = named("h2_b", Value(0.0))
    out_w1 = named("out_w1", Value(1.0))
    out_w2 = named("out_w2", Value(1.0))
    out_b = named("out_b", Value(0.0))

    # Each hidden neuron is a weighted sum followed by ReLU. The output neuron has no
    # activation, as in a regression network. The loss is the squared error against
    # the target, for a single example.
    h1_sum = named("h1_sum", h1_w1 * x1 + h1_w2 * x2 + h1_b)
    h1 = named("h1", h1_sum.relu())
    h2_sum = named("h2_sum", h2_w1 * x1 + h2_w2 * x2 + h2_b)
    h2 = named("h2", h2_sum.relu())
    prediction = named("prediction", out_w1 * h1 + out_w2 * h2 + out_b)
    error = named("error", prediction - target)
    loss = named("loss", error**2)
    return loss, names


def describe(node: Value, names: dict[Value, str]) -> str:
    """Return a readable label: the node's name, or its operation and value.

    A named node shows its name. An unnamed node that came from an operation shows the
    operation and its value, such as `(*) 3`. An unnamed leaf is a plain number that an
    operator wrapped in a `Value`, such as the target, and shows as `const`.

    Python note: `:g` formats a float compactly, so `3.0` prints as `3`.
    """
    if node in names:
        return names[node]
    if node._op:
        return f"({node._op}) {node.data:g}"
    return f"const {node.data:g}"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--graphs",
        type=Path,
        metavar="DIR",
        help="Also write one graph file per step into this directory.",
    )
    parser.add_argument("--format", choices=sorted(RENDERERS), default="svg")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Run backpropagation one closure at a time, printing what each one changes.

    This is `Value.backward()` unrolled. That method seeds the output gradient, then
    loops over the nodes in reverse topological order calling each `_backward`. Here
    the same loop runs in the script, with a snapshot of every gradient before and
    after each call, so the difference shows exactly what that closure contributed.
    """
    args = parse_args(argv)
    loss, names = build_loss()
    order = loss.topological_order()
    renderer = create_renderer(args.format)

    def save_graph(step: int) -> None:
        """Write the graph as it stands after this step, if `--graphs` was given.

        Every file draws the same graph from `loss`, but the `grad` shown in each box
        has changed, so the files form a frame-by-frame record of backpropagation.
        """
        if args.graphs is not None:
            args.graphs.mkdir(parents=True, exist_ok=True)
            to_file(renderer, loss, args.graphs / f"step_{step:02d}{renderer.extension}")

    print("Forward pass")
    for node in order:
        if node in names:
            print(f"  {names[node]:<11} data={node.data:g}")
    print()

    # Seed the gradient by hand: the derivative of the loss with respect to itself is 1.
    loss.grad = 1.0
    print("Seed: loss.grad = 1")
    print()
    save_graph(0)

    step = 0
    for node in reversed(order):
        if not node._prev:
            continue  # a leaf has no inputs, so its closure does nothing
        # Copy every gradient first, so we can report which ones this closure changed.
        before = {n: n.grad for n in order}
        node._backward()
        step += 1
        inputs = sorted(node._prev, key=order.index)
        print(f"Step {step}: {describe(node, names)} fires")
        print(f"  inputs: {', '.join(describe(n, names) for n in inputs)}")
        for n in order:
            if n.grad != before[n]:
                print(f"  {describe(n, names)}.grad  {before[n]:g} -> {n.grad:g}")
        print()
        save_graph(step)

    # After all closures have fired, the leaves hold the gradients that an optimizer
    # would use to update the weights.
    print("Final gradients of the inputs and parameters")
    for node in order:
        if node in names and not node._prev:
            print(f"  {names[node]:<11} grad={node.grad:g}")


if __name__ == "__main__":
    main()