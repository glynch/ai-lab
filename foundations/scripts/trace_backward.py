"""Step through backpropagation by hand and print every value."""

from foundations.engine import Value


def show(title: str, **nodes: Value) -> None:
    """Print the data and grad of each named node."""
    print(title)
    for name, node in nodes.items():
        print(f"  {name}: data={node.data} grad={node.grad} prev={node._prev} op={node._op}")
    print()


def main() -> None:
    """Build d = (a + b) * a and call each closure manually, in backward order."""
    a = Value(2.0)
    b = Value(3.0)
    c = a + b
    d = c * a
    show("After the forward pass", a=a, b=b, c=c, d=d)

    d.grad = 1.0
    show("Seed: d.grad = 1", a=a, b=b, c=c, d=d)

    d._backward()
    show("After d._backward()   (self=c, rhs=a, out=d)", a=a, b=b, c=c, d=d)

    c._backward()
    show("After c._backward()   (self=a, rhs=b, out=c)", a=a, b=b, c=c, d=d)


if __name__ == "__main__":
    main()