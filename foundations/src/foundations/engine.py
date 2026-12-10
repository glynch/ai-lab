"""A scalar automatic differentiation (autograd) engine.

Training a neural network means nudging each parameter in the direction that lowers
the loss. The gradient of the loss with respect to a parameter says which direction
that is and how strongly the loss reacts to it. Computing gradients by hand does not
scale, so we let the computation record itself instead.

Every arithmetic operation on a `Value` builds a new `Value` that remembers its inputs
and how to pass a gradient back to them. The result is a graph. Calling `backward()` on
the final value walks that graph in reverse and applies the chain rule at each step.

Python note: names like `__add__` are "dunder" (double underscore) methods. Python calls
them when you use an operator, so `a + b` runs `a.__add__(b)`. This is what lets us write
ordinary-looking maths on `Value` objects.
"""

import math
from collections.abc import Callable


class Value:
    """A scalar that records how it was computed, so gradients can flow back.

    Attributes:
        data: The number itself.
        grad: The derivative of the final output with respect to this value. It starts
            at zero and is filled in by `backward()`.
        _prev: The values this one was computed from (its inputs in the graph).
        _op: The operation that produced it, kept only for drawing the graph.
        _backward: A closure that adds this node's contribution to its inputs' grads.
            It is a no-op for leaf values, which have no inputs.
    """

    def __init__(self, data: float, _children: tuple["Value", ...] = (), _op: str = "") -> None:
        """Create a value, optionally recording the values and operation it came from.

        Users create leaf values with just `data`. The `_children` and `_op` arguments
        are filled in by the operators below when they build a new node.
        """
        self.data = data
        self.grad = 0.0
        self._prev = set(_children)
        self._op = _op
        self._backward: Callable[[], None] = lambda: None

    def __add__(self, other: "Value | float") -> "Value":
        """Return self + other as a new node.

        For out = a + b, a small change in a changes out by the same amount, so the
        local derivative is 1 for both inputs and each receives out.grad unchanged.
        A plain number is wrapped in a Value so `a + 1` works.
        """
        rhs = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + rhs.data, (self, rhs), "+")

        def _backward() -> None:
            # `+=`, not `=`: one value can feed several operations, and each one
            # contributes its own share of the gradient.
            self.grad += out.grad
            rhs.grad += out.grad

        out._backward = _backward
        return out

    def __radd__(self, other: float) -> "Value":
        """Handle `number + value`, where Python tries the number's `+` first and fails."""
        return self + other

    def __mul__(self, other: "Value | float") -> "Value":
        """Return self * other as a new node.

        For out = a * b, the derivative with respect to a is b and with respect to b is
        a. Each input's gradient is the other input's data times out.grad (the chain rule).
        """
        rhs = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * rhs.data, (self, rhs), "*")

        def _backward() -> None:
            self.grad += rhs.data * out.grad
            rhs.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __rmul__(self, other: float) -> "Value":
        """Handle `number * value`, where Python tries the number's `*` first and fails."""
        return self * other

    def __neg__(self) -> "Value":
        """Return -self, built as multiplication by -1 so it needs no backward of its own."""
        return self * -1

    def __sub__(self, other: "Value | float") -> "Value":
        """Return self - other, built as self + (-other) from operations we already have."""
        return self + (-other)

    def __rsub__(self, other: float) -> "Value":
        """Handle `number - value`, built as number + (-value)."""
        return other + (-self)

    def __pow__(self, exponent: float) -> "Value":
        """Return self ** exponent as a new node, for a constant (non-Value) exponent.

        The power rule gives d(x^n)/dx = n * x^(n-1). The exponent is a plain number,
        not a node, so no gradient flows to it. That is enough for division and squares.
        """
        out = Value(self.data**exponent, (self,), f"**{exponent}")

        def _backward() -> None:
            self.grad += exponent * self.data ** (exponent - 1) * out.grad

        out._backward = _backward
        return out

    def __truediv__(self, other: "Value | float") -> "Value":
        """Return self / other, built as self * other**-1 so it needs no backward of its own."""
        rhs = other if isinstance(other, Value) else Value(other)
        return self * rhs**-1

    def __rtruediv__(self, other: float) -> "Value":
        """Handle `number / value`, built as number * value**-1."""
        return other * self**-1

    def tanh(self) -> "Value":
        """Return tanh(self) as a new node.

        tanh squashes any number into the range -1 to 1. Its derivative is 1 - tanh(x)^2,
        which can be computed from the output t we already have, so nothing is recomputed.
        """
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")

        def _backward() -> None:
            self.grad += (1 - t**2) * out.grad

        out._backward = _backward
        return out

    def relu(self) -> "Value":
        """Return max(0, self) as a new node.

        The derivative is 1 where the input was positive and 0 where it was clipped, so
        the gradient either passes through unchanged or is blocked. The output is
        positive exactly when the input was, so we test the output.
        """
        out = Value(max(0.0, self.data), (self,), "relu")

        def _backward() -> None:
            self.grad += (1.0 if out.data > 0 else 0.0) * out.grad

        out._backward = _backward
        return out

    def __repr__(self) -> str:
        """Show the value and its gradient, which is what you want when printing a graph."""
        return f"Value(data={self.data}, grad={self.grad})"

    def topological_order(self) -> list["Value"]:
        """Return every node reachable from self, each one after all of its inputs.

        Backpropagation needs this order. A node's gradient is only complete once every
        node that uses it has pushed its share back, so we process the graph from the
        output towards the inputs, which is this list reversed. The search goes
        depth-first and appends a node only after all of its inputs.
        """
        order: list[Value] = []
        visited: set[Value] = set()

        def build(node: Value) -> None:
            if node not in visited:
                visited.add(node)
                for parent in node._prev:
                    build(parent)
                order.append(node)

        build(self)
        return order

    def backward(self) -> None:
        """Backpropagate from self: seed its gradient with 1, then run each closure in reverse order.

        The seed is 1 because the derivative of self with respect to itself is 1.
        Every other gradient is then the chain rule applied step by step: each node's
        closure multiplies its own local derivative by the gradient it received and
        adds the result to its inputs.
        """
        order = self.topological_order()
        self.grad = 1.0
        for node in reversed(order):
            node._backward()