"""A tensor autograd engine: the scalar `Value` idea with a NumPy array inside.

In `foundations`, every number was its own `Value` object, so a layer with 8 inputs and
8 outputs meant 64 separate multiplications, each a Python object with its own closure.
Here one `Tensor` holds a whole array. A single `matmul` does all 64 multiplications in
one call to compiled NumPy code, which is why this version is so much faster.

The autograd idea is unchanged. Every operation builds a new `Tensor` that remembers its
inputs and a closure (`_backward`) that adds its share of the gradient to those inputs.
`backward()` runs the closures in reverse order.

Two things are new compared with scalars, and they are what this file is really about:

1. `grad` always has the same shape as `data`. So when an operation combined arrays of
   different shapes (broadcasting), the gradient must be shrunk back to each input's own
   shape. That is `_unbroadcast`.
2. `matmul`, whose backward pass is itself two matrix multiplications.
"""

from collections.abc import Callable
from typing import Any
import numpy as np
from numpy.typing import ArrayLike, DTypeLike, NDArray

# Python note: `type X = ...` (Python 3.12+) declares a type alias, a name for a type
# that tools such as mypy understand. `NDArray[np.floating[Any]]` means "a NumPy array
# whose elements are floating-point numbers of any size (float32, float64, ...)".
type FloatArray = NDArray[np.floating[Any]]


def _unbroadcast(grad: FloatArray, shape: tuple[int, ...]) -> FloatArray:
    """Sum a gradient down to `shape`, undoing the copying that broadcasting did.

    Broadcasting lets NumPy combine arrays of different shapes. Adding a bias of shape
    (4,) to a batch of shape (32, 4) behaves as if the bias were copied onto all 32
    rows. Going forward that is a copy. Going backward it must be the opposite: the
    bias was used 32 times, so its gradient is the sum of the 32 row gradients.

    NumPy broadcasts in two ways, and each needs its own sum:

    - Missing leading axes, such as (4,) against (32, 4): sum over the extra leading axes.
    - Axes of size 1, such as (1, 4) against (32, 4): sum over that axis, keeping it as
      size 1.

    A scalar `Value` never had this problem, because it never had a shape.
    """
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad


class Tensor:
    """An array that records how it was computed, so gradients can flow back.

    Attributes:
        data: The array itself. It is always a floating-point array.
        grad: The derivative of the final output with respect to each element of
            `data`. It has the same shape and dtype as `data`, starts at zero and is
            filled in by `backward()`.
        _prev: The tensors this one was computed from.
        _op: The operation that produced it, kept for drawing and debugging.
        _backward: A closure that adds this node's contribution to its inputs' grads.
            It does nothing for leaf tensors, which have no inputs.

    Python note: `Tensor` does not define `__eq__`, so `==` compares identity (the same
    object), as `==` does for Java objects without an `equals` override. That is what
    lets tensors be used in sets, which the graph traversal relies on.
    """

    def __init__(
        self,
        data: ArrayLike,
        dtype: DTypeLike | None = None,
        _children: tuple["Tensor", ...] = (),
        _op: str = "",
    ) -> None:
        """Create a tensor from numbers, a list or an array.

        With no `dtype`, an array that is already floating-point keeps its dtype, and
        anything else (a Python float, a list of ints) becomes `float64`. An explicit
        `dtype` must be a floating-point type, because gradients are fractional and an
        integer tensor could not hold one.

        If `data` is already a NumPy array it is not copied, so the tensor shares memory
        with it. An optimizer that updates `data` in place will change that array too.

        Users create tensors with just `data`. The `_children` and `_op` arguments are
        filled in by the operators below when they build a new node.
        """
        array = np.asarray(data) if dtype is None else np.asarray(data, dtype=dtype)
        if not np.issubdtype(array.dtype, np.floating):
            if dtype is not None:
                raise TypeError(f"Tensor needs a floating-point dtype, got {array.dtype}")
            array = array.astype(np.float64)
        self.data: FloatArray = array
        self.grad: FloatArray = np.zeros_like(array)
        self._prev = set(_children)
        self._op = _op
        self._backward: Callable[[], None] = lambda: None

    @property
    def shape(self) -> tuple[int, ...]:
        """The shape of the underlying array, for example (32, 8) for a batch of 32 rows.

        Python note: `@property` makes a method readable like a field, so you write
        `t.shape` rather than `t.shape()`. It is like a Java getter without the call.
        """
        return self.data.shape

    def _wrap(self, other: "Tensor | float") -> "Tensor":
        """Return other as a Tensor, giving a plain number the same dtype as self.

        Matching the dtype matters: wrapping the 2.0 in `float32_tensor * 2.0` as a
        default `float64` would silently promote the whole result to `float64`.
        """
        if isinstance(other, Tensor):
            return other
        return Tensor(other, dtype=self.data.dtype)

    def __add__(self, other: "Tensor | float") -> "Tensor":
        """Return self + other as a new node, broadcasting if the shapes differ.

        The local derivative is 1 for both inputs, so each receives `out.grad`, shrunk
        back to its own shape by `_unbroadcast`.
        """
        rhs = self._wrap(other)
        out = Tensor(self.data + rhs.data, _children=(self, rhs), _op="+")

        def _backward() -> None:
            # `+=`, not `=`: one tensor can feed several operations, and each one
            # contributes its own share of the gradient.
            self.grad += _unbroadcast(out.grad, self.data.shape)
            rhs.grad += _unbroadcast(out.grad, rhs.data.shape)

        out._backward = _backward
        return out

    def __radd__(self, other: float) -> "Tensor":
        """Handle `number + tensor`, where Python tries the number's `+` first and fails."""
        return self + other

    def __mul__(self, other: "Tensor | float") -> "Tensor":
        """Return self * other as a new node, element by element (not a matrix product).

        As with scalars, each input's gradient is the other input's data times
        `out.grad`. Here that product is element-wise, then shrunk back to the input's
        shape if the multiplication broadcast it.
        """
        rhs = self._wrap(other)
        out = Tensor(self.data * rhs.data, _children=(self, rhs), _op="*")

        def _backward() -> None:
            self.grad += _unbroadcast(rhs.data * out.grad, self.data.shape)
            rhs.grad += _unbroadcast(self.data * out.grad, rhs.data.shape)

        out._backward = _backward
        return out

    def __rmul__(self, other: float) -> "Tensor":
        """Handle `number * tensor`, where Python tries the number's `*` first and fails."""
        return self * other

    def __neg__(self) -> "Tensor":
        """Return -self, built as multiplication by -1 so it needs no backward of its own."""
        return self * -1

    def __sub__(self, other: "Tensor | float") -> "Tensor":
        """Return self - other, built as self + (-other) from operations we already have."""
        return self + (-other)

    def __rsub__(self, other: float) -> "Tensor":
        """Handle `number - tensor`, built as number + (-tensor)."""
        return other + (-self)

    def __pow__(self, exponent: float) -> "Tensor":
        """Return self ** exponent element by element, for a constant (non-Tensor) exponent.

        The power rule gives d(x^n)/dx = n * x^(n-1). The exponent is a plain number, so
        no gradient flows to it. That is enough for division and squares.
        """
        out = Tensor(self.data**exponent, _children=(self,), _op=f"**{exponent}")

        def _backward() -> None:
            self.grad += exponent * self.data ** (exponent - 1) * out.grad

        out._backward = _backward
        return out

    def __truediv__(self, other: "Tensor | float") -> "Tensor":
        """Return self / other, built as self * other**-1 so it needs no backward of its own."""
        return self * self._wrap(other) ** -1

    def __rtruediv__(self, other: float) -> "Tensor":
        """Handle `number / tensor`, built as number * tensor**-1."""
        return other * self**-1

    def __matmul__(self, other: "Tensor") -> "Tensor":
        """Return the matrix product self @ other as a new node.

        Python note: `@` is Python's matrix-multiplication operator, and `a @ b` calls
        `a.__matmul__(b)`. Java has no equivalent, which is why libraries there use
        method calls such as `a.multiply(b)`.

        For shapes (n, k) @ (k, m) the result is (n, m): row i of the result is row i of
        `self` combined with every column of `other`. Both inputs need at least 2
        dimensions. Extra leading dimensions are treated as a batch of matrices, which
        is what attention will need later.

        Backward. Each result element is out[i, j] = sum over k of a[i, k] * b[k, j].
        So the derivative of out[i, j] with respect to a[i, k] is b[k, j], and the
        gradient of a[i, k] adds up over every j:

            grad_a[i, k] = sum over j of out.grad[i, j] * b[k, j]

        That sum is a matrix product again: `out.grad @ b.T`. By the same argument
        `grad_b = a.T @ out.grad`. The shapes check out: (n, m) @ (m, k) is (n, k), which
        is the shape of `a`. Transposing only the last two axes (`swapaxes`) keeps this
        correct when there are batch dimensions in front.
        """
        if self.data.ndim < 2 or other.data.ndim < 2:
            raise ValueError("matmul needs at least 2 dimensions on both sides")
        out = Tensor(self.data @ other.data, _children=(self, other), _op="@")

        def _backward() -> None:
            self.grad += _unbroadcast(out.grad @ np.swapaxes(other.data, -1, -2), self.data.shape)
            other.grad += _unbroadcast(np.swapaxes(self.data, -1, -2) @ out.grad, other.data.shape)

        out._backward = _backward
        return out

    def sum(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> "Tensor":
        """Add up the elements, over every axis or just the given ones.

        With `axis=None` the result is a single number. With `keepdims=True` the summed
        axes stay in the shape with size 1, which makes the result broadcast back
        against the original.

        Backward. Every element that went into a sum affects the result with weight 1,
        so each one receives the result's gradient. The reduced axes are put back (size
        1) and the gradient is broadcast out to the input's shape.
        """
        # NumPy's type stubs only accept the literal True or False for keepdims, not a
        # bool variable. Holding the array as `Any` means mypy has no overloads to match.
        # The call itself is unchanged and runs correctly.
        data: Any = self.data
        out = Tensor(np.asarray(data.sum(axis=axis, keepdims=keepdims)), _children=(self,), _op="sum")

        def _backward() -> None:
            grad = out.grad
            if axis is not None and not keepdims:
                grad = np.expand_dims(grad, axis)
            self.grad += np.broadcast_to(grad, self.data.shape)

        out._backward = _backward
        return out

    def mean(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> "Tensor":
        """Average the elements, over every axis or just the given ones.

        Built as a sum divided by the number of elements averaged, so it needs no
        backward of its own.
        """
        total = self.sum(axis=axis, keepdims=keepdims)
        return total / (self.data.size // total.data.size)

    def tanh(self) -> "Tensor":
        """Return tanh of every element as a new node.

        The derivative is 1 - tanh(x)^2, which can be computed from the output `t` we
        already have, so nothing is recomputed.
        """
        t = np.tanh(self.data)
        out = Tensor(t, _children=(self,), _op="tanh")

        def _backward() -> None:
            self.grad += (1 - t**2) * out.grad

        out._backward = _backward
        return out

    def relu(self) -> "Tensor":
        """Return max(0, x) for every element as a new node.

        The derivative is 1 where the input was positive and 0 where it was clipped, so
        each element's gradient either passes through or is blocked. The output is
        positive exactly when the input was, so we test the output.
        """
        out = Tensor(np.maximum(self.data, 0.0), _children=(self,), _op="relu")

        def _backward() -> None:
            self.grad += (out.data > 0) * out.grad

        out._backward = _backward
        return out

    def __repr__(self) -> str:
        """Show the array and its gradient, which is what you want when printing a graph."""
        return f"Tensor(data={self.data!r}, grad={self.grad!r})"

    def topological_order(self) -> list["Tensor"]:
        """Return every tensor reachable from self, each one after all of its inputs.

        Backpropagation needs this order. A node's gradient is only complete once every
        node that uses it has pushed its share back, so we process the graph from the
        output towards the inputs, which is this list reversed.
        """
        order: list[Tensor] = []
        visited: set[Tensor] = set()

        def build(node: Tensor) -> None:
            if node not in visited:
                visited.add(node)
                for parent in node._prev:
                    build(parent)
                order.append(node)

        build(self)
        return order

    def backward(self) -> None:
        """Backpropagate from self: seed its gradient with 1, then run each closure in reverse.

        The starting point must be a single number, such as a loss, because "the
        derivative of the output" is only well defined for one output. To start from an
        array, reduce it first with `sum()` or `mean()`.
        """
        if self.data.size != 1:
            raise ValueError("backward() needs a single-value result; reduce it with sum() or mean()")
        order = self.topological_order()
        self.grad = np.ones_like(self.data)
        for node in reversed(order):
            node._backward()