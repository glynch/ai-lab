# tensors

The `foundations` autograd engine and neural network library, rebuilt on NumPy
arrays. A `Tensor` holds a whole array instead of one number, so a single matrix
product does the work of thousands of scalar multiplications. The idea is the
same as in `foundations`: every operation records how to pass gradients back,
and `backward()` replays them in reverse. What changes is the speed, and a few
new problems that only arrays have.

NumPy is the only runtime dependency.

## Setup

This project needs Python 3.13 or newer and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

## Project layout

```text
tensors/
├── src/tensors/   the library
├── scripts/       programs to run
└── tests/         one test file per module
```

The tests mirror the library: `tests/test_tensor.py` tests `tensor.py`, and so
on for every module.

## What is new compared with foundations

- **One object, many numbers.** `Value` held a single float. `Tensor` holds an
  array, so a layer with 8 inputs and 8 outputs is one `matmul`, not 64 separate
  multiplications.
- **`grad` has the same shape as `data`.** When an operation combines arrays of
  different shapes, NumPy broadcasts them. Adding a bias of shape `(8,)` to a
  batch of shape `(32, 8)` copies the bias onto every row. Going backwards, the
  bias was used 32 times, so its gradient is the sum of 32 row gradients. That
  step is `_unbroadcast` in `tensor.py`.
- **`matmul` has a backward pass of its own.** For `C = A @ B`, the gradients are
  `grad @ B.T` for `A` and `A.T @ grad` for `B`. Both are matrix products again.
- **Layers are matrices.** A `Linear` layer holds one weight matrix and one bias
  vector, replacing the `Neuron` and `Layer` classes.
- **Targets are a column.** The model outputs shape `(n, 1)`, so targets must be
  `(n, 1)` too. A flat `(n,)` target would silently broadcast into an `(n, n)`
  array and give a wrong loss with no error, so the loss and the dataset reject it.
- **Precision is a choice.** A `Tensor` can be `float32` or `float64`, and plain
  numbers adopt the dtype of the tensor they meet. Integer dtypes are rejected,
  because a gradient is fractional.

The gradients are checked in the tests against finite differences, which nudge
each input a tiny amount and measure the change. That needs no calculus, so it
is an independent check of the backward passes.

## Reading order

Read the library in the order below. Each module uses only the ones above it.

| Module | What it adds | Read it for |
| --- | --- | --- |
| `tensor.py` | `Tensor`, with broadcasting-aware gradients and `matmul` | How the scalar engine becomes an array engine |
| `activations.py` | `Tanh`, `ReLU`, `Identity` | The nonlinearity applied to a whole array |
| `nn.py` | `Linear`, `MLP` | How a network is built from matrix products |
| `losses.py` | `MeanSquaredError` | A loss for a whole batch, with a shape check |
| `optim.py` | `SGD` | Updating every parameter array in place |
| `trainer.py` | `Trainer` | Mini-batches as slices of an array |
| `data.py` | `Dataset`, `load_csv` | Holding examples as arrays and splitting train from test |
| `preprocessing.py` | `Standardizer`, `standardize` | Rescaling columns with no loops |

## Train on real data

The training script needs the California housing CSV, which this project does
not download. The sibling `datafetch` project does. Fetch it once:

```bash
cd ../datafetch
uv run datafetch california_housing
cd ../tensors
```

Then pass the CSV path to the script with `--csv`:

```bash
uv run python scripts/train_housing.py \
  --csv ../datafetch/data/california_housing/california_housing.csv \
  --max-rows 0 --epochs 10
```

`--max-rows` defaults to 1000. `0` uses all 20,640 rows. `--dtype float32`
trains the model in single precision, and `float64` is the default. Run
`uv run python scripts/train_housing.py --help` for the other options.

## Results

One run on a MacBook Pro 16" (2021) with an M1 Max, 64 GB and macOS Tahoe 26.6,
using the defaults (batch size 32, learning rate 0.05, seed 0, `float64`):

```text
train=16512 test=4128 parameters=153 dtype=float64
baseline: always predicting the mean gives a loss of about 1.0
epoch   1  train 0.3857  test 0.3057  0.1s
epoch   2  train 0.2958  test 0.3041  0.1s
epoch   3  train 0.2776  test 0.2735  0.1s
epoch   4  train 0.2676  test 0.2685  0.1s
epoch   5  train 0.2611  test 0.2589  0.1s
epoch   6  train 0.2539  test 0.2493  0.1s
epoch   7  train 0.2514  test 0.2653  0.1s
epoch   8  train 0.2491  test 0.2488  0.1s
epoch   9  train 0.2443  test 0.2973  0.1s
epoch  10  train 0.2437  test 0.2475  0.1s
test RMSE: about $57,721
```

The whole command, including starting `uv` and Python, took 0.79 seconds.

The same problem with the scalar engine in `foundations` takes about 22 seconds
per epoch and 4 minutes 9 seconds for 10 epochs, so this is roughly 300 times
faster end to end. The per-epoch times here print as 0.1s because the output
rounds to one decimal place.

The network is the same shape as in `foundations` (8 inputs, hidden layers of 8
and 8, one output, 153 parameters), and both reach a test loss near 0.25 to 0.27
against a baseline of 1.0. They do not match digit for digit. NumPy's random
generator produces different numbers from Python's `random` module, so the same
seed gives a different split and different starting weights.

A `float32` run printed the same losses as the `float64` run to four decimal
places, which the output format cannot tell apart from a difference below that.

## Not built yet

The same MLP written in PyTorch is planned for this project, to show what a
framework does for you.

## Running the checks

```bash
uv run pytest
uv run mypy
```

`mypy` runs in strict mode over `src` and `tests`.
