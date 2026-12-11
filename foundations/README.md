# foundations

A scalar autograd engine and a small neural network library, written in plain
Python with no dependencies. Every number in the network is a `Value` object that
remembers how it was computed, so you can follow each step of training with
nothing hidden.

## Setup

This project needs Python 3.13 or newer and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

The library has no runtime dependencies. The only packages installed are the
development tools, mypy and pytest.

## Project layout

```text
foundations/
├── src/foundations/   the library
├── scripts/           programs to run
└── tests/             one test file per module
```

The tests mirror the library: `tests/test_engine.py` tests `engine.py`, and so
on for every module.

## Reading order

Read the library in the order below. Each module uses only the ones above it,
except for the drawing modules at the end, which only need `engine.py`.

| Module | What it adds | Read it for |
| --- | --- | --- |
| `engine.py` | `Value`, a number that records how it was computed | How gradients flow backwards through a graph |
| `activations.py` | `Tanh`, `ReLU`, `Identity` | The nonlinearity inside a neuron |
| `nn.py` | `Neuron`, `Layer`, `MLP` | How a network is built from `Value` operations |
| `losses.py` | `MeanSquaredError` | Turning predictions into one number to minimise |
| `optim.py` | `SGD` | Turning gradients into parameter updates |
| `data.py` | `Dataset`, `xor`, `load_csv` | Holding examples and splitting train from test |
| `preprocessing.py` | `Standardizer`, `standardize` | Rescaling columns, fitted on training data only |
| `trainer.py` | `Trainer` | The loop that ties the pieces together |
| `viz.py` | Graph renderers (DOT, Mermaid, SVG, PNG) | Drawing the graph behind a `Value` |
| `outputs.py` | `to_string`, `to_file`, `to_stdout` | Sending a rendered graph somewhere |

## Things to run

### See a graph

`draw.py` builds `(a + b) * a`, runs backpropagation and draws every node with
its `data` and `grad`.

```bash
uv run python scripts/draw.py --format mermaid
uv run python scripts/draw.py --format svg --output graph.svg
```

The `dot` and `mermaid` formats are plain text. The `svg` and `png` formats
need [Graphviz](https://graphviz.org/) installed, because they use its `dot`
program.

### Watch backpropagation step by step

`trace_network.py` builds a small regression network by hand (2 inputs, 2 hidden
ReLU neurons, 1 output) and fires each node's backward closure one at a time,
printing which gradients each one changed.

```bash
uv run python scripts/trace_network.py
uv run python scripts/trace_network.py --graphs graphs --format mermaid
```

With `--graphs DIR`, it also writes one graph file per step, so you can step
through the drawings as well as the text.

### Train on real data

The training script needs the California housing CSV, which this project does
not download. The sibling `datafetch` project does. Fetch it once:

```bash
cd ../datafetch
uv run datafetch california_housing
cd ../foundations
```

`datafetch` prints the path of the CSV it wrote. Pass that path to the script
with `--csv`:

```bash
uv run python scripts/train_housing.py \
  --csv ../datafetch/data/california_housing/california_housing.csv \
  --max-rows 0 --epochs 10
```

`--max-rows` defaults to 1000, which gives a quick run. `0` uses all 20,640
rows. Run `uv run python scripts/train_housing.py --help` for the other options.

## Results

One run on a MacBook Pro 16" (2021) with an M1 Max, 64 GB and macOS Tahoe 26.6,
using the defaults (batch size 32, learning rate 0.05, seed 0):

```text
train=16512 test=4128 parameters=153
baseline: always predicting the mean gives a loss of about 1.0
epoch   1  train 0.4069  test 0.3436  19.6s
epoch   2  train 0.3063  test 0.3219  24.2s
epoch   3  train 0.2929  test 0.3118  24.1s
epoch   4  train 0.2842  test 0.2879  23.1s
epoch   5  train 0.2817  test 0.3048  23.5s
epoch   6  train 0.2761  test 0.2805  25.9s
epoch   7  train 0.2714  test 0.2908  24.5s
epoch   8  train 0.2702  test 0.2719  24.6s
epoch   9  train 0.2664  test 0.2835  23.8s
epoch  10  train 0.2623  test 0.2689  23.8s
test RMSE: about $59,812
```

The whole run took 4 minutes 9 seconds.

Losses are on the standardised scale, so predicting the mean scores about 1.0
and the network gets to about 0.27. The test loss is noisy from epoch to epoch
(it rises at epochs 5, 7 and 9) because each update uses a small random batch of
32 rows. Timings depend on your machine.

An epoch takes about 24 seconds for 20,640 rows, roughly a millisecond per row.
That is slow because every number is a Python object, and every operation builds
a new node and a closure. It is the price of seeing everything, and it is why
this library is for learning how training works, not for training large models.

## Running the checks

```bash
uv run pytest
uv run mypy
```

`mypy` runs in strict mode over `src` and `tests`.
