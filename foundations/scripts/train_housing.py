"""Train an MLP on the California housing dataset with the scalar autograd engine.

This puts the whole library together: load a CSV, split it, standardise it, build an
MLP, and train it with SGD while printing the loss each epoch. It uses only the scalar
`Value` engine, so it is slow (about a millisecond per row). That is why `--max-rows`
defaults to 1000, and why the tensor version comes next.

The CSV is not part of this project. The sibling `datafetch` project downloads it, and
this script is pointed at the file with `--csv`.

Losses are on the standardised scale, where always predicting the mean scores about
1.0. The final line converts the test loss back into dollars.

Example:
    uv run python scripts/train_housing.py \
        --csv ../datafetch/data/california_housing/california_housing.csv \
        --max-rows 0 --epochs 10
"""

import argparse
import math
import random
import time
from pathlib import Path

from foundations.activations import Identity, Tanh
from foundations.data import Dataset, load_csv
from foundations.losses import MeanSquaredError
from foundations.nn import MLP
from foundations.optim import SGD
from foundations.preprocessing import standardize
from foundations.trainer import Trainer

TARGET_COLUMN = "MedHouseVal"
DOLLARS_PER_UNIT = 100_000  # the target is in units of $100,000


def parse_hidden(text: str) -> list[int]:
    """Parse a comma-separated list of hidden layer sizes, such as 8,8.

    Python note: raising `argparse.ArgumentTypeError` from a `type=` function makes
    argparse print a clean usage error instead of a stack trace.
    """
    sizes = [int(part) for part in text.split(",") if part.strip()]
    if not sizes or any(size < 1 for size in sizes):
        raise argparse.ArgumentTypeError("expected positive sizes such as 8,8")
    return sizes


def subsample(dataset: Dataset, max_rows: int, rng: random.Random) -> Dataset:
    """Return a random sample of max_rows examples, or the whole dataset if 0 or larger.

    The scalar engine is slow, so a small random sample keeps a run quick. `rng.sample`
    picks distinct rows without repeats, and the shared generator makes the sample
    repeatable from the seed.
    """
    if max_rows <= 0 or max_rows >= len(dataset):
        return dataset
    indices = rng.sample(range(len(dataset)), max_rows)
    return Dataset(
        inputs=[dataset.inputs[i] for i in indices],
        targets=[dataset.targets[i] for i in indices],
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line.

    `--csv` is required, so this project never has to know where another project keeps
    its data. `datafetch` prints the path when it downloads a dataset.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--csv", type=Path, required=True, help="The housing CSV to train on.")
    parser.add_argument("--hidden", type=parse_hidden, default=[8, 8])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument(
        "--max-rows",
        type=int,
        default=1000,
        help="Train on a random sample of this many rows; 0 means all rows.",
    )
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Load, split and standardise the data, then train and report progress.

    One generator seeded from `--seed` drives the sampling, the split, the weight
    initialisation and the shuffling, so a given seed reproduces a run exactly.
    The hidden layers use `Tanh` and the output layer uses `Identity`, because this
    is regression. The final layer size, `1`, is the single predicted price.
    """
    args = parse_args(argv)
    rng = random.Random(args.seed)
    dataset = subsample(load_csv(args.csv, TARGET_COLUMN), args.max_rows, rng)
    train, test = dataset.split(args.train_fraction, rng)
    data = standardize(train, test)

    model = MLP(len(data.train.inputs[0]), [*args.hidden, 1], rng, Tanh(), Identity())
    trainer = Trainer(model, MeanSquaredError(), SGD(model.parameters(), args.learning_rate))
    print(f"train={len(train)} test={len(test)} parameters={len(model.parameters())}")
    print("baseline: always predicting the mean gives a loss of about 1.0")

    # Calling `fit` for one epoch at a time lets us time each epoch and evaluate on
    # the test set after it, so we can watch whether the test loss follows the train loss.
    for epoch in range(1, args.epochs + 1):
        started = time.perf_counter()
        train_loss = trainer.fit(data.train, epochs=1, batch_size=args.batch_size, rng=rng)[0]
        test_loss = trainer.evaluate(data.test)
        elapsed = time.perf_counter() - started
        print(
            f"epoch {epoch:3d}  train {train_loss:.4f}  test {test_loss:.4f}  {elapsed:.1f}s"
        )

    # The loss is a mean of squared errors on the standardised scale. The square root
    # gives a typical error in standard deviations, and multiplying by the target's
    # standard deviation and the unit size converts that back into dollars.
    final_loss = trainer.evaluate(data.test)
    rmse = math.sqrt(final_loss) * data.target_scaler.stds[0] * DOLLARS_PER_UNIT
    print(f"test RMSE: about ${rmse:,.0f}")


if __name__ == "__main__":
    main()