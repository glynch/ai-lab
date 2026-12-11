# datafetch

Download and cache datasets by name. You give it a name such as
`california_housing`, it looks the name up in a specs file, picks the right
provider (scikit-learn, Hugging Face or Kaggle), and leaves the files in a
local folder that git ignores.

Nothing imports this project. It is a tool that puts data on disk, and other
projects read the files from there.

## Setup

This project needs Python 3.13 or newer and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

## Usage

List the datasets it knows about:

```bash
uv run datafetch --list
```

Download one, or several:

```bash
uv run datafetch california_housing
uv run datafetch name_one name_two
```

Each dataset goes in its own folder, `data/<name>/`. Running the command again
for a dataset that is already there does no harm. It prints the path of each
dataset's main file, such as the CSV, or its folder when there are many files,
plus the target column when the spec gives one. Every name is checked before
anything is downloaded, so a typo does not leave the earlier datasets half done.

| Option | Meaning |
| --- | --- |
| `names` | One or more datasets to download. Required unless you use `--list` |
| `--list` | List the known datasets, with their descriptions, and exit |
| `--data-dir DIR` | Where datasets are stored. Default: `data/` in this project |
| `--specs FILE` | A different specs file. Default: the one inside the package |

## Datasets

The known datasets are tables in
[`src/datafetch/datasets.toml`](src/datafetch/datasets.toml). The table name is
the dataset name. `provider` chooses how it is fetched, and the other keys
depend on the provider:

| Provider | Keys | Notes |
| --- | --- | --- |
| `sklearn` | `loader` | Written as a CSV. `loader` names a function in `SKLEARN_LOADERS` in `providers.py` |
| `huggingface` | `repo_id` | Downloads the whole dataset repo as it is, such as `org/name` |
| `kaggle` | `dataset` | Downloads and unzips `owner/slug` |

Two optional keys work for any provider: `description` (one line, shown by
`--list`) and `target` (the column to predict, for tabular data). Nothing checks
`target` against the downloaded file. It records the fact in one place.

Today the file holds one dataset:

```toml
[california_housing]
provider = "sklearn"
loader = "fetch_california_housing"
description = "Median house value from 1990 census block groups, with 8 numeric features."
target = "MedHouseVal"
```

### Adding a dataset

For Hugging Face or Kaggle, add a table and nothing else:

```toml
[my_dataset]
provider = "huggingface"
repo_id = "org/name"
```

A new scikit-learn dataset also needs a small function in `providers.py`,
because each one has its own fetch call and its own columns. Add the function
and one entry in `SKLEARN_LOADERS`, then refer to it with `loader`.

### Adding a source

Write a class that extends `Provider` and implements `download`, then add it to
`PROVIDERS` in `providers.py`. Each provider imports its own library inside
`download`, so a missing or broken library only affects the datasets that use
it.

## Credentials

Copy `.env.example` to `.env` and fill in what you need. `.env` is ignored by
git, and `datafetch` loads it when it starts.

| Source | Setting | Needed for |
| --- | --- | --- |
| Hugging Face | `HF_TOKEN` | Gated datasets only |
| Kaggle | `KAGGLE_API_TOKEN` | Every Kaggle dataset |

Kaggle can also read a token saved in `~/.kaggle/access_token`, or you can run
`kaggle auth login`. If no credentials are found, `datafetch` stops with a
message saying so.

## Project layout

```text
datafetch/
├── src/datafetch/
│   ├── cli.py            the command line
│   ├── specs.py          reads and checks datasets.toml
│   ├── providers.py      one class per source
│   └── datasets.toml     the known datasets
├── stubs/kaggle/         type stubs for the part of the Kaggle library we use
├── tests/                one test file per module
├── data/                 downloaded datasets (not tracked by git)
└── .env.example          template for .env
```

## Development

```bash
uv run pytest
uv run mypy
```

`mypy` runs in strict mode. scikit-learn types come from the
`scikit-learn-stubs` package. The Kaggle library ships no type information and
there is no published stub package, so `stubs/kaggle/` declares the two methods
we call, and `mypy_path` points at it. If the code starts using another Kaggle
method, add its signature to the stub.

The tests never touch the network. They replace each provider's library call
with a fake, so they check our code and not the services.

## Known limits

- The Hugging Face and Kaggle providers have not been run against the live
  services yet. Only the scikit-learn provider has downloaded real data.
- There is no `--verbose` option. The Kaggle library can show download progress,
  but the other two sources need different handling, so it is left as a TODO.
- The message does not say whether anything was fetched or how long it took.
