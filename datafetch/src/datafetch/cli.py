"""Command line: download a dataset by name.

    uv run datafetch --list
    uv run datafetch california_housing

The name is looked up in the specs file, which says which provider fetches it. The files
are left in `data/<name>/`, a folder that git ignores.
"""

import argparse
from pathlib import Path

from dotenv import load_dotenv

from datafetch.providers import create_provider
from datafetch.specs import DEFAULT_SPECS_PATH, find_spec, load_specs

# This file is datafetch/src/datafetch/cli.py, so going up to parents[2] reaches the
# project folder, and `data/` sits inside it.
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line.

    Python note: `nargs="?"` makes the positional `name` optional, because `--list`
    needs no name. Passing `argv` explicitly makes the function easy to call from tests.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("name", nargs="?", help="Name of the dataset to download.")
    parser.add_argument("--list", action="store_true", help="List the known datasets and exit.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--specs", type=Path, default=DEFAULT_SPECS_PATH)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """List the known datasets, or download one into `<data-dir>/<name>/`.

    `load_dotenv()` copies the settings in a `.env` file into the environment, which is
    where the Hugging Face and Kaggle libraries look for their credentials.
    """
    load_dotenv()
    args = parse_args(argv)
    specs = load_specs(args.specs)
    if args.list:
        for name, spec in sorted(specs.items()):
            print(f"{name}  ({spec.provider})")
        return
    if args.name is None:
        raise SystemExit("Give a dataset name, or use --list.")
    try:
        spec = find_spec(specs, args.name)
        provider = create_provider(spec.provider)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    target: Path = args.data_dir / spec.name
    target.mkdir(parents=True, exist_ok=True)
    provider.download(spec, target)
    files = sum(1 for path in target.rglob("*") if path.is_file())
    print(f"{spec.name}: {files} files in {target}")