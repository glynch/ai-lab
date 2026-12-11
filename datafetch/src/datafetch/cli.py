"""Command line: download one or more datasets by name.

    uv run datafetch --list
    uv run datafetch california_housing
    uv run datafetch name_one name_two

Each name is looked up in the specs file, which says which provider fetches it. The
files are left in `data/<name>/`, a folder that git ignores.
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

    Python note: `nargs="*"` collects any number of positional names into a list, which
    is empty when none are given. That is what lets `--list` run with no name. Passing
    `argv` explicitly makes the function easy to call from tests.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("names", nargs="*", help="Names of the datasets to download.")
    parser.add_argument("--list", action="store_true", help="List the known datasets and exit.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--specs", type=Path, default=DEFAULT_SPECS_PATH)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """List the known datasets, or download each named one into `<data-dir>/<name>/`.

    `load_dotenv()` copies the settings in a `.env` file into the environment, which is
    where the Hugging Face and Kaggle libraries look for their credentials. Every name
    and provider is checked before anything is downloaded, so a typo in the last name
    does not leave the earlier ones half done.
    """
    load_dotenv()
    args = parse_args(argv)
    specs = load_specs(args.specs)
    if args.list:
        for name, spec in sorted(specs.items()):
            line = f"{name}  ({spec.provider})"
            if spec.description:
                line += f"  {spec.description}"
            print(line)
        return
    if not args.names:
        raise SystemExit("Give one or more dataset names, or use --list.")
    try:
        chosen = [find_spec(specs, name) for name in args.names]
        providers = [create_provider(spec.provider) for spec in chosen]
    except ValueError as error:
        raise SystemExit(str(error)) from error
    for spec, provider in zip(chosen, providers, strict=True):
        target: Path = args.data_dir / spec.name
        target.mkdir(parents=True, exist_ok=True)
        print(f"{spec.name}: {provider.download(spec, target)}")
        if spec.target is not None:
            print(f"  target column: {spec.target}")