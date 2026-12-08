import argparse
from collections.abc import Callable, Iterable, Mapping, Sequence
import sys
from typing import TextIO

from modelkit.commands import Command, CountParams, Meta, Show
from modelkit.info import Info
from modelkit.model import FileModel
from modelkit.providers.base import ModelNotFoundError, Provider
from modelkit.providers.huggingface import HuggingFaceProvider
from modelkit.providers.lmstudio import LmStudioProvider
from modelkit.providers.ollama import OllamaProvider

PROVIDERS: dict[str, Callable[[], Provider]] = {
    "hf": HuggingFaceProvider,
    "lm-studio": LmStudioProvider,
    "ollama": OllamaProvider,
}

COMMANDS: dict[str, Callable[[argparse.Namespace], Command]] = {
    "show": lambda args: Show(args.limit),
    "count-params": lambda _args: CountParams(),
    "meta": lambda _args: Meta(),
    "info": lambda _args: Info(),
}


def build_parser(provider_names: Iterable[str]) -> argparse.ArgumentParser:
    """Build the command line: a required --provider, then one action."""
    parser = argparse.ArgumentParser(
        prog="modelkit",
        description="Inspect locally stored models without loading their weights.",
    )
    parser.add_argument("--provider", required=True, choices=sorted(provider_names))
    actions = parser.add_subparsers(dest="action", required=True)

    actions.add_parser("list", help="List the models this provider has.")

    model_argument = argparse.ArgumentParser(add_help=False)
    model_argument.add_argument("model", help="Model name, as shown by the list action.")

    show = actions.add_parser(
        "show", parents=[model_argument], help="Print each tensor's name, shape and dtype."
    )
    show.add_argument("--limit", type=int, help="Stop after this many tensors.")
    actions.add_parser(
        "count-params", parents=[model_argument], help="Count parameters, grouped by dtype."
    )
    actions.add_parser("meta", parents=[model_argument], help="Print each file's metadata.")
    actions.add_parser(
        "info", parents=[model_argument], help="Summarise the architecture and KV cache cost."
    )
    return parser


def run(
    argv: Sequence[str] | None,
    providers: Mapping[str, Callable[[], Provider]],
    out: TextIO,
    err: TextIO,
) -> int:
    """Run one command line and return the process exit code."""
    args = build_parser(providers).parse_args(argv)
    provider = providers[args.provider]()
    try:
        if args.action == "list":
            for name in provider.list_models():
                out.write(f"{name}\n")
            return 0
        model = FileModel(provider.resolve(args.model))
        COMMANDS[args.action](args).run(model, out)
    except (ModelNotFoundError, FileNotFoundError, ValueError, EOFError) as error:
        err.write(f"Error: {error}\n")
        return 1
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line against the real providers and the real terminal."""
    return run(argv, PROVIDERS, sys.stdout, sys.stderr)