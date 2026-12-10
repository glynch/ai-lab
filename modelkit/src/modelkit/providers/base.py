import difflib
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelRef:
    """A model a provider found: its name and the weight files that make it up."""

    name: str
    files: tuple[Path, ...]
    config_files: tuple[Path, ...] = ()
    """JSON files that describe the model, when they don't sit beside the weights."""


class ModelNotFoundError(LookupError):
    """Raised when a provider has no model with the requested name."""

    def __init__(self, provider: str, name: str, available: list[str]) -> None:
        message = f"{provider} has no model named {name!r}"
        close = difflib.get_close_matches(name, available, n=3)
        if close:
            message += f". Did you mean: {', '.join(close)}?"
        super().__init__(message)


class Provider(ABC):
    """A place that stores models, such as the Ollama or Hugging Face cache."""

    name: str

    @abstractmethod
    def list_models(self) -> list[str]:
        """Return the name of every model this provider has, sorted."""

    @abstractmethod
    def resolve(self, model: str) -> ModelRef:
        """Return the weight files for a model, or raise ModelNotFoundError."""