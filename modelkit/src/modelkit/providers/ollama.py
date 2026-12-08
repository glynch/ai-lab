import json
from pathlib import Path

from modelkit.providers.base import ModelNotFoundError, ModelRef, Provider

DEFAULT_ROOT = Path.home() / ".ollama" / "models"
DEFAULT_HOST = "registry.ollama.ai"
DEFAULT_NAMESPACE = "library"
MODEL_LAYER = "application/vnd.ollama.image.model"
MANIFEST_DEPTH = 4  # host / namespace / model / tag


def display_name(host: str, namespace: str, model: str, tag: str) -> str:
    """Name a model the way `ollama list` does, hiding the default host and namespace."""
    if host == DEFAULT_HOST and namespace == DEFAULT_NAMESPACE:
        return f"{model}:{tag}"
    if host == DEFAULT_HOST:
        return f"{namespace}/{model}:{tag}"
    return f"{host}/{namespace}/{model}:{tag}"


class OllamaProvider(Provider):
    """Finds models in an Ollama model directory by reading its manifests and blobs."""

    name = "ollama"

    def __init__(self, root: Path = DEFAULT_ROOT) -> None:
        self._root = root

    def _manifests(self) -> dict[str, Path]:
        base = self._root / "manifests"
        found: dict[str, Path] = {}
        if not base.is_dir():
            return found
        for path in base.rglob("*"):
            parts = path.relative_to(base).parts
            if not path.is_file() or len(parts) != MANIFEST_DEPTH or path.name.startswith("."):
                continue
            host, namespace, model, tag = parts
            found[display_name(host, namespace, model, tag)] = path
        return found

    def list_models(self) -> list[str]:
        return sorted(self._manifests())

    def resolve(self, model: str) -> ModelRef:
        manifests = self._manifests()
        manifest_path = manifests.get(model)
        if manifest_path is None:
            raise ModelNotFoundError(self.name, model, sorted(manifests))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        files = tuple(
            self._blob_path(layer["digest"])
            for layer in manifest["layers"]
            if layer["mediaType"] == MODEL_LAYER
        )
        if not files:
            raise ValueError(f"{model} has no model layer in its manifest")
        for blob in files:
            if not blob.is_file():
                raise FileNotFoundError(f"{model}: weight file {blob} is missing")
        return ModelRef(model, files)

    def _blob_path(self, digest: str) -> Path:
        return self._root / "blobs" / digest.replace(":", "-")