import json
from pathlib import Path

from modelkit.providers.base import ModelNotFoundError, ModelRef, Provider

DEFAULT_ROOT = Path.home() / ".ollama" / "models"
DEFAULT_HOST = "registry.ollama.ai"
DEFAULT_NAMESPACE = "library"
MODEL_LAYER = "application/vnd.ollama.image.model"
TENSOR_LAYER = "application/vnd.ollama.image.tensor"
JSON_LAYER = "application/vnd.ollama.image.json"
MANIFEST_DEPTH = 4  # host / namespace / model / tag


def display_name(host: str, namespace: str, model: str, tag: str) -> str:
    """Name a model the way `ollama list` does, hiding the default host and namespace."""
    if host == DEFAULT_HOST and namespace == DEFAULT_NAMESPACE:
        return f"{model}:{tag}"
    if host == DEFAULT_HOST:
        return f"{namespace}/{model}:{tag}"
    return f"{host}/{namespace}/{model}:{tag}"


class OllamaProvider(Provider):
    """Finds models in an Ollama model directory by reading its manifests and blobs.

    Most models are one weight blob, in a model layer. Some are stored as one small
    blob per tensor, in tensor layers, and those are used when there is no model layer.
    JSON layers are returned as config files, because a model's settings may be there.
    """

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
        layers = json.loads(manifest_path.read_text(encoding="utf-8"))["layers"]
        digests = self._digests(layers, MODEL_LAYER) or self._digests(layers, TENSOR_LAYER)
        if not digests:
            kinds = ", ".join(sorted({layer["mediaType"] for layer in layers})) or "none"
            raise ValueError(
                f"{model} has no model or tensor layer in its manifest (layer types: {kinds})"
            )
        files = tuple(self._blob_path(digest) for digest in digests)
        for blob in files:
            if not blob.is_file():
                raise FileNotFoundError(f"{model}: weight file {blob} is missing")
        configs = tuple(
            path
            for path in (self._blob_path(d) for d in self._digests(layers, JSON_LAYER))
            if path.is_file()
        )
        return ModelRef(model, files, configs)

    @staticmethod
    def _digests(layers: list[dict[str, str]], media_type: str) -> list[str]:
        """The digests of every layer of one type, in manifest order."""
        return [layer["digest"] for layer in layers if layer["mediaType"] == media_type]

    def _blob_path(self, digest: str) -> Path:
        return self._root / "blobs" / digest.replace(":", "-")