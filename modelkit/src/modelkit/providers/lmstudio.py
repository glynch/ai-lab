from pathlib import Path

from modelkit.providers.base import ModelNotFoundError, ModelRef, Provider

DEFAULT_ROOT = Path.home() / ".cache" / "lm-studio" / "models"
WEIGHT_SUFFIXES = (".safetensors", ".gguf")


class LmStudioProvider(Provider):
    """Finds models in LM Studio's folder, laid out as publisher/model/<weight files>."""

    name = "lm-studio"

    def __init__(self, root: Path = DEFAULT_ROOT) -> None:
        self._root = root

    def _models(self) -> dict[str, tuple[Path, ...]]:
        found: dict[str, tuple[Path, ...]] = {}
        if not self._root.is_dir():
            return found
        for publisher in sorted(self._root.iterdir()):
            if publisher.name.startswith(".") or not publisher.is_dir():
                continue
            for model in sorted(publisher.iterdir()):
                if model.name.startswith(".") or not model.is_dir():
                    continue
                files = tuple(
                    sorted(
                        path
                        for path in model.iterdir()
                        if path.is_file()
                        and not path.name.startswith(".")
                        and path.suffix in WEIGHT_SUFFIXES
                    )
                )
                if files:
                    found[f"{publisher.name}/{model.name}"] = files
        return found

    def list_models(self) -> list[str]:
        return sorted(self._models())

    def resolve(self, model: str) -> ModelRef:
        models = self._models()
        files = models.get(model)
        if files is None:
            raise ModelNotFoundError(self.name, model, sorted(models))
        return ModelRef(model, files)