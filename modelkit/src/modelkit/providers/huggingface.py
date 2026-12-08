from pathlib import Path

from modelkit.providers.base import ModelNotFoundError, ModelRef, Provider

DEFAULT_ROOT = Path.home() / ".cache" / "huggingface" / "hub"
WEIGHT_SUFFIXES = (".safetensors", ".gguf")
REPO_PREFIX = "models--"


def repo_id(folder_name: str) -> str:
    """Turn a cache folder name such as models--Qwen--Qwen2.5-0.5B into Qwen/Qwen2.5-0.5B."""
    return folder_name.removeprefix(REPO_PREFIX).replace("--", "/", 1)


class HuggingFaceProvider(Provider):
    """Finds models in the Hugging Face hub cache. It never downloads anything."""

    name = "hf"

    def __init__(self, root: Path = DEFAULT_ROOT) -> None:
        self._root = root

    def _repos(self) -> dict[str, Path]:
        """Map each cached repo id to its current snapshot folder."""
        found: dict[str, Path] = {}
        if not self._root.is_dir():
            return found
        for folder in sorted(self._root.iterdir()):
            if not folder.is_dir() or not folder.name.startswith(REPO_PREFIX):
                continue
            snapshot = self._snapshot(folder)
            if snapshot is not None:
                found[repo_id(folder.name)] = snapshot
        return found

    @staticmethod
    def _snapshot(folder: Path) -> Path | None:
        """Pick the snapshot refs/main points at, or else the most recently modified one."""
        snapshots = folder / "snapshots"
        if not snapshots.is_dir():
            return None
        ref = folder / "refs" / "main"
        if ref.is_file():
            candidate = snapshots / ref.read_text(encoding="utf-8").strip()
            if candidate.is_dir():
                return candidate
        candidates = [path for path in snapshots.iterdir() if path.is_dir()]
        return max(candidates, key=lambda path: path.stat().st_mtime, default=None)

    @staticmethod
    def _weights(snapshot: Path) -> tuple[Path, ...]:
        """The weight files directly inside a snapshot, skipping broken symlinks."""
        return tuple(
            sorted(
                path
                for path in snapshot.iterdir()
                if path.is_file()
                and not path.name.startswith(".")
                and path.suffix in WEIGHT_SUFFIXES
            )
        )

    def list_models(self) -> list[str]:
        return sorted(name for name, snapshot in self._repos().items() if self._weights(snapshot))

    def resolve(self, model: str) -> ModelRef:
        repos = self._repos()
        snapshot = repos.get(model)
        if snapshot is None:
            raise ModelNotFoundError(self.name, model, sorted(repos))
        files = self._weights(snapshot)
        if not files:
            raise FileNotFoundError(
                f"{model} is cached but has no weight files, only config or tokenizer files"
            )
        return ModelRef(model, files)