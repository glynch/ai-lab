"""Dataset specs: which provider fetches each named dataset, and with what details.

The specs live in a TOML file, so adding a dataset is one new table and no code change.
This module reads that file and checks it, and nothing more.
"""

import tomllib
from dataclasses import dataclass
from pathlib import Path

DEFAULT_SPECS_PATH = Path(__file__).with_name("datasets.toml")

# Keys in a dataset's table that belong to datafetch itself. Everything else is passed
# to the provider as an option.
RESERVED_KEYS = {"provider", "description", "target"}


@dataclass(frozen=True)
class DatasetSpec:
    """One named dataset: the provider that fetches it and that provider's settings.

    Attributes:
        name: The dataset's name, which is also the name of its folder under `data/`.
        provider: The key of the provider class that fetches it, such as "kaggle".
        options: Every other key from the dataset's TOML table, such as `repo_id`.
        description: One line saying what the data is. Empty if the spec gives none.
        target: The column to predict, for a tabular dataset. It is recorded here so the
            fact lives in one place, but nothing checks it against the downloaded file.
    """

    name: str
    provider: str
    options: dict[str, str]
    description: str = ""
    target: str | None = None

    def require(self, key: str) -> str:
        """Return the option called key, or raise a clear error if the spec lacks it."""
        value = self.options.get(key)
        if value is None:
            raise ValueError(f"dataset {self.name!r} needs a {key!r} entry in the specs file")
        return value


def load_specs(path: Path) -> dict[str, DatasetSpec]:
    """Read a specs file and return its datasets keyed by name.

    Python note: `tomllib` is in the standard library from Python 3.11. It only reads
    TOML, and it needs the file opened in binary mode (`"rb"`) so that it can decode the
    text itself. Each top-level table in the file becomes one dictionary here.
    """
    with path.open("rb") as stream:
        raw = tomllib.load(stream)
    specs: dict[str, DatasetSpec] = {}
    for name, table in raw.items():
        provider = table.get("provider") if isinstance(table, dict) else None
        if not isinstance(provider, str):
            raise ValueError(f"dataset {name!r} in {path} needs a 'provider' entry")
        options = {key: str(value) for key, value in table.items() if key not in RESERVED_KEYS}
        target = table.get("target")
        specs[name] = DatasetSpec(
            name,
            provider,
            options,
            description=str(table.get("description", "")),
            target=None if target is None else str(target),
        )
    return specs


def find_spec(specs: dict[str, DatasetSpec], name: str) -> DatasetSpec:
    """Return the spec called name, or raise an error that lists the known names."""
    spec = specs.get(name)
    if spec is None:
        raise ValueError(f"Unknown dataset {name!r}. Available: {sorted(specs)}")
    return spec