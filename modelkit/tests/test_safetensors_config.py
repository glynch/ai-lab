import json
import struct
from pathlib import Path

import pytest

from modelkit.config import ModelConfig
from modelkit.formats.safetensors_format import SafetensorsReader
from modelkit.layers import FullAttention

SETTINGS = {
    "model_type": "demo",
    "num_hidden_layers": 2,
    "hidden_size": 256,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
}


def write_weights(path: Path) -> Path:
    body = json.dumps({"w": {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]}}).encode()
    path.write_bytes(struct.pack("<Q", len(body)) + body + bytes(2))
    return path


def test_config_is_read_from_the_config_json_beside_the_weights(tmp_path: Path) -> None:
    weights = write_weights(tmp_path / "model.safetensors")
    (tmp_path / "config.json").write_text(json.dumps(SETTINGS), encoding="utf-8")
    config = SafetensorsReader().config(weights)

    assert config.architecture == "demo"
    assert config.layers == (FullAttention(2, 64),) * 2


def test_a_missing_config_json_gives_an_empty_config(tmp_path: Path) -> None:
    weights = write_weights(tmp_path / "model.safetensors")

    assert SafetensorsReader().config(weights) == ModelConfig()


def test_a_config_json_that_is_not_valid_json_raises_a_value_error(tmp_path: Path) -> None:
    weights = write_weights(tmp_path / "model.safetensors")
    (tmp_path / "config.json").write_text("{not json", encoding="utf-8")

    with pytest.raises(ValueError):
        SafetensorsReader().config(weights)


def test_a_config_json_that_is_not_an_object_gives_an_empty_config(tmp_path: Path) -> None:
    weights = write_weights(tmp_path / "model.safetensors")
    (tmp_path / "config.json").write_text("[1, 2]", encoding="utf-8")

    assert SafetensorsReader().config(weights) == ModelConfig()


def test_symlinked_files_in_a_snapshot_folder_are_followed(tmp_path: Path) -> None:
    blobs = tmp_path / "blobs"
    snapshot = tmp_path / "snapshots" / "abc"
    blobs.mkdir()
    snapshot.mkdir(parents=True)
    write_weights(blobs / "weights-blob")
    (blobs / "config-blob").write_text(json.dumps(SETTINGS), encoding="utf-8")
    (snapshot / "model.safetensors").symlink_to(blobs / "weights-blob")
    (snapshot / "config.json").symlink_to(blobs / "config-blob")
    config = SafetensorsReader().config(snapshot / "model.safetensors")

    assert config.architecture == "demo"