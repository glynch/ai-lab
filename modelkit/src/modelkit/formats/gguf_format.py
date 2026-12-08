from collections.abc import Iterator
from pathlib import Path

from modelkit.config import ModelConfig
from modelkit.formats.base import FormatReader
from modelkit.formats.binary import ByteReader
from modelkit.formats.gguf_config import gguf_config
from modelkit.formats.gguf_parse import MAGIC, MetadataValue, read_header, read_metadata
from modelkit.formats.gguf_tensors import read_tensor_infos
from modelkit.tensors import TensorInfo


class GgufReader(FormatReader):
    """Reads the header, metadata and tensor descriptions of a GGUF file."""

    def matches(self, path: Path) -> bool:
        with path.open("rb") as stream:
            return stream.read(len(MAGIC)) == MAGIC

    def tensors(self, path: Path) -> Iterator[TensorInfo]:
        with path.open("rb") as stream:
            reader = ByteReader(stream)
            header = read_header(reader)
            read_metadata(reader, header.metadata_count)  # the tensors come after it
            yield from read_tensor_infos(reader, header.tensor_count)

    def metadata(self, path: Path) -> dict[str, MetadataValue]:
        with path.open("rb") as stream:
            reader = ByteReader(stream)
            header = read_header(reader)
            return read_metadata(reader, header.metadata_count)

    def config(self, path: Path) -> ModelConfig:
        return gguf_config(self.metadata(path))