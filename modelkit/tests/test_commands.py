import io
from collections.abc import Iterator

from modelkit.commands import CountParams, Meta, Show, preview
from modelkit.formats.gguf_parse import MetadataValue
from modelkit.model import Model
from modelkit.tensors import TensorInfo

TENSORS = [
    TensorInfo("embed", (10, 4), "F16"),
    TensorInfo("w1", (4, 4), "Q4_K"),
    TensorInfo("w2", (4, 4), "Q4_K"),
    TensorInfo("norm", (4,), "F32"),
]


class FakeModel(Model):
    def __init__(
        self,
        tensors: list[TensorInfo] | None = None,
        metadata: dict[str, dict[str, MetadataValue]] | None = None,
        logical: list[TensorInfo] | None = None,
    ) -> None:
        self.name = "fake"
        self._tensors = tensors or []
        self._metadata = metadata or {}
        self._logical = logical

    def tensors(self) -> Iterator[TensorInfo]:
        yield from self._tensors

    def logical_tensors(self) -> Iterator[TensorInfo]:
        yield from (self._logical if self._logical is not None else self._tensors)

    def is_packed(self) -> bool:
        return self._logical is not None

    def metadata(self) -> dict[str, dict[str, MetadataValue]]:
        return self._metadata


def test_show_prints_one_line_per_tensor() -> None:
    out = io.StringIO()
    Show().run(FakeModel(TENSORS), out)

    assert out.getvalue().splitlines() == [
        "embed (10, 4) F16",
        "w1 (4, 4) Q4_K",
        "w2 (4, 4) Q4_K",
        "norm (4,) F32",
    ]


def test_show_stops_at_the_limit() -> None:
    out = io.StringIO()
    Show(limit=2).run(FakeModel(TENSORS), out)

    assert len(out.getvalue().splitlines()) == 2


def test_show_prints_the_stored_shapes_even_for_a_packed_model() -> None:
    stored = [TensorInfo("w.weight", (4, 16), "U32")]
    logical = [TensorInfo("w.weight", (4, 128), "4-bit")]
    out = io.StringIO()
    Show().run(FakeModel(stored, logical=logical), out)

    assert out.getvalue() == "w.weight (4, 16) U32\n"


def test_count_params_reports_the_total_and_tensor_count() -> None:
    out = io.StringIO()
    CountParams().run(FakeModel(TENSORS), out)
    text = out.getvalue()

    assert "4 tensors" in text
    assert "76 parameters" in text


def test_count_params_groups_parameters_by_dtype() -> None:
    out = io.StringIO()
    CountParams().run(FakeModel(TENSORS), out)
    lines = out.getvalue().splitlines()

    assert any("Q4_K" in line and "32" in line for line in lines)
    assert any("F16" in line and "40" in line for line in lines)
    assert any("F32" in line and "4" in line for line in lines)


def test_count_params_counts_a_packed_model_at_its_logical_size_and_says_so() -> None:
    stored = [TensorInfo("w.weight", (4, 16), "U32")]
    logical = [TensorInfo("w.weight", (4, 128), "4-bit")]
    out = io.StringIO()
    CountParams().run(FakeModel(stored, logical=logical), out)
    text = out.getvalue()

    assert "512 parameters" in text
    assert "4-bit" in text
    assert "counted at their logical size" in text


def test_count_params_adds_no_note_for_an_unpacked_model() -> None:
    out = io.StringIO()
    CountParams().run(FakeModel(TENSORS), out)

    assert "logical size" not in out.getvalue()


def test_count_params_reports_bytes_and_bits_per_weight_when_sizes_are_known() -> None:
    tensors = [
        TensorInfo("a", (1024,), "F16", 2048),
        TensorInfo("b", (256,), "Q4_K", 144),
    ]
    out = io.StringIO()
    CountParams().run(FakeModel(tensors), out)
    text = out.getvalue()

    assert "2,192 bytes" in text
    assert "bits per weight on average" in text
    assert "16.00" in text
    assert "4.50" in text


def test_count_params_says_unknown_for_a_dtype_without_byte_sizes() -> None:
    out = io.StringIO()
    CountParams().run(FakeModel(TENSORS), out)
    text = out.getvalue()

    assert "unknown" in text
    assert "bytes (" not in text


def test_meta_prints_a_section_per_file() -> None:
    model = FakeModel(
        metadata={
            "a.gguf": {"general.architecture": "llama"},
            "b.gguf": {"general.architecture": "clip"},
        }
    )
    out = io.StringIO()
    Meta().run(model, out)
    lines = out.getvalue().splitlines()

    assert lines[0] == "== a.gguf"
    assert "general.architecture" in lines[1]
    assert "'llama'" in lines[1]
    assert "== b.gguf" in lines


def test_meta_says_when_a_file_has_no_metadata() -> None:
    out = io.StringIO()
    Meta().run(FakeModel(metadata={"m.safetensors": {}}), out)

    assert "(no metadata)" in out.getvalue()


def test_preview_truncates_a_long_value() -> None:
    text = preview("x" * 200)

    assert len(text) == 73
    assert text.endswith("...")


def test_preview_summarises_a_long_list() -> None:
    long_list: list[MetadataValue] = [i for i in range(1000)]

    assert preview(long_list) == "[1,000 items] [0, 1, 2, ...]"


def test_preview_shows_a_short_list_in_full() -> None:
    short_list: list[MetadataValue] = [1, 2]

    assert preview(short_list) == "[2 items] [1, 2]"