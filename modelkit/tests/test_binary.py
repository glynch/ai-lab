import io
import struct

import pytest

from modelkit.formats.binary import ByteReader


def reader_for(data: bytes) -> ByteReader:
    return ByteReader(io.BytesIO(data))


def test_reads_little_endian_unsigned_integers_in_sequence() -> None:
    reader = reader_for(struct.pack("<BHIQ", 1, 2, 3, 4))

    assert (reader.u8(), reader.u16(), reader.u32(), reader.u64()) == (1, 2, 3, 4)


def test_reads_signed_integers() -> None:
    reader = reader_for(struct.pack("<bhiq", -1, -2, -3, -4))

    assert (reader.i8(), reader.i16(), reader.i32(), reader.i64()) == (-1, -2, -3, -4)


def test_reads_floats() -> None:
    reader = reader_for(struct.pack("<fd", 1.5, 2.25))

    assert (reader.f32(), reader.f64()) == (1.5, 2.25)


def test_reads_booleans() -> None:
    reader = reader_for(bytes([0, 1]))

    assert (reader.boolean(), reader.boolean()) == (False, True)


def test_reads_a_length_prefixed_utf8_string() -> None:
    encoded = "héllo".encode()
    reader = reader_for(struct.pack("<Q", len(encoded)) + encoded)

    assert reader.string() == "héllo"


def test_reading_past_the_end_raises_eof_error() -> None:
    reader = reader_for(b"\x01\x02")

    with pytest.raises(EOFError):
        reader.u32()


def test_rejects_an_implausible_string_length() -> None:
    reader = reader_for(struct.pack("<Q", 1 << 40))

    with pytest.raises(ValueError, match="implausibly large"):
        reader.string()