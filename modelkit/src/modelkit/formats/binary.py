import struct
from typing import BinaryIO

MAX_STRING_BYTES = 1 << 30  # sanity limit, so a corrupt length can't exhaust memory


class ByteReader:
    """Reads little-endian primitive values one after another from a binary stream."""

    def __init__(self, stream: BinaryIO) -> None:
        self._stream = stream

    def read_exact(self, size: int) -> bytes:
        """Read exactly size bytes, or raise EOFError if the stream ends first."""
        data = self._stream.read(size)
        if len(data) != size:
            raise EOFError(f"expected {size} bytes but only {len(data)} were left")
        return data

    def _int(self, fmt: str) -> int:
        value: int = struct.unpack(fmt, self.read_exact(struct.calcsize(fmt)))[0]
        return value

    def _float(self, fmt: str) -> float:
        value: float = struct.unpack(fmt, self.read_exact(struct.calcsize(fmt)))[0]
        return value

    def u8(self) -> int:
        return self._int("<B")

    def i8(self) -> int:
        return self._int("<b")

    def u16(self) -> int:
        return self._int("<H")

    def i16(self) -> int:
        return self._int("<h")

    def u32(self) -> int:
        return self._int("<I")

    def i32(self) -> int:
        return self._int("<i")

    def u64(self) -> int:
        return self._int("<Q")

    def i64(self) -> int:
        return self._int("<q")

    def f32(self) -> float:
        return self._float("<f")

    def f64(self) -> float:
        return self._float("<d")

    def boolean(self) -> bool:
        return self.u8() != 0

    def string(self) -> str:
        """Read a 64-bit byte length, then that many bytes decoded as UTF-8."""
        length = self.u64()
        if length > MAX_STRING_BYTES:
            raise ValueError(f"string length {length} is implausibly large")
        return self.read_exact(length).decode("utf-8")