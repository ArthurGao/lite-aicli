"""Server-sent events: the line splitter and the constants every reader shares (standard library
only)."""

from __future__ import annotations

import re

DATA = b"data:"  # the field prefix of an event's data line
DONE = b"[DONE]"  # the data of the OpenAI stream's last event
LINE_LIMIT = 65_536  # the layer's cap: a longer line is dropped, never buffered

_EOL = re.compile(rb"\r\n|\r|\n")


class LineSplitter:
    """Splits bytes into lines ended by CRLF, CR or LF, across chunks (a CRLF split between two
    chunks is one line end).

    With `limit`, a line longer than it is dropped as soon as it passes the limit: its bytes
    (without the line end) are added to `overflow` and nothing of it is held. Without one, every
    line is kept whole.
    """

    def __init__(self, limit: int | None = LINE_LIMIT) -> None:
        self._limit = limit
        self._buf = bytearray()
        self._skipping = False
        self._after_cr = False
        self.overflow = 0

    @property
    def pending(self) -> int:
        """Bytes of the incomplete last line held so far."""
        return len(self._buf)

    def feed(self, chunk: bytes) -> list[bytes]:
        """The lines `chunk` completes, without their line ends."""
        lines: list[bytes] = []
        start = 1 if self._after_cr and chunk.startswith(b"\n") else 0
        if chunk:
            self._after_cr = False
        for m in _EOL.finditer(chunk, start):
            line = self._end(chunk[start : m.start()])
            if line is not None:
                lines.append(line)
            start = m.end()
            self._after_cr = m.group() == b"\r" and start == len(chunk)
        self._hold(chunk[start:])
        return lines

    def flush(self) -> list[bytes]:
        """The incomplete last line, as a line (at the end of the stream)."""
        if self._skipping or not self._buf:
            self._skipping = False
            return []
        line = bytes(self._buf)
        self._buf.clear()
        return [line]

    def _too_long(self, size: int) -> bool:
        return self._limit is not None and size > self._limit

    def _end(self, piece: bytes) -> bytes | None:
        if self._skipping or self._too_long(len(self._buf) + len(piece)):
            self.overflow += len(self._buf) + len(piece)
            self._buf.clear()
            self._skipping = False
            return None
        self._buf += piece
        line = bytes(self._buf)
        self._buf.clear()
        return line

    def _hold(self, rest: bytes) -> None:
        if self._skipping:
            self.overflow += len(rest)
        elif self._too_long(len(self._buf) + len(rest)):
            self.overflow += len(self._buf) + len(rest)
            self._buf.clear()
            self._skipping = True
        else:
            self._buf += rest
