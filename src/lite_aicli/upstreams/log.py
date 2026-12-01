"""Local request log: one JSON object per line in `state_dir/log.jsonl` (standard library only).

Request and reply text are written only when the log was opened with `log_bodies=True`. Once the
file has passed `ROTATE_BYTES` it is renamed to `log.jsonl.1` (replacing an older one) before the
next line, under an exclusive `flock` on the file, so two writers never rotate twice.
"""

from __future__ import annotations

import contextlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

from lite_aicli.common import WINDOWS, lock_fd, locked_file, restrict_to_owner
from lite_aicli.upstreams.usage import ensure_private_dir

_FILE = "log.jsonl"
ROTATE_BYTES = 10 * 1024 * 1024
_BLOCK = 65_536  # read_tail reads backwards in blocks of this size


@dataclass(frozen=True)
class LogEntry:
    time: str
    upstream: str
    model: str
    status: int
    duration_s: float
    tokens: int
    tokens_estimated: bool
    error: str | None = None
    request: str | None = None
    reply: str | None = None


class UsageLog:
    def __init__(
        self, state_dir: Path, *, log_bodies: bool = False, max_bytes: int = ROTATE_BYTES
    ) -> None:
        self._dir = state_dir
        self._log_bodies = log_bodies
        self._max_bytes = max_bytes

    def write(self, entry: LogEntry) -> None:
        if not self._log_bodies:
            entry = LogEntry(**{**asdict(entry), "request": None, "reply": None})
        line = json.dumps(asdict(entry), ensure_ascii=False) + "\n"
        ensure_private_dir(self._dir)
        path = self._dir / _FILE
        if WINDOWS:
            self._write_windows(path, line)
            return
        fd = self._open_current(path)
        try:
            data = memoryview(line.encode("utf-8"))
            while data:
                data = data[os.write(fd, data) :]
        finally:
            os.close(fd)  # releases the lock

    def _write_windows(self, path: Path, line: str) -> None:
        """Windows: a file open elsewhere cannot be renamed, so writers serialize on a lock file
        beside the log, and a rotation that a reader blocks waits for the next write."""
        with locked_file(self._dir / (_FILE + ".lock")):
            if path.exists() and path.stat().st_size > self._max_bytes:
                with contextlib.suppress(PermissionError):
                    os.replace(path, path.with_name(_FILE + ".1"))
            flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_BINARY", 0)
            fd = os.open(path, flags, 0o600)
            try:
                data = memoryview(line.encode("utf-8"))
                while data:
                    data = data[os.write(fd, data) :]
            finally:
                os.close(fd)

    def _open_current(self, path: Path) -> int:
        """The log file opened for appending and locked, rotated first if it passed the size."""
        while True:
            fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
            try:
                restrict_to_owner(fd)
                lock_fd(fd)
                st = os.fstat(fd)
                try:
                    current = os.stat(path).st_ino == st.st_ino
                except FileNotFoundError:
                    current = False
                if not current:  # another writer rotated it after we opened it
                    os.close(fd)
                    continue
                if st.st_size <= self._max_bytes:
                    return fd
                os.replace(path, path.with_name(_FILE + ".1"))
            except BaseException:
                os.close(fd)
                raise
            os.close(fd)


def _entry(line: str) -> LogEntry | None:
    try:
        return LogEntry(**json.loads(line))
    except (ValueError, TypeError, RecursionError):
        return None


def _read_at(fd: int, size: int, offset: int) -> bytes:
    if WINDOWS:  # no pread; the descriptor is this call's own
        os.lseek(fd, offset, os.SEEK_SET)
        return os.read(fd, size)
    return os.pread(fd, size, offset)


def _join(blocks: list[bytes]) -> bytes:
    return b"".join(reversed(blocks))  # read last block first


def read_tail(state_dir: Path, n: int) -> list[LogEntry]:
    """The last `n` valid entries, oldest first; lines that are not entries are skipped.

    Each file is read backwards in blocks, only as far as the `n` entries need; when `log.jsonl`
    holds fewer (just after a rotation), the rest come from `log.jsonl.1`.
    """
    if n <= 0:
        return []
    found: list[LogEntry] = []  # newest first
    for name in (_FILE, _FILE + ".1"):
        found += _tail(state_dir / name, n - len(found))
        if len(found) >= n:
            break
    return found[::-1]


def _tail(path: Path, n: int) -> list[LogEntry]:
    """Up to `n` valid entries from the end of `path`, newest first."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except FileNotFoundError:
        return []
    found: list[LogEntry] = []
    try:
        end = os.fstat(fd).st_size
        blocks: list[bytes] = []
        newlines = 0
        wanted = n  # line ends to read past: n lines need n + 1 of them, unless at the start
        while True:
            while end > 0 and newlines <= wanted:
                start = max(0, end - _BLOCK)
                block = _read_at(fd, end - start, start)
                blocks.append(block)
                newlines += block.count(b"\n")
                end = start
            lines = _join(blocks).split(b"\n")
            if end > 0:
                lines = lines[1:]  # the first may start before what was read
            found = []
            for raw in reversed(lines):
                if len(found) >= n:
                    break
                _take(raw, found)
            if len(found) >= n or end == 0:
                return found
            wanted = newlines + (n - len(found))  # lines that were not entries: read further
    finally:
        os.close(fd)


def _take(raw: bytes, found: list[LogEntry]) -> None:
    text = raw.decode("utf-8", errors="replace")
    if text.strip():
        e = _entry(text)
        if e is not None:
            found.append(e)
