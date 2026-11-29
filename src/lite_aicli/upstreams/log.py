"""Local request log: one JSON object per line in `state_dir/log.jsonl` (standard library only).

Request and reply text are written only when the log was opened with `log_bodies=True`.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

from lite_aicli.upstreams.usage import ensure_private_dir

_FILE = "log.jsonl"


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
    def __init__(self, state_dir: Path, *, log_bodies: bool = False) -> None:
        self._dir = state_dir
        self._log_bodies = log_bodies

    def write(self, entry: LogEntry) -> None:
        if not self._log_bodies:
            entry = LogEntry(**{**asdict(entry), "request": None, "reply": None})
        line = json.dumps(asdict(entry), ensure_ascii=False) + "\n"
        ensure_private_dir(self._dir)
        fd = os.open(self._dir / _FILE, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            os.fchmod(fd, 0o600)
            data = memoryview(line.encode("utf-8"))
            while data:
                data = data[os.write(fd, data) :]
        finally:
            os.close(fd)


def _entry(line: str) -> LogEntry | None:
    try:
        return LogEntry(**json.loads(line))
    except (ValueError, TypeError, RecursionError):
        return None


def read_tail(state_dir: Path, n: int) -> list[LogEntry]:
    """The last `n` valid entries, oldest first; lines that are not entries are skipped."""
    if n <= 0:
        return []
    try:
        text = (state_dir / _FILE).read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return []
    entries = (_entry(line) for line in text.splitlines() if line.strip())
    return [e for e in entries if e is not None][-n:]
