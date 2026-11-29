"""Daily usage counters kept in the state directory (standard library only).

The file holds one entry per local day (the last 31). Every `add` is a read-modify-write under an
exclusive `flock` on a sibling lock file, so several processes and several store instances agree.
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

_log = logging.getLogger(__name__)

_KEEP_DAYS = 31


def estimate_tokens(n_bytes: int) -> int:
    """Rough token count for text of `n_bytes` UTF-8 bytes: ceil(n_bytes / 3)."""
    return -(-n_bytes // 3)


@dataclass(frozen=True)
class DayUsage:
    date: str
    requests: int
    tokens: int


def ensure_private_dir(path: Path) -> None:
    """Create `path` (and parents) if missing; a directory made here gets mode 700."""
    if path.is_dir():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.mkdir(mode=0o700)
    except FileExistsError:
        return
    path.chmod(0o700)


class _Corrupt(Exception):
    pass


def _parse(text: str) -> dict[str, tuple[int, int]]:
    try:
        data = json.loads(text)
        days = data["days"]
        if not isinstance(days, dict):
            raise _Corrupt
        out: dict[str, tuple[int, int]] = {}
        for date, row in days.items():
            requests, tokens = row["requests"], row["tokens"]
            for v in (requests, tokens):
                if type(v) is not int or v < 0:
                    raise _Corrupt
            out[str(date)] = (requests, tokens)
        return out
    except (ValueError, KeyError, TypeError, RecursionError, _Corrupt):
        raise _Corrupt from None


class UsageStore:
    """`state_dir/usage.json`; `clock` returns an aware datetime, the day is its local date."""

    def __init__(self, state_dir: Path, clock: Callable[[], datetime]) -> None:
        self._dir = state_dir
        self._clock = clock
        self._path = state_dir / "usage.json"
        self._lock_path = state_dir / "usage.json.lock"
        self._warned = False

    def today(self) -> DayUsage:
        date = self._clock().date().isoformat()
        if not self._path.exists():
            return DayUsage(date, 0, 0)
        with self._locked():
            days = self._load()
        return DayUsage(date, *days.get(date, (0, 0)))

    def add(self, *, requests: int = 0, tokens: int = 0) -> DayUsage:
        for name, value in (("requests", requests), ("tokens", tokens)):
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative int")
        date = self._clock().date().isoformat()
        with self._locked():
            days = self._load()
            r, t = days.get(date, (0, 0))
            days[date] = (r + requests, t + tokens)
            for old in sorted(days)[:-_KEEP_DAYS]:
                del days[old]
            self._save(days)
        return DayUsage(date, *days[date])

    def _locked(self) -> _FileLock:
        ensure_private_dir(self._dir)
        return _FileLock(self._lock_path)

    def _load(self) -> dict[str, tuple[int, int]]:
        try:
            text = self._path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return {}
        except UnicodeDecodeError:
            return self._set_aside()
        if not text.strip():
            return {}
        try:
            return _parse(text)
        except _Corrupt:
            return self._set_aside()

    def _set_aside(self) -> dict[str, tuple[int, int]]:
        stamp = self._clock().strftime("%Y%m%dT%H%M%S%f")
        aside = self._path.with_name(f"usage.json.corrupt-{stamp}")
        n = 1
        while aside.exists():  # never overwrite an earlier set-aside file
            n += 1
            aside = self._path.with_name(f"usage.json.corrupt-{stamp}-{n}")
        os.replace(self._path, aside)
        if not self._warned:
            self._warned = True
            _log.warning("usage file was unreadable; moved aside to %s, counting from zero", aside)
        return {}

    def _save(self, days: dict[str, tuple[int, int]]) -> None:
        payload = {"days": {d: {"requests": r, "tokens": t} for d, (r, t) in sorted(days.items())}}
        for leftover in self._dir.glob(
            "usage.json.*.tmp"
        ):  # from a crashed writer; we hold the lock
            leftover.unlink(missing_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self._dir, prefix="usage.json.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(payload, f)
                f.flush()
                os.fsync(f.fileno())
            os.chmod(tmp, 0o600)
            os.replace(tmp, self._path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        dir_fd = os.open(self._dir, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)


class _FileLock:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._fd = -1

    def __enter__(self) -> None:
        fd = os.open(self._path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            os.fchmod(fd, 0o600)  # the umask may have narrowed the creation mode
            fcntl.flock(fd, fcntl.LOCK_EX)
        except BaseException:
            os.close(fd)
            raise
        self._fd = fd

    def __exit__(self, *exc: object) -> None:
        try:
            fcntl.flock(self._fd, fcntl.LOCK_UN)
        finally:
            os.close(self._fd)
