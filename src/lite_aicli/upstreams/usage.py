"""Daily usage counters kept in the state directory (standard library only).

The file holds one entry per local day (the last 31) and the token reservations of requests still
in flight, in any process on this state dir. Every write (`add`, `reserve`, `update_reservation`,
`release`) is one read-modify-write under an exclusive `flock` on a sibling lock file, so several
processes and several store instances agree; `today` and `reserved_tokens` read under a shared one,
so readers never wait behind each other.

A reservation is `{key: {"pid", "tokens", "expires"}}`. It is stale, and ignored and dropped on the
next write, once `expires` (a POSIX time from the store's clock) has passed or lies more than
`MAX_RESERVATION_S` ahead, or its process is gone. A malformed entry is dropped when read.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from lite_aicli.common import WINDOWS, fsync_dir, locked_file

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


@dataclass(frozen=True)
class ReservationSnapshot:
    """The day's tokens and every live reservation (key -> tokens), read under one lock."""

    tokens: int
    reservations: dict[str, int] = field(default_factory=dict)


_PID_MAX = 2**31 - 1  # os.kill raises OverflowError past a C int
# Bounds of a plausible reservation: none lives longer than this from now (every write clamps its
# ttl to it; a longer one in the file is stale), and none holds more tokens than this.
MAX_RESERVATION_S = 2 * 3600
MAX_RESERVED_TOKENS = 10**12


def pid_alive(pid: int) -> bool:
    """Whether process `pid` exists; one we may not signal still exists, and a pid the OS cannot
    take (OverflowError, ValueError) does not. On Windows the OS is asked: os.kill(pid, 0) there
    sends CTRL_C_EVENT to every process on the console."""
    if WINDOWS:
        return _windows_pid_alive(pid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except (OverflowError, ValueError):
        return False
    return True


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


def _windows_pid_alive(pid: int) -> bool:
    import ctypes

    process_query_limited_information, still_active = 0x1000, 259
    if not 0 < pid < 2**32:
        return False
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined, unused-ignore]
    handle = kernel32.OpenProcess(process_query_limited_information, False, pid)
    if not handle:  # gone, or not ours to open: access denied (5) still means it exists
        return bool(ctypes.get_last_error() == 5)  # type: ignore[attr-defined, unused-ignore]
    try:
        code = ctypes.c_ulong()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return True
        return code.value == still_active
    finally:
        kernel32.CloseHandle(handle)


class _Corrupt(Exception):
    pass


_Days = dict[str, tuple[int, int]]


@dataclass
class _Reservation:
    pid: int
    tokens: int
    expires: float


@dataclass
class _State:
    days: _Days = field(default_factory=dict)
    reservations: dict[str, _Reservation] = field(default_factory=dict)


def _parse(text: str) -> _State:
    try:
        data = json.loads(text)
        days = data["days"]
        if not isinstance(days, dict):
            raise _Corrupt
        out: _Days = {}
        for date, row in days.items():
            requests, tokens = row["requests"], row["tokens"]
            for v in (requests, tokens):
                if type(v) is not int or v < 0:
                    raise _Corrupt
            out[str(date)] = (requests, tokens)
        raw = data.get("reservations")
    except (ValueError, KeyError, TypeError, RecursionError, AttributeError, _Corrupt):
        raise _Corrupt from None
    return _State(out, _parse_reservations(raw))


def _parse_reservations(raw: object) -> dict[str, _Reservation]:
    """The well-formed entries; anything else (an older file has none) is dropped, not corrupt.

    Never raises, whatever JSON value `raw` is.
    """
    if not isinstance(raw, dict):
        return {}
    out: dict[str, _Reservation] = {}
    for key, entry in raw.items():
        try:
            reservation = _reservation(entry)
        except (OverflowError, ValueError, TypeError):
            reservation = None
        if reservation is not None:
            out[str(key)] = reservation
    return out


def _reservation(entry: object) -> _Reservation | None:
    if not isinstance(entry, dict):
        return None
    pid, tokens, expires = entry.get("pid"), entry.get("tokens"), entry.get("expires")
    if type(pid) is not int or not 1 <= pid <= _PID_MAX:
        return None
    if type(tokens) is not int or not 0 <= tokens <= MAX_RESERVED_TOKENS:
        return None
    if isinstance(expires, bool) or not isinstance(expires, int | float):
        return None
    when = float(expires)  # OverflowError for an integer past the float range
    if not math.isfinite(when) or when < 0:
        return None
    return _Reservation(pid, tokens, when)


class UsageStore:
    """`state_dir/usage.json`; `clock` returns an aware datetime, the day is its local date."""

    def __init__(self, state_dir: Path, clock: Callable[[], datetime]) -> None:
        self._dir = state_dir
        self._clock = clock
        self._path = state_dir / "usage.json"
        self._lock_path = state_dir / "usage.json.lock"
        self._warned = False

    def today(self) -> DayUsage:
        date = self._date()
        return DayUsage(date, *self._read_shared().days.get(date, (0, 0)))

    def reserved_tokens(self) -> int:
        """The tokens of every live reservation, in any process."""
        state = self._read_shared()
        now = self._clock().timestamp()
        return sum(r.tokens for r in state.reservations.values() if _live(r, now))

    def add(self, *, requests: int = 0, tokens: int = 0) -> DayUsage:
        _check(requests=requests, tokens=tokens)
        result = self._add(requests, tokens, None)
        assert result is not None
        return result

    def add_if_below(self, *, requests: int, limit: int) -> DayUsage | None:
        """Add `requests` unless the day's count would pass `limit`, checked under one lock.

        Returns None (and adds nothing) when the limit is reached.
        """
        _check(requests=requests, limit=limit)
        return self._add(requests, 0, limit)

    def reserve(self, *, key: str, tokens: int, limit: int | None, ttl_s: float) -> bool:
        """Reserve `tokens` under `key` for `ttl_s` seconds, unless the cap would be reached.

        Refused (False, nothing recorded) when `limit` is set and the day's tokens plus every live
        reservation plus `tokens` reach it; checked and recorded under one lock.
        """
        _check(tokens=tokens)
        date = self._date()
        with self._locked():
            state, now, changed = self._read_live()
            if limit is not None:
                held = sum(r.tokens for r in state.reservations.values())
                if state.days.get(date, (0, 0))[1] + held + tokens >= limit:
                    if changed:
                        self._save(state)
                    return False
            state.reservations[key] = _Reservation(os.getpid(), tokens, now + _ttl(ttl_s))
            self._save(state)
        return True

    def update_reservation(self, key: str, tokens: int, ttl_s: float) -> ReservationSnapshot:
        """Set `key`'s tokens and expiry (recorded again if it went stale); one write.

        Returns the day's tokens and every live reservation, this one included.
        """
        _check(tokens=tokens)
        date = self._date()
        with self._locked():
            state, now, _ = self._read_live()
            state.reservations[key] = _Reservation(os.getpid(), tokens, now + _ttl(ttl_s))
            self._save(state)
        return ReservationSnapshot(
            state.days.get(date, (0, 0))[1],
            {k: r.tokens for k, r in state.reservations.items()},
        )

    def release(self, key: str, *, add_tokens: int) -> DayUsage:
        """Remove `key`'s reservation and add `add_tokens` to the day, in the same write."""
        _check(tokens=add_tokens)
        date = self._date()
        with self._locked():
            state, _, _ = self._read_live()
            state.reservations.pop(key, None)
            r, t = state.days.get(date, (0, 0))
            state.days[date] = (r, t + add_tokens)
            self._save(state)
        return DayUsage(date, *state.days[date])

    def _date(self) -> str:
        return self._clock().date().isoformat()

    def _read_shared(self) -> _State:
        if not self._path.exists():
            return _State()
        with self._locked(shared=True):
            state = self._load(repair=False)
        if state is None:  # unreadable: moving it aside is a write, so it needs the exclusive lock
            with self._locked():
                state = self._read()
        return state

    def _read_live(self) -> tuple[_State, float, bool]:
        """Under the exclusive lock: the state without stale reservations, now, and whether any
        were dropped."""
        state = self._read()
        now = self._clock().timestamp()
        live = {k: r for k, r in state.reservations.items() if _live(r, now)}
        changed = len(live) != len(state.reservations)
        state.reservations = live
        return state, now, changed

    def _add(self, requests: int, tokens: int, limit: int | None) -> DayUsage | None:
        date = self._date()
        with self._locked():
            state = self._read()
            r, t = state.days.get(date, (0, 0))
            if limit is not None and r + requests > limit:
                return None
            state.days[date] = (r + requests, t + tokens)
            self._save(state)
        return DayUsage(date, *state.days[date])

    def _locked(self, *, shared: bool = False) -> contextlib.AbstractContextManager[int]:
        ensure_private_dir(self._dir)
        return locked_file(self._lock_path, shared=shared)

    def _read(self) -> _State:
        """Load under the exclusive lock; an unreadable file is moved aside and counts as empty."""
        state = self._load(repair=True)
        assert state is not None
        return state

    def _load(self, *, repair: bool) -> _State | None:
        """The file's state; for an unreadable file, None unless `repair` moves it aside."""
        try:
            text = self._path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return _State()
        except UnicodeDecodeError:
            return self._set_aside() if repair else None
        if not text.strip():
            return _State()
        try:
            return _parse(text)
        except _Corrupt:
            return self._set_aside() if repair else None

    def _set_aside(self) -> _State:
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
        return _State()

    def _save(self, state: _State) -> None:
        days = state.days
        for old in sorted(days)[:-_KEEP_DAYS]:
            del days[old]
        payload: dict[str, object] = {
            "days": {d: {"requests": r, "tokens": t} for d, (r, t) in sorted(days.items())}
        }
        if state.reservations:
            payload["reservations"] = {
                k: {"pid": r.pid, "tokens": r.tokens, "expires": r.expires}
                for k, r in sorted(state.reservations.items())
            }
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
        fsync_dir(self._dir)


def _ttl(ttl_s: float) -> float:
    return min(ttl_s, MAX_RESERVATION_S)


def _live(reservation: _Reservation, now: float) -> bool:
    # pid_alive is looked up through the module so a test can stand in for another process
    plausible = now < reservation.expires <= now + MAX_RESERVATION_S
    return plausible and pid_alive(reservation.pid)


def _check(**values: object) -> None:
    for name, value in values.items():
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a non-negative int")
