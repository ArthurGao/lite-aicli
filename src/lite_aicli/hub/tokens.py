"""Pairing tokens (design §6.4), stored as SHA-256 only (standard library and `protocol` only).

A token is `lac_` + 32 random bytes in unpadded base64url. A store keeps, per token, the hex
SHA-256 of its UTF-8 bytes, the account, a label and the creation and last-seen times; the token
itself is returned once by `add` and kept nowhere. An entry's id is the first 8 hex digits of the
hash, unique within the store. The token carries 256 random bits, so a slow KDF would add nothing.

`FileTokenStore` keeps one JSON file. Every write is a read-modify-write under an exclusive `flock`
on a sibling lock file, written to a temporary file and renamed into place, so `liteaicli hub token`
in another process and the hub never lose each other's changes. Reads re-read the file when its
inode, size, mode, owner or times changed, so a revoke from another process is seen on the next
`lookup`. A file the store cannot trust (a symlink, another owner, any group or other mode bit, bad
JSON, a wrong shape) raises `TokenFileError` on every call until it is fixed: the hub then refuses
every token and never answers from a stale copy. No message quotes a token or the file's content.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import stat
import tempfile
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

from lite_aicli.protocol import ACCOUNT, no_duplicates  # ACCOUNT: the one account-name rule

_log = logging.getLogger(__name__)

DEFAULT_FILE = "hub-tokens.json"  # in the state directory, when no file is named
PREFIX = "lac_"
TOUCH_INTERVAL = timedelta(seconds=60)  # `touch` writes `last_seen` to the file at most this often
MAX_LABEL = 64

_SHAPE = re.compile(r"lac_[A-Za-z0-9_-]{43}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_MAX_FILE = 1024 * 1024
_VERSION = 1
_ENTRY_KEYS = frozenset({"sha256", "account", "label", "created", "last_seen"})
_ID_LEN = 8  # hex digits of the hash that make an entry's id

Clock = Callable[[], datetime]


class TokenFileError(Exception):
    """The token file cannot be trusted or read; names the path and the problem, never content."""


class TokenInputError(ValueError):
    """An account name or label that a token cannot be created with."""


@dataclass(frozen=True)
class TokenEntry:
    id: str
    account: str
    label: str
    created: datetime
    last_seen: datetime | None


class TokenStore(Protocol):
    def lookup(self, token: str) -> TokenEntry | None: ...

    def add(self, account: str, label: str) -> str: ...

    def revoke(self, token_id: str) -> bool: ...

    def touch(self, token_id: str) -> None: ...

    def check_and_touch(self, token: str, entry: TokenEntry) -> bool: ...

    def entries(self) -> list[TokenEntry]: ...


@dataclass(frozen=True)
class _Record:
    sha256: str
    account: str
    label: str
    created: datetime
    last_seen: datetime | None

    @property
    def id(self) -> str:
        return _id_of(self.sha256)


_Records = dict[str, _Record]  # by id, in insertion order


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _id_of(digest: str) -> str:
    return digest[:_ID_LEN]


def token_id(token: str) -> str:
    """The id a store gives `token`: the first 8 hex digits of its SHA-256."""
    return _id_of(_digest(token))


def _draw() -> str:
    return PREFIX + base64.urlsafe_b64encode(secrets.token_bytes(32)).rstrip(b"=").decode("ascii")


def _check_input(account: str, label: str) -> None:
    if not isinstance(account, str) or ACCOUNT.fullmatch(account) is None:
        raise TokenInputError(f"account must match {ACCOUNT.pattern}")
    if not isinstance(label, str) or len(label) > MAX_LABEL or not label.isprintable():
        raise TokenInputError(f"label must be at most {MAX_LABEL} printable characters")


class _BaseStore:
    """The store's rules over `_records` (read) and `_update` (read-modify-write).

    Every public method holds the store's thread lock: the hub calls them from worker threads,
    and the cache, `_seen` and the file must change one caller at a time."""

    def __init__(self, clock: Clock | None) -> None:
        self._mutex = threading.Lock()
        self._clock = clock or _utcnow
        self._seen: dict[str, datetime] = {}  # last_seen kept in memory, newer than the file's

    def _records(self) -> _Records:
        raise NotImplementedError

    def _update(self, change: Callable[[_Records], bool]) -> bool:
        """Apply `change` to the current records; it returns whether it changed anything."""
        raise NotImplementedError

    def _now(self) -> datetime:
        return self._clock().astimezone(UTC).replace(microsecond=0)

    def _entry(self, rec: _Record) -> TokenEntry:
        last = rec.last_seen
        seen = self._seen.get(rec.id)
        if seen is not None and seen >= rec.created and (last is None or seen > last):
            last = seen
        return TokenEntry(rec.id, rec.account, rec.label, rec.created, last)

    def _match(self, token: str) -> _Record | None:
        """The record of `token` (one read of the records), or None."""
        if not isinstance(token, str) or _SHAPE.fullmatch(token) is None:
            return None
        digest = _digest(token)
        rec = self._records().get(_id_of(digest))
        if rec is None or not hmac.compare_digest(rec.sha256, digest):
            return None
        return rec

    def lookup(self, token: str) -> TokenEntry | None:
        with self._mutex:
            rec = self._match(token)
            return None if rec is None else self._entry(rec)

    def check_and_touch(self, token: str, entry: TokenEntry) -> bool:
        """Whether `token` still names `entry` (the same id and account); then its last-seen
        time is recorded as `touch` records it, under one lock and one read of the records.
        A failure to record last seen is logged (by type) and does not refuse the token."""
        with self._mutex:
            rec = self._match(token)
            if rec is None or rec.account != entry.account or rec.id != entry.id:
                return False
            try:
                self._touch(rec)
            except Exception as exc:
                _log.warning("the token store failed to record last seen (%s)", type(exc).__name__)
            return True

    def add(self, account: str, label: str = "") -> str:
        with self._mutex:
            _check_input(account, label)
            created = self._now()
            while True:
                token = _draw()
                rec = _Record(_digest(token), account, label, created, None)

                def insert(records: _Records, rec: _Record = rec) -> bool:
                    if rec.id in records:  # an id collision: draw another token
                        return False
                    records[rec.id] = rec
                    return True

                if self._update(insert):
                    return token

    def revoke(self, token_id: str) -> bool:
        with self._mutex:
            self._seen.pop(token_id, None)
            return self._update(lambda records: records.pop(token_id, None) is not None)

    def touch(self, token_id: str) -> None:
        with self._mutex:
            rec = self._records().get(token_id)
            if rec is not None:
                self._touch(rec)

    def _touch(self, rec: _Record) -> None:
        token_id = rec.id
        now = self._now()
        self._seen[token_id] = now

        def due(r: _Record | None) -> bool:
            return r is not None and (r.last_seen is None or now - r.last_seen >= TOUCH_INTERVAL)

        def stamp(records: _Records) -> bool:
            r = records.get(token_id)
            if r is None or not due(r):
                return False
            records[token_id] = replace(r, last_seen=now)
            return True

        if due(rec):
            self._update(stamp)

    def entries(self) -> list[TokenEntry]:
        with self._mutex:
            return [self._entry(rec) for rec in self._records().values()]


class InMemoryTokenStore(_BaseStore):
    """Tokens in this process's memory, for tests."""

    def __init__(self, *, clock: Clock | None = None) -> None:
        super().__init__(clock)
        self._data: _Records = {}

    def _records(self) -> _Records:
        return self._data

    def _update(self, change: Callable[[_Records], bool]) -> bool:
        return change(self._data)


_Signature = tuple[int, int, int, int, int, int, int]


def _signature(st: os.stat_result) -> _Signature:
    return (st.st_dev, st.st_ino, st.st_size, st.st_mode, st.st_uid, st.st_mtime_ns, st.st_ctime_ns)


class FileTokenStore(_BaseStore):
    """Tokens in one JSON file (mode 600), shared by every process that names the same path."""

    def __init__(self, path: Path | str, *, clock: Clock | None = None) -> None:
        super().__init__(clock)
        self._path = Path(path)
        self._lock = self._path.with_name(self._path.name + ".lock")
        self._cached: tuple[_Signature | None, _Records | TokenFileError] | None = None

    @property
    def path(self) -> Path:
        return self._path

    def _fail(self, problem: str) -> TokenFileError:
        return TokenFileError(f"token file {self._path}: {problem}")

    def _records(self) -> _Records:
        try:
            now: _Signature | None = _signature(os.lstat(self._path))
        except FileNotFoundError:
            now = None
        if self._cached is None or self._cached[0] != now:
            self._cached = self._read()
        result = self._cached[1]
        if isinstance(result, TokenFileError):
            raise result
        return result

    def _read(self) -> tuple[_Signature | None, _Records | TokenFileError]:
        """The file's signature and records, or the error that makes it untrusted."""
        try:
            link = os.lstat(self._path)
            if stat.S_ISLNK(link.st_mode):
                return _signature(link), self._fail("is a symbolic link")
            if not stat.S_ISREG(link.st_mode):  # opening a FIFO would block
                return _signature(link), self._fail("is not a regular file")
            # O_NONBLOCK: a FIFO swapped in after the check must not block the open either
            fd = os.open(self._path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except FileNotFoundError:
            return None, {}
        except OSError as exc:
            return None, self._fail(f"cannot be read ({exc.strerror or type(exc).__name__})")
        try:
            st = os.fstat(fd)
            sig = _signature(st)
            mode = stat.S_IMODE(st.st_mode)
            if not stat.S_ISREG(st.st_mode):
                return sig, self._fail("is not a regular file")
            if st.st_uid != os.getuid():
                return sig, self._fail("is not owned by the current user")
            if mode & 0o077:
                return sig, self._fail(f"must have mode 600 (it has {mode:o})")
            if st.st_size > _MAX_FILE:
                return sig, self._fail(f"is larger than {_MAX_FILE} bytes")
            raw = b""
            while chunk := os.read(fd, _MAX_FILE + 1 - len(raw)):
                raw += chunk
                if len(raw) > _MAX_FILE:
                    return sig, self._fail(f"is larger than {_MAX_FILE} bytes")
        finally:
            os.close(fd)
        try:
            return sig, self._parse(raw)
        except TokenFileError as exc:
            return sig, exc

    def _parse(self, raw: bytes) -> _Records:
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            raise self._fail("is not UTF-8") from None
        try:
            data = json.loads(text, object_pairs_hook=self._no_duplicates)
        except (ValueError, RecursionError):
            raise self._fail("is not valid JSON") from None
        if not isinstance(data, dict) or set(data) != {"version", "tokens"}:
            raise self._fail('must be an object with exactly "version" and "tokens"')
        if data["version"] != _VERSION or type(data["version"]) is not int:
            raise self._fail(f"has an unknown version (this program reads {_VERSION})")
        if not isinstance(data["tokens"], list):
            raise self._fail('"tokens" must be a list')
        records: _Records = {}
        for n, item in enumerate(data["tokens"], 1):
            rec = self._record(n, item)
            if rec.id in records:
                raise self._fail(f"entry {n} has the same id as an earlier entry")
            records[rec.id] = rec
        return records

    def _no_duplicates(self, pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        try:
            return no_duplicates(pairs)
        except ValueError:
            raise self._fail("has an object with a duplicate key") from None

    def _record(self, n: int, item: Any) -> _Record:
        where = f"entry {n}"
        if not isinstance(item, dict) or set(item) != _ENTRY_KEYS:
            raise self._fail(f"{where} must be an object with exactly {sorted(_ENTRY_KEYS)}")
        sha = item["sha256"]
        if not isinstance(sha, str) or _SHA256.fullmatch(sha) is None:
            raise self._fail(f"{where}: sha256 must be 64 lower-case hex digits")
        try:
            _check_input(item["account"], item["label"])
        except TokenInputError as exc:
            raise self._fail(f"{where}: {exc}") from None
        created = self._time(where, "created", item["created"])
        if created is None:
            raise self._fail(f"{where}: created must be a time with an offset")
        last_seen = self._time(where, "last_seen", item["last_seen"])
        return _Record(sha, item["account"], item["label"], created, last_seen)

    def _time(self, where: str, key: str, value: Any) -> datetime | None:
        if value is None:
            return None
        when = None
        if isinstance(value, str):
            with contextlib.suppress(ValueError):
                when = datetime.fromisoformat(value)
        if when is None or when.tzinfo is None:
            raise self._fail(f"{where}: {key} must be a time with an offset, or null")
        return when

    def _update(self, change: Callable[[_Records], bool]) -> bool:
        self._make_dir()
        with self._locked():
            sig, current = self._read()
            if isinstance(current, TokenFileError):
                self._cached = (sig, current)
                raise current
            records = dict(current)
            if not change(records):
                self._cached = (sig, current)
                return False
            self._write(records)
            self._cached = (_signature(os.lstat(self._path)), records)
            return True

    def _make_dir(self) -> None:
        parent = self._path.parent
        if not parent.exists():
            parent.mkdir(mode=0o700, parents=True)
            parent.chmod(0o700)  # the umask may have narrowed the creation mode

    @contextmanager
    def _locked(self) -> Iterator[None]:
        import fcntl  # the hub runs on POSIX only (design §15); importable elsewhere

        fd = os.open(self._lock, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        try:
            os.fchmod(fd, 0o600)
            fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def _write(self, records: _Records) -> None:
        payload = {
            "version": _VERSION,
            "tokens": [
                {
                    "sha256": r.sha256,
                    "account": r.account,
                    "label": r.label,
                    "created": r.created.isoformat(),
                    "last_seen": None if r.last_seen is None else r.last_seen.isoformat(),
                }
                for r in records.values()
            ],
        }
        directory = self._path.parent
        fd, tmp = tempfile.mkstemp(dir=directory, prefix=self._path.name + ".", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                os.fchmod(f.fileno(), 0o600)
                json.dump(payload, f, indent=2)
                f.write("\n")
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self._path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        dir_fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
