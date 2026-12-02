"""Helpers every layer may use that are not about the wire (standard library only; imports nothing
from the package): ASGI plumbing, the OpenAI error body, the loopback bind check, the async race
and logging filters, and the file primitives that differ on Windows. Status mapping and limits stay
with each server.
"""

from __future__ import annotations

import asyncio
import contextlib
import errno
import json
import logging
import os
import stat
import sys
from collections.abc import Awaitable, Callable, Iterable, Iterator, MutableMapping
from pathlib import Path
from typing import Any, Protocol

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]

LOOPBACK_HOSTS = ("127.0.0.1", "::1")  # literals only: a name may resolve anywhere


# ---- errors and ASGI --------------------------------------------------------------------------


def error_body(message: str, type: str) -> dict[str, Any]:
    """The OpenAI-shaped error body every entrance answers with."""
    return {"error": {"message": message, "type": type, "param": None, "code": None}}


async def send_json(
    send: Send, status: int, payload: Any, extra: Iterable[tuple[bytes, bytes]] = ()
) -> None:
    """A whole JSON response: its status, content type and length, and `extra` headers."""
    data = json.dumps(payload).encode()
    headers = [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(data)).encode()),
        *extra,
    ]
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": data, "more_body": False})


def header_values(scope: Scope, name: bytes) -> list[bytes]:
    """Every value of the request header `name` (lower case), in order."""
    return [v for k, v in scope["headers"] if k.lower() == name]


def is_json(scope: Scope) -> bool:
    """Exactly one Content-Type, `application/json` with or without parameters."""
    values = header_values(scope, b"content-type")
    if len(values) != 1:
        return False
    return values[0].split(b";", 1)[0].strip().lower() == b"application/json"


class BodyTooLarge(Exception):
    """The request body passed the limit `receive_body` was given."""


async def receive_body(receive: Receive, max_bytes: int) -> bytes | None:
    """The whole body, or None on a disconnect; `BodyTooLarge` as soon as it passes `max_bytes`."""
    parts: list[bytes] = []
    size = 0
    while True:
        message = await receive()
        if message["type"] == "http.disconnect":
            return None
        part: bytes = message.get("body", b"")
        size += len(part)
        if size > max_bytes:
            raise BodyTooLarge
        parts.append(part)
        if not message.get("more_body", False):
            return b"".join(parts)


class _Cancellable(Protocol):
    def cancel(self) -> Any: ...


async def watch_disconnect(receive: Receive, scope: _Cancellable) -> None:
    """Read until the client disconnects, then cancel `scope`."""
    while (await receive())["type"] != "http.disconnect":
        pass
    scope.cancel()


# ---- binding ----------------------------------------------------------------------------------


def check_bind(host: str, port: int, what: str) -> None:
    """ValueError unless `host` is 127.0.0.1 or ::1 and `port` is in 1..65535; `what` names the
    command in the message."""
    if host not in LOOPBACK_HOSTS:
        raise ValueError(f"{what} binds loopback only ({', '.join(LOOPBACK_HOSTS)})")
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise ValueError("the port must be in 1..65535")


# ---- async ------------------------------------------------------------------------------------


def retrieve(task: asyncio.Future[Any]) -> None:
    """A done callback that marks a task's exception as retrieved (never "never retrieved")."""
    if not task.cancelled():
        task.exception()


async def race[T](aw: Awaitable[T], other: Awaitable[Any]) -> asyncio.Future[T] | None:
    """Run `aw` against `other`: the finished `aw` when it is done first (it wins a tie), else
    None with `aw` cancelled. `other` is cancelled either way; a cancellation of the caller
    cancels both. Neither is awaited after its cancel."""
    work = asyncio.ensure_future(aw)
    work.add_done_callback(retrieve)
    rival = asyncio.ensure_future(other)
    try:
        await asyncio.wait({work, rival}, return_when=asyncio.FIRST_COMPLETED)
    except BaseException:
        work.cancel()
        rival.cancel()
        raise
    rival.cancel()
    if work.done():
        return work
    work.cancel()
    return None


# ---- logging ----------------------------------------------------------------------------------


def add_filter_once(logger: logging.Logger, log_filter: logging.Filter) -> None:
    """Install `log_filter` on `logger` unless it is there already (`Filterer.addFilter` skips
    a filter it holds, checked in CPython 3.12). A logger's filters survive uvicorn's dictConfig
    (it replaces handlers and adds filters only)."""
    logger.addFilter(log_filter)


# ---- files on every platform ------------------------------------------------------------------
# Windows has no fcntl, no O_NOFOLLOW / O_NONBLOCK, no fchmod (before 3.13) and no POSIX modes:
# a file under the user's profile is private by its ACL. The user's side (upstreams, drivers, local
# entrance, doctor) runs there; the hub runs on a POSIX host and keeps its own checks.

WINDOWS = os.name == "nt"
MACOS = sys.platform == "darwin"
O_NOFOLLOW: int = getattr(os, "O_NOFOLLOW", 0)
O_NONBLOCK: int = getattr(os, "O_NONBLOCK", 0)
O_BINARY: int = getattr(os, "O_BINARY", 0)  # Windows: no newline translation
# msvcrt locks a byte range, and a locked range cannot be read through another handle: lock one
# byte far past any content, so readers of the file itself are never blocked.
_WIN_LOCK_OFFSET = 0x7FFFFFFF
# What msvcrt.locking raises when another holder kept the byte past its own retries.
_CONTENTION = frozenset({errno.EACCES, errno.EDEADLK, getattr(errno, "EDEADLOCK", errno.EDEADLK)})


def restrict_to_owner(fd: int) -> None:
    """Mode 600 on POSIX (the umask or a leftover file may carry another); nothing on Windows."""
    if not WINDOWS:
        os.fchmod(fd, 0o600)


def open_to_others(mode: int) -> bool:
    """Whether a file's mode lets anyone but its owner in (never on Windows: no POSIX modes)."""
    return not WINDOWS and bool(stat.S_IMODE(mode) & 0o077)


def lock_fd(fd: int, *, shared: bool = False) -> None:
    """Block until `fd` is locked (shared where the platform has it; exclusive on Windows)."""
    if WINDOWS:
        import msvcrt  # type: ignore[import-not-found, unused-ignore]

        os.lseek(fd, _WIN_LOCK_OFFSET, os.SEEK_SET)
        while True:  # LK_LOCK retries for about 10 s, then raises: keep waiting, like flock
            try:
                msvcrt.locking(fd, msvcrt.LK_LOCK, 1)  # type: ignore[attr-defined, unused-ignore]
                return
            except OSError as exc:
                if exc.errno not in _CONTENTION:  # a real error (a bad descriptor): raise it
                    raise
    import fcntl

    fcntl.flock(fd, fcntl.LOCK_SH if shared else fcntl.LOCK_EX)


def unlock_fd(fd: int) -> None:
    if WINDOWS:
        import msvcrt  # type: ignore[import-not-found, unused-ignore]

        os.lseek(fd, _WIN_LOCK_OFFSET, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)  # type: ignore[attr-defined, unused-ignore]
        return
    import fcntl

    fcntl.flock(fd, fcntl.LOCK_UN)


@contextlib.contextmanager
def locked_file(path: Path, *, shared: bool = False) -> Iterator[int]:
    """`path` opened (created mode 600) and locked for the block; closed and unlocked after."""
    fd = os.open(path, os.O_RDWR | os.O_CREAT | O_NOFOLLOW, 0o600)
    try:
        restrict_to_owner(fd)
        lock_fd(fd, shared=shared)
    except BaseException:
        os.close(fd)
        raise
    try:
        yield fd
    finally:
        try:
            unlock_fd(fd)
        finally:
            os.close(fd)


def fsync_dir(path: Path) -> None:
    """Make a rename in `path` durable (POSIX; Windows cannot open a directory for fsync)."""
    if WINDOWS:
        return
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
