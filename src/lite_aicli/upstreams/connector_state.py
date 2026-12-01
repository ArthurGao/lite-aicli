"""`<state dir>/connector.json`: what `liteaicli connect` is doing, for `liteaicli status`
(design §5.1).

The connector rewrites the file (mode 600, atomic replace) on each transition: `pid`, `hub` (the
dialled URL without user information, query or fragment), `state` (`connected`, `reconnecting`
or `stopped`), `since` (local time, ISO 8601) and `account` (from the hub's welcome, while
connected). It never holds the pairing token. It lives here, beside the other state-dir files,
so `status` reads it without loading the connector.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import tempfile
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from lite_aicli.common import O_NOFOLLOW, O_NONBLOCK, restrict_to_owner
from lite_aicli.upstreams.usage import ensure_private_dir, pid_alive

FILE_NAME = "connector.json"
_READ_LIMIT = 8192
_SHOWN = re.compile(r"[\x21-\x7e]{1,2048}")  # what `status` prints of a field read from the file

State = Literal["connected", "reconnecting", "stopped"]
_STATES = frozenset({"connected", "reconnecting", "stopped"})

_log = logging.getLogger(__name__)


def _default_now() -> datetime:
    return datetime.now().astimezone().replace(microsecond=0)


def shown_hub(url: str) -> str:
    """`url` without user information, query or fragment (none of which may name a credential)."""
    parts = urlsplit(url)
    netloc = parts.netloc.rpartition("@")[2]
    return f"{parts.scheme}://{netloc}{parts.path}"


class ConnectorState:
    """Writes `connector.json` when the connector's state changes; a failed write is logged and
    never stops the connector."""

    def __init__(
        self,
        state_dir: Path,
        hub: str,
        *,
        now: Callable[[], datetime] = _default_now,
        pid: int | None = None,
    ) -> None:
        self._dir = state_dir
        self._hub = shown_hub(hub)
        self._now = now
        self._pid = pid if pid is not None else os.getpid()
        self._last: tuple[State, str | None] | None = None

    @property
    def path(self) -> Path:
        return self._dir / FILE_NAME

    def set(self, state: State, account: str | None = None) -> None:
        """Record `state` (and the account, while connected); the same state again is no change,
        so `since` stays the moment it began."""
        if account is not None and state != "connected":
            raise ValueError("only a connected state names an account")
        if self._last == (state, account):
            return
        if state != "connected" and not self._ours():
            # Another connector on this state dir connected after us (a replace, or a second
            # account): its line stays; only the writer of record says "reconnecting" or "stopped".
            self._last = (state, account)
            return
        self._last = (state, account)
        data = {
            "pid": self._pid,
            "hub": self._hub,
            "state": state,
            "since": self._now().isoformat(),
            "account": account,
        }
        try:
            self._write(json.dumps(data).encode())
        except OSError as exc:
            _log.warning("could not write %s (%s)", self.path, exc.strerror or type(exc).__name__)

    def _ours(self) -> bool:
        """Whether the file is missing, unreadable, or was last written by this process."""
        try:
            data = json.loads(self.path.read_bytes())
        except (OSError, ValueError):
            return True
        return not isinstance(data, dict) or data.get("pid") == self._pid

    def _write(self, raw: bytes) -> None:
        ensure_private_dir(self._dir)
        fd, tmp = tempfile.mkstemp(dir=self._dir, prefix=f".{FILE_NAME}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as fh:
                restrict_to_owner(fh.fileno())
                fh.write(raw)
            os.replace(tmp, self.path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            raise


def _shown(value: object) -> str:
    return value if isinstance(value, str) and _SHOWN.fullmatch(value) else "?"


def status_line(state_dir: Path, alive: Callable[[int], bool] = pid_alive) -> str:
    """The `connector:` line of `liteaicli status`: not running when there is no file, its
    process is gone, or it stopped; a file that cannot be read says so."""
    try:
        fd = os.open(state_dir / FILE_NAME, os.O_RDONLY | O_NOFOLLOW | O_NONBLOCK)
    except FileNotFoundError:
        return "connector: not running"
    except OSError as exc:
        return f"connector: unknown (cannot read {FILE_NAME}: {exc.strerror or type(exc).__name__})"
    try:
        raw = os.read(fd, _READ_LIMIT)
    except OSError:
        raw = b""
    finally:
        os.close(fd)
    try:
        data = json.loads(raw)
    except ValueError:
        data = None
    pid = data.get("pid") if isinstance(data, dict) else None
    state = data.get("state") if isinstance(data, dict) else None
    if type(pid) is not int or state not in _STATES or not isinstance(data, dict):
        return f"connector: unknown ({FILE_NAME} is not a state this version wrote)"
    if state == "stopped" or not alive(pid):
        return "connector: not running"
    hub, since = _shown(data.get("hub")), _shown(data.get("since"))
    if state == "connected":
        return f"connector: connected to {hub} as {_shown(data.get('account'))} since {since}"
    return f"connector: reconnecting to {hub} since {since}"
