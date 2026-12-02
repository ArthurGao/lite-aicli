"""The first-run risk notice (design §3, as adapted for the local entrance in L2).

`liteaicli serve` and `Local.from_config` refuse to start until the user has accepted the notice
once; `liteaicli accept-risk` prints it and records the acceptance in `<state_dir>/accepted-notice`
(mode 600: the notice version and the date). A new notice version must be accepted again.
"""

from __future__ import annotations

import contextlib
import os
from datetime import date
from pathlib import Path

from lite_aicli.common import O_NOFOLLOW, restrict_to_owner
from lite_aicli.upstreams.errors import ConfigError
from lite_aicli.upstreams.usage import ensure_private_dir

NOTICE_VERSION = 3  # 2 (A5): Codex and Gemini CLI; 3: Gemini through Antigravity CLI, its terms
FILE_NAME = "accepted-notice"
_READ_LIMIT = 4096

NOTICE = f"""\
lite-aicli: read this before first use (notice version {NOTICE_VERSION})

- What it does: it runs the signed-in AI CLIs on this computer (Claude Code, Codex, Antigravity CLI)
  as plain model calls, for programs on this computer.
- Whose subscription, whose risk: your subscription, and the risk is yours. The vendors' terms
  restrict products that run on consumer subscriptions; a vendor may rate-limit or suspend your
  account. The basis and the date checked for each channel are in the README's channel table.
- Gemini (through Antigravity CLI): Antigravity's terms forbid using it "as a raw model proxy for
  an external agent loop or inference backend", which is what lite-aicli does; Google may suspend
  your Antigravity access for it. Use it only if you accept that.
- Any program on this computer that can reach 127.0.0.1:8761 can spend your subscription, within
  the caps. Set LITEAICLI_LOCAL_TOKEN before `liteaicli serve`, and set daily caps
  ([limits] daily_requests and daily_tokens in the configuration).
- lite-aicli never reads your credentials: you sign in with each vendor's own tool."""

NOT_ACCEPTED = "the risk notice has not been accepted: run `liteaicli accept-risk` first"


def notice_path(state_dir: Path) -> Path:
    return state_dir / FILE_NAME


def accept(state_dir: Path, today: date) -> Path:
    """Record that the user accepted this notice version today; return the file written."""
    ensure_private_dir(state_dir)
    path = notice_path(state_dir)
    tmp = state_dir / f".{FILE_NAME}.{os.getpid()}.tmp"
    data = f"version {NOTICE_VERSION}\naccepted {today.isoformat()}\n".encode()
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | O_NOFOLLOW, 0o600)
    try:
        try:
            restrict_to_owner(fd)  # a leftover temporary file may carry another mode
            os.write(fd, data)
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise
    return path


def accepted_on(state_dir: Path) -> str | None:
    """The date this notice version was accepted, or None (missing, unreadable, other version)."""
    try:
        with notice_path(state_dir).open("rb") as fh:
            raw = fh.read(_READ_LIMIT)
        text = raw.decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    fields = dict(line.partition(" ")[::2] for line in text.splitlines() if line)
    if fields.get("version") != str(NOTICE_VERSION):
        return None
    when = fields.get("accepted", "")
    try:
        date.fromisoformat(when)
    except ValueError:
        return None
    return when


def require_accepted(state_dir: Path) -> None:
    if accepted_on(state_dir) is None:
        raise ConfigError(NOT_ACCEPTED, key="notice")
