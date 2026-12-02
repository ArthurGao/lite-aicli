"""One headless CLI process: the prompt on stdin, JSON lines on stdout (standard library only).

The process runs in its own process group (POSIX) or process group / job of `taskkill /T`
(Windows, where an npm-installed CLI is a `.cmd` shim that starts node), so a timeout, a cancel
or an early close stops the whole tree. stderr is drained concurrently, keeping only a short tail
for the error kind; it is never put into a reply, since it can quote the prompt.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import signal
import subprocess
from collections.abc import AsyncGenerator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lite_aicli.drivers.base import DriverError

LINE_LIMIT = 16 * 1024 * 1024  # one JSON event; a whole reply can be one line
STDERR_TAIL = 4096


@dataclass(frozen=True)
class Exit:
    """The last item of `jsonl_events`: how the process ended."""

    returncode: int
    stderr_tail: str


async def jsonl_events(
    argv: Sequence[str],
    *,
    stdin: bytes,
    env: Mapping[str, str],
    cwd: Path,
    timeout_s: float,
    what: str,
) -> AsyncGenerator[dict[str, Any] | Exit, None]:
    """Every JSON object the process prints on stdout, then one Exit. Lines that are not a JSON
    object are skipped. Raises DriverError 504 past `timeout_s` and 502 when it cannot start."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    try:
        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=dict(env),
            cwd=cwd,
            limit=LINE_LIMIT,
            **_group_options(),
        )
    except OSError as exc:
        raise DriverError(
            502, "liteaicli_upstream_error", f"{what} could not start ({type(exc).__name__})"
        ) from None
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
    stderr_task = asyncio.ensure_future(_tail(proc.stderr))
    try:
        with contextlib.suppress(BrokenPipeError, ConnectionResetError):
            proc.stdin.write(stdin)
            try:  # a CLI that stops reading its prompt holds the write up to the deadline
                await asyncio.wait_for(proc.stdin.drain(), _left(deadline, loop))
            except TimeoutError:
                raise _timeout(what, timeout_s) from None
            proc.stdin.close()
        while True:
            try:
                line = await asyncio.wait_for(proc.stdout.readline(), _left(deadline, loop))
            except TimeoutError:
                raise _timeout(what, timeout_s) from None
            except ValueError:  # a line past LINE_LIMIT
                raise DriverError(
                    502, "liteaicli_upstream_error", f"{what} printed a line too long to read"
                ) from None
            if not line:
                break
            event = _event(line)
            if event is not None:
                yield event
        try:
            returncode = await asyncio.wait_for(proc.wait(), _left(deadline, loop))
        except TimeoutError:
            raise _timeout(what, timeout_s) from None
        yield Exit(returncode, await stderr_task)
    finally:
        if proc.returncode is None:
            await _stop(proc)
        stderr_task.cancel()
        with contextlib.suppress(BaseException):
            await stderr_task


def _event(line: bytes) -> dict[str, Any] | None:
    try:
        value = json.loads(line)
    except (ValueError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


def _left(deadline: float, loop: asyncio.AbstractEventLoop) -> float:
    return max(0.0, deadline - loop.time())


def _timeout(what: str, timeout_s: float) -> DriverError:
    return DriverError(504, "liteaicli_timeout", f"{what} call exceeded timeout_s={timeout_s}")


async def _tail(stream: asyncio.StreamReader) -> str:
    kept = b""
    while chunk := await stream.read(65_536):
        kept = (kept + chunk)[-STDERR_TAIL:]
    return kept.decode("utf-8", "replace")


def _group_options() -> dict[str, Any]:
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}  # type: ignore[attr-defined, unused-ignore]
    return {"start_new_session": True}


async def _stop(proc: asyncio.subprocess.Process) -> None:
    """Stop the process and everything it started; wait for it so no zombie is left."""
    with contextlib.suppress(ProcessLookupError, OSError):
        if os.name == "nt":
            killer = await asyncio.create_subprocess_exec(
                "taskkill", "/T", "/F", "/PID", str(proc.pid),
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )  # fmt: skip
            await killer.wait()
        else:
            os.killpg(proc.pid, signal.SIGKILL)
    with contextlib.suppress(ProcessLookupError, OSError):
        proc.kill()
    with contextlib.suppress(BaseException):
        await asyncio.shield(proc.wait())
