"""A headless CLI as a driver (design §5.4, A5): one process per request, at most `max_concurrency`
at a time, in a fresh private directory that is removed afterwards.

What differs per CLI — its command line, its environment, its billing lock and how its events read —
is a `HeadlessCli`; this module is the rest: prompt, process, reply and stream.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import shutil
import stat
import subprocess
import tempfile
import time
import uuid
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

from lite_aicli.drivers.base import DriverError, StreamUsage
from lite_aicli.drivers.claude.prompt import read_back_written_calls
from lite_aicli.drivers.headless.process import Exit, jsonl_events
from lite_aicli.drivers.headless.prompt import headless_prompt
from lite_aicli.drivers.wire import (
    ChatRequest,
    ToolCall,
    chunk,
    compact_json,
    completion,
    ignored_params,
    parse_request,
    tool_calls_wire,
    usage_chunk,
)

# A model name goes on the CLI's command line (on Windows through a .cmd shim, where cmd.exe
# reads it): only names made of these characters are passed.
SAFE_MODEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,99}")
_FENCE = re.compile(r"\A```[A-Za-z0-9_-]*\n(.*)\n```\Z", re.S)
SCHEMA_FILE = "schema.json"  # a request's JSON Schema, in the run directory


@dataclass(frozen=True)
class Invocation:
    """How to start one run: argv, its whole environment, and what the run directory holds first:
    empty folders, files (name -> text: a schema) and links to folders (name -> the folder). The
    prompt goes on stdin."""

    argv: list[str]
    env: dict[str, str]
    files: dict[str, str] = field(default_factory=dict)
    links: dict[str, Path] = field(default_factory=dict)
    folders: tuple[str, ...] = ()


@dataclass
class Outcome:
    text: str
    usage: dict[str, int]  # OpenAI-shaped: prompt_tokens, completion_tokens, total_tokens


CheckStatus = Literal["ok", "warn", "fail"]
DoctorCheck = tuple[str, CheckStatus, str]  # (what, status, detail) for `liteaicli doctor`


class EventReader(Protocol):
    def read(self, event: Mapping[str, Any]) -> str | None:
        """Text that may be streamed now (None: nothing to stream for this event)."""

    def finish(self, exit: Exit) -> Outcome:
        """The run's reply, or raises DriverError (quota, sign-in, billing, upstream)."""


class HeadlessCli(Protocol):
    name: str  # "codex", "gemini": the config's `driver`
    binary: str  # the program found on PATH: "codex", "agy"
    features: frozenset[str]
    streams_text: bool  # whether its events carry text as it is written

    def invocation(
        self, binary: Sequence[str], model: str, run_dir: Path, work: Path, schema: Any | None
    ) -> Invocation: ...

    async def check_billing(self, binary: Sequence[str], env: Mapping[str, str], cwd: Path) -> None:
        """Raise DriverError unless the CLI is signed in to the subscription (before any run;
        `cwd` is the run's empty working directory)."""

    def reader(self) -> EventReader: ...

    def stdin(self, prompt: str) -> bytes:
        """What the run reads on stdin: the prompt, as the CLI takes it."""

    def doctor_checks(self, binary: str, environ: Mapping[str, str]) -> list[DoctorCheck]:
        """(what, "ok" | "warn" | "fail", detail) for `liteaicli doctor`: the sign-in, read the
        way `check_billing` reads it, and anything else worth saying about the channel."""


class CliBase:
    """What every headless CLI shares: the environment its child gets — this process's (or the
    one given) without the CLI's billing and endpoint variables — and NO_COLOR."""

    scrubbed_prefixes: tuple[str, ...] = ()
    kept_env: frozenset[str] = frozenset()

    def __init__(self, environ: Mapping[str, str] | None = None) -> None:
        self._environ = environ

    def scrubbed(self, environ: Mapping[str, str]) -> dict[str, str]:
        return scrub_env(environ, self.scrubbed_prefixes, self.kept_env)

    def stdin(self, prompt: str) -> bytes:
        return prompt.encode("utf-8")

    def child_env(self, environ: Mapping[str, str] | None = None) -> dict[str, str]:
        """The child's environment from `environ`, else the one given at construction, else this
        process's."""
        if environ is None:
            environ = os.environ if self._environ is None else self._environ
        env = self.scrubbed(environ)
        env["NO_COLOR"] = "1"
        return env


def run_status(
    argv: Sequence[str], env: Mapping[str, str], cwd: Path, timeout_s: float
) -> tuple[int, str]:
    """A short status command (`codex login status`, `agy models`): its exit code and what it said
    (stdout and stderr), stdin closed. Raises OSError or SubprocessError."""
    done = subprocess.run(
        list(argv),
        env=dict(env),
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    return done.returncode, f"{done.stdout}\n{done.stderr}"


def prepare_run_dir(run_dir: Path, inv: Invocation) -> None:
    """Puts the invocation's folders, files and folder links into the run directory."""
    for name in inv.folders:
        (run_dir / name).mkdir(parents=True, exist_ok=True)
    for name, text in inv.files.items():
        _placed(run_dir, name).write_text(text, encoding="utf-8")
    for name, target in inv.links.items():
        _placed(run_dir, name).symlink_to(target, target_is_directory=True)


def _placed(run_dir: Path, name: str) -> Path:
    path = run_dir / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def scrub_env(
    environ: Mapping[str, str], prefixes: tuple[str, ...], kept: frozenset[str]
) -> dict[str, str]:
    """`environ` without every name that starts with one of `prefixes` (any case), but `kept`."""
    return {k: v for k, v in environ.items() if k in kept or not k.upper().startswith(prefixes)}


def find_binary(name: str, path: str | None = None) -> str | None:
    """The CLI the driver runs, as PATH finds it (the doctor reports the same one)."""
    return shutil.which(name, path=path)


@dataclass(frozen=True)
class HeadlessOptions:
    max_concurrency: int = 2
    timeout_s: float = 300.0
    runs_dir: Path | None = None  # None: `default_runs_dir()`


def default_runs_dir() -> Path:
    """Where runs live: a folder of this user's, never the shared temp folder, so a CLI that looks
    upward from its directory for configuration finds nothing of anyone else's."""
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    if not base.is_relative_to(Path.home()):  # a cache folder elsewhere is not known to be private
        base = Path.home() / ".cache"
    return base / "liteaicli" / "runs"


class HeadlessDriver:
    def __init__(
        self,
        cli: HeadlessCli,
        binary: Sequence[str] | None = None,
        options: HeadlessOptions = HeadlessOptions(),  # noqa: B008 - frozen, so safe to share
        *,
        clock: Callable[[], float] = time.time,
        new_id: Callable[[], str] = lambda: uuid.uuid4().hex,
    ) -> None:
        self._cli = cli
        self.name = cli.name
        self.features = cli.features
        self._binary = list(binary) if binary is not None else None  # found once, then kept
        self._options = options
        self._slots = asyncio.Semaphore(options.max_concurrency)
        self._clock = clock
        self._new_id = new_id

    def ignored(self, request: Mapping[str, Any]) -> tuple[str, ...]:
        return ignored_params(request)

    async def complete(self, request: Mapping[str, Any]) -> dict[str, Any]:
        parsed = parse_request(request)
        outcome = await self._outcome(parsed)
        text, calls = self._reply(parsed, outcome.text)
        return completion(
            id=f"chatcmpl-{self._new_id()}",
            created=int(self._clock()),
            model=parsed.model,
            text=text,
            tool_calls=calls,
            finish_reason="tool_calls" if calls else "stop",
            usage=outcome.usage,
        )

    async def stream(
        self, request: Mapping[str, Any], *, usage: StreamUsage | None = None
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Incremental for plain text when the CLI streams text; buffered otherwise."""
        parsed = parse_request(request)
        reply_id = f"chatcmpl-{self._new_id()}"
        created = int(self._clock())

        def make(delta: Mapping[str, Any], finish: str | None = None) -> dict[str, Any]:
            return chunk(
                id=reply_id, created=created, model=parsed.model, delta=delta, finish_reason=finish
            )

        incremental = self._cli.streams_text and not parsed.tools and parsed.schema is None
        role = make({"role": "assistant", "content": ""})
        if incremental:
            yield role
        sent = False
        outcome: Outcome | None = None
        run = self._run(parsed, stream_text=incremental)
        async with contextlib.aclosing(run):
            async for item in run:
                if isinstance(item, Outcome):
                    outcome = item
                else:
                    sent = True
                    yield make({"content": item})
        assert outcome is not None
        if usage is not None:
            usage.total_tokens, usage.final = outcome.usage["total_tokens"], True
        text, calls = self._reply(parsed, outcome.text)
        if not incremental:
            yield role
        if text and not sent:
            yield make({"content": text})
        if calls:
            yield make({"tool_calls": tool_calls_wire(calls, indexed=True)})
        yield make({}, "tool_calls" if calls else "stop")
        if parsed.include_usage:
            yield usage_chunk(id=reply_id, created=created, model=parsed.model, usage=outcome.usage)

    async def aclose(self) -> None:
        """Nothing to release: each run owns and removes its own process and directory."""

    # ---- one run --------------------------------------------------------------------------------

    async def _outcome(self, parsed: ChatRequest) -> Outcome:
        """The finished run (without streaming, `_run` yields exactly one Outcome)."""
        run = self._run(parsed, stream_text=False)
        async with contextlib.aclosing(run):  # its cleanup runs now, not at garbage collection
            async for item in run:
                if isinstance(item, Outcome):
                    return item
        raise AssertionError("a run ends with an Outcome or raises")

    def _resolve_binary(self) -> list[str]:
        if self._binary is None:  # looked up again after a miss: the CLI may be installed later
            found = find_binary(self._cli.binary)
            if found is None:
                raise DriverError(
                    502,
                    "liteaicli_upstream_error",
                    f"the `{self._cli.binary}` CLI is not installed or not on PATH",
                )
            self._binary = [found]
        return self._binary

    async def _run(
        self, parsed: ChatRequest, *, stream_text: bool
    ) -> AsyncGenerator[str | Outcome, None]:
        if not SAFE_MODEL.fullmatch(parsed.model):
            raise DriverError(400, "invalid_request_error", "model name has unsupported characters")
        binary = self._resolve_binary()
        async with self._slots:
            runs = self._options.runs_dir or default_runs_dir()
            run_dir = Path(await asyncio.to_thread(_make_run_dir, runs, self.name))
            try:
                work = run_dir / "work"  # the CLI's working directory: empty
                inv = self._cli.invocation(binary, parsed.model, run_dir, work, parsed.schema)
                await self._cli.check_billing(binary, inv.env, work)
                await asyncio.to_thread(prepare_run_dir, run_dir, inv)
                reader = self._cli.reader()
                events = jsonl_events(
                    inv.argv,
                    stdin=self._cli.stdin(headless_prompt(parsed)),
                    env=inv.env,
                    cwd=work,
                    timeout_s=self._options.timeout_s,
                    what=self.name,
                )
                async with contextlib.aclosing(events):
                    async for event in events:
                        if isinstance(event, Exit):
                            yield reader.finish(event)
                            return
                        delta = reader.read(event)
                        if delta and stream_text:
                            yield delta
            finally:
                with contextlib.suppress(Exception):
                    await asyncio.shield(asyncio.to_thread(shutil.rmtree, run_dir, True))

    def _reply(self, parsed: ChatRequest, text: str) -> tuple[str, tuple[ToolCall, ...]]:
        if parsed.schema is not None:
            return _json_reply(self.name, text), ()
        if parsed.tools:
            return read_back_written_calls(text, parsed.tools, self._new_id)
        return text, ()


def _json_reply(name: str, text: str) -> str:
    """The reply as compact JSON: the CLI was asked for one JSON value; a code fence around it is
    taken off. Anything else is a failed call, never passed on as if it were the value."""
    body = text.strip()
    fenced = _FENCE.match(body)
    if fenced:
        body = fenced.group(1).strip()
    try:
        value = json.loads(body)
    except (ValueError, RecursionError):
        raise DriverError(
            502, "liteaicli_upstream_error", f"{name} replied with something that is not JSON"
        ) from None
    return compact_json(value)


def _make_run_dir(runs: Path, name: str) -> str:
    runs.mkdir(parents=True, exist_ok=True)
    if os.name != "nt":
        st = os.stat(runs, follow_symlinks=False)
        if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid():
            raise DriverError(
                502, "liteaicli_upstream_error", f"{runs} is not a private folder of this user"
            )
        os.chmod(runs, 0o700)
    run_dir = tempfile.mkdtemp(prefix=f"{name}-", dir=runs)
    os.mkdir(os.path.join(run_dir, "work"))
    return run_dir
