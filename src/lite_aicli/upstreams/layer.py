"""The upstream layer (design §5.5): the one place the model list, features, concurrency, daily
caps and the local log are applied, whichever entrance a request came through.

In-flight estimates live in this process only. A second process on the same state dir (another
`serve`, later a connector) is counted through the store's daily total, which is re-read at every
arrival and at most every 250 ms while replies stream, but not through its requests still in flight.
The daily request cap is checked and counted under the store's lock, so it holds across processes.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import AsyncGenerator, Callable, Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

from lite_aicli.upstreams.base import Upstream, UpstreamReply
from lite_aicli.upstreams.config import CliUpstreamConfig, Config, HttpUpstreamConfig
from lite_aicli.upstreams.errors import (
    AicliError,
    BadRequest,
    Busy,
    ModelNotAllowed,
    OverLimit,
    UnsupportedFeature,
    UsageUnavailable,
)
from lite_aicli.upstreams.log import LogEntry, UsageLog
from lite_aicli.upstreams.usage import DayUsage, UsageStore, estimate_tokens

_log = logging.getLogger(__name__)

UpstreamConfig = CliUpstreamConfig | HttpUpstreamConfig

UPSTREAM_HEADER = "X-LiteAICLI-Upstream"
_LINE_LIMIT = 65_536  # an SSE line longer than this is skipped, never buffered
_LOG_REPLY_LIMIT = 65_536
_REREAD_S = 0.25  # how stale the day's total may be while replies stream


def default_state_dir() -> Path:
    return Path.home() / ".local" / "state" / "liteaicli"


def _default_clock() -> datetime:
    return datetime.now().astimezone()


def _build(config: UpstreamConfig) -> Upstream:
    if isinstance(config, CliUpstreamConfig):
        from lite_aicli.upstreams.cli import CliUpstream

        return CliUpstream(config)
    from lite_aicli.upstreams.http import HttpUpstream

    return HttpUpstream(config)


def _error_type(exc: BaseException) -> str:
    if isinstance(exc, AicliError):
        return exc.type
    if isinstance(exc, asyncio.CancelledError):
        return "cancelled"
    return type(exc).__name__


def _error_status(exc: BaseException) -> int:
    """The log status of a request that ended before any reply: 499 when the caller went away."""
    if isinstance(exc, AicliError):
        return exc.status
    return 499 if isinstance(exc, asyncio.CancelledError) else 500


def _total_tokens(obj: Any) -> int | None:
    """`usage.total_tokens` when it is an int >= 0, else None."""
    if not isinstance(obj, dict):
        return None
    usage = obj.get("usage")
    if not isinstance(usage, dict):
        return None
    total = usage.get("total_tokens")
    if type(total) is not int or total < 0:
        return None
    return total


def _utf8_len(value: Any) -> int:
    return len(value.encode("utf-8", "surrogatepass")) if isinstance(value, str) else 0


def _content_bytes(obj: dict[str, Any]) -> int:
    """UTF-8 bytes of the text a chat.completion.chunk carries (content, reasoning, tool calls)."""
    choices = obj.get("choices")
    if not isinstance(choices, list):
        return 0
    n = 0
    for choice in choices:
        delta = choice.get("delta") if isinstance(choice, dict) else None
        if not isinstance(delta, dict):
            continue
        n += _utf8_len(delta.get("content")) + _utf8_len(delta.get("reasoning_content"))
        calls = delta.get("tool_calls")
        for call in calls if isinstance(calls, list) else ():
            function = call.get("function") if isinstance(call, dict) else None
            if isinstance(function, dict):
                n += _utf8_len(function.get("name")) + _utf8_len(function.get("arguments"))
    return n


class _ReplyScan:
    """Measures a reply and finds its reported usage as its bytes pass.

    An SSE reply is scanned line by line (only the incomplete last line is held, at most
    `_LINE_LIMIT` bytes). A `data:` line that is a JSON object counts the text it carries; any other
    line, one that does not parse and one longer than the buffer count all their raw bytes, as does
    the incomplete line until it ends. The last `data:` object carrying a valid `usage` wins.
    Any other reply is a JSON body: it counts its wire bytes and is held whole (bounded by
    `max_reply_bytes`) to be parsed at the end.
    """

    def __init__(self, sse: bool) -> None:
        self._sse = sse
        self._pending = bytearray()
        self._skipping = False
        self._counted = 0
        self._sse_total: int | None = None

    def counted(self) -> int:
        """Bytes the running estimate counts so far."""
        return self._counted + len(self._pending)

    def feed(self, chunk: bytes) -> None:
        if not self._sse:
            self._pending += chunk
            return
        start = 0
        while True:
            end = chunk.find(b"\n", start)
            if end < 0:
                break
            piece = chunk[start:end]
            if self._skipping or len(self._pending) + len(piece) > _LINE_LIMIT:
                self._counted += len(self._pending) + len(piece)
            else:
                self._pending += piece
                self._counted += self._line(bytes(self._pending))
            self._pending.clear()
            self._skipping = False
            start = end + 1
        rest = chunk[start:]
        if self._skipping:
            self._counted += len(rest)
        elif len(self._pending) + len(rest) > _LINE_LIMIT:
            self._counted += len(self._pending) + len(rest)
            self._pending.clear()
            self._skipping = True
        else:
            self._pending += rest

    def _line(self, line: bytes) -> int:
        """Reads one complete line; returns the bytes it adds to the estimate."""
        line = line.rstrip(b"\r")
        if line.startswith(b"data:"):
            try:
                obj = json.loads(line[5:])
            except (ValueError, RecursionError):
                obj = None
            if isinstance(obj, dict):
                total = _total_tokens(obj)
                if total is not None:
                    self._sse_total = total
                return _content_bytes(obj)
        return len(line)

    def total(self) -> int | None:
        if self._sse:
            return self._sse_total
        try:
            return _total_tokens(json.loads(bytes(self._pending)))
        except (ValueError, RecursionError):
            return None


class _Flight:
    """One accepted request: its running estimate, its slot and its single end."""

    def __init__(
        self, upstream: str, model: str, body: bytes, start: datetime, trust_usage: bool
    ) -> None:
        self.upstream = upstream
        self.trust_usage = trust_usage
        self.model = model
        self.body = body
        self.start = start
        self.estimate = estimate_tokens(len(body))
        self.status = 0
        self.done = False


class Upstreams:
    """Routes a chat-completions request to one upstream and holds it to the user's limits."""

    def __init__(
        self,
        config: Config,
        *,
        state_dir: Path | None = None,
        clock: Callable[[], datetime] | None = None,
        build: Callable[[UpstreamConfig], Upstream] | None = None,
        monotonic: Callable[[], float] | None = None,
    ) -> None:
        self._config = config
        self._limits = config.limits
        self._state_dir = state_dir if state_dir is not None else default_state_dir()
        self._clock = clock if clock is not None else _default_clock
        self._usage = UsageStore(self._state_dir, self._clock)
        self._log = UsageLog(self._state_dir, log_bodies=config.log_bodies)
        make = build if build is not None else _build
        self._upstreams = tuple(make(c) for c in config.upstreams)
        self._by_name = {u.name: u for u in self._upstreams}
        self._by_model = {m: u for u in self._upstreams for m in u.models}
        self._active = {u.name: 0 for u in self._upstreams}
        self._flights: set[_Flight] = set()
        self._mono = monotonic if monotonic is not None else time.monotonic
        # The day's total as last read, and the tokens this process had added by then: what it
        # adds afterwards is counted at once, another process's within `_REREAD_S`.
        self._day_read: tuple[float, int, int] | None = None  # (when, tokens, added)
        self._added = 0

    @property
    def upstreams(self) -> tuple[Upstream, ...]:
        return self._upstreams

    def models(self) -> list[dict[str, Any]]:
        return [
            {"id": m, "object": "model", "owned_by": u.name}
            for u in self._upstreams
            for m in u.models
        ]

    def _unavailable(self, exc: OSError) -> UsageUnavailable:
        _log.warning(
            "usage could not be recorded in the state directory %s (%s)",
            self._state_dir,
            type(exc).__name__,
        )
        return UsageUnavailable("usage could not be recorded")

    def _read_day(self) -> DayUsage:
        try:
            today = self._usage.today()
        except OSError as exc:
            raise self._unavailable(exc) from exc
        self._day_read = (self._mono(), today.tokens, self._added)
        return today

    def _day_tokens(self) -> int:
        read = self._day_read
        if read is None or self._mono() - read[0] >= _REREAD_S:
            self._read_day()
            read = self._day_read
            assert read is not None
        return read[1] + self._added - read[2]

    def _choose(self, parsed: Mapping[str, Any], name: str | None) -> Upstream:
        model = parsed["model"]
        if name is not None:
            up = self._by_name.get(name)
            if up is None:
                raise BadRequest(f"the {UPSTREAM_HEADER} header names no configured upstream")
            if model not in up.models:
                raise ModelNotAllowed(
                    f"the requested model is not in upstream {up.name!r}'s model list"
                )
            return up
        found = self._by_model.get(model)
        if found is None:
            raise ModelNotAllowed("no configured upstream lists the requested model")
        return found

    @staticmethod
    def _check_features(up: Upstream, parsed: Mapping[str, Any]) -> None:
        response_format = parsed.get("response_format")
        wanted = [
            ("tools", bool(parsed.get("tools"))),
            (
                "structured",
                isinstance(response_format, Mapping)
                and response_format.get("type") in ("json_schema", "json_object"),
            ),
            ("stream", parsed.get("stream") is True),
        ]
        for feature, asked in wanted:
            if asked and feature not in up.features:
                raise UnsupportedFeature(f"upstream {up.name!r} does not support `{feature}`")

    def _check_caps(self, body: bytes) -> None:
        limits = self._limits
        if limits.daily_requests is None and limits.daily_tokens is None:
            return
        today = self._read_day()
        if limits.daily_requests is not None and today.requests >= limits.daily_requests:
            raise OverLimit("the daily request limit is reached")
        if limits.daily_tokens is not None:
            own = estimate_tokens(len(body))
            if today.tokens + self._in_flight() + own >= limits.daily_tokens:
                raise OverLimit("the daily token limit is reached")

    def _count_request(self) -> None:
        """Count the request; with a request cap, checked and added under the store's lock."""
        limit = self._limits.daily_requests
        try:
            if limit is None:
                self._usage.add(requests=1)
                return
            counted = self._usage.add_if_below(requests=1, limit=limit)
        except OSError as exc:
            raise self._unavailable(exc) from exc
        if counted is None:
            raise OverLimit("the daily request limit is reached")

    def _in_flight(self) -> int:
        return sum(f.estimate for f in self._flights)

    async def open(self, body: bytes, *, upstream: str | None = None) -> UpstreamReply:
        """Check `body` against the configuration and limits, then open it on one upstream.

        The returned reply holds a concurrency slot until it ends: the caller must consume its
        `chunks` to the end or `aclose()` it (in a `finally`), or the slot is never given back.
        """
        try:
            parsed = json.loads(body)
        except (ValueError, RecursionError):
            raise BadRequest("the request body is not valid JSON") from None
        if not isinstance(parsed, dict):
            raise BadRequest("the request body must be a JSON object")
        model = parsed.get("model")
        if not isinstance(model, str) or not model:
            raise BadRequest("the request field `model` must be a non-empty string")
        up = self._choose(parsed, upstream)
        self._check_features(up, parsed)
        self._check_caps(body)
        # From the busy check to taking the slot nothing awaits, so no other task interleaves.
        if self._active[up.name] >= up.max_concurrency:
            raise Busy(f"upstream {up.name!r} is busy")
        self._active[up.name] += 1
        flight = _Flight(up.name, model, body, self._clock(), up.trust_reported_usage)
        self._flights.add(flight)
        try:
            self._count_request()
        except BaseException:
            self._release(flight)
            raise
        try:
            inner = await up.open(body, parsed)
        except BaseException as exc:
            flight.status = _error_status(exc)
            self._finish(flight, None, _error_type(exc), b"")
            raise
        flight.status = inner.status
        return _Wrapped(self, flight, inner).reply()

    def _release(self, flight: _Flight) -> None:
        self._flights.discard(flight)
        self._active[flight.upstream] -= 1

    def _finish(
        self, flight: _Flight, reported: int | None, error: str | None, reply_text: bytes
    ) -> None:
        """Release the slot, add the tokens, write one log line. Runs once; never raises."""
        if flight.done:
            return
        flight.done = True
        self._release(flight)
        if reported == 0 and not flight.trust_usage:
            reported = None  # an upstream that reports nothing as zero
        tokens = reported if reported is not None else flight.estimate
        self._added += tokens
        try:
            self._usage.add(tokens=tokens)
        except (OSError, ValueError) as exc:
            _log.warning(
                "could not add %d tokens to the usage file in %s (%s)",
                tokens,
                self._state_dir,
                type(exc).__name__,
            )
        end = self._clock()
        log_bodies = self._config.log_bodies
        entry = LogEntry(
            time=flight.start.isoformat(timespec="seconds"),
            upstream=flight.upstream,
            model=flight.model,
            status=flight.status,
            duration_s=round(max(0.0, (end - flight.start).total_seconds()), 3),
            tokens=tokens,
            tokens_estimated=reported is None,
            error=error,
            request=flight.body.decode("utf-8", "replace") if log_bodies else None,
            reply=reply_text.decode("utf-8", "replace") if log_bodies else None,
        )
        try:
            self._log.write(entry)
        except OSError as exc:
            _log.warning("could not write the request log in %s (%s)", self._state_dir, exc.errno)

    def _tokens_reached(self) -> bool:
        cap = self._limits.daily_tokens
        return cap is not None and self._day_tokens() + self._in_flight() >= cap

    async def aclose(self) -> None:
        errors: list[Exception] = []
        for up in self._upstreams:
            try:
                await up.aclose()
            except Exception as exc:
                errors.append(exc)
        if errors:
            raise errors[0]


class _Wrapped:
    """The caller's view of an upstream reply, with the cut-offs and the single end applied."""

    def __init__(self, layer: Upstreams, flight: _Flight, inner: UpstreamReply) -> None:
        self._layer = layer
        self._flight = flight
        self._inner = inner
        content_type = inner.headers.get("content-type", "").lower()
        self._scan = _ReplyScan(sse=content_type.startswith("text/event-stream"))
        self._bytes = len(flight.body)
        self._reply_bytes = 0
        self._log_reply = bytearray()
        self._inner_closed = False
        self._gen = self._chunks()

    def reply(self) -> UpstreamReply:
        return UpstreamReply(self._inner.status, dict(self._inner.headers), self._gen, self._close)

    async def _close_inner(self) -> None:
        if self._inner_closed:
            return
        self._inner_closed = True
        try:
            close = getattr(self._inner.chunks, "aclose", None)
            if close is not None:
                await close()
        except Exception as exc:
            _log.warning("closing an upstream's chunks failed (%s)", type(exc).__name__)
        finally:
            try:
                await self._inner.aclose()
            except Exception as exc:
                _log.warning("closing an upstream reply failed (%s)", type(exc).__name__)

    def _end(self, error: str | None) -> None:
        reported = self._scan.total() if self._flight.status < 400 else None
        self._layer._finish(self._flight, reported, error, bytes(self._log_reply))

    def _take(self, chunk: bytes) -> None:
        self._reply_bytes += len(chunk)
        self._scan.feed(chunk)
        self._flight.estimate = estimate_tokens(self._bytes + self._scan.counted())
        if self._layer._config.log_bodies and len(self._log_reply) < _LOG_REPLY_LIMIT:
            self._log_reply += chunk[: _LOG_REPLY_LIMIT - len(self._log_reply)]
        if self._reply_bytes > self._layer._limits.max_reply_bytes:
            raise OverLimit("the reply exceeds max_reply_bytes")
        if self._layer._tokens_reached():
            raise OverLimit("the daily token limit is reached")

    async def _chunks(self) -> AsyncGenerator[bytes, None]:
        error: str | None = None
        try:
            async for chunk in self._inner.chunks:
                self._take(chunk)
                yield chunk
        except GeneratorExit:
            error = "closed"
            raise
        except BaseException as exc:
            error = _error_type(exc)
            raise
        finally:
            try:
                await self._close_inner()
            finally:
                self._end(error)

    async def _close(self) -> None:
        try:
            await self._gen.aclose()  # runs `_chunks`' finally when it was started
        finally:
            try:
                await self._close_inner()
            finally:
                self._end("closed")
