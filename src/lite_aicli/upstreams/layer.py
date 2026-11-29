"""The upstream layer (design §5.5): the one place the model list, features, concurrency, daily
caps and the local log are applied, whichever entrance a request came through.

In-flight estimates live in this process only. A second process on the same state dir (another
`serve`, later a connector) is counted through the store's daily total, which every check re-reads,
but not through its requests still in flight.
"""

from __future__ import annotations

import asyncio
import json
import logging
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
from lite_aicli.upstreams.usage import UsageStore, estimate_tokens

_log = logging.getLogger(__name__)

UpstreamConfig = CliUpstreamConfig | HttpUpstreamConfig

UPSTREAM_HEADER = "X-LiteAICLI-Upstream"
_LINE_LIMIT = 65_536  # an SSE line longer than this is skipped, never buffered
_LOG_REPLY_LIMIT = 65_536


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


class _UsageScan:
    """Finds reported usage in a reply as its bytes pass.

    An SSE reply is scanned line by line (only the incomplete last line is held, at most
    `_LINE_LIMIT` bytes); the last `data:` object carrying a valid `usage` wins. Any other reply is
    a JSON body, held whole (it is bounded by `max_reply_bytes`) and parsed at the end.
    """

    def __init__(self, sse: bool) -> None:
        self._sse = sse
        self._pending = bytearray()
        self._skipping = False
        self._sse_total: int | None = None

    def feed(self, chunk: bytes) -> None:
        if not self._sse:
            self._pending += chunk
            return
        start = 0
        while True:
            end = chunk.find(b"\n", start)
            if end < 0:
                break
            if not self._skipping and len(self._pending) + (end - start) <= _LINE_LIMIT:
                self._pending += chunk[start:end]
                self._line(bytes(self._pending))
            self._pending.clear()
            self._skipping = False
            start = end + 1
        rest = chunk[start:]
        if self._skipping:
            return
        if len(self._pending) + len(rest) > _LINE_LIMIT:
            self._pending.clear()
            self._skipping = True
        else:
            self._pending += rest

    def _line(self, line: bytes) -> None:
        if not line.startswith(b"data:") or b'"usage"' not in line:
            return
        payload = line[5:].strip()
        if not payload.startswith(b"{"):
            return
        try:
            total = _total_tokens(json.loads(payload))
        except (ValueError, RecursionError):
            return
        if total is not None:
            self._sse_total = total

    def total(self) -> int | None:
        if self._sse:
            return self._sse_total
        try:
            return _total_tokens(json.loads(bytes(self._pending)))
        except (ValueError, RecursionError):
            return None


class _Flight:
    """One accepted request: its running estimate, its slot and its single end."""

    def __init__(self, upstream: str, model: str, body: bytes, start: datetime) -> None:
        self.upstream = upstream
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
        return UsageUnavailable(
            f"usage cannot be counted in the state directory {self._state_dir} "
            f"({type(exc).__name__})"
        )

    def _day_tokens(self) -> int:
        try:
            return self._usage.today().tokens
        except OSError as exc:
            raise self._unavailable(exc) from exc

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

    def _check_caps(self) -> None:
        limits = self._limits
        if limits.daily_requests is None and limits.daily_tokens is None:
            return
        try:
            today = self._usage.today()
        except OSError as exc:
            raise self._unavailable(exc) from exc
        if limits.daily_requests is not None and today.requests >= limits.daily_requests:
            raise OverLimit("the daily request limit is reached")
        if limits.daily_tokens is not None:
            if today.tokens + self._in_flight() >= limits.daily_tokens:
                raise OverLimit("the daily token limit is reached")

    def _in_flight(self) -> int:
        return sum(f.estimate for f in self._flights)

    async def open(self, body: bytes, *, upstream: str | None = None) -> UpstreamReply:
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
        self._check_caps()
        # From the busy check to taking the slot nothing awaits, so no other task interleaves.
        if self._active[up.name] >= up.max_concurrency:
            raise Busy(f"upstream {up.name!r} is busy")
        self._active[up.name] += 1
        flight = _Flight(up.name, model, body, self._clock())
        self._flights.add(flight)
        try:
            self._usage.add(requests=1)
        except OSError as exc:
            self._release(flight)
            raise self._unavailable(exc) from exc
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
        tokens = reported if reported is not None else flight.estimate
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
        self._scan = _UsageScan(sse=content_type.startswith("text/event-stream"))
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
        self._flight.estimate = estimate_tokens(self._bytes + self._reply_bytes)
        self._scan.feed(chunk)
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
