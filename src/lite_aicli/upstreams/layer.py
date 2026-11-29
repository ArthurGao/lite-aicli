"""The upstream layer (design §5.5): the one place the model list, features, concurrency, daily
caps and the local log are applied, whichever entrance a request came through.

With a daily token cap, every request holds a reservation in the usage file (one key each, shared
by every process on the state dir): its body's estimate is reserved at arrival under the store's
lock (refused when the day's tokens plus every live reservation would reach the cap), its running
estimate is written back at most every 250 ms while it streams, and its final count replaces the
reservation in one write at its end. Between writes this process counts its own flights from
memory and other processes' from the last read. The daily request cap is checked and counted
under the store's lock too, so both caps hold across processes.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections.abc import AsyncGenerator, Callable, Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

from lite_aicli.upstreams.base import Upstream, UpstreamReply, close_within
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
from lite_aicli.upstreams.sse import DATA, LINE_LIMIT, LineSplitter
from lite_aicli.upstreams.usage import DayUsage, UsageStore, estimate_tokens

_log = logging.getLogger(__name__)

UpstreamConfig = CliUpstreamConfig | HttpUpstreamConfig

UPSTREAM_HEADER = "X-LiteAICLI-Upstream"
_LOG_REPLY_LIMIT = 65_536
_REREAD_S = 0.25  # how stale the day's total and the reservations may be while replies stream
_TTL_MARGIN_S = 60.0  # a reservation outlives its upstream's timeout by this much
CLOSE_GRACE_S = 10.0  # how long a reply's cleanup may take before it is abandoned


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


# Keys the layer or an upstream reads, at the top level and inside two of its objects: a key equal
# to one of these after casefold() but not exactly it would mean different things to different
# JSON readers, so it is refused, as is a repeated key in those objects.
_READ_KEYS = ("model", "tools", "stream", "stream_options", "response_format", "messages")
_NESTED_READ_KEYS = {"response_format": ("type",), "stream_options": ("include_usage",)}


def _ambiguous(pairs: list[tuple[str, Any]], read: tuple[str, ...]) -> str | None:
    """Why these keys are ambiguous ("repeats" or the read key a variant shadows), or None."""
    if len({k for k, _ in pairs}) != len(pairs):
        return "repeats"
    folded = {k.casefold(): k for k in read}
    for key, _ in pairs:
        name = folded.get(key.casefold())
        if name is not None and key != name:
            return name
    return None


def _parse_body(body: bytes) -> dict[str, Any]:
    """The request as a JSON object whose read keys are unique and unambiguous."""
    pairs_of: dict[int, list[tuple[str, Any]]] = {}  # id of each parsed object -> its pairs

    def pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj = dict(pairs)
        pairs_of[id(obj)] = pairs  # the objects looked up stay alive, so their ids stay theirs
        return obj

    try:
        parsed = json.loads(body, object_pairs_hook=pairs_hook)
    except (ValueError, RecursionError):
        raise BadRequest("the request body is not valid JSON") from None
    if not isinstance(parsed, dict):
        raise BadRequest("the request body must be a JSON object")
    problem = _ambiguous(pairs_of[id(parsed)], _READ_KEYS)
    if problem == "repeats":
        raise BadRequest("the request body repeats a top-level key")
    if problem is not None:
        raise BadRequest(
            f"the request body has a top-level key that differs from `{problem}` only in case"
        )
    for field, read in _NESTED_READ_KEYS.items():
        value = parsed.get(field)
        if not isinstance(value, dict):
            continue
        problem = _ambiguous(pairs_of[id(value)], read)
        if problem == "repeats":
            raise BadRequest(f"the request field `{field}` repeats a key")
        if problem is not None:
            raise BadRequest(
                f"the request field `{field}` has a key that differs from `{problem}` only in case"
            )
    return parsed


# Values under these keys are framing, at any depth; every other string is text that cost tokens.
_FRAMING_KEYS = frozenset(
    {"id", "object", "model", "role", "finish_reason", "type", "system_fingerprint", "index"}
)


def _content_bytes(obj: dict[str, Any]) -> int:
    """UTF-8 bytes of every string value in a parsed SSE event, except under framing keys.

    Keys never count, nor do numbers, booleans or null. Walked with an explicit stack, so a
    deeply nested event cannot exhaust the recursion limit.
    """
    n = 0
    stack: list[Any] = [obj]
    while stack:
        value = stack.pop()
        if isinstance(value, str):
            n += len(value.encode("utf-8", "surrogatepass"))
        elif isinstance(value, dict):
            stack.extend(v for k, v in value.items() if k not in _FRAMING_KEYS)
        elif isinstance(value, list):
            stack.extend(value)
    return n


class _ReplyScan:
    """Measures a reply and finds its reported usage as its bytes pass.

    An SSE reply is scanned line by line (lines end in LF, CRLF or CR; only the incomplete last
    line is held, at most `LINE_LIMIT` bytes). A `data:` line that is a JSON object counts its
    string values outside the framing keys; any other line, one that does not parse and one
    longer than the buffer count all their raw bytes, as does the incomplete line until it ends.
    The last `data:` object carrying a valid `usage` wins. Any other reply is a JSON body: it
    counts its wire bytes and is held whole (bounded by `max_reply_bytes`) to be parsed at the end.
    """

    def __init__(self, sse: bool) -> None:
        self._sse = sse
        self._lines = LineSplitter(LINE_LIMIT)
        self._body = bytearray()  # a JSON body, held whole
        self._counted = 0
        self._sse_total: int | None = None

    def counted(self) -> int:
        """Bytes the running estimate counts so far."""
        if not self._sse:
            return len(self._body)
        return self._counted + self._lines.overflow + self._lines.pending

    def feed(self, chunk: bytes) -> None:
        if not self._sse:
            self._body += chunk
            return
        for line in self._lines.feed(chunk):
            self._counted += self._line(line)

    def _line(self, line: bytes) -> int:
        """Reads one complete line; returns the bytes it adds to the estimate."""
        if line.startswith(DATA):
            try:
                obj = json.loads(line[len(DATA) :])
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
            return _total_tokens(json.loads(bytes(self._body)))
        except (ValueError, RecursionError):
            return None


class _Flight:
    """One accepted request: its running estimate, its slot and its single end."""

    def __init__(
        self,
        upstream: str,
        model: str,
        body: bytes,
        start: datetime,
        trust_usage: bool,
        ttl_s: float,
    ) -> None:
        self.key = uuid.uuid4().hex
        self.reserved = False  # a reservation for `key` is in the usage file
        self.written = 0.0  # monotonic time of its last write there
        self.ttl_s = ttl_s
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
        self._ttl = {c.name: c.timeout_s + _TTL_MARGIN_S for c in config.upstreams}
        self._flights: set[_Flight] = set()
        self._mono = monotonic if monotonic is not None else time.monotonic
        # As last read with a reservation write: (when, the day's tokens, the reservations of
        # other processes, the tokens this process had added by then). What this process adds
        # afterwards is counted at once, another process's within `_REREAD_S`.
        self._snap: tuple[float, int, int, int] | None = None
        self._added = 0

    @property
    def config(self) -> Config:
        return self._config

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
            return self._usage.today()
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

    def _check_requests(self) -> None:
        limit = self._limits.daily_requests
        if limit is not None and self._read_day().requests >= limit:
            raise OverLimit("the daily request limit is reached")

    def _reserve(self, flight: _Flight) -> None:
        """With a token cap, reserve the body's estimate under the store's lock, or refuse."""
        cap = self._limits.daily_tokens
        if cap is None:
            return
        try:
            granted = self._usage.reserve(
                key=flight.key, tokens=flight.estimate, limit=cap, ttl_s=flight.ttl_s
            )
        except OSError as exc:
            raise self._unavailable(exc) from exc
        if not granted:
            raise OverLimit("the daily token limit is reached")
        flight.reserved = True
        flight.written = self._mono()

    def _unreserve(self, flight: _Flight) -> None:
        """Give back the reservation of a request that never ran; never raises."""
        if not flight.reserved:
            return
        flight.reserved = False
        try:
            self._usage.release(flight.key, add_tokens=0)
        except OSError as exc:
            _log.warning(
                "could not release a token reservation in %s (%s); it expires by itself",
                self._state_dir,
                type(exc).__name__,
            )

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
        parsed = _parse_body(body)
        model = parsed.get("model")
        if not isinstance(model, str) or not model:
            raise BadRequest("the request field `model` must be a non-empty string")
        up = self._choose(parsed, upstream)
        self._check_features(up, parsed)
        self._check_requests()
        flight = _Flight(
            up.name, model, body, self._clock(), up.trust_reported_usage, self._ttl[up.name]
        )
        # From the reservation to taking the slot nothing awaits, so no other task interleaves.
        self._reserve(flight)
        if self._active[up.name] >= up.max_concurrency:
            self._unreserve(flight)
            raise Busy(f"upstream {up.name!r} is busy")
        self._active[up.name] += 1
        self._flights.add(flight)
        try:
            self._count_request()
        except BaseException:
            self._release(flight)
            self._unreserve(flight)
            raise
        try:
            inner = await up.open(body, parsed)
        except BaseException as exc:
            if isinstance(exc, asyncio.CancelledError):
                # The caller left before a reply: a run may have started and its usage is
                # unknown (a buffered cli stream - tools or a schema - sends nothing before its
                # run ends, so leaving early always ends here), so the body counts twice.
                flight.estimate += estimate_tokens(len(body))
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
            if flight.reserved:
                flight.reserved = False
                self._usage.release(flight.key, add_tokens=tokens)
            else:
                self._usage.add(tokens=tokens)
        except Exception as exc:  # the single end never raises; the type only, never the text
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
        except Exception as exc:
            _log.warning(
                "could not write the request log in %s (%s)", self._state_dir, type(exc).__name__
            )

    def _tokens_reached(self, flight: _Flight) -> bool:
        """Whether the day's tokens, other processes' reservations and this process's flights
        reach the cap. Writes `flight`'s running estimate (and re-reads) at most every 250 ms."""
        cap = self._limits.daily_tokens
        if cap is None:
            return False
        now = self._mono()
        snap = self._snap
        if snap is None or now - snap[0] >= _REREAD_S or now - flight.written >= _REREAD_S:
            snap = self._sync(flight, now)
        _, day, others, added = snap
        return day + others + (self._added - added) + self._in_flight() >= cap

    def _sync(self, flight: _Flight, now: float) -> tuple[float, int, int, int]:
        try:
            read = self._usage.update_reservation(flight.key, flight.estimate, flight.ttl_s)
        except OSError as exc:
            raise self._unavailable(exc) from exc
        flight.reserved = True
        flight.written = now
        own = {f.key for f in self._flights}
        others = sum(t for k, t in read.reservations.items() if k not in own)
        self._snap = (now, read.tokens, others, self._added)
        return self._snap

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

        async def cleanup() -> None:
            try:
                close = getattr(self._inner.chunks, "aclose", None)
                if close is not None:
                    await close()
            except Exception as exc:
                _log.warning("closing an upstream's chunks failed (%s)", type(exc).__name__)
            finally:
                await self._inner.aclose()

        # Its own task: a cancelled caller (the usual mid-stream cancel) cannot cut an upstream's
        # cleanup short, and a hung one is abandoned after CLOSE_GRACE_S.
        await close_within(cleanup, CLOSE_GRACE_S, _log, "an upstream reply")

    def _usage_so_far(self) -> int:
        """What a trusted upstream says the run used so far (0 when it says nothing): the running
        amount, in the cut check and the reservation, is never below it - the same rule as the
        end of a run that did not finish."""
        if not self._flight.trust_usage or self._inner.usage is None:
            return 0
        own = self._inner.usage()
        total = own.total_tokens if own is not None else None
        return total if type(total) is int and total >= 0 else 0

    def _reported(self) -> int | None:
        """The reply's total tokens: the upstream's own count, else what the body reported.

        For a run that had not finished (closed early, cut, cancelled), None after raising the
        flight's estimate to what the run used so far, when that is more.
        """
        flight = self._flight
        if flight.status >= 400:
            return None
        own = self._inner.usage() if self._inner.usage is not None else None
        if own is not None:
            total = own.total_tokens
            known = total if type(total) is int and total >= 0 else None
            if not own.final:
                flight.estimate = max(flight.estimate, known or 0)
                return None
            if known is not None:
                return known
        return self._scan.total()

    def _end(self, error: str | None) -> None:
        reported = self._reported()
        self._layer._finish(self._flight, reported, error, bytes(self._log_reply))

    def _take(self, chunk: bytes) -> None:
        self._reply_bytes += len(chunk)
        self._scan.feed(chunk)
        self._flight.estimate = max(
            estimate_tokens(self._bytes + self._scan.counted()), self._usage_so_far()
        )
        if self._layer._config.log_bodies and len(self._log_reply) < _LOG_REPLY_LIMIT:
            self._log_reply += chunk[: _LOG_REPLY_LIMIT - len(self._log_reply)]
        if self._reply_bytes > self._layer._limits.max_reply_bytes:
            raise OverLimit("the reply exceeds max_reply_bytes")
        if self._layer._tokens_reached(self._flight):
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
