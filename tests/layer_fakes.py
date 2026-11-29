"""Scripted fake upstreams, clock and a layer environment shared by the layer and Local tests."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Mapping
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from lite_aicli.upstreams import Upstreams
from lite_aicli.upstreams.base import Upstream, UpstreamReply
from lite_aicli.upstreams.config import FEATURES, Config, parse
from lite_aicli.upstreams.layer import UpstreamConfig
from lite_aicli.upstreams.usage import UsageStore

TZ = timezone(timedelta(hours=10))
END = object()


def at(day: int, hour: int = 12, minute: int = 0, second: int = 0) -> datetime:
    return datetime(2026, 11, day, hour, minute, second, tzinfo=TZ)


class Clock:
    def __init__(self, now: datetime) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now


class Mono:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class Feed:
    """One scripted reply: chunks (or exceptions) are pushed; END ends it."""

    def __init__(
        self,
        *items: object,
        status: int = 200,
        headers: dict[str, str] | None = None,
        end: bool = True,
    ) -> None:
        self.status = status
        self.headers = headers if headers is not None else {"content-type": "application/json"}
        self.queue: asyncio.Queue[object] = asyncio.Queue()
        for item in items:
            self.queue.put_nowait(item)
        if end:
            self.queue.put_nowait(END)
        self.closed = 0

    def push(self, *items: object) -> None:
        for item in items:
            self.queue.put_nowait(item)

    async def chunks(self) -> AsyncIterator[bytes]:
        while True:
            item = await self.queue.get()
            if item is END:
                return
            if isinstance(item, BaseException):
                raise item
            assert isinstance(item, bytes)
            yield item

    async def close(self) -> None:
        self.closed += 1


class GatedFeed(Feed):
    """A reply whose close waits for `gate`; `closing` is set once the close has begun."""

    def __init__(self, *items: object, end: bool = True, status: int = 200) -> None:
        super().__init__(*items, end=end, status=status)
        self.gate = asyncio.Event()
        self.closing = asyncio.Event()

    async def close(self) -> None:
        self.closing.set()
        await self.gate.wait()
        self.closed += 1


class FakeUpstream:
    def __init__(
        self, name: str, models: tuple[str, ...], features: frozenset[str], max_concurrency: int
    ) -> None:
        self.name = name
        self.models = models
        self.features = features
        self.max_concurrency = max_concurrency
        self.feeds: list[Feed] = []
        self.calls: list[tuple[bytes, dict[str, Any]]] = []
        self.open_raises: BaseException | None = None
        self.closed = False
        self.trust_reported_usage = True

    async def open(self, body: bytes, parsed: Mapping[str, Any]) -> UpstreamReply:
        self.calls.append((body, dict(parsed)))
        if self.open_raises is not None:
            raise self.open_raises
        feed = self.feeds.pop(0) if self.feeds else Feed(b'{"ok":true}')
        return UpstreamReply(feed.status, feed.headers, feed.chunks(), feed.close)

    async def aclose(self) -> None:
        self.closed = True


def config(
    *,
    limits: dict[str, int] | None = None,
    a_concurrency: int = 2,
    log_bodies: bool = False,
) -> Config:
    return parse(
        {
            "upstreams": {
                "a": {
                    "kind": "http",
                    "base_url": "http://127.0.0.1:1",
                    "models": ["m1", "m2"],
                    "max_concurrency": a_concurrency,
                },
                "b": {"kind": "http", "base_url": "http://127.0.0.1:2", "models": ["m3"]},
            },
            "limits": limits or {},
            "log_bodies": log_bodies,
        }
    )


class Env:
    def __init__(
        self,
        tmp_path: Path,
        cfg: Config | None = None,
        *,
        features: frozenset[str] = FEATURES,
        b_features: frozenset[str] = frozenset(),
        now: datetime | None = None,
    ) -> None:
        self.state = tmp_path / "state"
        self.clock = Clock(now or at(29))
        self.mono = Mono()
        self.fakes: dict[str, FakeUpstream] = {}

        def build(c: UpstreamConfig) -> Upstream:
            feats = features if c.name == "a" else b_features
            fake = FakeUpstream(c.name, c.models, feats, c.max_concurrency)
            self.fakes[c.name] = fake
            return fake

        self.layer = Upstreams(
            cfg or config(),
            state_dir=self.state,
            clock=self.clock,
            build=build,
            monotonic=self.mono,
        )
        self.store = UsageStore(self.state, self.clock)

    @property
    def a(self) -> FakeUpstream:
        return self.fakes["a"]

    @property
    def b(self) -> FakeUpstream:
        return self.fakes["b"]

    def calls(self) -> int:
        return len(self.a.calls) + len(self.b.calls)


def body(**fields: Any) -> bytes:
    data: dict[str, Any] = {"model": "m1", "messages": [{"role": "user", "content": "hi"}]}
    data.update(fields)
    return json.dumps(data).encode()


async def drain(reply: UpstreamReply) -> list[bytes]:
    try:
        return [c async for c in reply.chunks]
    finally:
        await reply.aclose()


SSE = {"content-type": "text/event-stream"}
