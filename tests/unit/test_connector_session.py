"""The connector's request handling (`Session`) over fake upstreams and a recording `send`."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from pathlib import Path

import pytest

import lite_aicli
from lite_aicli.connector import Session
from lite_aicli.protocol import (
    Cancel,
    Chunk,
    End,
    Error,
    Frame,
    Head,
    Hello,
    Ping,
    Pong,
    Request,
    Unknown,
    UpstreamInfo,
    encode,
    split_chunk,
)
from lite_aicli.upstreams import layer as layer_module
from lite_aicli.upstreams.config import parse
from lite_aicli.upstreams.errors import (
    AicliError,
    BadRequest,
    Busy,
    ModelNotAllowed,
    OverLimit,
    UnsupportedFeature,
    UpstreamLost,
    UpstreamUnreachable,
    UsageUnavailable,
)
from lite_aicli.upstreams.log import read_tail
from tests.layer_fakes import SSE, Env, Feed, GatedFeed, body, config, drain

pytestmark = pytest.mark.posix  # the hub and connector run on POSIX only (design §15)

PATH = "/v1/chat/completions"
JSON = (("content-type", "application/json"),)


class Recorder:
    """A `send` that checks every frame passes the codec and records it in order."""

    def __init__(self) -> None:
        self.frames: list[Frame] = []
        self._changed = asyncio.Event()

    async def __call__(self, frame: Frame) -> None:
        encode(frame)  # a frame the peer would refuse fails the test here
        self.frames.append(frame)
        self._changed.set()

    async def until(self, pred: Callable[[list[Frame]], bool], timeout: float = 2.0) -> None:
        async def wait() -> None:
            while not pred(self.frames):
                self._changed.clear()
                await self._changed.wait()

        await asyncio.wait_for(wait(), timeout)

    def of(self, rid: str) -> list[Frame]:
        return [f for f in self.frames if getattr(f, "id", None) == rid]

    async def ended(self, rid: str) -> None:
        await self.until(lambda fs: any(isinstance(f, End | Error) and f.id == rid for f in fs))


async def settle(cond: Callable[[], bool], timeout: float = 2.0) -> None:
    async def wait() -> None:
        while not cond():
            await asyncio.sleep(0)

    await asyncio.wait_for(wait(), timeout)


def request(
    rid: str = "r1",
    *,
    upstream: str | None = None,
    method: str = "POST",
    path: str = PATH,
    headers: tuple[tuple[str, str], ...] = (),
    data: bytes | None = None,
) -> Request:
    return Request(rid, upstream, method, path, headers, (data or body()).decode())


def message(code: str) -> str:
    return f"the connector could not serve the request ({code})"


@pytest.fixture
def env(tmp_path: Path) -> Env:
    return Env(tmp_path)


@pytest.fixture
def sent() -> Recorder:
    return Recorder()


# ---- hello --------------------------------------------------------------------------------------


def test_hello_describes_each_upstream_from_the_layer(tmp_path: Path) -> None:
    cfg = parse(
        {
            "upstreams": {
                "a": {"kind": "cli", "driver": "claude", "models": ["s", "o"]},
                "b": {
                    "kind": "http",
                    "base_url": "http://127.0.0.1:1",
                    "models": ["q"],
                    "max_concurrency": 3,
                },
            }
        }
    )
    env = Env(tmp_path, cfg, b_features=frozenset({"stream"}))
    session = Session(env.layer, Recorder())
    hello = session.hello()
    assert hello == Hello(
        connector=lite_aicli.__version__,
        upstreams=(
            UpstreamInfo("a", "cli", ("s", "o"), ("stream", "structured", "tools"), 2),
            UpstreamInfo("b", "http", ("q",), ("stream",), 3),
        ),
    )
    encode(hello)


# ---- replies ------------------------------------------------------------------------------------


async def test_a_json_reply_is_head_chunk_end_and_the_body_reaches_the_layer_unchanged(
    env: Env, sent: Recorder
) -> None:
    data = body(model="m1", temperature=0.5)
    session = Session(env.layer, sent)
    await session.handle(request("r1", data=data, headers=(("x-forward-me", "no"),)))
    await sent.ended("r1")
    assert sent.frames == [Head("r1", 200, JSON), Chunk("r1", '{"ok":true}'), End("r1")]
    assert [c[0] for c in env.a.calls] == [data]
    await session.aclose()


async def test_an_sse_reply_is_carried_chunk_by_chunk_with_only_allowed_headers(
    env: Env, sent: Recorder
) -> None:
    headers = {
        "content-type": "text/event-stream",
        "set-cookie": "a=b",
        "x-llmgw-route": "r",
        "content-length": "10",
        "retry-after": "3",
        "x-llmgw-bad": "a\nb",
        "x-liteaicli-ignored-params": "seed",
        "authorization": "Bearer x",
    }
    session = Session(env.layer, sent)
    env.a.feeds.append(Feed(b"data: 1\n\n", b"data: [DONE]\n\n", headers=headers))
    await session.handle(request("r1", upstream="a", data=body(stream=True)))
    await sent.ended("r1")
    assert sent.frames == [
        Head(
            "r1",
            200,
            (
                ("content-type", "text/event-stream"),
                ("x-llmgw-route", "r"),
                ("retry-after", "3"),
                ("x-liteaicli-ignored-params", "seed"),
            ),
        ),
        Chunk("r1", "data: 1\n\n"),
        Chunk("r1", "data: [DONE]\n\n"),
        End("r1"),
    ]
    await session.aclose()


async def test_an_upstream_http_error_is_a_plain_head(env: Env, sent: Recorder) -> None:
    env.a.feeds.append(Feed(b'{"error":{}}', status=429, headers={"retry-after": "5"}))
    session = Session(env.layer, sent)
    await session.handle(request())
    await sent.ended("r1")
    assert sent.frames == [
        Head("r1", 429, (("retry-after", "5"),)),
        Chunk("r1", '{"error":{}}'),
        End("r1"),
    ]
    await session.aclose()


async def test_a_large_chunk_is_split_into_protocol_sized_pieces(env: Env, sent: Recorder) -> None:
    text = "数据" * 50_000  # 300 000 bytes, three-byte code points across the cut points
    env.a.feeds.append(Feed(text.encode(), headers=dict(SSE)))
    session = Session(env.layer, sent)
    await session.handle(request(data=body(stream=True)))
    await sent.ended("r1")
    pieces = split_chunk(text)
    assert len(pieces) == 5
    assert sent.frames == [
        Head("r1", 200, (("content-type", "text/event-stream"),)),
        *[Chunk("r1", p) for p in pieces],
        End("r1"),
    ]
    await session.aclose()


async def test_a_code_point_split_across_upstream_chunks_is_carried_whole(
    env: Env, sent: Recorder
) -> None:
    raw = "你".encode()
    env.a.feeds.append(Feed(b"a" + raw[:2], raw[2:] + b"b"))
    session = Session(env.layer, sent)
    await session.handle(request())
    await sent.ended("r1")
    assert sent.frames == [Head("r1", 200, JSON), Chunk("r1", "a"), Chunk("r1", "你b"), End("r1")]
    await session.aclose()


@pytest.mark.parametrize(
    "items",
    [(b"ok", b"\xff\xfe"), (b"ok", b"\xe4\xbd")],  # invalid bytes; a code point cut off at the end
    ids=["invalid", "truncated"],
)
async def test_a_non_utf8_reply_after_the_head_is_unsupported_body_and_closed(
    env: Env, sent: Recorder, items: tuple[bytes, ...]
) -> None:
    feed = Feed(*items)
    env.a.feeds.append(feed)
    session = Session(env.layer, sent)
    await session.handle(request())
    await sent.ended("r1")
    assert sent.frames == [
        Head("r1", 200, JSON),
        Chunk("r1", "ok"),
        Error(
            "r1", "unsupported_body", 502, "liteaicli_unsupported_body", message("unsupported_body")
        ),
    ]
    assert feed.closed == 1
    await session.aclose()


async def test_an_upstream_status_the_protocol_cannot_carry_is_upstream_error(
    env: Env, sent: Recorder
) -> None:
    feed = Feed(b"x", status=99)
    env.a.feeds.append(feed)
    session = Session(env.layer, sent)
    await session.handle(request())
    await sent.ended("r1")
    assert sent.frames == [
        Error("r1", "upstream_error", 502, "liteaicli_upstream_error", message("upstream_error"))
    ]
    assert feed.closed == 1
    await session.aclose()


# ---- errors -------------------------------------------------------------------------------------

MAPPED: list[tuple[type[AicliError], str]] = [
    (BadRequest, "bad_request"),
    (ModelNotAllowed, "model_not_allowed"),
    (UnsupportedFeature, "unsupported_feature"),
    (Busy, "busy"),
    (OverLimit, "over_limit"),
    (UsageUnavailable, "usage_unavailable"),
    (UpstreamUnreachable, "upstream_unreachable"),
    (UpstreamLost, "upstream_lost"),
]


@pytest.mark.parametrize(("cls", "code"), MAPPED, ids=[c for _, c in MAPPED])
async def test_an_error_before_the_head_is_one_error_frame_with_its_status_and_type(
    env: Env, sent: Recorder, cls: type[AicliError], code: str
) -> None:
    env.a.open_raises = cls("secret upstream text")
    session = Session(env.layer, sent)
    await session.handle(request())
    await sent.ended("r1")
    assert sent.frames == [Error("r1", code, cls.status, cls.type, message(code))]
    await session.aclose()


@pytest.mark.parametrize(("cls", "code"), MAPPED, ids=[c for _, c in MAPPED])
async def test_an_error_after_the_head_cuts_the_reply_and_closes_it(
    env: Env, sent: Recorder, cls: type[AicliError], code: str
) -> None:
    feed = Feed(b"part", cls("secret upstream text"), end=False)
    env.a.feeds.append(feed)
    session = Session(env.layer, sent)
    await session.handle(request())
    await sent.ended("r1")
    assert sent.frames == [
        Head("r1", 200, JSON),
        Chunk("r1", "part"),
        Error("r1", code, cls.status, cls.type, message(code)),
    ]
    assert feed.closed == 1
    await session.aclose()


async def test_the_layer_own_refusals_reach_the_hub_mapped(env: Env, sent: Recorder) -> None:
    session = Session(env.layer, sent)
    await session.handle(request("r1", data=body(model="nope")))
    await session.handle(request("r2", upstream="b", data=body(model="m1")))
    await session.handle(request("r3", data=b"not json"))
    for rid in ("r1", "r2", "r3"):
        await sent.ended(rid)
    by_id = {f.id: f for f in sent.frames if isinstance(f, Error)}
    assert by_id["r1"] == Error(
        "r1", "model_not_allowed", 400, "liteaicli_model_not_allowed", message("model_not_allowed")
    )
    assert by_id["r2"].code == "model_not_allowed"
    assert by_id["r3"] == Error(
        "r3", "bad_request", 400, "invalid_request_error", message("bad_request")
    )
    assert env.calls() == 0
    await session.aclose()


async def test_an_unknown_upstream_name_is_upstream_unknown(env: Env, sent: Recorder) -> None:
    session = Session(env.layer, sent)
    await session.handle(request(upstream="zz"))
    await sent.ended("r1")
    assert sent.frames == [
        Error(
            "r1", "upstream_unknown", 400, "liteaicli_upstream_unknown", message("upstream_unknown")
        )
    ]
    assert env.calls() == 0
    await session.aclose()


async def test_an_unexpected_exception_is_upstream_error(env: Env, sent: Recorder) -> None:
    env.a.open_raises = RuntimeError("secret")
    session = Session(env.layer, sent)
    await session.handle(request())
    await sent.ended("r1")
    assert sent.frames == [
        Error("r1", "upstream_error", 502, "liteaicli_upstream_error", message("upstream_error"))
    ]
    await session.aclose()


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", PATH),
        ("POST", "/v1/models"),
        ("POST", PATH + "?x=1"),
        ("POST", PATH + "/"),
        ("POST", "/v1/chat/%63ompletions"),
        ("POST", "/v1/Chat/completions"),
    ],
)
async def test_a_method_or_path_outside_the_allowlist_is_not_allowed(
    env: Env, sent: Recorder, method: str, path: str
) -> None:
    session = Session(env.layer, sent)
    await session.handle(request(method=method, path=path))
    await sent.ended("r1")
    assert sent.frames == [
        Error("r1", "not_allowed", 403, "liteaicli_not_allowed", message("not_allowed"))
    ]
    assert env.calls() == 0
    await session.aclose()


async def test_the_allowlist_is_checked_before_the_body(env: Env, sent: Recorder) -> None:
    session = Session(env.layer, sent)
    await session.handle(request(path="/v1/embeddings", data=b"not json"))
    await sent.ended("r1")
    assert [f.code for f in sent.frames if isinstance(f, Error)] == ["not_allowed"]
    await session.aclose()


async def test_a_non_json_content_type_is_refused_as_bad_request(env: Env, sent: Recorder) -> None:
    session = Session(env.layer, sent)
    await session.handle(request("r1", headers=(("Content-Type", "text/plain"),)))
    await session.handle(request("r2", headers=(("content-type", "application/json; utf-8"),)))
    await sent.ended("r1")
    await sent.ended("r2")
    assert sent.of("r1") == [
        Error("r1", "bad_request", 400, "invalid_request_error", message("bad_request"))
    ]
    assert [type(f) for f in sent.of("r2")] == [Head, Chunk, End]
    assert len(env.a.calls) == 1
    await session.aclose()


async def test_a_duplicate_id_in_flight_is_a_protocol_error_and_ends_the_first(
    env: Env, sent: Recorder
) -> None:
    feed = Feed(b"one", end=False)
    env.a.feeds.append(feed)
    session = Session(env.layer, sent)
    await session.handle(request("r1"))
    await sent.until(lambda fs: len(fs) == 2)
    await session.handle(request("r1"))
    await sent.ended("r1")
    assert feed.closed == 1
    feed.push(b"late")
    await asyncio.sleep(0.01)
    assert sent.frames == [
        Head("r1", 200, JSON),
        Chunk("r1", "one"),
        Error("r1", "protocol", 400, "liteaicli_protocol", message("protocol")),
    ]
    assert len(env.a.calls) == 1
    await session.aclose()


async def test_an_id_may_be_reused_once_its_request_ended(env: Env, sent: Recorder) -> None:
    session = Session(env.layer, sent)
    await session.handle(request("r1"))
    await sent.ended("r1")
    await settle(lambda: session.in_flight == 0)
    await session.handle(request("r1"))
    await sent.until(lambda fs: sum(isinstance(f, End) for f in fs) == 2)
    assert [type(f) for f in sent.frames] == [Head, Chunk, End, Head, Chunk, End]
    await session.aclose()


# ---- cancel and close ---------------------------------------------------------------------------


async def test_cancel_mid_stream_closes_the_reply_frees_the_slot_and_logs_once(
    tmp_path: Path, sent: Recorder
) -> None:
    env = Env(tmp_path, config(a_concurrency=1))
    feed = Feed(b"first", end=False)
    env.a.feeds.append(feed)
    session = Session(env.layer, sent)
    await session.handle(request("r1"))
    await sent.until(lambda fs: len(fs) == 2)
    await session.handle(Cancel("r1"))
    await settle(lambda: session.in_flight == 0)
    assert feed.closed == 1
    feed.push(b"late")
    await asyncio.sleep(0.01)
    assert sent.frames == [Head("r1", 200, JSON), Chunk("r1", "first")]
    entries = read_tail(env.state, 10)
    assert [(e.upstream, e.error) for e in entries] == [("a", "cancelled")]
    # The one slot of upstream `a` is free again: a second request is served, not `busy`.
    await session.handle(request("r2"))
    await sent.ended("r2")
    assert [type(f) for f in sent.of("r2")] == [Head, Chunk, End]
    await session.aclose()


async def test_cancel_for_an_unknown_id_does_nothing(env: Env, sent: Recorder) -> None:
    session = Session(env.layer, sent)
    await session.handle(Cancel("nope"))
    await asyncio.sleep(0)
    assert sent.frames == []
    await session.aclose()


async def test_aclose_cancels_every_request_and_closes_every_reply(
    env: Env, sent: Recorder
) -> None:
    feeds = [Feed(b"a", end=False), Feed(b"b", end=False)]
    env.a.feeds.extend(feeds)
    session = Session(env.layer, sent)
    await session.handle(request("r1"))
    await session.handle(request("r2"))
    await sent.until(lambda fs: len(fs) == 4)
    await asyncio.wait_for(session.aclose(), 2.0)
    assert session.in_flight == 0
    assert [f.closed for f in feeds] == [1, 1]
    for feed in feeds:
        feed.push(b"late")
    await asyncio.sleep(0.01)
    assert len(sent.frames) == 4
    assert not any(isinstance(f, End | Error) for f in sent.frames)
    assert sorted(e.error or "" for e in read_tail(env.state, 10)) == ["cancelled", "cancelled"]


async def test_frames_that_are_not_requests_are_ignored_and_logged_by_type(
    env: Env, sent: Recorder, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG, logger="lite_aicli.connector")
    session = Session(env.layer, sent)
    await session.handle(Ping())
    await session.handle(Pong())
    await session.handle(Head("r9", 200, ()))
    await session.handle(End("r9"))
    await session.handle(Unknown("future", "r9"))
    await asyncio.sleep(0)
    assert sent.frames == []
    assert session.in_flight == 0
    ignored = [r.getMessage() for r in caplog.records if r.name.startswith("lite_aicli.connector")]
    assert ignored == [
        "ignored a frame of type Head from the hub",
        "ignored a frame of type End from the hub",
        "ignored a frame of type Unknown from the hub",
    ]
    await session.aclose()


# ---- bounds, slow closes, closed session --------------------------------------------------------


class BlockingSend(Recorder):
    """Records frames; a frame whose type is in `block` never returns until `release` is set."""

    def __init__(self, *block: type) -> None:
        super().__init__()
        self.block = block
        self.release = asyncio.Event()

    async def __call__(self, frame: Frame) -> None:
        await super().__call__(frame)
        if isinstance(frame, self.block):
            await self.release.wait()


async def test_handle_waits_at_the_task_cap_while_send_is_stuck(env: Env) -> None:
    send = BlockingSend(Error)
    session = Session(env.layer, send)
    cap = 2 + 2 + 8  # upstream a and b allow 2 each
    big = body(model="m1", note="x" * 100_000)
    for i in range(cap):
        await session.handle(request(f"r{i}", path="/v1/nope", data=big))
    await send.until(lambda fs: len(fs) == cap)
    assert session.in_flight == cap
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(session.handle(request("over", path="/v1/nope")), 0.05)
    assert session.in_flight == cap
    assert [f.id for f in send.frames if isinstance(f, Error)] == [f"r{i}" for i in range(cap)]
    # Once send moves again, the waiting request is taken.
    send.release.set()
    await asyncio.wait_for(session.handle(request("next")), 1.0)
    await send.ended("next")
    assert session.in_flight <= cap
    await session.aclose()


async def test_cancel_returns_at_once_and_aclose_waits_for_a_slow_close(env: Env) -> None:
    send = BlockingSend(Chunk)
    feed = GatedFeed(b"first", end=False)
    env.a.feeds.append(feed)
    session = Session(env.layer, send)
    await session.handle(request("r1"))
    await send.until(lambda fs: len(fs) == 2)  # head, then the chunk whose send never returns
    await asyncio.wait_for(session.handle(Cancel("r1")), 0.5)
    await asyncio.wait_for(feed.closing.wait(), 1.0)
    assert feed.closed == 0
    closer = asyncio.create_task(session.aclose())
    await asyncio.sleep(0.05)
    assert not closer.done()
    feed.gate.set()
    await asyncio.wait_for(closer, 1.0)
    assert feed.closed == 1
    assert session.in_flight == 0
    assert [type(f) for f in send.frames] == [Head, Chunk]


async def test_a_second_cancel_during_the_close_does_not_interrupt_it(env: Env) -> None:
    feed = GatedFeed(b"\xff")  # unsupported body: the close runs in the request's own cleanup
    env.a.feeds.append(feed)
    sent = Recorder()
    session = Session(env.layer, sent)
    await session.handle(request("r1"))
    await asyncio.wait_for(feed.closing.wait(), 1.0)
    # The hub reuses the id while the first request is still closing: that cancels it.
    await asyncio.wait_for(session.handle(request("r1")), 0.5)
    await sent.until(lambda fs: any(isinstance(f, Error) and f.code == "protocol" for f in fs))
    await asyncio.sleep(0.01)
    feed.gate.set()
    await asyncio.wait_for(session.aclose(), 1.0)
    assert feed.closed == 1
    assert [e.error for e in read_tail(env.state, 10)] == ["closed"]


async def test_after_aclose_every_frame_is_ignored(
    env: Env, sent: Recorder, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="lite_aicli.connector")
    session = Session(env.layer, sent)
    await session.aclose()
    await session.handle(request("r1"))
    await session.handle(Cancel("r1"))
    await asyncio.sleep(0.01)
    assert sent.frames == []
    assert session.in_flight == 0
    assert env.calls() == 0
    logged = [r.getMessage() for r in caplog.records if r.name.startswith("lite_aicli.connector")]
    assert logged == [
        "ignored a frame of type Request: the session is closed",
        "ignored a frame of type Cancel: the session is closed",
    ]


async def test_cancel_while_waiting_on_a_chunk_lets_the_upstream_close_finish(env: Env) -> None:
    feed = GatedFeed(b"first", end=False)
    env.a.feeds.append(feed)
    sent = Recorder()
    session = Session(env.layer, sent)
    await session.handle(request("r1"))
    await sent.until(lambda fs: len(fs) == 2)  # the task now waits on the next chunk
    await session.handle(Cancel("r1"))
    await asyncio.wait_for(feed.closing.wait(), 1.0)
    asyncio.get_running_loop().call_later(0.1, feed.gate.set)
    with pytest.raises(TimeoutError):  # the outer timeout cancels aclose and its tasks again
        await asyncio.wait_for(session.aclose(), 0.02)
    await settle(lambda: session.in_flight == 0)
    assert feed.closed == 1
    assert [type(f) for f in sent.frames] == [Head, Chunk]


@pytest.mark.layer_warnings  # the layer abandons the hung close with a warning
@pytest.mark.parametrize("where", ["mid_stream", "after_the_reply"])
async def test_a_hung_close_is_abandoned_after_the_grace_period(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    where: str,
) -> None:
    monkeypatch.setattr(layer_module, "CLOSE_GRACE_S", 0.1)
    env = Env(tmp_path, config(a_concurrency=1))
    sent = Recorder()
    session = Session(env.layer, sent, close_grace_s=0.1)
    if where == "mid_stream":
        feed = GatedFeed(b"first", end=False)  # the gate never opens
        env.a.feeds.append(feed)
        await session.handle(request("r1"))
        await sent.until(lambda fs: len(fs) == 2)
        await session.handle(Cancel("r1"))
    else:
        feed = GatedFeed(b"\xff")  # unsupported body: the close runs in the task's cleanup
        env.a.feeds.append(feed)
        await session.handle(request("r1"))
    await asyncio.wait_for(feed.closing.wait(), 1.0)
    loop = asyncio.get_running_loop()
    started = loop.time()
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(session.aclose(), 0.02)
    await asyncio.wait_for(session.aclose(), 1.0)
    assert loop.time() - started < 0.6
    assert session.in_flight == 0
    assert feed.closed == 0
    await drain(await env.layer.open(body()))  # the layer's one slot is free again
    warned = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert "closing an upstream reply took over 0.1 s; it was abandoned" in warned


async def test_a_request_waiting_at_the_cap_is_logged_when_the_session_closes(
    env: Env, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="lite_aicli.connector")
    send = BlockingSend(Error)
    session = Session(env.layer, send)
    for i in range(12):
        await session.handle(request(f"r{i}", path="/v1/nope"))
    waiting = asyncio.create_task(session.handle(request("late")))
    await asyncio.sleep(0.01)
    assert not waiting.done()
    await asyncio.wait_for(session.aclose(), 1.0)
    await asyncio.wait_for(waiting, 1.0)
    logged = [r.getMessage() for r in caplog.records if r.name.startswith("lite_aicli.connector")]
    assert logged.count("ignored a frame of type Request: the session is closed") == 1
    assert send.of("late") == []


@pytest.mark.layer_warnings  # the layer abandons the hung close later, with its own warning
async def test_the_session_grace_bounds_aclose_even_when_the_layer_waits_longer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(layer_module, "CLOSE_GRACE_S", 0.5)
    env = Env(tmp_path, config(a_concurrency=1))
    feed = GatedFeed(b"\xff")  # unsupported body: the close runs in the task's cleanup
    env.a.feeds.append(feed)
    session = Session(env.layer, Recorder(), close_grace_s=0.05)
    await session.handle(request("r1"))
    await asyncio.wait_for(feed.closing.wait(), 1.0)
    loop = asyncio.get_running_loop()
    started = loop.time()
    await asyncio.wait_for(session.aclose(), 1.0)
    assert loop.time() - started < 0.3
    warned = [r.getMessage() for r in caplog.records if r.name == "lite_aicli.connector.session"]
    assert warned == ["closing a reply took over 0.05 s; it was abandoned"]
    # The layer gives up on its own grace and frees the slot.
    await asyncio.wait_for(feed.closing.wait(), 1.0)
    await asyncio.sleep(0.6)
    await drain(await env.layer.open(body()))


# ---- reject (a frame for one request broke the protocol) ----------------------------------------


async def test_reject_ends_an_in_flight_request_with_one_protocol_error(
    env: Env, sent: Recorder
) -> None:
    feed = Feed(b"first", end=False)
    env.a.feeds.append(feed)
    session = Session(env.layer, sent)
    await session.handle(request("r1"))
    await sent.until(lambda fs: len(fs) == 2)
    await session.reject("r1")
    await sent.ended("r1")
    await settle(lambda: session.in_flight == 0)
    protocol = Error("r1", "protocol", 400, "liteaicli_protocol", message("protocol"))
    assert sent.of("r1") == [Head("r1", 200, JSON), Chunk("r1", "first"), protocol]
    assert feed.closed == 1
    await session.aclose()


async def test_reject_of_an_unknown_id_sends_one_protocol_error(env: Env, sent: Recorder) -> None:
    session = Session(env.layer, sent)
    await session.reject("fresh")
    await sent.ended("fresh")
    assert sent.frames == [
        Error("fresh", "protocol", 400, "liteaicli_protocol", message("protocol"))
    ]
    assert env.calls() == 0
    await session.aclose()
