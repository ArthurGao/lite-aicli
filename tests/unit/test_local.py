"""`Local` over `Upstreams` with fake upstreams, and over `CliUpstream` on the fake SDK."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from claude_agent_sdk import TextBlock

from lite_aicli.drivers.claude.driver import ClaudeDriver
from lite_aicli.drivers.claude.runner import ClaudeRunner
from lite_aicli.local.library import Local, UpstreamError
from lite_aicli.upstreams import Upstreams, notice
from lite_aicli.upstreams.base import Upstream
from lite_aicli.upstreams.cli import CliUpstream
from lite_aicli.upstreams.config import FEATURES, CliUpstreamConfig, parse
from lite_aicli.upstreams.errors import (
    AicliError,
    BadRequest,
    Busy,
    ModelNotAllowed,
    OverLimit,
    UpstreamLost,
    UpstreamUnreachable,
)
from lite_aicli.upstreams.layer import UpstreamConfig
from lite_aicli.upstreams.usage import UsageStore
from tests.fakes import FakeQuery, RecordingTransport, assistant, init_message, result, stream_text
from tests.layer_fakes import SSE, Clock, Env, FakeUpstream, Feed, at, config

REQ: dict[str, Any] = {"model": "m1", "messages": [{"role": "user", "content": "hi"}]}


def ev(**obj: Any) -> bytes:
    return b"data: " + json.dumps(obj).encode() + b"\n\n"


async def collect(local: Local, request: dict[str, Any] = REQ) -> list[dict[str, Any]]:
    return [e async for e in local.chat_completions_stream(request)]


# --- chat_completions -----------------------------------------------------------------------------


async def test_chat_completions_returns_the_exact_dict_and_sends_the_request(
    tmp_path: Path,
) -> None:
    env = Env(tmp_path)
    answer = {
        "id": "x",
        "choices": [{"message": {"content": "héllo"}}],
        "usage": {"total_tokens": 3},
    }
    env.a.feeds.append(Feed(json.dumps(answer).encode()))
    local = Local(env.layer)

    assert await local.chat_completions(REQ) == answer
    [(raw, _)] = env.a.calls
    assert json.loads(raw) == REQ
    assert env.layer._active["a"] == 0  # the slot is back


async def test_chat_completions_joins_chunks(tmp_path: Path) -> None:
    env = Env(tmp_path)
    env.a.feeds.append(Feed(b'{"a": ', b"[1, ", b"2]}"))
    assert await Local(env.layer).chat_completions(REQ) == {"a": [1, 2]}


@pytest.mark.parametrize("stream", [True, 1, "yes"])
async def test_chat_completions_refuses_stream(tmp_path: Path, stream: Any) -> None:
    env = Env(tmp_path)
    with pytest.raises(BadRequest, match="chat_completions_stream"):
        await Local(env.layer).chat_completions({**REQ, "stream": stream})
    assert env.calls() == 0


@pytest.mark.parametrize("extra", [{}, {"stream": False}, {"stream": None}])
async def test_chat_completions_accepts_stream_absent_false_or_null(
    tmp_path: Path, extra: dict[str, Any]
) -> None:
    env = Env(tmp_path)
    env.a.feeds.append(Feed(b'{"ok": 1}'))
    assert await Local(env.layer).chat_completions({**REQ, **extra}) == {"ok": 1}


async def test_a_request_that_is_not_json_is_bad_request(tmp_path: Path) -> None:
    env = Env(tmp_path)
    with pytest.raises(BadRequest):
        await Local(env.layer).chat_completions({**REQ, "x": object()})
    assert env.calls() == 0


async def test_4xx_is_upstream_error_with_status_type_and_body(tmp_path: Path) -> None:
    env = Env(tmp_path)
    err = {"error": {"message": "secret upstream words", "type": "rate_limit_error"}}
    env.a.feeds.append(Feed(json.dumps(err).encode(), status=429))
    with pytest.raises(UpstreamError) as raised:
        await Local(env.layer).chat_completions(REQ)
    exc = raised.value
    assert (exc.status, exc.type) == (429, "rate_limit_error")
    assert exc.upstream_body == err
    assert exc.message == "the upstream answered with status 429"
    assert "secret" not in json.dumps(exc.body())
    assert env.layer._active["a"] == 0


@pytest.mark.parametrize(
    "body",
    [
        {"error": {"type": "Bad Type!"}},
        {"error": {"type": "x" * 65}},
        {"error": {"type": ""}},
        {"error": {"type": 5}},
        {"error": "text"},
        {"nothing": 1},
    ],
)
async def test_error_type_falls_back_unless_a_plain_token(
    tmp_path: Path, body: dict[str, Any]
) -> None:
    env = Env(tmp_path)
    env.a.feeds.append(Feed(json.dumps(body).encode(), status=400))
    with pytest.raises(UpstreamError) as raised:
        await Local(env.layer).chat_completions(REQ)
    assert raised.value.type == "liteaicli_upstream_error"
    assert raised.value.upstream_body == body


@pytest.mark.parametrize("raw", [b"<html>nope</html>", b"[1]", b""])
async def test_4xx_with_a_body_that_is_not_an_object_has_none(tmp_path: Path, raw: bytes) -> None:
    env = Env(tmp_path)
    env.a.feeds.append(Feed(raw, status=502))
    with pytest.raises(UpstreamError) as raised:
        await Local(env.layer).chat_completions(REQ)
    assert (raised.value.status, raised.value.type, raised.value.upstream_body) == (
        502,
        "liteaicli_upstream_error",
        None,
    )


@pytest.mark.parametrize("raw", [b"not json at all with secret", b"[1, 2]", b""])
async def test_a_success_that_is_not_a_json_object_is_upstream_lost(
    tmp_path: Path, raw: bytes
) -> None:
    env = Env(tmp_path)
    env.a.feeds.append(Feed(raw))
    with pytest.raises(UpstreamLost) as raised:
        await Local(env.layer).chat_completions(REQ)
    assert "secret" not in raised.value.message
    assert env.layer._active["a"] == 0


async def test_layer_errors_pass_through_unchanged(tmp_path: Path) -> None:
    env = Env(tmp_path)
    local = Local(env.layer)
    with pytest.raises(ModelNotAllowed):
        await local.chat_completions({**REQ, "model": "nope"})
    env.a.open_raises = UpstreamUnreachable("down")
    with pytest.raises(UpstreamUnreachable) as raised:
        await local.chat_completions(REQ)
    assert raised.value is env.a.open_raises
    with pytest.raises(BadRequest, match="Upstream"):
        await local.chat_completions(REQ, upstream="zzz")


async def test_upstream_name_selects_the_upstream(tmp_path: Path) -> None:
    env = Env(tmp_path)
    env.b.feeds.append(Feed(b'{"who": "b"}'))
    got = await Local(env.layer).chat_completions({**REQ, "model": "m3"}, upstream="b")
    assert got == {"who": "b"}
    assert (len(env.a.calls), len(env.b.calls)) == (0, 1)


async def test_the_reply_is_closed_when_the_body_breaks(tmp_path: Path) -> None:
    env = Env(tmp_path)
    feed = Feed(b'{"a":', UpstreamLost("cut"))
    env.a.feeds.append(feed)
    with pytest.raises(UpstreamLost):
        await Local(env.layer).chat_completions(REQ)
    assert feed.closed == 1
    assert env.layer._active["a"] == 0


async def test_cancelling_chat_completions_closes_the_reply(tmp_path: Path) -> None:
    env = Env(tmp_path)
    feed = Feed(b"{", end=False)
    env.a.feeds.append(feed)
    task = asyncio.ensure_future(Local(env.layer).chat_completions(REQ))
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert feed.closed == 1
    assert env.layer._active["a"] == 0


# --- chat_completions_stream ----------------------------------------------------------------------


async def test_stream_dicts_in_order_and_stops_at_done_ignoring_the_rest(tmp_path: Path) -> None:
    env = Env(tmp_path)
    feed = Feed(ev(n=1), ev(n=2), b"data: [DONE]\n\n", ev(n=3), headers=SSE)
    env.a.feeds.append(feed)
    assert await collect(Local(env.layer)) == [{"n": 1}, {"n": 2}]
    assert feed.closed == 1
    assert env.layer._active["a"] == 0


async def test_stream_sets_stream_true_without_mutating_the_callers_request(tmp_path: Path) -> None:
    env = Env(tmp_path)
    env.a.feeds.append(Feed(b"data: [DONE]\n\n", headers=SSE))
    request = dict(REQ)
    await collect(Local(env.layer), request)
    assert request == REQ
    [(raw, _)] = env.a.calls
    assert json.loads(raw) == {**REQ, "stream": True}


async def test_stream_overrides_a_false_stream_field(tmp_path: Path) -> None:
    env = Env(tmp_path)
    env.a.feeds.append(Feed(b"data: [DONE]\n\n", headers=SSE))
    await collect(Local(env.layer), {**REQ, "stream": False})
    assert json.loads(env.a.calls[0][0])["stream"] is True


async def test_stream_without_done_is_upstream_lost_after_the_events(tmp_path: Path) -> None:
    env = Env(tmp_path)
    feed = Feed(ev(n=1), headers=SSE)
    env.a.feeds.append(feed)
    seen: list[dict[str, Any]] = []
    with pytest.raises(UpstreamLost):
        async for e in Local(env.layer).chat_completions_stream(REQ):
            seen.append(e)
    assert seen == [{"n": 1}]
    assert feed.closed == 1


async def test_stream_error_from_the_reply_propagates_and_closes(tmp_path: Path) -> None:
    env = Env(tmp_path)
    feed = Feed(ev(n=1), UpstreamLost("cut"), headers=SSE)
    env.a.feeds.append(feed)
    seen = []
    with pytest.raises(UpstreamLost, match="cut"):
        async for e in Local(env.layer).chat_completions_stream(REQ):
            seen.append(e)
    assert seen == [{"n": 1}]
    assert feed.closed == 1


@pytest.mark.parametrize(
    ("pieces", "expected"),
    [
        ([b'data: {"n":1}\r\n\r\ndata: {"n":2}\r\n\r\ndata: [DONE]\r\n\r\n'], [1, 2]),
        ([b'data: {"n":1}\r\rdata: {"n":2}\rdata: [DONE]\r'], [1, 2]),
        ([b'data:{"n":1}\n', b"data:[DONE]\n"], [1]),
        ([b': comment\nevent: x\nid: 7\nretry: 5\ndata: {"n":1}\n\ndata: [DONE]\n\n'], [1]),
        ([b'data: {"n":1}\r', b"\ndata: [DONE]\r", b"\n"], [1]),
        ([b"da", b'ta: {"n"', b":1}\n\nd", b"ata: [DO", b"NE]\n\n"], [1]),
        ([b'data: {"n":1}\n\ndata: [DONE]'], [1]),  # last line without a terminator
        ([b'data: {"n":1}\n\n\ndata:\n\ndata: [DONE]\n'], [1]),  # blank and empty data lines
    ],
)
async def test_sse_framing_variants(
    tmp_path: Path, pieces: list[bytes], expected: list[int]
) -> None:
    env = Env(tmp_path)
    env.a.feeds.append(Feed(*pieces, headers=SSE))
    got = await collect(Local(env.layer))
    assert [e["n"] for e in got] == expected


async def test_non_data_lines_do_not_count_as_done(tmp_path: Path) -> None:
    env = Env(tmp_path)
    env.a.feeds.append(Feed(b": [DONE]\nevent: data: [DONE]\n\n", headers=SSE))
    with pytest.raises(UpstreamLost):
        await collect(Local(env.layer))


@pytest.mark.parametrize("line", [b"data: not json secret", b"data: [1]", b'data: "s"', b"data: 5"])
async def test_a_data_line_that_is_not_a_json_object_is_upstream_lost(
    tmp_path: Path, line: bytes
) -> None:
    env = Env(tmp_path)
    feed = Feed(ev(n=1), line + b"\n\n", b"data: [DONE]\n\n", headers=SSE)
    env.a.feeds.append(feed)
    seen: list[dict[str, Any]] = []
    with pytest.raises(UpstreamLost) as raised:
        async for e in Local(env.layer).chat_completions_stream(REQ):
            seen.append(e)
    assert seen == [{"n": 1}]
    assert "secret" not in raised.value.message
    assert feed.closed == 1


async def test_stream_4xx_is_upstream_error_and_closes(tmp_path: Path) -> None:
    env = Env(tmp_path)
    err = {"error": {"type": "invalid_request_error", "message": "m"}}
    feed = Feed(json.dumps(err).encode(), status=400)
    env.a.feeds.append(feed)
    with pytest.raises(UpstreamError) as raised:
        await collect(Local(env.layer))
    assert (raised.value.status, raised.value.type) == (400, "invalid_request_error")
    assert raised.value.upstream_body == err
    assert feed.closed == 1


async def test_stream_layer_error_raises_on_first_iteration(tmp_path: Path) -> None:
    env = Env(tmp_path)
    gen = Local(env.layer).chat_completions_stream({**REQ, "model": "nope"})
    with pytest.raises(ModelNotAllowed):
        await gen.__anext__()


async def test_consumer_aclose_closes_the_upstream_reply(tmp_path: Path) -> None:
    env = Env(tmp_path)
    feed = Feed(ev(n=1), ev(n=2), headers=SSE, end=False)
    env.a.feeds.append(feed)
    gen = Local(env.layer).chat_completions_stream(REQ)
    assert await gen.__anext__() == {"n": 1}
    assert feed.closed == 0
    await gen.aclose()
    assert feed.closed == 1
    assert env.layer._active["a"] == 0


async def test_breaking_out_of_the_loop_then_aclose_closes_the_reply(tmp_path: Path) -> None:
    env = Env(tmp_path)
    feed = Feed(ev(n=1), ev(n=2), b"data: [DONE]\n\n", headers=SSE)
    env.a.feeds.append(feed)
    gen = Local(env.layer).chat_completions_stream(REQ)
    async for _ in gen:
        break
    await gen.aclose()
    assert feed.closed == 1


async def test_cancelling_a_waiting_consumer_closes_the_reply(tmp_path: Path) -> None:
    env = Env(tmp_path)
    feed = Feed(ev(n=1), headers=SSE, end=False)
    env.a.feeds.append(feed)

    async def consume() -> None:
        async for _ in Local(env.layer).chat_completions_stream(REQ):
            pass

    task = asyncio.ensure_future(consume())
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert feed.closed == 1
    assert env.layer._active["a"] == 0


# --- the entrance's surface -----------------------------------------------------------------------


def test_upstream_error_is_an_aicli_error_with_an_openai_shaped_body() -> None:
    exc = UpstreamError(503, None)
    assert isinstance(exc, AicliError)
    assert exc.body() == {
        "error": {
            "message": "the upstream answered with status 503",
            "type": "liteaicli_upstream_error",
            "param": None,
            "code": None,
        }
    }


async def test_models_and_aclose_delegate(tmp_path: Path) -> None:
    env = Env(tmp_path)
    local = Local(env.layer)
    assert local.models() == env.layer.models()
    assert [m["id"] for m in local.models()] == ["m1", "m2", "m3"]
    await local.aclose()
    assert env.a.closed and env.b.closed


async def test_from_config_loads_the_file_and_passes_kwargs_to_the_layer(tmp_path: Path) -> None:
    path = tmp_path / "c.toml"
    path.write_text(
        '[upstreams.a]\nkind = "http"\nbase_url = "http://127.0.0.1:1"\nmodels = ["m1"]\n'
    )
    fakes: list[FakeUpstream] = []

    def build(c: UpstreamConfig) -> Upstream:
        fake = FakeUpstream(c.name, c.models, FEATURES, c.max_concurrency)
        fake.feeds.append(Feed(b'{"ok": 1}'))
        fakes.append(fake)
        return fake

    state = tmp_path / "s"
    notice.accept(state, at(29).date())
    local = Local.from_config(path, state_dir=state, clock=Clock(at(29)), build=build)
    assert [m["id"] for m in local.models()] == ["m1"]
    assert await local.chat_completions(REQ) == {"ok": 1}
    assert (state / "usage.json").exists()
    today = UsageStore(state, Clock(at(29))).today()
    assert (today.date, today.requests) == ("2026-11-29", 1)
    await local.aclose()
    assert fakes[0].closed


def test_from_config_with_a_missing_file_is_a_config_error(tmp_path: Path) -> None:
    from lite_aicli.upstreams.errors import ConfigError

    with pytest.raises(ConfigError):
        Local.from_config(tmp_path / "missing.toml", state_dir=tmp_path / "s")


HTTP_ONE = '[upstreams.a]\nkind = "http"\nbase_url = "http://127.0.0.1:1"\nmodels = ["m1"]\n'


def test_from_config_refuses_until_the_notice_is_accepted(tmp_path: Path) -> None:
    from lite_aicli.upstreams.errors import ConfigError

    path = tmp_path / "c.toml"
    path.write_text(HTTP_ONE)
    state = tmp_path / "s"
    with pytest.raises(ConfigError) as caught:
        Local.from_config(path, state_dir=state)
    assert caught.value.key == "notice"
    assert str(caught.value) == notice.NOT_ACCEPTED
    assert not state.exists()  # refused before the layer made its state dir


async def test_from_config_checks_the_layers_default_state_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lite_aicli.upstreams import layer
    from lite_aicli.upstreams.errors import ConfigError

    path = tmp_path / "c.toml"
    path.write_text(HTTP_ONE)
    default = tmp_path / "default-state"
    monkeypatch.setattr(layer, "default_state_dir", lambda: default)
    with pytest.raises(ConfigError):
        Local.from_config(path)
    notice.accept(default, at(29).date())
    local = Local.from_config(path)
    assert [m["id"] for m in local.models()] == ["m1"]
    await local.aclose()


def test_local_built_directly_does_not_check_the_notice(tmp_path: Path) -> None:
    env = Env(tmp_path)  # its state dir has no accepted notice
    assert notice.accepted_on(env.state) is None
    Local(env.layer)  # no raise


# --- over CliUpstream and the L0 fake SDK ---------------------------------------------------------


def cli_local(tmp_path: Path, fq: FakeQuery) -> Local:
    cfg = parse({"upstreams": {"sub": {"kind": "cli", "driver": "claude", "models": ["m"]}}})

    def build(c: UpstreamConfig) -> Upstream:
        assert isinstance(c, CliUpstreamConfig)
        runner = ClaudeRunner(query=fq, transport_factory=RecordingTransport)
        driver = ClaudeDriver(runner, clock=lambda: 7.9, new_id=lambda: "abc")
        return CliUpstream(c, driver=driver)

    return Local(Upstreams(cfg, state_dir=tmp_path / "s", clock=Clock(at(29)), build=build))


CLI_REQ = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}


async def test_over_the_cli_upstream_a_completion(tmp_path: Path) -> None:
    fq = FakeQuery([init_message("none"), assistant(TextBlock("Hello 你好")), result()])
    local = cli_local(tmp_path, fq)
    got = await local.chat_completions(CLI_REQ)
    assert got["object"] == "chat.completion"
    assert got["choices"][0]["message"] == {"role": "assistant", "content": "Hello 你好"}
    assert got["choices"][0]["finish_reason"] == "stop"
    await local.aclose()


async def test_over_the_cli_upstream_a_stream(tmp_path: Path) -> None:
    fq = FakeQuery(
        [
            init_message("none"),
            stream_text("He"),
            stream_text("llo"),
            assistant(TextBlock("Hello")),
            result(),
        ]
    )
    local = cli_local(tmp_path, fq)
    events = await collect(local, CLI_REQ)
    deltas = [e["choices"][0]["delta"].get("content") for e in events]
    assert [d for d in deltas if d] == ["He", "llo"]
    assert events[-1]["choices"][0]["finish_reason"] == "stop"
    await local.aclose()


async def test_busy_passes_through_while_a_stream_holds_the_slot(tmp_path: Path) -> None:
    env = Env(tmp_path)
    for _ in range(2):
        env.a.feeds.append(Feed(ev(n=1), headers=SSE, end=False))
    local = Local(env.layer)
    held = [local.chat_completions_stream(REQ) for _ in range(2)]
    for gen in held:
        assert await gen.__anext__() == {"n": 1}
    with pytest.raises(Busy):
        await local.chat_completions(REQ)
    for gen in held:
        await gen.aclose()
    env.a.feeds.append(Feed(b'{"ok": 1}'))
    assert await local.chat_completions(REQ) == {"ok": 1}


# --- fix round 1: limits and hostile bodies ---


async def test_over_limit_surfaces_from_chat_completions(tmp_path: Path) -> None:
    env = Env(tmp_path, config(limits={"max_reply_bytes": 1024}))
    feed = Feed(*[b"x" * 512] * 8)
    env.a.feeds.append(feed)
    with pytest.raises(OverLimit):
        await Local(env.layer).chat_completions(REQ)
    assert feed.closed == 1
    assert env.layer._active["a"] == 0


async def test_over_limit_surfaces_from_the_stream(tmp_path: Path) -> None:
    env = Env(tmp_path, config(limits={"max_reply_bytes": 1024}))
    feed = Feed(*[ev(t="x" * 400)] * 8, headers=SSE)
    env.a.feeds.append(feed)
    seen: list[dict[str, Any]] = []
    with pytest.raises(OverLimit):
        async for e in Local(env.layer).chat_completions_stream(REQ):
            seen.append(e)
    assert len(ev(t="x" * 400)) == 417  # two events fit in 1024 bytes, the third crosses
    assert seen == [{"t": "x" * 400}] * 2
    assert feed.closed == 1
    assert env.layer._active["a"] == 0


DEEP = b"[" * 1_000_000


async def test_a_deeply_nested_success_body_is_upstream_lost(tmp_path: Path) -> None:
    env = Env(tmp_path)
    env.a.feeds.append(Feed(DEEP))
    with pytest.raises(UpstreamLost):
        await Local(env.layer).chat_completions(REQ)


async def test_a_deeply_nested_error_body_is_upstream_error_without_a_body(tmp_path: Path) -> None:
    env = Env(tmp_path)
    env.a.feeds.append(Feed(DEEP, status=500))
    with pytest.raises(UpstreamError) as raised:
        await Local(env.layer).chat_completions(REQ)
    assert (raised.value.status, raised.value.upstream_body) == (500, None)


async def test_a_deeply_nested_data_line_is_upstream_lost(tmp_path: Path) -> None:
    env = Env(tmp_path)
    env.a.feeds.append(Feed(b"data: " + DEEP + b"\n\n", headers=SSE))
    with pytest.raises(UpstreamLost):
        await collect(Local(env.layer))


# --- final fix wave -------------------------------------------------------------------------------


@pytest.mark.parametrize("request_", [[{"model": "m1"}], "model", None, 3])
async def test_a_request_that_is_not_a_mapping_is_bad_request(
    tmp_path: Path, request_: Any
) -> None:
    """A10 (M7)."""
    env = Env(tmp_path)
    local = Local(env.layer)
    with pytest.raises(BadRequest, match="mapping"):
        await local.chat_completions(request_)
    with pytest.raises(BadRequest, match="mapping"):
        await local.chat_completions_stream(request_).__anext__()
    assert env.calls() == 0


@pytest.mark.parametrize("status", [199, 302, 304, 399])
async def test_any_status_outside_2xx_is_upstream_error(tmp_path: Path, status: int) -> None:
    """A10 (T6): a redirect or an informational status is not a reply either."""
    env = Env(tmp_path)
    env.a.feeds.append(Feed(b'{"moved":true}', status=status))
    env.a.feeds.append(Feed(b'{"moved":true}', status=status, headers=SSE))
    local = Local(env.layer)
    with pytest.raises(UpstreamError) as info:
        await local.chat_completions(REQ)
    assert (info.value.status, info.value.upstream_body) == (status, {"moved": True})
    with pytest.raises(UpstreamError) as info:
        await local.chat_completions_stream(REQ).__anext__()
    assert info.value.status == status


def ignored_by(local: Local) -> tuple[str, ...]:
    return local.last_ignored  # read through a call: mypy would narrow the attribute


async def test_last_ignored_names_the_params_of_the_last_call(tmp_path: Path) -> None:
    """B1 (M1)."""
    env = Env(tmp_path)
    ignored = {"content-type": "application/json", "x-liteaicli-ignored-params": "seed,top_k"}
    env.a.feeds.append(Feed(b"{}", headers=ignored))
    env.a.feeds.append(Feed(b"{}"))
    env.a.feeds.append(Feed(ev(n=1), b"data: [DONE]\n\n", headers={**SSE, **ignored}))
    local = Local(env.layer)
    assert ignored_by(local) == ()
    await local.chat_completions(REQ)
    assert ignored_by(local) == ("seed", "top_k")
    await local.chat_completions(REQ)
    assert ignored_by(local) == ()
    assert await collect(local) == [{"n": 1}]
    assert ignored_by(local) == ("seed", "top_k")
    with pytest.raises(BadRequest):
        await local.chat_completions({"model": "m1", "stream": True})
    assert ignored_by(local) == ()  # reset by every call, even one refused before a reply
