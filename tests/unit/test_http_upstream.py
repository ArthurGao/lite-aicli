import asyncio
import json
import socket
from collections.abc import Iterator
from typing import Any

import httpx
import pytest

from lite_aicli.upstreams.base import UpstreamReply
from lite_aicli.upstreams.config import HttpUpstreamConfig
from lite_aicli.upstreams.errors import UpstreamLost, UpstreamUnreachable
from lite_aicli.upstreams.http import HttpUpstream
from tests.fake_openai import FakeOpenAI, serve_fake


@pytest.fixture
def fake() -> Iterator[FakeOpenAI]:
    with serve_fake() as app:
        yield app


def make(
    port: int, host: str = "127.0.0.1", transport: httpx.AsyncBaseTransport | None = None, **kw: Any
) -> HttpUpstream:
    config = HttpUpstreamConfig(
        name="local", base_url=f"http://{host}:{port}", models=("m",), timeout_s=5.0, **kw
    )
    return HttpUpstream(config, transport=transport)


def body_for(model: str, **extra: Any) -> tuple[bytes, dict[str, Any]]:
    import json

    parsed = {"model": model, "messages": [], **extra}
    # Odd spacing on purpose: the bytes must go out exactly as given.
    return json.dumps(parsed, separators=(", ", ":  ")).encode(), parsed


async def drain(reply: UpstreamReply) -> list[bytes]:
    return [c async for c in reply.chunks]


async def test_body_bytes_and_headers_arrive_exactly(fake: FakeOpenAI) -> None:
    up = make(fake.port)
    raw, parsed = body_for("json")
    reply = await up.open(raw, parsed)
    assert reply.status == 200
    assert b"".join(await drain(reply)) == b'{"ok": true}'
    await reply.aclose()
    await up.aclose()
    (req,) = fake.requests
    assert req["body"] == raw
    assert (req["method"], req["path"], req["query"]) == ("POST", "/v1/chat/completions", b"")
    assert sorted(req["headers"]) == sorted(
        [
            ("host", f"127.0.0.1:{fake.port}"),
            ("content-type", "application/json"),
            ("accept", "application/json"),
            ("accept-encoding", "identity"),
            ("content-length", str(len(raw))),
        ]
    )


async def test_stream_request_asks_for_event_stream(fake: FakeOpenAI) -> None:
    up = make(fake.port)
    raw, parsed = body_for("json", stream=True)
    reply = await up.open(raw, parsed)
    await drain(reply)
    await reply.aclose()
    await up.aclose()
    assert dict(fake.requests[0]["headers"])["accept"] == "text/event-stream"


async def test_query_string_in_base_url_is_never_sent(fake: FakeOpenAI) -> None:
    config = HttpUpstreamConfig(
        name="local", base_url=f"http://127.0.0.1:{fake.port}/?key=1", models=("m",)
    )
    up = HttpUpstream(config)
    raw, parsed = body_for("json")
    reply = await up.open(raw, parsed)
    await drain(reply)
    await reply.aclose()
    await up.aclose()
    assert (fake.requests[0]["path"], fake.requests[0]["query"]) == ("/v1/chat/completions", b"")


async def test_authorization_only_when_configured_and_read_at_request_time(
    fake: FakeOpenAI, monkeypatch: pytest.MonkeyPatch
) -> None:
    up = make(fake.port, api_key_env="LITEAICLI_TEST_KEY")
    raw, parsed = body_for("json")
    monkeypatch.delenv("LITEAICLI_TEST_KEY", raising=False)
    with pytest.raises(UpstreamUnreachable) as err:
        await up.open(raw, parsed)
    assert "LITEAICLI_TEST_KEY" in err.value.message
    assert fake.requests == []
    monkeypatch.setenv("LITEAICLI_TEST_KEY", "sekret")
    reply = await up.open(raw, parsed)
    await drain(reply)
    await reply.aclose()
    await up.aclose()
    assert dict(fake.requests[0]["headers"])["authorization"] == "Bearer sekret"


async def test_sse_passes_through_chunk_wise(fake: FakeOpenAI) -> None:
    fake.pace_s = 0.05  # each chunk is read on its own
    up = make(fake.port)
    raw, parsed = body_for("sse", stream=True)
    reply = await up.open(raw, parsed)
    assert reply.headers == {"content-type": "text/event-stream"}
    chunks = await drain(reply)
    await reply.aclose()
    await up.aclose()
    assert chunks == [b'data: {"n": 1}\n\n', b'data: {"n": 2}\n\n', b"data: [DONE]\n\n"]


async def test_reply_headers_are_filtered(fake: FakeOpenAI) -> None:
    up = make(fake.port)
    raw, parsed = body_for("json")
    reply = await up.open(raw, parsed)
    await drain(reply)
    await reply.aclose()
    await up.aclose()
    assert reply.headers == {
        "content-type": "application/json",
        "x-llmgw-profile": "p",
        "retry-after": "7",
    }


async def test_redirect_is_passed_through_not_followed(fake: FakeOpenAI) -> None:
    up = make(fake.port)
    raw, parsed = body_for("redirect")
    reply = await up.open(raw, parsed)
    assert b"".join(await drain(reply)) == b'{"moved": true}'
    await reply.aclose()
    await up.aclose()
    assert reply.status == 302
    assert reply.headers == {"content-type": "application/json"}
    assert [r["path"] for r in fake.requests] == ["/v1/chat/completions"]


async def test_non_utf8_body_passes_byte_for_byte(fake: FakeOpenAI) -> None:
    up = make(fake.port)
    raw, parsed = body_for("binary")
    reply = await up.open(raw, parsed)
    assert b"".join(await drain(reply)) == b"\xff\xfe\x00\x80"
    await reply.aclose()
    await up.aclose()


async def test_unreachable_port_is_upstream_unreachable() -> None:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    up = make(port)
    raw, parsed = body_for("json")
    with pytest.raises(UpstreamUnreachable) as err:
        await up.open(raw, parsed)
    await up.aclose()
    assert err.value.message == "upstream 'local' unreachable (ConnectError)"


async def test_reset_mid_stream_is_upstream_lost_after_the_first_chunks(fake: FakeOpenAI) -> None:
    fake.pace_s = 0.1  # the first chunk arrives before the reset
    up = make(fake.port)
    raw, parsed = body_for("reset", stream=True)
    reply = await up.open(raw, parsed)
    got: list[bytes] = []
    with pytest.raises(UpstreamLost) as err:
        async for chunk in reply.chunks:
            got.append(chunk)
    await reply.aclose()
    await reply.aclose()  # idempotent
    await up.aclose()
    assert got == [b'data: {"n": 1}\n\n']
    assert err.value.message.startswith("upstream 'local' lost mid-reply (")


async def test_aclose_is_idempotent_after_exhaustion(fake: FakeOpenAI) -> None:
    up = make(fake.port)
    raw, parsed = body_for("json")
    reply = await up.open(raw, parsed)
    await drain(reply)
    await reply.aclose()
    await reply.aclose()
    await up.aclose()


async def test_closing_the_reply_early_makes_the_fake_see_the_disconnect(fake: FakeOpenAI) -> None:
    up = make(fake.port)
    raw, parsed = body_for("slow", stream=True)
    reply = await up.open(raw, parsed)
    first = await anext(reply.chunks)
    assert first == b'data: {"n": 1}\n\n'
    assert not fake.disconnected.is_set()
    await reply.aclose()
    assert fake.disconnected.wait(timeout=5)
    await up.aclose()


async def test_localhost_resolving_to_a_non_loopback_address_makes_no_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_getaddrinfo(host: str, port: Any, *args: Any, **kwargs: Any) -> list[Any]:
        return [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("203.0.113.5", port)),
        ]

    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200)

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
    up = make(9, host="localhost", transport=httpx.MockTransport(handler))
    raw, parsed = body_for("json")
    with pytest.raises(UpstreamUnreachable) as err:
        await up.open(raw, parsed)
    await up.aclose()
    assert calls == []
    assert "loopback" in err.value.message
    assert "203.0.113.5" not in err.value.message


async def test_unresolvable_host_is_upstream_unreachable(monkeypatch: pytest.MonkeyPatch) -> None:
    def failing(*args: Any, **kwargs: Any) -> list[Any]:
        raise socket.gaierror("nope")

    monkeypatch.setattr(socket, "getaddrinfo", failing)
    up = make(9, host="localhost", transport=httpx.MockTransport(lambda r: httpx.Response(200)))
    raw, parsed = body_for("json")
    with pytest.raises(UpstreamUnreachable):
        await up.open(raw, parsed)
    await up.aclose()


async def test_connects_to_the_resolved_literal_with_the_original_host_header(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_getaddrinfo(host: str, port: Any, *args: Any, **kwargs: Any) -> list[Any]:
        return [
            (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("::1", port, 0, 0)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port)),
        ]

    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, stream=httpx.ByteStream(b"{}"))

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
    up = make(4321, host="localhost", transport=httpx.MockTransport(handler))
    raw, parsed = body_for("json")
    reply = await up.open(raw, parsed)
    await drain(reply)
    await reply.aclose()
    await up.aclose()
    (req,) = seen
    assert str(req.url) == "http://127.0.0.1:4321/v1/chat/completions"
    assert req.headers["host"] == "localhost:4321"
    assert "sni_hostname" not in req.extensions


async def test_https_keeps_the_host_name_for_the_tls_check() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, stream=httpx.ByteStream(b"{}"))

    config = HttpUpstreamConfig(name="local", base_url="https://localhost:8443", models=("m",))
    up = HttpUpstream(config, transport=httpx.MockTransport(handler))
    raw, parsed = body_for("json")
    reply = await up.open(raw, parsed)
    await drain(reply)
    await reply.aclose()
    await up.aclose()
    (req,) = seen
    assert req.url.host in {"127.0.0.1", "::1"}
    assert req.extensions["sni_hostname"] == "localhost"
    assert req.headers["host"] == "localhost:8443"


async def test_a_cookie_set_by_a_reply_is_never_replayed(fake: FakeOpenAI) -> None:
    up = make(fake.port)
    raw, parsed = body_for("cookie")
    for _ in range(2):
        reply = await up.open(raw, parsed)
        await drain(reply)
        await reply.aclose()
    await up.aclose()
    assert len(fake.requests) == 2
    assert all("cookie" not in dict(r["headers"]) for r in fake.requests)


@pytest.mark.parametrize("key", ["caf\u00e9", "ab\r\nX-Evil: 1", "ab\x7fcd"])
async def test_an_invalid_api_key_is_refused_without_echoing_it(
    fake: FakeOpenAI, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    monkeypatch.setenv("LITEAICLI_TEST_KEY", key)
    up = make(fake.port, api_key_env="LITEAICLI_TEST_KEY")
    raw, parsed = body_for("json")
    with pytest.raises(UpstreamUnreachable) as err:
        await up.open(raw, parsed)
    await up.aclose()
    assert err.value.message == (
        "upstream 'local' refused: LITEAICLI_TEST_KEY holds an invalid value"
    )
    assert fake.requests == []


async def test_a_build_failure_is_mapped_not_leaked(fake: FakeOpenAI) -> None:
    # A header value httpx cannot encode must not escape as a bare exception.
    up = make(fake.port)
    up._host_header = "bad\u00e9host"
    raw, parsed = body_for("json")
    with pytest.raises(UpstreamUnreachable) as err:
        await up.open(raw, parsed)
    await up.aclose()
    assert "\u00e9" not in err.value.message


async def test_the_status_wait_is_bounded_by_timeout_s(fake: FakeOpenAI) -> None:
    import time

    config = HttpUpstreamConfig(
        name="local", base_url=f"http://127.0.0.1:{fake.port}", models=("m",), timeout_s=0.2
    )
    up = HttpUpstream(config)
    raw, parsed = body_for("hang")
    start = time.monotonic()
    with pytest.raises(UpstreamUnreachable) as err:
        await up.open(raw, parsed)
    await up.aclose()
    assert time.monotonic() - start < 1.5
    assert err.value.message == "upstream 'local' unreachable (TimeoutError)"


async def test_the_resolution_is_bounded_by_timeout_s(monkeypatch: pytest.MonkeyPatch) -> None:
    import threading
    import time

    release = threading.Event()

    def slow(*args: Any, **kwargs: Any) -> list[Any]:
        release.wait(5)  # held until the test has seen the timeout
        return []

    monkeypatch.setattr(socket, "getaddrinfo", slow)
    config = HttpUpstreamConfig(
        name="local", base_url="http://localhost:9", models=("m",), timeout_s=0.2
    )
    up = HttpUpstream(config, transport=httpx.MockTransport(lambda r: httpx.Response(200)))
    raw, parsed = body_for("json")
    start = time.monotonic()
    try:
        with pytest.raises(UpstreamUnreachable) as err:
            await up.open(raw, parsed)
        assert time.monotonic() - start < 0.8
    finally:
        release.set()
    await up.aclose()
    assert "TimeoutError" in err.value.message


async def test_a_stream_longer_than_timeout_s_is_read_to_the_end(fake: FakeOpenAI) -> None:
    config = HttpUpstreamConfig(
        name="local", base_url=f"http://127.0.0.1:{fake.port}", models=("m",), timeout_s=0.2
    )
    fake.pace_s = 0.3  # three chunks 0.3 s apart: longer than timeout_s
    up = HttpUpstream(config)
    raw, parsed = body_for("longstream", stream=True)
    reply = await up.open(raw, parsed)
    chunks = await drain(reply)
    await reply.aclose()
    await up.aclose()
    assert chunks == [b"data: x\n\n"] * 3


async def test_a_stream_error_during_the_read_is_upstream_lost() -> None:
    class Broken(httpx.AsyncByteStream):
        async def __aiter__(self) -> Any:
            yield b"a"
            raise httpx.StreamClosed()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=Broken())

    config = HttpUpstreamConfig(name="local", base_url="http://127.0.0.1:9", models=("m",))
    up = HttpUpstream(config, transport=httpx.MockTransport(handler))
    raw, parsed = body_for("json")
    reply = await up.open(raw, parsed)
    got: list[bytes] = []
    with pytest.raises(UpstreamLost):
        async for chunk in reply.chunks:
            got.append(chunk)
    await up.aclose()
    assert got == [b"a"]


@pytest.mark.parametrize(
    ("addresses", "refused"),
    [
        (["::ffff:127.0.0.1"], False),
        (["::ffff:8.8.8.8"], True),
        (["::ffff:127.0.0.1", "8.8.8.8"], True),
    ],
)
async def test_ipv4_mapped_addresses_are_judged_by_their_ipv4_part(
    monkeypatch: pytest.MonkeyPatch, addresses: list[str], refused: bool
) -> None:
    def fake_getaddrinfo(host: str, port: Any, *args: Any, **kwargs: Any) -> list[Any]:
        return [(socket.AF_INET6, socket.SOCK_STREAM, 6, "", (a, port, 0, 0)) for a in addresses]

    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, stream=httpx.ByteStream(b"{}"))

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
    up = make(9, host="localhost", transport=httpx.MockTransport(handler))
    raw, parsed = body_for("json")
    if refused:
        with pytest.raises(UpstreamUnreachable):
            await up.open(raw, parsed)
        assert calls == []
    else:
        reply = await up.open(raw, parsed)
        await drain(reply)
        await reply.aclose()
        assert len(calls) == 1
    await up.aclose()


async def test_proxy_environment_variables_are_ignored(
    fake: FakeOpenAI, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        monkeypatch.setenv(name, "http://203.0.113.9:3128")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    up = make(fake.port)
    raw, parsed = body_for("json")
    reply = await up.open(raw, parsed)
    assert b"".join(await drain(reply)) == b'{"ok": true}'
    await reply.aclose()
    await up.aclose()
    assert len(fake.requests) == 1


def _models_app(
    status: int, payload: Any, seen: list[dict[str, Any]], raw: bytes | None = None
) -> Any:
    import json

    async def app(scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            return
        seen.append(
            {
                "method": scope["method"],
                "path": scope["path"],
                "auth": dict(scope["headers"]).get(b"authorization"),
            }
        )
        body = raw if raw is not None else json.dumps(payload).encode()
        await send({"type": "http.response.start", "status": status, "headers": []})
        await send({"type": "http.response.body", "body": body})

    return lambda port: app


async def test_probe_models_gets_v1_models_over_loopback_with_the_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.serve_helpers import serve_on_loopback

    seen: list[dict[str, Any]] = []
    monkeypatch.setenv("LOCAL_KEY", "k-1")
    app = _models_app(200, {"data": [{"id": "m1"}, {"id": "m2"}]}, seen)
    with serve_on_loopback(app) as port:
        cfg = HttpUpstreamConfig(
            "local", f"http://127.0.0.1:{port}/base", ("m1",), api_key_env="LOCAL_KEY"
        )
        up = HttpUpstream(cfg)
        assert await up.probe_models(5) == ["m1", "m2"]
        await up.aclose()
    assert seen == [{"method": "GET", "path": "/base/v1/models", "auth": b"Bearer k-1"}]


@pytest.mark.parametrize(
    ("status", "payload", "raw", "message"),
    [
        (503, {"data": []}, None, "answered status 503"),
        (200, {"data": "x"}, None, "not a model list"),
        (200, {"data": [{"id": 1}]}, None, "not a model list"),
        (200, None, b"[" * 100000, "not a model list"),
        (200, None, b" " * 1_100_000, "more than 1 MiB"),
    ],
)
async def test_probe_models_refuses_a_bad_answer_with_a_safe_message(
    status: int, payload: Any, raw: bytes | None, message: str
) -> None:
    from tests.serve_helpers import serve_on_loopback

    with serve_on_loopback(_models_app(status, payload, [], raw)) as port:
        up = HttpUpstream(HttpUpstreamConfig("local", f"http://127.0.0.1:{port}", ("m1",)))
        with pytest.raises(UpstreamUnreachable, match=message):
            await up.probe_models(5)
        await up.aclose()


async def test_probe_models_resolves_through_the_loopback_rule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def addresses(host: str, port: Any, *args: Any, **kwargs: Any) -> list[Any]:
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("203.0.113.5", port))]

    monkeypatch.setattr(socket, "getaddrinfo", addresses)
    up = HttpUpstream(HttpUpstreamConfig("local", "http://localhost:80", ("m1",)))
    with pytest.raises(UpstreamUnreachable, match="loopback only"):
        await up.probe_models(5)
    await up.aclose()


async def test_probe_models_is_bounded_by_its_timeout() -> None:
    from tests.serve_helpers import serve_on_loopback

    async def slow(scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] == "http":
            await asyncio.sleep(5)

    with serve_on_loopback(lambda port: slow) as port:
        up = HttpUpstream(HttpUpstreamConfig("local", f"http://127.0.0.1:{port}", ("m1",)))
        with pytest.raises(UpstreamUnreachable, match="TimeoutError"):
            await up.probe_models(0.2)
        await up.aclose()


@pytest.mark.parametrize("coding", ["gzip", "br, identity"])
async def test_a_coded_reply_is_a_502_reply_and_its_body_is_dropped(
    fake: FakeOpenAI, coding: str
) -> None:
    """A8: a reply with a content coding other than identity is never passed on."""
    up = make(fake.port)
    raw, parsed = body_for(coding)
    reply = await up.open(raw, parsed)
    data = b"".join(await drain(reply))
    await up.aclose()
    assert (reply.status, reply.headers) == (502, {"content-type": "application/json"})
    error = json.loads(data)["error"]
    assert error["type"] == "liteaicli_upstream_error"
    assert "content coding" in error["message"]
    assert b"secret" not in data


async def test_an_identity_coded_reply_passes(fake: FakeOpenAI) -> None:
    up = make(fake.port)
    raw, parsed = body_for("identity")
    reply = await up.open(raw, parsed)
    assert reply.status == 200
    assert b"".join(await drain(reply)) == b'{"coded": "secret"}'
    await up.aclose()


async def test_the_catch_all_drops_the_cause_whose_text_may_echo_headers(fake: FakeOpenAI) -> None:
    """A10 (T3): `raise ... from None`, so a traceback never prints the original exception."""
    up = make(fake.port)
    up._host_header = "badéhost"
    raw, parsed = body_for("json")
    with pytest.raises(UpstreamUnreachable) as err:
        await up.open(raw, parsed)
    with pytest.raises(UpstreamUnreachable) as probe_err:
        await up.probe_models(5)
    await up.aclose()
    for raised in (err.value, probe_err.value):
        assert raised.__cause__ is None
        assert raised.__suppress_context__
