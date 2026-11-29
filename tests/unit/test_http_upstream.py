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
    await drain(reply)
    await reply.aclose()
    await up.aclose()
    assert reply.status == 302
    assert "location" not in reply.headers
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
