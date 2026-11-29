"""`liteaicli serve`: the loopback endpoint's guards, routes and streaming (design §5.6)."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from collections.abc import AsyncIterator, Iterable, MutableMapping
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn

from lite_aicli.local import server
from lite_aicli.local.server import DEFAULT_PORT, MAX_BODY_BYTES, create_app, run
from lite_aicli.upstreams.config import parse
from lite_aicli.upstreams.errors import UpstreamUnreachable
from tests.layer_fakes import END, SSE, Env, Feed, body, config
from tests.serve_helpers import serve_on_loopback

BASE = f"http://127.0.0.1:{DEFAULT_PORT}"
CHAT = "/v1/chat/completions"
JSON_TYPE = "application/json"
JSON_HEADERS = {"content-type": JSON_TYPE}


def err(message: str, type_: str = "invalid_request_error") -> dict[str, Any]:
    return {"error": {"message": message, "type": type_, "param": None, "code": None}}


def client(app: Any) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url=BASE,
        headers={"content-type": JSON_TYPE},  # every POST here is JSON unless a test says not
    )


def ev(**obj: Any) -> bytes:
    return b"data: " + json.dumps(obj).encode() + b"\n\n"


def no_cors(response: httpx.Response) -> None:
    assert [k for k in response.headers if k.lower().startswith("access-control-")] == []


class Raw:
    """Drives the ASGI app by hand: what it sent, and how often it read the request."""

    def __init__(self, parts: Iterable[bytes] = (b"",)) -> None:
        self.parts = list(parts)
        self.reads = 0
        self.sent: list[MutableMapping[str, Any]] = []
        self.disconnect = asyncio.Event()
        self.first_body = asyncio.Event()

    async def receive(self) -> MutableMapping[str, Any]:
        self.reads += 1
        if self.parts:
            part = self.parts.pop(0)
            return {"type": "http.request", "body": part, "more_body": bool(self.parts)}
        await self.disconnect.wait()
        return {"type": "http.disconnect"}

    async def send(self, message: MutableMapping[str, Any]) -> None:
        self.sent.append(message)
        if message["type"] == "http.response.body" and message.get("body"):
            self.first_body.set()

    def status(self) -> int:
        start = self.sent[0]
        assert start["type"] == "http.response.start"
        status: int = start["status"]
        return status

    def body(self) -> bytes:
        return b"".join(m.get("body", b"") for m in self.sent[1:])


def scope(
    headers: list[tuple[bytes, bytes]],
    method: str = "POST",
    path: str = CHAT,
    *,
    content_type: bytes | None = JSON_TYPE.encode(),
) -> dict[str, Any]:
    """A request scope; a POST gets `Content-Type: content_type` unless it is None."""
    if method == "POST" and content_type is not None:
        headers = [*headers, (b"content-type", content_type)]
    return {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.4"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "root_path": "",
        "query_string": b"",
        "headers": headers,
        "client": ("127.0.0.1", 50000),
        "server": ("127.0.0.1", DEFAULT_PORT),
    }


GOOD_HOST = (b"host", f"127.0.0.1:{DEFAULT_PORT}".encode())


# --- Host -----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "host",
    [
        f"127.0.0.1:{DEFAULT_PORT}",
        f"localhost:{DEFAULT_PORT}",
        f"LocalHost:{DEFAULT_PORT}",
        f"[::1]:{DEFAULT_PORT}",
    ],
)
async def test_a_loopback_host_with_the_port_is_served(tmp_path: Path, host: str) -> None:
    env = Env(tmp_path)
    async with client(create_app(env.layer)) as c:
        response = await c.get("/v1/models", headers={"Host": host})
    assert response.status_code == 200


@pytest.mark.parametrize(
    "host",
    [
        f"evil.example:{DEFAULT_PORT}",  # a rebinding name with the right port
        f"127.0.0.1.nip.io:{DEFAULT_PORT}",
        f"localhost:{DEFAULT_PORT}.evil.example",
        f"127.0.0.1:{DEFAULT_PORT + 1}",
        f"localhost:{DEFAULT_PORT + 1}",
        "127.0.0.1",
        "localhost",
        "[::1]",
        f"0.0.0.0:{DEFAULT_PORT}",
        f"127.0.0.2:{DEFAULT_PORT}",
        f"::1:{DEFAULT_PORT}",
        "",
    ],
)
async def test_any_other_host_is_421_before_the_layer(tmp_path: Path, host: str) -> None:
    env = Env(tmp_path)
    async with client(create_app(env.layer)) as c:
        response = await c.post(CHAT, content=body(), headers={"Host": host})
    assert response.status_code == 421
    assert response.json() == err("host not allowed")
    assert response.headers["content-type"] == JSON_TYPE
    assert env.calls() == 0


async def test_forwarding_headers_do_not_stand_in_for_host(tmp_path: Path) -> None:
    env = Env(tmp_path)
    headers = {
        "Host": f"evil.example:{DEFAULT_PORT}",
        "X-Forwarded-Host": f"127.0.0.1:{DEFAULT_PORT}",
        "Forwarded": f"host=127.0.0.1:{DEFAULT_PORT}",
    }
    async with client(create_app(env.layer)) as c:
        response = await c.get("/v1/models", headers=headers)
    assert response.status_code == 421


async def test_the_host_check_uses_the_port_the_app_was_built_for(tmp_path: Path) -> None:
    env = Env(tmp_path)
    app = create_app(env.layer, port=9999)
    async with client(app) as c:
        wrong = await c.get("/v1/models")  # the client's Host names 8761
        right = await c.get("/v1/models", headers={"Host": "localhost:9999"})
    assert (wrong.status_code, right.status_code) == (421, 200)


@pytest.mark.parametrize(
    "headers",
    [
        [],  # no Host at all
        [GOOD_HOST, GOOD_HOST],  # two Host headers
        [GOOD_HOST, (b"host", b"evil.example:8761")],
    ],
)
async def test_a_missing_or_repeated_host_is_421_and_the_body_is_never_read(
    tmp_path: Path, headers: list[tuple[bytes, bytes]]
) -> None:
    env = Env(tmp_path)
    raw = Raw([body()])
    await create_app(env.layer)(scope(headers), raw.receive, raw.send)
    assert raw.status() == 421
    assert json.loads(raw.body()) == err("host not allowed")
    assert raw.reads == 0
    assert env.calls() == 0


# --- Origin and browser fetches -------------------------------------------------------------------


@pytest.mark.parametrize(
    "origin", ["http://evil.example", f"http://127.0.0.1:{DEFAULT_PORT}", "null", ""]
)
async def test_any_origin_header_is_403(tmp_path: Path, origin: str) -> None:
    env = Env(tmp_path)
    async with client(create_app(env.layer)) as c:
        post = await c.post(CHAT, content=body(), headers={"Origin": origin})
        get = await c.get("/v1/models", headers={"Origin": origin})
    for response in (post, get):
        assert response.status_code == 403
        assert response.json() == err("browser requests are not allowed")
        no_cors(response)
    assert env.calls() == 0


@pytest.mark.parametrize("site", ["cross-site", "same-site", "bogus"])
async def test_a_cross_site_fetch_marker_is_403(tmp_path: Path, site: str) -> None:
    env = Env(tmp_path)
    async with client(create_app(env.layer)) as c:
        response = await c.post(CHAT, content=body(), headers={"Sec-Fetch-Site": site})
    assert response.status_code == 403
    assert response.json() == err("browser requests are not allowed")
    assert env.calls() == 0


@pytest.mark.parametrize("site", ["none", "same-origin"])
async def test_a_direct_fetch_marker_is_allowed(tmp_path: Path, site: str) -> None:
    env = Env(tmp_path)
    async with client(create_app(env.layer)) as c:
        response = await c.get("/v1/models", headers={"Sec-Fetch-Site": site})
    assert response.status_code == 200


async def test_an_origin_is_refused_before_the_body_is_read(tmp_path: Path) -> None:
    env = Env(tmp_path)
    raw = Raw([body()])
    await create_app(env.layer)(scope([GOOD_HOST, (b"origin", b"null")]), raw.receive, raw.send)
    assert (raw.status(), raw.reads, env.calls()) == (403, 0, 0)


# --- OPTIONS, routes, 404 -------------------------------------------------------------------------


@pytest.mark.parametrize("path", [CHAT, "/v1/models", "/elsewhere"])
async def test_options_is_405_with_no_cors_headers(tmp_path: Path, path: str) -> None:
    env = Env(tmp_path)
    async with client(create_app(env.layer)) as c:
        response = await c.options(
            path,
            headers={
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "authorization",
            },
        )
    assert response.status_code == 405
    assert response.json() == err("method not allowed")
    no_cors(response)


@pytest.mark.parametrize(
    ("method", "path", "status", "message"),
    [
        ("GET", "/", 404, "not found"),
        ("GET", "/v1/models/", 404, "not found"),  # no slash redirect
        ("POST", "/v1/completions", 404, "not found"),
        ("GET", "/v1/chat/completions/", 404, "not found"),
        ("GET", CHAT, 405, "method not allowed"),
        ("POST", "/v1/models", 405, "method not allowed"),
        ("DELETE", CHAT, 405, "method not allowed"),
    ],
)
async def test_other_routes_and_methods_have_the_openai_error_shape(
    tmp_path: Path, method: str, path: str, status: int, message: str
) -> None:
    env = Env(tmp_path)
    async with client(create_app(env.layer)) as c:
        response = await c.request(method, path)
    assert response.status_code == status
    assert response.json() == err(message)
    assert response.headers["content-type"] == JSON_TYPE
    assert "location" not in response.headers
    no_cors(response)
    assert env.calls() == 0


async def test_models_is_the_openai_list_of_the_layer(tmp_path: Path) -> None:
    env = Env(tmp_path)
    async with client(create_app(env.layer)) as c:
        response = await c.get("/v1/models")
    assert response.status_code == 200
    assert response.headers["content-type"] == JSON_TYPE
    assert response.json() == {
        "object": "list",
        "data": [
            {"id": "m1", "object": "model", "owned_by": "a"},
            {"id": "m2", "object": "model", "owned_by": "a"},
            {"id": "m3", "object": "model", "owned_by": "b"},
        ],
    }
    no_cors(response)


# --- the local token ------------------------------------------------------------------------------


TOKEN = "s3cret-token"


@pytest.mark.parametrize(
    "authorization",
    [
        None,
        "Bearer wrong",
        f"Bearer {TOKEN}x",
        f"Basic {TOKEN}",
        TOKEN,
        "Bearer",
        f"Bearer  {TOKEN}",
    ],
)
async def test_a_missing_or_wrong_token_is_401_with_no_hint(
    tmp_path: Path, authorization: str | None
) -> None:
    env = Env(tmp_path)
    headers = {} if authorization is None else {"Authorization": authorization}
    async with client(create_app(env.layer, local_token=TOKEN)) as c:
        post = await c.post(CHAT, content=body(), headers=headers)
        get = await c.get("/v1/models", headers=headers)
    for response in (post, get):
        assert response.status_code == 401
        assert response.json() == err("a valid local token is required")
        assert response.headers["www-authenticate"] == "Bearer"
    assert env.calls() == 0


@pytest.mark.parametrize("scheme", ["Bearer", "bearer", "BEARER"])
async def test_the_right_token_is_served(tmp_path: Path, scheme: str) -> None:
    env = Env(tmp_path)
    async with client(create_app(env.layer, local_token=TOKEN)) as c:
        response = await c.post(
            CHAT, content=body(), headers={"Authorization": f"{scheme} {TOKEN}"}
        )
    assert response.status_code == 200
    assert response.content == b'{"ok":true}'
    assert len(env.a.calls) == 1


async def test_two_authorization_headers_are_401(tmp_path: Path) -> None:
    env = Env(tmp_path)
    auth = (b"authorization", f"Bearer {TOKEN}".encode())
    raw = Raw([body()])
    app = create_app(env.layer, local_token=TOKEN)
    await app(scope([GOOD_HOST, auth, auth]), raw.receive, raw.send)
    assert (raw.status(), raw.reads, env.calls()) == (401, 0, 0)


async def test_a_token_refusal_never_reads_the_body(tmp_path: Path) -> None:
    env = Env(tmp_path)
    raw = Raw([body()])
    await create_app(env.layer, local_token=TOKEN)(scope([GOOD_HOST]), raw.receive, raw.send)
    assert (raw.status(), raw.reads) == (401, 0)


async def test_without_a_token_an_authorization_header_is_ignored(tmp_path: Path) -> None:
    env = Env(tmp_path)
    async with client(create_app(env.layer)) as c:
        response = await c.post(CHAT, content=body(), headers={"Authorization": "Bearer anything"})
    assert response.status_code == 200
    [(raw, _)] = env.a.calls
    assert raw == body()


def test_an_empty_token_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="local_token"):
        create_app(Env(tmp_path).layer, local_token="")


# --- body size ------------------------------------------------------------------------------------


def padded(size: int) -> bytes:
    """A valid request body of exactly `size` bytes."""
    base = body(pad="")
    raw = body(pad="x" * (size - len(base)))
    assert len(raw) == size
    return raw


async def test_a_body_of_exactly_the_limit_reaches_the_upstream(tmp_path: Path) -> None:
    env = Env(tmp_path)
    raw = padded(MAX_BODY_BYTES)
    async with client(create_app(env.layer)) as c:
        response = await c.post(CHAT, content=raw)
    assert response.status_code == 200
    [(sent, _)] = env.a.calls
    assert sent == raw


async def test_a_content_length_over_the_limit_is_413(tmp_path: Path) -> None:
    env = Env(tmp_path)
    async with client(create_app(env.layer)) as c:
        response = await c.post(CHAT, content=padded(MAX_BODY_BYTES + 1))
    assert response.status_code == 413
    assert response.json() == err("the request body is larger than 8 MiB")
    assert env.calls() == 0


async def test_a_chunked_body_over_the_limit_is_413_as_it_streams(tmp_path: Path) -> None:
    env = Env(tmp_path)
    sent = 0

    async def parts() -> AsyncIterator[bytes]:
        nonlocal sent
        for _ in range(20):
            sent += 1
            yield b"x" * (1024 * 1024)

    async with client(create_app(env.layer)) as c:
        response = await c.post(CHAT, content=parts())
    assert response.status_code == 413
    assert response.json() == err("the request body is larger than 8 MiB")
    assert sent == 9  # refused at the first part past the limit, not after all 20
    assert env.calls() == 0


async def test_a_lying_content_length_does_not_lift_the_limit(tmp_path: Path) -> None:
    env = Env(tmp_path)
    parts = [b"x" * (4 * 1024 * 1024)] * 3
    raw = Raw(parts)
    headers = [GOOD_HOST, (b"content-length", b"10")]
    await create_app(env.layer)(scope(headers), raw.receive, raw.send)
    assert raw.status() == 413
    assert raw.reads == 3  # stopped at the first part past the limit
    assert env.calls() == 0


async def test_a_bad_content_length_is_400(tmp_path: Path) -> None:
    env = Env(tmp_path)
    raw = Raw([body()])
    headers = [GOOD_HOST, (b"content-length", b"abc")]
    await create_app(env.layer)(scope(headers), raw.receive, raw.send)
    assert raw.status() == 400
    assert json.loads(raw.body()) == err("the Content-Length header is not a number")
    assert env.calls() == 0


# --- chat completions -----------------------------------------------------------------------------


async def test_the_body_is_passed_byte_for_byte_and_the_reply_comes_back(tmp_path: Path) -> None:
    env = Env(tmp_path)
    request = b'{"model": "m1",   "messages": [{"role": "user", "content": "h\\u00e9"}]}'
    env.a.feeds.append(
        Feed(
            b'{"id": "x", ',
            b'"usage": {"total_tokens": 2}}',
            headers={
                "content-type": JSON_TYPE,
                "x-llmgw-profile": "p",
                "retry-after": "3",
                "set-cookie": "a=1",
                "x-secret": "no",
                "content-length": "999",
            },
        )
    )
    async with client(create_app(env.layer)) as c:
        response = await c.post(CHAT, content=request)
    assert response.status_code == 200
    assert response.content == b'{"id": "x", "usage": {"total_tokens": 2}}'
    assert response.headers["content-type"] == JSON_TYPE
    assert response.headers["x-llmgw-profile"] == "p"
    assert response.headers["retry-after"] == "3"
    for absent in ("set-cookie", "x-secret", "server"):
        assert absent not in response.headers
    assert response.headers.get("content-length") != "999"
    no_cors(response)
    [(sent, _)] = env.a.calls
    assert sent == request
    assert env.a.feeds == [] and env.layer._active["a"] == 0


async def test_an_upstream_error_status_and_body_pass_through(tmp_path: Path) -> None:
    env = Env(tmp_path)
    upstream_body = b'{"error": {"message": "nope", "type": "rate_limit_error"}}'
    env.a.feeds.append(Feed(upstream_body, status=429, headers={"content-type": JSON_TYPE}))
    async with client(create_app(env.layer)) as c:
        response = await c.post(CHAT, content=body())
    assert response.status_code == 429
    assert response.content == upstream_body


async def test_the_upstream_header_picks_the_upstream(tmp_path: Path) -> None:
    env = Env(tmp_path)
    async with client(create_app(env.layer)) as c:
        to_b = await c.post(CHAT, content=body(model="m3"), headers={"X-LiteAICLI-Upstream": "b"})
        wrong = await c.post(CHAT, content=body(model="m3"), headers={"X-LiteAICLI-Upstream": "a"})
        unknown = await c.post(CHAT, content=body(), headers={"X-LiteAICLI-Upstream": "zz"})
    assert to_b.status_code == 200
    assert [json.loads(raw)["model"] for raw, _ in env.b.calls] == ["m3"]
    assert env.a.calls == []
    assert wrong.status_code == 400
    assert wrong.json() == err(
        "the requested model is not in upstream 'a''s model list", "liteaicli_model_not_allowed"
    )
    assert unknown.status_code == 400
    assert unknown.json() == err(
        "the X-LiteAICLI-Upstream header names no configured upstream", "invalid_request_error"
    )


async def test_a_repeated_upstream_header_is_400(tmp_path: Path) -> None:
    env = Env(tmp_path)
    up = (b"x-liteaicli-upstream", b"a")
    raw = Raw([body()])
    await create_app(env.layer)(scope([GOOD_HOST, up, up]), raw.receive, raw.send)
    assert raw.status() == 400
    assert json.loads(raw.body()) == err("the X-LiteAICLI-Upstream header is repeated")
    assert env.calls() == 0


@pytest.mark.parametrize(
    ("request_body", "status", "expected"),
    [
        (b"not json", 400, err("the request body is not valid JSON")),
        (b"[]", 400, err("the request body must be a JSON object")),
        (
            body(model="nope"),
            400,
            err("no configured upstream lists the requested model", "liteaicli_model_not_allowed"),
        ),
        (
            body(model="m3", stream=True),
            400,
            err("upstream 'b' does not support `stream`", "liteaicli_unsupported_feature"),
        ),
    ],
)
async def test_layer_errors_have_their_status_and_body(
    tmp_path: Path, request_body: bytes, status: int, expected: dict[str, Any]
) -> None:
    env = Env(tmp_path)
    async with client(create_app(env.layer)) as c:
        response = await c.post(CHAT, content=request_body)
    assert response.status_code == status
    assert response.json() == expected
    assert response.headers["content-type"] == JSON_TYPE
    assert env.calls() == 0


async def test_over_limit_and_busy_are_429(tmp_path: Path) -> None:
    env = Env(tmp_path, config(limits={"daily_requests": 1}, a_concurrency=1))
    env.a.feeds.append(Feed(b"{}", end=False))  # holds the only slot
    async with client(create_app(env.layer)) as c:
        reply = await env.layer.open(body())  # the day's one request, and a's slot
        busy = await c.post(CHAT, content=body())
        over = await c.post(CHAT, content=body(model="m3"))
        await reply.aclose()
    assert busy.status_code == 429
    assert over.status_code == 429
    assert over.json() == err("the daily request limit is reached", "liteaicli_over_limit")
    env2 = Env(tmp_path / "2", config(a_concurrency=1))
    env2.a.feeds.append(Feed(b"{}", end=False))
    async with client(create_app(env2.layer)) as c:
        held = await env2.layer.open(body())
        busy2 = await c.post(CHAT, content=body())
        await held.aclose()
    assert busy2.status_code == 429
    assert busy2.json() == err("upstream 'a' is busy", "liteaicli_busy")


async def test_an_unreachable_upstream_is_502(tmp_path: Path) -> None:
    env = Env(tmp_path)
    env.a.open_raises = UpstreamUnreachable("upstream 'a' could not be reached")
    async with client(create_app(env.layer)) as c:
        response = await c.post(CHAT, content=body())
    assert response.status_code == 502
    assert response.json() == err(
        "upstream 'a' could not be reached", "liteaicli_upstream_unreachable"
    )


async def test_an_unexpected_error_is_500_with_a_fixed_message_and_no_request_text_logged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    env = Env(tmp_path)
    env.a.open_raises = RuntimeError("secret prompt text")
    caplog.set_level(logging.DEBUG)
    async with client(create_app(env.layer)) as c:
        response = await c.post(
            CHAT, content=body(messages=[{"role": "user", "content": "PROMPT"}])
        )
    assert response.status_code == 500
    assert response.json() == err("internal error", "liteaicli_error")
    assert "RuntimeError" in caplog.text
    assert "secret prompt text" not in caplog.text
    assert "PROMPT" not in caplog.text
    assert env.layer._active["a"] == 0


# --- streaming ------------------------------------------------------------------------------------


async def test_a_streamed_reply_passes_through_byte_for_byte(tmp_path: Path) -> None:
    env = Env(tmp_path)
    parts = [ev(n=1), b'data: {"n"', b": 2}\n\n", b"data: [DONE]\n\n"]
    feed = Feed(*parts, headers={**SSE, "x-llmgw-profile": "p", "x-other": "no"})
    env.a.feeds.append(feed)
    async with client(create_app(env.layer)) as c:
        response = await c.post(CHAT, content=body(stream=True))
    assert response.status_code == 200
    assert response.headers["content-type"] == "text/event-stream"
    assert response.headers["x-llmgw-profile"] == "p"
    assert "x-other" not in response.headers
    assert response.content == b"".join(parts)
    assert feed.closed == 1
    assert env.layer._active["a"] == 0


async def test_chunks_are_sent_as_they_arrive(tmp_path: Path) -> None:
    env = Env(tmp_path)
    feed = Feed(ev(n=1), headers=SSE, end=False)
    env.a.feeds.append(feed)
    raw = Raw([body(stream=True)])
    task = asyncio.create_task(create_app(env.layer)(scope([GOOD_HOST]), raw.receive, raw.send))
    await asyncio.wait_for(raw.first_body.wait(), 2)
    assert raw.status() == 200
    assert raw.body() == ev(n=1)  # sent before the upstream ended
    feed.push(b"data: [DONE]\n\n", END)
    await asyncio.wait_for(task, 2)
    assert raw.body() == ev(n=1) + b"data: [DONE]\n\n"
    assert raw.sent[-1] == {"type": "http.response.body", "body": b"", "more_body": False}


async def test_a_client_disconnect_closes_the_reply_and_frees_the_slot(tmp_path: Path) -> None:
    env = Env(tmp_path)
    feed = Feed(ev(n=1), headers=SSE, end=False)  # the upstream never ends by itself
    env.a.feeds.append(feed)
    raw = Raw([body(stream=True)])
    task = asyncio.create_task(create_app(env.layer)(scope([GOOD_HOST]), raw.receive, raw.send))
    await asyncio.wait_for(raw.first_body.wait(), 2)
    assert env.layer._active["a"] == 1
    raw.disconnect.set()
    await asyncio.wait_for(task, 2)
    assert feed.closed == 1
    assert env.layer._active["a"] == 0
    assert not any(m.get("more_body") is False for m in raw.sent)


async def test_a_disconnect_before_the_first_chunk_also_closes_the_reply(tmp_path: Path) -> None:
    env = Env(tmp_path)
    feed = Feed(headers=SSE, end=False)  # nothing ever arrives
    env.a.feeds.append(feed)
    raw = Raw([body(stream=True)])
    task = asyncio.create_task(create_app(env.layer)(scope([GOOD_HOST]), raw.receive, raw.send))
    for _ in range(100):
        if env.layer._active["a"] == 1:
            break
        await asyncio.sleep(0.01)
    raw.disconnect.set()
    await asyncio.wait_for(task, 2)
    assert (feed.closed, env.layer._active["a"], raw.sent) == (1, 0, [])


def capped(tmp_path: Path) -> Env:
    cfg = parse(
        {
            "upstreams": {
                "a": {"kind": "http", "base_url": "http://127.0.0.1:1", "models": ["m1"]}
            },
            "limits": {"max_reply_bytes": 1024},
        }
    )
    return Env(tmp_path, cfg)


FIRST = b"data: " + b"x" * 600 + b"\n\n"


async def test_over_limit_on_the_first_chunk_is_a_clean_429(tmp_path: Path) -> None:
    env = capped(tmp_path)
    env.a.feeds.append(Feed(FIRST + FIRST, headers=SSE))
    async with client(create_app(env.layer)) as c:
        response = await c.post(CHAT, content=body(stream=True))
    assert response.status_code == 429
    assert response.json() == err("the reply exceeds max_reply_bytes", "liteaicli_over_limit")
    assert env.layer._active["a"] == 0


async def test_over_limit_mid_stream_raises_from_the_app_without_ending_the_body(
    tmp_path: Path,
) -> None:
    env = capped(tmp_path)
    feed = Feed(FIRST, FIRST, b"data: [DONE]\n\n", headers=SSE)
    env.a.feeds.append(feed)
    raw = Raw([body(stream=True)])
    with pytest.raises(server.StreamBrokeOff) as caught:
        await create_app(env.layer)(scope([GOOD_HOST]), raw.receive, raw.send)
    assert caught.value.__suppress_context__  # the cause's text is not printed with it
    assert raw.status() == 200
    assert raw.body() == FIRST
    assert not any(m.get("more_body") is False for m in raw.sent)
    assert (feed.closed, env.layer._active["a"]) == (1, 0)


def test_over_limit_mid_stream_is_an_incomplete_response_at_a_real_client(
    tmp_path: Path,
) -> None:
    env = capped(tmp_path)
    env.a.feeds.append(Feed(FIRST, FIRST, b"data: [DONE]\n\n", headers=SSE))
    got = b""
    with serve_on_loopback(lambda port: create_app(env.layer, port=port)) as port:
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", headers=JSON_HEADERS) as c:
            with c.stream("POST", CHAT, content=body(stream=True)) as response:
                assert response.status_code == 200
                with pytest.raises(httpx.RemoteProtocolError):
                    for part in response.iter_raw():
                        got += part
    assert got == FIRST
    assert b"[DONE]" not in got
    assert env.layer._active["a"] == 0


# --- run ------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "host",
    [
        "0.0.0.0",
        "::",
        "",
        "192.168.1.10",
        "127.0.0.2",
        "::ffff:127.0.0.1",
        "example.com",
        "localhost",  # A10 (M10): a name may resolve anywhere; only the two literals bind
    ],
)
def test_run_refuses_a_non_loopback_host_before_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, host: str
) -> None:
    def no_server(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("a server was configured")

    monkeypatch.setattr(uvicorn, "Config", no_server)
    monkeypatch.setattr(uvicorn, "Server", no_server)
    with pytest.raises(ValueError, match="loopback"):
        run(Env(tmp_path).layer, host=host)


@pytest.mark.parametrize("host", ["127.0.0.1", "::1"])
def test_run_configures_uvicorn_for_loopback_and_closes_the_layer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    host: str,
) -> None:
    seen: list[uvicorn.Config] = []

    async def fake_serve(self: uvicorn.Server, sockets: Any = None) -> None:
        seen.append(self.config)

    monkeypatch.setattr(uvicorn.Server, "serve", fake_serve)
    env = Env(tmp_path)
    run(env.layer, host=host, port=8799)
    [cfg] = seen
    assert (cfg.host, cfg.port) == (host, 8799)
    assert cfg.proxy_headers is False
    assert cfg.server_header is False
    assert env.a.closed and env.b.closed
    assert "LITEAICLI_LOCAL_TOKEN" in capsys.readouterr().err


def test_run_with_a_token_prints_no_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def fake_serve(self: uvicorn.Server, sockets: Any = None) -> None:
        return None

    monkeypatch.setattr(uvicorn.Server, "serve", fake_serve)
    run(Env(tmp_path).layer, local_token=TOKEN)
    assert capsys.readouterr().err == ""


async def test_a_declared_length_over_the_limit_is_refused_before_reading(tmp_path: Path) -> None:
    env = Env(tmp_path)
    raw = Raw([body()])
    headers = [GOOD_HOST, (b"content-length", str(MAX_BODY_BYTES + 1).encode())]
    await create_app(env.layer)(scope(headers), raw.receive, raw.send)
    assert (raw.status(), raw.reads, env.calls()) == (413, 0, 0)


async def test_a_failing_send_mid_stream_still_closes_the_reply(tmp_path: Path) -> None:
    env = Env(tmp_path)
    feed = Feed(ev(n=1), ev(n=2), headers=SSE, end=False)
    env.a.feeds.append(feed)
    raw = Raw([body(stream=True)])

    async def send(message: MutableMapping[str, Any]) -> None:
        await raw.send(message)
        if message["type"] == "http.response.body":
            raise OSError("the socket went away")

    with pytest.raises(server.StreamBrokeOff):
        await create_app(env.layer)(scope([GOOD_HOST]), raw.receive, send)
    assert (feed.closed, env.layer._active["a"]) == (1, 0)


async def test_a_websocket_is_closed_without_reaching_a_route(tmp_path: Path) -> None:
    env = Env(tmp_path)
    raw = Raw()
    ws = {**scope([GOOD_HOST], method="GET", path="/v1/models"), "type": "websocket"}
    await create_app(env.layer)(ws, raw.receive, raw.send)
    assert raw.sent == [{"type": "websocket.close", "code": 1008}]
    assert raw.reads == 0


# --- final fix wave -------------------------------------------------------------------------------


def _post_raw(port: int, raw: bytes, *, content_type: bytes = b"application/json") -> bytes:
    head = (
        f"POST {CHAT} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n".encode()
        + b"Content-Type: "
        + content_type
        + f"\r\nContent-Length: {len(raw)}\r\n\r\n".encode()
    )
    return head + raw


def test_a_disconnect_while_open_is_pending_cancels_it_and_frees_the_slot(
    tmp_path: Path,
) -> None:
    """A3: a non-streamed cli call runs entirely inside `open`; a client leaving must stop it."""
    import socket
    import threading

    from tests.layer_fakes import FakeUpstream

    env = Env(tmp_path)
    entered = threading.Event()
    cancelled = threading.Event()

    async def hangs(self: FakeUpstream, raw: bytes, parsed: Any) -> Any:
        entered.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    env.a.open = hangs.__get__(env.a)  # type: ignore[method-assign]
    with serve_on_loopback(lambda port: create_app(env.layer, port=port)) as port:
        sock = socket.create_connection(("127.0.0.1", port))
        try:
            sock.sendall(_post_raw(port, body()))
            assert entered.wait(5)
        finally:
            sock.close()
        assert cancelled.wait(5)
        for _ in range(500):
            if env.layer._active["a"] == 0:
                break
            threading.Event().wait(0.01)
    assert env.layer._active["a"] == 0
    from lite_aicli.upstreams.log import read_tail

    [line] = read_tail(env.state, 10)
    assert (line.status, line.error) == (499, "cancelled")


async def test_a_json_reply_over_the_limit_in_two_chunks_is_a_clean_429(tmp_path: Path) -> None:
    """A6: a non-SSE reply is held whole before the response starts."""
    env = capped(tmp_path)
    feed = Feed(b'{"a":"' + b"x" * 600, b"y" * 600 + b'"}')
    env.a.feeds.append(feed)
    raw = Raw([body()])
    await create_app(env.layer)(scope([GOOD_HOST]), raw.receive, raw.send)
    assert raw.status() == 429
    assert json.loads(raw.body()) == err(
        "the reply exceeds max_reply_bytes", "liteaicli_over_limit"
    )
    assert (feed.closed, env.layer._active["a"]) == (1, 0)


async def test_a_json_reply_in_several_chunks_is_sent_whole_with_its_length(
    tmp_path: Path,
) -> None:
    env = Env(tmp_path)
    env.a.feeds.append(Feed(b'{"a":', b"1}", headers={"content-type": "application/json"}))
    raw = Raw([body()])
    await create_app(env.layer)(scope([GOOD_HOST]), raw.receive, raw.send)
    assert raw.status() == 200
    bodies = [m for m in raw.sent if m["type"] == "http.response.body"]
    assert bodies == [{"type": "http.response.body", "body": b'{"a":1}', "more_body": False}]
    assert (b"content-length", b"7") in raw.sent[0]["headers"]


@pytest.mark.parametrize(
    "content_type",
    [b"text/plain", b"application/x-www-form-urlencoded", None, b"application/jsonx", b""],
    ids=["text", "form", "missing", "jsonx", "empty"],
)
async def test_a_post_that_is_not_json_is_415_before_the_body_is_read(
    tmp_path: Path, content_type: bytes | None
) -> None:
    """A7."""
    env = Env(tmp_path)
    raw = Raw([body()])
    await create_app(env.layer)(
        scope([GOOD_HOST], content_type=content_type), raw.receive, raw.send
    )
    assert (raw.status(), raw.reads, env.calls()) == (415, 0, 0)
    assert json.loads(raw.body()) == err("the request body must be application/json")


async def test_two_content_types_are_415(tmp_path: Path) -> None:
    env = Env(tmp_path)
    raw = Raw([body()])
    headers = [GOOD_HOST, (b"content-type", b"application/json")]
    await create_app(env.layer)(scope(headers), raw.receive, raw.send)
    assert (raw.status(), raw.reads, env.calls()) == (415, 0, 0)


@pytest.mark.parametrize(
    "content_type", [b"application/json", b"application/json; charset=utf-8", b"Application/JSON"]
)
async def test_json_with_parameters_is_accepted(tmp_path: Path, content_type: bytes) -> None:
    env = Env(tmp_path)
    raw = Raw([body()])
    await create_app(env.layer)(
        scope([GOOD_HOST], content_type=content_type), raw.receive, raw.send
    )
    assert (raw.status(), env.calls()) == (200, 1)


def test_a_body_that_stalls_is_408_at_the_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A9: the body is read under a deadline (30 s; shortened here)."""
    import socket

    assert server.BODY_TIMEOUT_S == 30.0
    monkeypatch.setattr(server, "BODY_TIMEOUT_S", 0.3)
    env = Env(tmp_path)
    with serve_on_loopback(lambda port: create_app(env.layer, port=port)) as port:
        sock = socket.create_connection(("127.0.0.1", port))
        sock.settimeout(5)
        try:
            request = _post_raw(port, body())
            sock.sendall(request[:-5])  # the body never completes
            answer = b""
            while b"\r\n\r\n" not in answer or not answer.endswith(b"}"):
                part = sock.recv(65536)
                if not part:
                    break
                answer += part
        finally:
            sock.close()
    head, _, payload = answer.partition(b"\r\n\r\n")
    assert head.startswith(b"HTTP/1.1 408 ")
    assert json.loads(payload) == err("the request body did not arrive in time")
    assert env.calls() == 0


def test_run_bounds_connections_and_keep_alive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[uvicorn.Config] = []

    async def fake_serve(self: uvicorn.Server, sockets: Any = None) -> None:
        seen.append(self.config)

    monkeypatch.setattr(uvicorn.Server, "serve", fake_serve)
    run(Env(tmp_path).layer, local_token=TOKEN)
    [cfg] = seen
    assert (cfg.limit_concurrency, cfg.timeout_keep_alive) == (64, 5)


@pytest.mark.parametrize("port", [0, -1, 65536, 70000])
def test_run_refuses_a_port_outside_the_range_before_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, port: int
) -> None:
    def no_server(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("a server was configured")

    monkeypatch.setattr(uvicorn, "Config", no_server)
    monkeypatch.setattr(uvicorn, "Server", no_server)
    with pytest.raises(ValueError, match=r"1\.\.65535"):
        run(Env(tmp_path).layer, port=port)


async def test_the_ignored_params_header_reaches_the_client(tmp_path: Path) -> None:
    """B1 (M1)."""
    env = Env(tmp_path)
    headers = {"content-type": "application/json", "x-liteaicli-ignored-params": "seed"}
    env.a.feeds.append(Feed(b"{}", headers=headers))
    async with client(create_app(env.layer)) as c:
        response = await c.post(CHAT, content=body())
    assert response.status_code == 200
    assert response.headers["x-liteaicli-ignored-params"] == "seed"


def test_a_cut_stream_logs_no_traceback_at_the_default_level(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """B2 (M4): the cut is a warning line of ours, not uvicorn's "Exception in ASGI application"."""
    env = capped(tmp_path)
    env.a.feeds.append(Feed(FIRST, FIRST, b"data: [DONE]\n\n", headers=SSE))
    uvicorn_error = logging.getLogger("uvicorn.error")
    with serve_on_loopback(lambda port: create_app(env.layer, port=port), log_level="info") as port:
        uvicorn_error.addHandler(caplog.handler)  # after uvicorn configured its loggers
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{port}", headers=JSON_HEADERS) as c:
                with c.stream("POST", CHAT, content=body(stream=True)) as response:
                    with pytest.raises(httpx.RemoteProtocolError):
                        for _ in response.iter_raw():
                            pass
            for _ in range(200):  # the server thread logs after the client saw the cut
                if env.layer._active["a"] == 0:
                    break
                threading.Event().wait(0.01)
            threading.Event().wait(0.1)
        finally:
            uvicorn_error.removeHandler(caplog.handler)
    from_uvicorn = [r for r in caplog.records if r.name == "uvicorn.error"]
    assert [r for r in from_uvicorn if r.levelno >= logging.ERROR] == []
    assert all(r.exc_info is None for r in from_uvicorn)
    assert any("broke off" in r.getMessage() for r in caplog.records)
