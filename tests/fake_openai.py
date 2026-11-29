"""An in-process fake OpenAI-compatible server on a real loopback port (for the http upstream)."""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import uvicorn


class FakeOpenAI:
    """Behaviour is chosen by the `model` field of the JSON body (nothing else is forwarded).

    The streaming modes pause `pace_s` seconds between chunks; it is 0 unless a test needs
    pacing (separate reads, a reset after the first chunk, a stream longer than a timeout).
    """

    def __init__(self) -> None:
        self.pace_s = 0.0
        self.requests: list[dict[str, Any]] = []
        self.disconnected = threading.Event()
        self.first_chunk_sent = threading.Event()
        self.port = 0

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            return
        body = b""
        while True:
            message = await receive()
            body += message.get("body", b"")
            if not message.get("more_body"):
                break
        self.requests.append(
            {
                "method": scope["method"],
                "path": scope["path"],
                "query": scope["query_string"],
                "headers": [(k.decode(), v.decode()) for k, v in scope["headers"]],
                "body": body,
            }
        )
        try:
            mode = json.loads(body).get("model", "json")
        except ValueError:
            mode = "json"

        async def start(status: int, headers: list[tuple[bytes, bytes]]) -> None:
            await send({"type": "http.response.start", "status": status, "headers": headers})

        async def chunk(data: bytes, more: bool = True) -> None:
            await send({"type": "http.response.body", "body": data, "more_body": more})

        json_type = (b"content-type", b"application/json")
        sse_type = (b"content-type", b"text/event-stream")
        if mode == "json":
            await start(
                200,
                [
                    json_type,
                    (b"x-llmgw-profile", b"p"),
                    (b"x-secret", b"no"),
                    (b"retry-after", b"7"),
                ],
            )
            await chunk(b'{"ok": true}', False)
        elif mode == "sse":
            await start(200, [sse_type])
            for data in (b'data: {"n": 1}\n\n', b'data: {"n": 2}\n\n', b"data: [DONE]\n\n"):
                await chunk(data)
                await asyncio.sleep(self.pace_s)
            await chunk(b"", False)
        elif mode == "slow":
            await start(200, [sse_type])
            await chunk(b'data: {"n": 1}\n\n')
            self.first_chunk_sent.set()
            while (await receive())["type"] != "http.disconnect":
                pass
            self.disconnected.set()
        elif mode == "reset":
            await start(200, [sse_type])
            await chunk(b'data: {"n": 1}\n\n')
            await asyncio.sleep(self.pace_s)
            raise RuntimeError("fake upstream reset")
        elif mode == "redirect":
            await start(
                302, [(b"location", b"/elsewhere"), (b"set-cookie", b"r=1; Path=/"), json_type]
            )
            await chunk(b'{"moved": true}', False)
        elif mode == "cookie":
            await start(200, [json_type, (b"set-cookie", b"planted=1; Path=/")])
            await chunk(b"{}", False)
        elif mode == "hang":
            while (await receive())["type"] != "http.disconnect":
                pass
        elif mode == "longstream":
            await start(200, [sse_type])
            for _ in range(3):
                await chunk(b"data: x\n\n")
                await asyncio.sleep(self.pace_s)
            await chunk(b"", False)
        elif mode in ("gzip", "identity", "br, identity"):
            await start(200, [json_type, (b"content-encoding", mode.encode())])
            await chunk(b'{"coded": "secret"}', False)
        elif mode == "binary":
            await start(200, [(b"content-type", b"application/octet-stream")])
            await chunk(b"\xff\xfe\x00\x80", False)
        else:
            await start(404, [json_type])
            await chunk(b"{}", False)


@contextmanager
def serve_fake() -> Iterator[FakeOpenAI]:
    app = FakeOpenAI()
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=0, lifespan="off", log_level="critical")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        if not thread.is_alive():
            raise RuntimeError("fake server did not start")
        threading.Event().wait(0.01)
    app.port = server.servers[0].sockets[0].getsockname()[1]
    try:
        yield app
    finally:
        server.should_exit = True
        thread.join(timeout=5)
