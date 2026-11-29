"""The installed wheel works from a clean environment (CI `package` job, design §14 L2).

Against a stdlib fake OpenAI-compatible server on an ephemeral loopback port: the risk notice is
required and accepted, `Local.from_config` answers non-streamed and streamed, `liteaicli serve`
answers JSON and SSE and refuses a request without the token or with an `Origin`, and
`liteaicli status` counts the four requests. Uses only the installed package and the standard
library. Run with `python -I` from outside the repository, so the installed package is the one
imported; it writes only into a temporary directory (HOME points there for the subprocesses).
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.metadata import version
from pathlib import Path
from typing import Any, ClassVar

import lite_aicli
from lite_aicli import ConfigError, Local

MODEL = "smoke-model"
TOKEN = "smoke-token"
PIECES = ["hello", " from", " the fake"]
ANSWER = "".join(PIECES)
USAGE = {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}


def check(ok: bool, what: str) -> None:
    if not ok:
        raise SystemExit(f"smoke: FAIL: {what}")


# --- the fake upstream ----------------------------------------------------------------------------


def _chunk(delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
    return {
        "id": "s1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": MODEL,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }


class FakeOpenAI(BaseHTTPRequestHandler):
    """`GET /v1/models` and `POST /v1/chat/completions`, JSON or SSE (HTTP/1.0: SSE ends at
    the close)."""

    seen: ClassVar[list[dict[str, Any]]] = []

    def log_message(self, format: str, *args: Any) -> None:
        return None

    def _send(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path != "/v1/models":
            self._send(404, "application/json", b'{"error": {"message": "not found"}}')
            return
        listing = {"object": "list", "data": [{"id": MODEL, "object": "model"}]}
        self._send(200, "application/json", json.dumps(listing).encode())

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeOpenAI.seen.append(body)
        if body.get("stream") is not True:
            reply = {
                "id": "r1",
                "object": "chat.completion",
                "created": 1,
                "model": MODEL,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": ANSWER},
                        "finish_reason": "stop",
                    }
                ],
                "usage": USAGE,
            }
            self._send(200, "application/json", json.dumps(reply).encode())
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        events = [_chunk({"role": "assistant", "content": ""})]
        events += [_chunk({"content": piece}) for piece in PIECES]
        events.append(_chunk({}, "stop"))
        if (body.get("stream_options") or {}).get("include_usage"):
            events.append({**_chunk({}), "choices": [], "usage": USAGE})
        for event in events:
            self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
            self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")


# --- helpers --------------------------------------------------------------------------------------


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port: int = sock.getsockname()[1]
        return port


def stream_text(events: list[dict[str, Any]]) -> list[str]:
    return [
        e["choices"][0]["delta"]["content"]
        for e in events
        if e.get("choices") and e["choices"][0]["delta"].get("content")
    ]


_NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def call(
    url: str, body: dict[str, Any] | None = None, headers: dict[str, str] | None = None
) -> tuple[int, str, bytes]:
    """(status, content type, body) of one request; HTTP errors are answers, not exceptions."""
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(url, data=data, headers=headers or {})
    if data is not None:
        request.add_header("Content-Type", "application/json")
    try:
        with _NO_PROXY.open(request, timeout=30) as response:
            return response.status, response.headers.get("Content-Type", ""), response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.headers.get("Content-Type", ""), exc.read()


def sse_events(raw: bytes) -> tuple[list[dict[str, Any]], bool]:
    """The `data:` objects of an SSE body, and whether it ended with `[DONE]`."""
    data = [line[5:].strip() for line in raw.decode().splitlines() if line.startswith("data:")]
    done = bool(data) and data[-1] == "[DONE]"
    return [json.loads(d) for d in data if d != "[DONE]"], done


def liteaicli(env: dict[str, str], cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    exe = Path(sys.executable).parent / "liteaicli"
    return subprocess.run(
        [str(exe), *args], env=env, cwd=cwd, capture_output=True, text=True, timeout=60, check=False
    )


# --- the checks -----------------------------------------------------------------------------------


async def through_local(config: Path, state: Path) -> None:
    aicli = Local.from_config(config, state_dir=state)
    try:
        request = {"model": MODEL, "messages": [{"role": "user", "content": "hi"}]}
        reply = await aicli.chat_completions(request)
        check(reply["choices"][0]["message"]["content"] == ANSWER, f"Local reply {reply}")
        events = [e async for e in aicli.chat_completions_stream(request)]
        check(stream_text(events) == PIECES, f"Local stream {events}")
    finally:
        await aicli.aclose()


def through_serve(env: dict[str, str], cwd: Path) -> None:
    port = free_port()
    base = f"http://127.0.0.1:{port}/v1"
    auth = {"Authorization": f"Bearer {TOKEN}"}
    log = (cwd / "serve.log").open("w")
    exe = Path(sys.executable).parent / "liteaicli"
    proc = subprocess.Popen(
        [str(exe), "serve", "--port", str(port)], env=env, cwd=cwd, stdout=log, stderr=log
    )
    try:
        deadline = time.monotonic() + 30
        while True:
            check(proc.poll() is None, f"serve exited early: {(cwd / 'serve.log').read_text()}")
            check(time.monotonic() < deadline, "serve did not answer within 30 s")
            try:
                if call(f"{base}/models", headers=auth)[0] == 200:
                    break
            except OSError:
                pass
            time.sleep(0.1)

        request = {"model": MODEL, "messages": [{"role": "user", "content": "hi"}]}
        status, ctype, raw = call(f"{base}/chat/completions", request, auth)
        check(status == 200 and ctype.startswith("application/json"), f"serve JSON {status}")
        check(json.loads(raw)["choices"][0]["message"]["content"] == ANSWER, f"serve JSON {raw!r}")

        status, ctype, raw = call(f"{base}/chat/completions", {**request, "stream": True}, auth)
        check(status == 200 and ctype.startswith("text/event-stream"), f"serve SSE {status}")
        events, done = sse_events(raw)
        check(stream_text(events) == PIECES and done, f"serve SSE {raw!r}")

        status, _, _ = call(f"{base}/chat/completions", request)
        check(status == 401, f"without the token: {status}, expected 401")
        status, _, _ = call(
            f"{base}/chat/completions", request, {**auth, "Origin": "http://evil.example"}
        )
        check(status == 403, f"with an Origin: {status}, expected 403")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log.close()


def main() -> None:
    check(lite_aicli.__version__ == version("lite-aicli"), "__version__ matches the metadata")
    fake = ThreadingHTTPServer(("127.0.0.1", 0), FakeOpenAI)
    threading.Thread(target=fake.serve_forever, daemon=True).start()
    try:
        with tempfile.TemporaryDirectory(prefix="liteaicli-smoke-") as tmp:
            root = Path(tmp)
            home = root / "home"
            state = home / ".local" / "state" / "liteaicli"  # the layer's default under this HOME
            config = root / "config.toml"
            config.write_text(
                "[upstreams.fake]\n"
                'kind = "http"\n'
                f'base_url = "http://127.0.0.1:{fake.server_address[1]}"\n'
                f'models = ["{MODEL}"]\n'
                'features = ["stream"]\n\n'
                "[limits]\n"
                "daily_requests = 100\n"
                "daily_tokens = 100000\n"
            )
            config.chmod(0o600)
            env = {
                **os.environ,
                "HOME": str(home),
                "LITEAICLI_CONFIG": str(config),
                "LITEAICLI_LOCAL_TOKEN": TOKEN,
            }

            try:
                Local.from_config(config, state_dir=state)
                check(False, "Local.from_config ran before the notice was accepted")
            except ConfigError as exc:
                check(exc.key == "notice", f"refusal key {exc.key!r}")
            refused = liteaicli(env, root, "serve", "--port", str(free_port()))
            check(refused.returncode == 2, f"serve before accept-risk exited {refused.returncode}")
            check("liteaicli accept-risk" in refused.stderr, "serve names accept-risk")

            accepted = liteaicli(env, root, "accept-risk")
            check(accepted.returncode == 0, f"accept-risk: {accepted.stderr}")
            check((state / "accepted-notice").is_file(), "the acceptance is recorded")

            asyncio.run(through_local(config, state))
            through_serve(env, root)

            status = liteaicli(env, root, "status")
            check(status.returncode == 0, f"status: {status.stderr}")
            counted = re.search(r"requests (\d+) of 100", status.stdout)
            check(counted is not None and int(counted.group(1)) == 4, f"status: {status.stdout}")
            check(len(FakeOpenAI.seen) == 4, f"the fake upstream saw {len(FakeOpenAI.seen)}")
    finally:
        fake.shutdown()
        fake.server_close()
    summary = {"lite-aicli": version("lite-aicli"), "upstream_requests": len(FakeOpenAI.seen)}
    print(status.stdout, end="")
    print(json.dumps(summary), "ok")


if __name__ == "__main__":
    main()
