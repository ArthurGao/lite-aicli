"""The installed wheel works from a clean environment (CI `package` job, design §14 L2).

Against a stdlib fake OpenAI-compatible server on an ephemeral loopback port: the risk notice is
required and accepted, `Local.from_config` answers non-streamed and streamed, `liteaicli serve`
answers JSON and SSE and refuses a request without the token or with an `Origin`, and
`liteaicli status` counts the four requests. Then the tunnel (design §14 A3): a pairing token
from `liteaicli hub token create`, `liteaicli hub serve` and `liteaicli connect` as subprocesses on
loopback (an `http` upstream to the same fake), and one call through the facade, with the official
`openai` SDK when it is installed in this environment, else with httpx; both stop on SIGTERM with
exit 0. Needs the `serve`, `connect` and `hub` extras.

Uses only the installed package, its dependencies and the standard library. Run with `python -I`
from outside the repository, so the installed package is the one imported; it writes only into a
temporary directory (HOME points there for the subprocesses). Every subprocess has a hard
timeout and is killed on the way out, whatever ends the script (a failed check, an exception,
SIGTERM, or the overall deadline).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.metadata import version
from pathlib import Path
from typing import IO, Any, ClassVar

import httpx

import lite_aicli
from lite_aicli import ConfigError, Local

MODEL = "smoke-model"
TOKEN = "smoke-token"
PIECES = ["hello", " from", " the fake"]
ANSWER = "".join(PIECES)
USAGE = {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}
ACCOUNT = "smoke"
FACADE_KEY = "smoke-facade-key-" + "f" * 32  # hub serve asks for at least 32 characters
OVERALL_S = 180  # the whole script; past it every child is killed and the script exits 1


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


# --- subprocesses that cannot outlive the script ----------------------------------------------

_CHILDREN: list[subprocess.Popen[bytes]] = []


def _kill_group(proc: subprocess.Popen[bytes]) -> None:
    """SIGKILL the child's process group (its own session), so nothing it started survives."""
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(proc.pid, signal.SIGKILL)


def kill_children() -> None:
    """Kill every child's process group (idempotent; safe from the watchdog thread)."""
    for proc in _CHILDREN:
        _kill_group(proc)
    for proc in _CHILDREN:
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass


def spawn(
    args: list[str], env: dict[str, str], cwd: Path, log: IO[bytes]
) -> subprocess.Popen[bytes]:
    """Start `liteaicli` in a session of its own; it is registered before anything else runs."""
    exe = Path(sys.executable).parent / "liteaicli"
    proc = subprocess.Popen(
        [str(exe), *args],
        env=env,
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        stdout=log,
        stderr=log,
        start_new_session=True,
    )
    _CHILDREN.append(proc)
    return proc


Watched = list[tuple[subprocess.Popen[bytes], str, Path]]


def wait_until(
    ready: Callable[[], bool], what: str, watched: Watched, timeout_s: float = 30
) -> None:
    """Poll `ready` every 0.1 s until it holds (an OSError counts as not yet); fail as soon as a
    watched child exits, or after `timeout_s` with the last watched child's log."""
    deadline = time.monotonic() + timeout_s
    while True:
        for proc, name, log in watched:
            check(proc.poll() is None, f"{name} exited early: {log.read_text()}")
        if time.monotonic() >= deadline:
            check(False, f"{what} within {timeout_s:g} s: {watched[-1][2].read_text()}")
        try:
            if ready():
                return
        except OSError:
            pass
        time.sleep(0.1)


def stop(proc: subprocess.Popen[bytes], what: str, log: Path, *, uvicorn: bool = False) -> None:
    """SIGTERM, then a clean exit within 15 s (killed otherwise): exit 0, or for a uvicorn
    server a graceful shutdown ending in the signal itself (uvicorn 0.55.0 re-raises a captured
    SIGTERM once it has shut down, `Server.capture_signals`, so the process ends by SIGTERM)."""
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
    try:
        code = proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        _kill_group(proc)
        proc.wait()
        check(False, f"{what} did not stop within 15 s of SIGTERM: {log.read_text()}")
    text = log.read_text()
    graceful = "Application shutdown complete." in text and "Finished server process" in text
    clean = code == 0 or (uvicorn and code == -signal.SIGTERM and graceful)
    check(clean, f"{what} exited {code} on SIGTERM: {text}")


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
    log_path = cwd / "serve.log"
    with log_path.open("wb") as log:
        proc = spawn(["serve", "--port", str(port)], env, cwd, log)
        wait_until(
            lambda: call(f"{base}/models", headers=auth)[0] == 200,
            "serve did not answer",
            [(proc, "serve", log_path)],
        )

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
        stop(proc, "serve", log_path, uvicorn=True)  # a failure above leaves it to main's kill


def facade_call(base: str) -> tuple[str, dict[str, str], str]:
    """(content, X-LiteAICLI-* headers, client) of one call through the facade; never a proxy
    (each client is built with `trust_env=False`)."""
    request: dict[str, Any] = {"model": MODEL, "messages": [{"role": "user", "content": "hi"}]}
    try:
        import httpx2  # the openai SDK's own HTTP client
        import openai
    except ImportError:
        with httpx.Client(trust_env=False, timeout=30) as http:
            reply = http.post(
                f"{base}/chat/completions",
                json=request,
                headers={"Authorization": f"Bearer {FACADE_KEY}"},
            )
        check(reply.status_code == 200, f"facade {reply.status_code}: {reply.text}")
        content = reply.json()["choices"][0]["message"]["content"]
        headers, client = dict(reply.headers), "httpx"
    else:
        with httpx2.Client(trust_env=False, timeout=30) as http2:
            sdk = openai.OpenAI(base_url=base, api_key=FACADE_KEY, max_retries=0, http_client=http2)
            raw = sdk.chat.completions.with_raw_response.create(**request)
            content = raw.parse().choices[0].message.content or ""
            headers, client = dict(raw.headers), "openai"
    ours = {k.lower(): v for k, v in headers.items() if k.lower().startswith("x-liteaicli-")}
    return content, ours, client


def through_hub(env: dict[str, str], root: Path, fake_port: int) -> str:
    """Pair, serve the hub, connect, call through the facade, stop both; the client used."""
    hub_port = free_port()
    token_store = root / "hub-tokens.json"
    created = liteaicli(
        env,
        root,
        "hub",
        "token",
        "create",
        "--account",
        ACCOUNT,
        "--label",
        "smoke",
        "--file",
        str(token_store),
    )
    check(created.returncode == 0, f"hub token create: {created.stderr}")
    token = created.stdout.strip()
    check(token.startswith("lac_") and token not in created.stderr, "the token printed once")
    token_file = root / "token"
    token_file.write_text(token + "\n")
    token_file.chmod(0o600)
    connect_config = root / "connect.toml"
    connect_config.write_text(
        f'hub = "http://127.0.0.1:{hub_port}/connect"\n'
        f'token_file = "{token_file}"\n\n'
        "[upstreams.fake]\n"
        'kind = "http"\n'
        f'base_url = "http://127.0.0.1:{fake_port}"\n'
        f'models = ["{MODEL}"]\n'
    )
    connect_config.chmod(0o600)

    hub_log_path, connect_log_path = root / "hub.log", root / "connect.log"
    hub_env = {**env, "LITEAICLI_FACADE_KEY": FACADE_KEY}
    connect_env = {k: v for k, v in env.items() if k != "LITEAICLI_TOKEN"}
    base = f"http://127.0.0.1:{hub_port}/a/{ACCOUNT}/v1"
    with hub_log_path.open("wb") as hub_log, connect_log_path.open("wb") as connect_log:
        hub = spawn(
            ["hub", "serve", "--port", str(hub_port), "--tokens", str(token_store)],
            hub_env,
            root,
            hub_log,
        )
        connector = spawn(
            ["connect", "--config", str(connect_config)], connect_env, root, connect_log
        )
        # The facade lists the models once the connector is attached (503 until then).
        auth = {"Authorization": f"Bearer {FACADE_KEY}"}
        listed: list[bytes] = []

        def attached() -> bool:
            status, _, raw = call(f"{base}/models", headers=auth)
            listed[:] = [raw]
            return status == 200

        wait_until(
            attached,
            "no connector attached",
            [(hub, "hub serve", hub_log_path), (connector, "connect", connect_log_path)],
        )
        check(json.loads(listed[0])["data"][0]["id"] == MODEL, f"facade models {listed[0]!r}")

        content, headers, client = facade_call(base)
        check(content == ANSWER, f"facade reply {content!r}")
        expected = {
            "x-liteaicli-account": ACCOUNT,
            "x-liteaicli-upstream": "fake",
            "x-liteaicli-connector": version("lite-aicli"),
        }
        check(headers == expected, f"facade headers {headers}")

        # A failure above leaves both children to main's kill.
        stop(connector, "connect", connect_log_path)
        stop(hub, "hub serve", hub_log_path, uvicorn=True)
    logged = connect_log_path.read_text()
    check(f"connected to the hub as account {ACCOUNT}" in logged, f"connect log: {logged}")
    for name in (hub_log_path, connect_log_path):
        check(token not in name.read_text(), f"{name.name} holds no token")
    return client


def _on_sigterm(signum: int, frame: object) -> None:
    raise SystemExit(f"smoke: FAIL: stopped by signal {signum}")


def _watchdog() -> None:
    print(f"smoke: FAIL: over {OVERALL_S} s; killing every child", file=sys.stderr, flush=True)
    kill_children()
    os._exit(1)


def main() -> None:
    signal.signal(signal.SIGTERM, _on_sigterm)
    watchdog = threading.Timer(OVERALL_S, _watchdog)
    watchdog.daemon = True
    watchdog.start()
    try:
        run_checks()
    finally:
        watchdog.cancel()
        kill_children()


def run_checks() -> None:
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

            client = through_hub(env, root, fake.server_address[1])
            check(len(FakeOpenAI.seen) == 5, f"the fake upstream saw {len(FakeOpenAI.seen)}")
            sent = {"model": MODEL, "messages": [{"role": "user", "content": "hi"}]}
            check(
                FakeOpenAI.seen[-1] == sent, f"the tunnel changed the body: {FakeOpenAI.seen[-1]}"
            )
    finally:
        fake.shutdown()
        fake.server_close()
    summary = {
        "lite-aicli": version("lite-aicli"),
        "upstream_requests": len(FakeOpenAI.seen),
        "facade_client": client,
    }
    print(status.stdout, end="")
    print(json.dumps(summary), "ok")


if __name__ == "__main__":
    main()
