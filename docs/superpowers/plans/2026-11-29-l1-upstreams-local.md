# L1: Upstream Layer and Local Entrance Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** An app on the user's computer makes model calls on the user's subscription through `Local` (a
Python call) or `liteaicli serve` (an OpenAI-compatible endpoint on 127.0.0.1:8761), with the user's model
list, concurrency, daily caps and a local log applied, over a `cli` upstream (the L0 Claude driver) or an
`http` upstream (Ollama or another OpenAI-compatible endpoint on loopback).

**Architecture:** A new package `src/lite_aicli/upstreams/` holds configuration, the two upstream kinds, the
usage store and log, and the `Upstreams` layer that every entrance goes through. Every upstream answers in
wire form — a status, headers and an async iterator of body bytes (a JSON body, or SSE) — so the layer
counts bytes the same way for both kinds and the connector (A1) can later carry the bytes unchanged.
`src/lite_aicli/local/` holds `Local` (parses those bytes into dicts) and the Starlette app behind
`liteaicli serve` (passes them through). `src/lite_aicli/cli.py` is the Typer CLI.

**Tech Stack:** Python 3.12, uv, httpx, typer, starlette + uvicorn (extra `serve`), tomllib (stdlib), the L0
driver; pytest + pytest-asyncio + hypothesis, ruff, mypy strict.

**Spec:** `docs/lite-aicli-design.md` — §5.2 (configuration), §5.3 (`http` upstream), §5.4 (driver, already
built), §5.5 (limits and log), §5.6 (local entrance), §2 (layers), §8 rows on the local endpoint, §11, §14 row
L1, §15. `AGENTS.md` rules (notably 3, 4, 5, 6, 8, 9, 10, 11, 14, 15).

## Global Constraints

- Layers (design §2; extend `tests/unit/test_layers.py`): `drivers` and `protocol` import nothing else from
  the package; `upstreams` may import `drivers`; `local` may import `upstreams`; `local`, `connector`, `hub`
  never import each other; `hub` imports neither `drivers` nor `upstreams`; importing `lite_aicli` or
  `lite_aicli.upstreams` must not load `claude_agent_sdk`, `starlette` or `uvicorn` (the Claude upstream
  imports the driver lazily, when built).
- Dependencies, exact pins in the lock: run-time `httpx==0.28.1`, `typer` (pin the version uv resolves and say
  which); extra `serve`: `starlette`, `uvicorn` (pinned the same way); extra `claude` unchanged. Add
  `[project.scripts] liteaicli = "lite_aicli.cli:main"`. Version stays `0.0.0` (the release is L2).
- Errors that leave the layer are `AicliError(status: int, type: str, message: str)` subclasses with
  `.body()` → `{"error": {"message", "type", "param": None, "code": None}}`; messages never carry prompt,
  reply or upstream text (AGENTS rule 15; same discipline as L0).
- The upstream layer is the only place the model list, features, concurrency, caps and the log are applied:
  both entrances (and the connector later) call `Upstreams.open(...)`; nothing else checks them.
- No socket but loopback in tests (`tests/conftest.py`); the `http` upstream is tested against an in-process
  fake ASGI app served on a real loopback port (or `httpx.MockTransport` where a real connection is not the
  point); `serve` is tested with Starlette's/httpx's ASGI transport and once through the official `openai`
  SDK. The real `claude` CLI is never started (the `cli` upstream is tested on the L0 fake SDK).
- Time and paths are injected: the layer takes `clock: Callable[[], datetime]` (aware, local time zone) and
  `state_dir: Path`; tests never touch `~/.config` or `~/.local`.
- Code-facing text in English. Commits: one per task on branch `l1-upstreams-local`, Conventional Commits,
  `git add <paths>` only, each message ending with a blank line and
  `Claude-Session: https://claude.ai/code/session_01Uw8yeXJqKm2LJPs4QFEtr9`. Per-task commits on this branch
  are pre-approved; merge and push are approved by the owner for when the stage is closed.
- Checks, each run on its own with its exit status read: `uv run pytest -q`, `uv run pytest -q -W error`,
  `uv run ruff check`, `uv run ruff format --check`, `uv run mypy`.

## Review Focus

1. A request arriving while another is streaming on the same upstream at `max_concurrency=1` is `busy` at
   once (429), never queued — including on the `cli` upstream, whose driver has its own semaphore (Task 5).
2. Two requests in flight whose estimates together cross `daily_tokens`: the one that crosses is cut, the
   other completes; the day's total afterwards uses reported usage where it came (Task 5).
3. A streamed reply cut by `over_limit` or `max_reply_bytes` through `serve`: the client sees a broken stream
   (no `[DONE]`, no final chunk), never a clean end (Task 7).
4. The usage file is missing, empty, corrupt, from yesterday, or written by a second process at the same
   time: never a crash, never a reset that loses today's count silently (Task 2).
5. `serve` behind `localhost` with a DNS-rebinding `Host`, with an `Origin` header, without the token when
   one is set, and on a non-loopback `--host`: refused in each case (Task 7).

---

### Task 1: Errors and configuration

**Files:** Create `src/lite_aicli/upstreams/__init__.py`, `upstreams/errors.py`, `upstreams/config.py`;
tests `tests/unit/test_upstream_config.py`, `tests/unit/test_upstream_errors.py`; modify `pyproject.toml`
(httpx, typer, extra `serve`, script entry), `tests/unit/test_layers.py`.

**Interfaces (produced):**

```python
# upstreams/errors.py — standard library only
class AicliError(Exception):
    status: int; type: str; message: str
    def __init__(self, message: str) -> None   # status/type are class attributes on subclasses
    def body(self) -> dict[str, Any]
class BadRequest(AicliError):          status, type = 400, "invalid_request_error"
class ModelNotAllowed(AicliError):     status, type = 400, "liteaicli_model_not_allowed"
class UnsupportedFeature(AicliError):  status, type = 400, "liteaicli_unsupported_feature"
class Busy(AicliError):                status, type = 429, "liteaicli_busy"
class OverLimit(AicliError):           status, type = 429, "liteaicli_over_limit"
class UpstreamUnreachable(AicliError): status, type = 502, "liteaicli_upstream_unreachable"
class UpstreamLost(AicliError):        status, type = 502, "liteaicli_upstream_lost"
class ConfigError(Exception)           # bad configuration; message names the key; never AicliError

# upstreams/config.py
FEATURES = frozenset({"tools", "structured", "stream"})
@dataclass(frozen=True) class CliUpstreamConfig:  name: str; driver: Literal["claude"]; models: tuple[str, ...]
                                                  max_concurrency: int = 2; timeout_s: float = 300.0
@dataclass(frozen=True) class HttpUpstreamConfig: name: str; base_url: str; models: tuple[str, ...]
                                                  features: frozenset[str] = frozenset(); max_concurrency: int = 2
                                                  timeout_s: float = 300.0; api_key_env: str | None = None
@dataclass(frozen=True) class Limits:  daily_requests: int | None = None; daily_tokens: int | None = None
                                       max_reply_bytes: int = 4_194_304
@dataclass(frozen=True) class Config:  upstreams: tuple[CliUpstreamConfig | HttpUpstreamConfig, ...]
                                       limits: Limits; log_bodies: bool = False
                                       hub: str | None = None; token_file: str | None = None; path: Path | None = None
def default_path() -> Path            # $LITEAICLI_CONFIG or ~/.config/liteaicli/config.toml
def load(path: Path | None = None) -> Config     # reads TOML (tomllib), then parse()
def parse(data: Mapping[str, Any], *, path: Path | None = None) -> Config
def loopback_host(url: str) -> bool   # host is localhost, 127.0.0.0/8 or ::1
```

Validation (each a `ConfigError` naming the key, e.g. `upstreams.ollama.models`): unknown keys at any level;
at least one upstream; upstream names `^[a-z0-9][a-z0-9_-]{0,31}$`; `kind` is `cli` or `http`; `cli` needs
`driver = "claude"` and takes no `features`/`base_url`/`api_key_env`; `http` needs `base_url` with scheme
`http`/`https` whose host passes `loopback_host` (a name other than `localhost` is refused — no resolution of
arbitrary names); `models` non-empty, strings, unique, and a model may be listed by only one upstream (so
routing by model is unambiguous); `features` ⊆ `FEATURES`; integers ≥ 1; `timeout_s` > 0; `hub`, when
present, `https`/`wss` unless `loopback_host`; `max_reply_bytes` ≥ 1024.

- [ ] Tests first: one per rule above (good config → exact `Config`; each bad case → `ConfigError` whose
  message names the key), the example of design §5.2 parses, `load` on a file, `LITEAICLI_CONFIG` honoured
  (monkeypatched env, tmp file). Errors: every class's `(status, type)` and `body()`.
- [ ] Layer test additions: `lite_aicli.upstreams` imports load no `claude_agent_sdk`, `starlette`, `uvicorn`.
- [ ] Implement, run checks, commit `feat(upstreams): configuration and its validation; the layer's errors`.

### Task 2: Usage store, token estimate, local log

**Files:** Create `upstreams/usage.py`, `upstreams/log.py`; tests `tests/unit/test_usage.py`,
`tests/unit/test_upstream_log.py`.

**Interfaces:**

```python
def estimate_tokens(n_bytes: int) -> int                     # ceil(n_bytes / 3)
class UsageStore:                                            # ~state_dir/usage.json
    def __init__(self, state_dir: Path, clock: Callable[[], datetime]) -> None
    def today(self) -> DayUsage                              # DayUsage(date: str, requests: int, tokens: int)
    def add(self, *, requests: int = 0, tokens: int = 0) -> DayUsage
class UsageLog:                                              # ~state_dir/log.jsonl, one JSON object per line
    def __init__(self, state_dir: Path, *, log_bodies: bool = False) -> None
    def write(self, entry: LogEntry) -> None
@dataclass(frozen=True) class LogEntry: time: str; upstream: str; model: str; status: int
    duration_s: float; tokens: int; tokens_estimated: bool; error: str | None = None
    request: str | None = None; reply: str | None = None    # only filled when log_bodies
def read_tail(state_dir: Path, n: int) -> list[LogEntry]
```

Rules: the day is `clock().date().isoformat()` (local time zone of the aware datetime); a stored day other
than today reads as zero for today (the old day's numbers are kept under its date in the file, one entry per
day, last 31 days). Each `add` is a read-modify-write under `fcntl.flock` on `usage.json.lock`, written to a
temp file and `os.replace`d. A missing or empty file is zero. A corrupt file (not JSON, wrong shape) is moved
aside to `usage.json.corrupt-<timestamp>` and today starts at zero — and `add`/`today` report it once through
a `logging` warning (no text from the file). State dir created with mode 700, files 600. `log_bodies` false →
`request`/`reply` are `None`.

- [ ] Tests first: estimate rounding (0, 1, 3, 4 bytes); add/today; midnight rollover (clock injected: 23:59
  → 00:01 local, totals reset for the new day, old day kept); 31-day retention; missing / empty / corrupt
  file (moved aside, zero, one warning); two `UsageStore` instances on the same dir adding concurrently from
  threads (final total exact); file modes; log line exact JSON; bodies only with `log_bodies`; `read_tail`.
- [ ] Implement, checks, commit `feat(upstreams): daily usage store, token estimate, local log`.

### Task 3: The `http` upstream

**Files:** Create `upstreams/base.py`, `upstreams/http.py`; tests `tests/unit/test_http_upstream.py`,
`tests/fake_openai.py` (an ASGI fake recording requests: JSON reply, SSE reply, slow SSE, reset mid-stream,
redirect, non-UTF-8 body).

**Interfaces:**

```python
# upstreams/base.py
@dataclass class UpstreamReply:
    status: int; headers: dict[str, str]; chunks: AsyncIterator[bytes]
    async def aclose(self) -> None
class Upstream(Protocol):
    name: str; models: tuple[str, ...]; features: frozenset[str]; max_concurrency: int
    async def open(self, body: bytes, parsed: Mapping[str, Any]) -> UpstreamReply
    async def aclose(self) -> None
REPLY_HEADERS = frozenset({"content-type", "retry-after"})   # plus any "x-llmgw-*"

# upstreams/http.py
class HttpUpstream:  # satisfies Upstream
    def __init__(self, config: HttpUpstreamConfig, *, transport: httpx.AsyncBaseTransport | None = None) -> None
```

Behaviour (design §5.3): `POST {base_url}/v1/chat/completions` with the body bytes unchanged; request headers
only `content-type: application/json`, `accept`, and `Authorization: Bearer $api_key_env` when configured
(read at request time; missing variable → `UpstreamUnreachable` naming the variable); no redirects
(`follow_redirects=False`; a 3xx is passed through as a reply, never followed); the host is resolved at
request time (`localhost` → `getaddrinfo`), every resolved address must be loopback, and the request is sent
to that literal address with the original `Host` header, so the address connected to is the checked one;
connect or read failure before the status → `UpstreamUnreachable`; after it → `UpstreamLost` raised from
`chunks`; `timeout_s` bounds the wait for the status (`httpx.Timeout(connect=…, read=None, …)` for streams);
reply headers filtered to `REPLY_HEADERS` and `x-llmgw-*`; `aclose()` on the reply closes the httpx stream.
`features` and `models` come from config. Query strings are never sent.

- [ ] Tests first (fake upstream on a real loopback port via uvicorn in a thread, or `httpx.ASGITransport`
  where the connection itself is not tested): body bytes received exactly; headers received exactly (no
  `Authorization` unless configured; a header the caller might pass never forwarded — the upstream takes only
  bytes); JSON reply and SSE reply passed through chunk-wise; 3xx not followed; reply headers filtered;
  unreachable port → `UpstreamUnreachable`; reset mid-stream → `UpstreamLost` after the first chunks; closing
  the reply early makes the fake see the disconnect; `localhost` resolving to a non-loopback address
  (monkeypatched `getaddrinfo`) → `UpstreamUnreachable`, no connection attempted.
- [ ] Implement, checks, commit `feat(upstreams): the http upstream (loopback only, no redirects, bytes unchanged)`.

### Task 4: The `cli` upstream; a non-finite number is not a written call

**Files:** Create `upstreams/cli.py`; tests `tests/unit/test_cli_upstream.py`; modify
`src/lite_aicli/drivers/claude/prompt.py` and `tests/unit/test_claude_prompt.py` (L0's parked item).

**Interfaces:**

```python
class CliUpstream:  # satisfies Upstream
    def __init__(self, config: CliUpstreamConfig, *, driver: Driver | None = None) -> None
        # driver None → build ClaudeDriver(ClaudeRunner(RunnerOptions(max_concurrency, timeout_s))),
        # importing lite_aicli.drivers.claude.* inside this function only
```

Behaviour: `open` calls the driver. Not streamed → `driver.complete(parsed)`; the reply is `200`,
`content-type: application/json`, one chunk `json.dumps(reply, ensure_ascii=False, separators=(",", ":"))`.
Streamed → `driver.stream(parsed)`; status 200, `content-type: text/event-stream`; each chunk dict becomes
`b"data: " + compact JSON + b"\n\n"`, then `b"data: [DONE]\n\n"` after the last. A `DriverError` before the
first chunk → a reply with `DriverError.status`, `content-type: application/json`, body `err.body()` (design
§5.4: driver errors are replies). A `DriverError` after chunks → `UpstreamLost` from `chunks` (no `[DONE]`).
Always add header `x-liteaicli-ignored-params: <comma-joined driver.ignored(parsed)>` when non-empty.
`features = driver.features`. `aclose()` on the reply closes the driver's stream generator (`aclosing`).

Parked from L0 (design §14 L0 record): `written_calls` must not accept `NaN`, `Infinity` or `-Infinity` in
arguments — use a `json.JSONDecoder(parse_constant=…)` that raises, so such a call has `args=None` and the
reply stays text.

- [ ] Tests first (driver = `ClaudeDriver` on the L0 fake SDK from `tests/fakes.py`, or a tiny fake `Driver`
  where the SDK is not the point): exact bytes of a JSON reply and of an SSE stream including `[DONE]`; a
  400 from parsing is a 400 reply with the driver's body and the fake SDK never called; a 429 from the run is
  a 429 reply; mid-stream failure → chunks then `UpstreamLost`, no `[DONE]`; ignored-params header; closing
  the reply early closes the SDK generator (`fq.closed`); importing `lite_aicli.upstreams.cli` does not load
  the SDK until a `CliUpstream` is built. Prompt: `{"x":NaN}` / `Infinity` → `args is None`, stays text.
- [ ] Implement, checks, commit `feat(upstreams): the cli upstream over the Claude driver; no NaN in written calls`.

### Task 5: The `Upstreams` layer

**Files:** Create `upstreams/layer.py`; tests `tests/unit/test_layer.py`; export from `upstreams/__init__.py`.

**Interfaces:**

```python
class Upstreams:
    def __init__(self, config: Config, *, state_dir: Path | None = None,
                 clock: Callable[[], datetime] | None = None,
                 build: Callable[[UpstreamConfig], Upstream] | None = None) -> None
        # state_dir default ~/.local/state/liteaicli; clock default datetime.now().astimezone()
        # build default: CliUpstream / HttpUpstream by kind
    @property def upstreams(self) -> tuple[Upstream, ...]
    def models(self) -> list[dict[str, Any]]      # OpenAI list items: {"id", "object": "model", "owned_by": upstream name}
    async def open(self, body: bytes, *, upstream: str | None = None) -> UpstreamReply
    async def aclose(self) -> None
```

`open` steps, in this order, each failure raised as the named error before anything reaches an upstream:
1. Parse `body` as a JSON object (`BadRequest` on failure or a non-object; message names `request`).
2. `model` a non-empty string (`BadRequest`).
3. Choose the upstream: by name when `upstream` is given (unknown → `BadRequest` naming the header), else the
   one that lists the model. The model must be in that upstream's `models` (`ModelNotAllowed`).
4. Features: `tools` present and non-empty without `tools`; `response_format.type` in (`json_schema`,
   `json_object`) without `structured`; `stream: true` without `stream` → `UnsupportedFeature` naming it.
5. Caps: today's requests ≥ `daily_requests` → `OverLimit`; today's tokens + in-flight estimates ≥
   `daily_tokens` → `OverLimit`.
6. Concurrency: a per-upstream counter; at `max_concurrency` → `Busy` at once (no waiting).
7. Count the request (`UsageStore.add(requests=1)`), open the upstream.

The returned reply wraps the upstream's: every chunk adds to the request's running estimate
(`estimate_tokens(len(body) + reply bytes so far)`); when today's tokens plus all in-flight estimates reach
`daily_tokens`, or the reply's bytes exceed `max_reply_bytes`, the wrapper closes the upstream reply and raises
`OverLimit` from `chunks`. At the end (normal, error, or early close — always, in `finally`): read reported
usage (non-streamed JSON body `usage.total_tokens`; or the last SSE `data:` object carrying `usage`, found
by scanning complete lines as they pass, without buffering the whole reply), add reported-or-estimate to the
day's tokens, release the concurrency slot, write one `LogEntry` (status, duration, tokens,
`tokens_estimated`, error type if any). Upstream replies with status ≥ 400 pass through as replies (counted,
logged with that status).

- [ ] Tests first, with fake upstreams (an in-test `Upstream` that yields scripted chunks, can be slow, can
  fail) and an injected clock and tmp state dir: each step's error with its exact type and that the fake was
  not called; routing by model and by name; the two `busy` cases (second request while the first streams;
  slot released after normal end, error and early close — a third request succeeds); daily requests cap;
  token cap crossed mid-stream by a stream without usage → `OverLimit` after the first chunks, fake upstream
  sees the close; Review Focus 2 (two in flight, the one that crosses is cut); reported usage replaces the
  estimate (JSON and SSE); `max_reply_bytes`; caps across midnight (clock moved between requests); one log
  line per request with exact fields; `models()` exact list.
- [ ] Implement, checks, commit `feat(upstreams): the layer — routing, model list, features, caps, busy, log`.

### Task 6: `Local`

**Files:** Create `src/lite_aicli/local/__init__.py`, `local/library.py`; modify `src/lite_aicli/__init__.py`
(export `Local` lazily, the error classes); tests `tests/unit/test_local.py`.

**Interfaces:**

```python
class Local:
    def __init__(self, upstreams: Upstreams) -> None
    @classmethod def from_config(cls, path: Path | None = None, **kwargs: Any) -> "Local"   # load() + Upstreams(**kwargs)
    async def chat_completions(self, request: Mapping[str, Any], *, upstream: str | None = None) -> dict[str, Any]
    def chat_completions_stream(self, request: Mapping[str, Any], *, upstream: str | None = None
                                ) -> AsyncGenerator[dict[str, Any], None]
    def models(self) -> list[dict[str, Any]]
    async def aclose(self) -> None
class UpstreamError(AicliError):   # a reply with status >= 400 from an upstream
    def __init__(self, status: int, body: dict[str, Any] | None) -> None   # type from body.error.type or "liteaicli_upstream_error"
```

`chat_completions` requires `stream` absent or false (`BadRequest` otherwise; use the stream method), sends
`json.dumps(request)` through `Upstreams.open`, reads all chunks, returns the parsed JSON on status < 400,
raises `UpstreamError(status, parsed body or None)` otherwise. `chat_completions_stream` sets `stream: true`,
parses SSE `data:` lines into dicts, stops at `[DONE]`, raises `UpstreamLost` if the stream ends without
`[DONE]`, and closes the reply when the consumer closes the generator. Layer errors propagate as raised.
`lite_aicli/__init__.py`: `from lite_aicli import Local` works but does not import the SDK (module-level
`__getattr__`).

- [ ] Tests first (Local over `Upstreams` with fake upstreams, and once over `CliUpstream` + the L0 fake SDK):
  exact dict back; stream dicts in order; missing `[DONE]` → `UpstreamLost`; a 4xx reply → `UpstreamError`
  with status and body; layer errors pass through unchanged; consumer `aclose()` closes the upstream reply;
  `import lite_aicli; lite_aicli.Local` loads no SDK.
- [ ] Implement, checks, commit `feat(local): Local — chat completions over the upstream layer`.

### Task 7: `liteaicli serve` (the local endpoint)

**Files:** Create `local/server.py`; tests `tests/unit/test_local_server.py`; contract test
`tests/contract/test_serve_openai_sdk.py` (official `openai` SDK added to the dev group, exact pin).

**Interfaces:**

```python
DEFAULT_PORT = 8761
def create_app(upstreams: Upstreams, *, port: int = DEFAULT_PORT, local_token: str | None = None) -> Starlette
def run(upstreams: Upstreams, *, host: str = "127.0.0.1", port: int = DEFAULT_PORT,
        local_token: str | None = None) -> None    # refuses a non-loopback host (ValueError) before binding
```

Behaviour (design §5.6): routes `POST /v1/chat/completions`, `GET /v1/models` (OpenAI list shape from
`Upstreams.models()`); everything else 404 in the OpenAI error shape. Before any route: `Host` must be
`127.0.0.1:<port>`, `localhost:<port>` or `[::1]:<port>` (else 421 `invalid_request_error`, message "host not
allowed"); any `Origin` header → 403; no CORS headers ever, and `OPTIONS` is 405; when `local_token` is set,
`Authorization: Bearer <token>` compared with `hmac.compare_digest`, else 401. Body limit 8 MiB (413).
`X-LiteAICLI-Upstream` header passed as `upstream=`. Layer errors → their status and `body()`. A reply is
streamed through as it arrives with its status and filtered headers; when `chunks` raises after the response
started, the server ends the connection without the remaining bytes (the ASGI app raises; uvicorn drops the
connection) — the test asserts the client sees an incomplete stream. Client disconnect closes the reply.
`run` prints a warning to stderr at start when `local_token` is None. `LITEAICLI_LOCAL_TOKEN` is read in
`cli.py`, not here.

- [ ] Tests first (httpx `ASGITransport`, fake upstreams): each guard (Host variants incl. a rebinding name
  with the right port, `Origin`, `OPTIONS`, token missing/wrong/right, 413), no `access-control-*` header on
  any response, routing header, layer errors' status and body exact, `/v1/models` exact, a streamed reply's
  bytes exact, a stream cut by `OverLimit` mid-way is incomplete at the client (Review Focus 3), `run` with
  `host="0.0.0.0"` raises before binding. Contract: the official `openai` SDK against a real uvicorn on a
  loopback port (thread) and a fake upstream — `chat.completions.create`, streamed and not, tool calls.
- [ ] Implement, checks, commit `feat(local): liteaicli serve — the loopback endpoint and its guards`.

### Task 8: The CLI — `serve`, `status`, `doctor`

**Files:** Create `src/lite_aicli/cli.py`, `src/lite_aicli/doctor.py`; tests `tests/unit/test_cli.py`,
`tests/unit/test_doctor.py`.

**Interfaces:** Typer app `main()`. `liteaicli serve [--port 8761] [--config PATH]` → `load` + `Upstreams` +
`server.run` (token from `LITEAICLI_LOCAL_TOKEN`); `liteaicli status [--config PATH]` → today's requests and
tokens against the caps, the last 5 log lines (time, upstream, model, status, tokens), and "connector: not
built yet"; `liteaicli doctor [--config PATH]` → one line per check, exit 1 if any fails.
`doctor.py`: `def run_checks(config_path: Path | None, *, environ: Mapping[str, str]) -> list[Check]` with
`Check(name, status: Literal["ok","warn","fail"], detail)`: config loads (fail with the `ConfigError`
message); config file mode is 600 (warn otherwise); state dir mode 700 (warn); per `cli` upstream: the SDK is
importable and its bundled CLI found, and `claude auth status --json` (run with the driver's scrubbed
environment, in a temp dir, 15 s timeout, no model call) reports logged in — warn when `authMethod` is not
`claude.ai` or `oauth_token` ("this login bills per token; the driver will refuse it"); port the shape of
llm-gateway's `src/llmgw/backends/claude_sdk/check.py` (read it; import nothing from it); per `http`
upstream: `GET /v1/models` answers within 5 s and lists each configured model (warn for a missing one);
scrubbed variables present in the environment → warn listing their names only. CLI holds no logic (rule 8).

- [ ] Tests first: Typer `CliRunner` for each command's exact output and exit code on a tmp config and state
  dir (serve with `run` monkeypatched to record its arguments); doctor checks with `subprocess.run` and the
  http client injected/monkeypatched — never the real CLI.
- [ ] Implement, checks, commit `feat: liteaicli serve, status and doctor`.

### Task 9: Stage close-out (controller)

`/simplify` on `git diff main...HEAD`; a Codex adversarial review `--base main`; a whole-branch review on the
most capable model; one fix wave (+ one more round only for a reproduced security hole); re-run every check;
L1 stage record in design §14 (rule → test, findings, what only L2 can prove) and status lines in the design,
`AGENTS.md`, `README.md`; merge to `main` and push (approved); KB status line.

## Not in this stage

The connector and the hub (A0–A3); the release wheel, smoke script and README install guide (L2); browser
pages calling the endpoint (§9); Windows.
