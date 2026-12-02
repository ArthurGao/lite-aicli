# lite-aicli design document

**Status: A0–A3 done (2026-11-30): v0.2.0 — the connector (`liteaicli connect`) and the hub (connect
endpoint, pairing tokens, the OpenAI-compatible facade, `liteaicli hub serve`) on top of L2's v0.1.0 for local
use (the Claude driver, the upstream layer, `Local`, `serve` / `status` / `doctor` / `accept-risk`); every test
on fakes and loopback, the smoke script on the installed wheel (§14 A0–A3 record). A4 done 2026-11-30: host A
mounts the hub and serves roles through the connector, accepted on the owner's machine (§14 A4 record). W1 and A5
done 2026-12-01: **v0.3.0** — the user's side on Windows (§15 item 8) and the headless drivers `codex` and `gemini`
(§5.4, §14 A5 record). 2026-12-02: **v0.3.1** — the `gemini` driver runs Antigravity CLI (`agy`), since Google stopped
serving personal accounts through Gemini CLI (§3, §5.4, §14 A5 follow-up). Next: A6, then D0–D1. Repository github.com/ArthurGao/lite-aicli (public, §0). The first host is a
personal learning web app that brings its own LLM layer (host A below, §12).**
When this document conflicts with the code, update it in the same change and say why in the commit.

## 0. Decision log

The reasons for a decision are written only here; other sections cite this one (§0). "owner" means the owner
decided; "proposed" means it was the drafting judgment, followed until the owner overrules it, and then changed
here.

| Date | Decision | Who | Reason |
| --- | --- | --- | --- |
| 2026-11-29 | Build lite-aicli: a hosted web app's model calls are served by the AI CLI subscription its user is logged in to on their own computer | owner | The owner and a few friends use host A; each already pays for Claude / ChatGPT / Gemini / Copilot subscriptions and does not want to pay API fees on top |
| 2026-11-29 | Shape: a **connector** on the user's computer dials out to a **hub** inside the host; the hub hands the host an OpenAI-compatible endpoint | proposed | The host's model calls happen in its backend and background jobs, not in the browser, so "the page calls localhost" cannot serve them; the user's computer has no public address and should open no port |
| 2026-11-29 | Audience: the owner and a few friends, each with their own subscription on their own computer. No public sign-up | owner | The vendors' terms restrict third-party products that run on consumer subscriptions (§3). The owner read the terms and accepts the risk at this scale; a wider audience needs the terms read again first |
| 2026-11-29 | One host instance with several accounts is the target, built later; v1 runs with one account per instance. The hub's protocol, token store and endpoint are keyed by account from the first stage | owner | Several accounts in the host is a separate, larger project in the host's own repository; keying by account now costs a path segment and avoids a protocol change later |
| 2026-11-29 | **The connector wraps the official CLI itself; llm-gateway is not needed.** A user installs one thing, `liteaicli`, next to the CLI they are signed in to. (Overrules the first draft, which forwarded to an llm-gateway on the user's loopback) | owner | "With liteaicli there is no need for the gateway; one of the two is enough. What is wrapped is the CLI's call." Three installs is too much for a friend, and a second project in the path hides what this one is for |
| 2026-11-29 | **Three layers: drivers, the local entrance, the connector + hub.** The driver (an official CLI as one plain model call) is the core and is usable by itself; an app on the same computer calls it directly and needs neither connector nor hub; the tunnel is a layer on top for apps hosted elsewhere | owner | An app that runs locally has no distance to cross. The first draft made the driver an inner part of the connector, which hid the piece every use needs |
| 2026-11-29 | Build order: drivers and the local entrance first (v0.1.0), then the connector and hub (v0.2.0) | owner | The driver is the hard and risky part; with the local entrance it can be proved on a real subscription on one machine before any tunnel exists |
| 2026-11-29 | The Claude driver drives the CLI through the official Claude Agent SDK (which starts the `claude` binary as a subprocess), not by parsing `claude -p` output | proposed | Host A needs the model's tool calls handed back and not run, and structured output. The SDK can do both (a hook that defers every tool call; `output_format`); the bare command line cannot hand a call back. llm-gateway measured this route and its edge cases (its design §7.3, §8.5); the driver is written from those notes, with its own tests. No code is imported from llm-gateway |
| 2026-11-29 | The `http` upstream (forward to an OpenAI-compatible endpoint on the user's loopback) stays as a second upstream kind | proposed | It is small, it serves Ollama and a user who already runs a gateway, and it is the simplest thing to test the tunnel with before a driver exists |
| 2026-11-29 | Drivers for Codex, Gemini CLI and Copilot CLI follow the Claude driver, each declaring only what it can really do | proposed | A driver that cannot hand tool calls back says so in its feature list instead of imitating them |
| 2026-11-29 | Agent mode (the CLI works in a folder on the user's computer, a local web API) is designed in outline (§9) and built only when a host needs it | proposed | Host A needs model calls only. Agent mode is where the security cost is (a web page reaching a process with file access), so it should not ship unused |
| 2026-11-29 | No fallback and no queue in the hub: connector offline is an error the host sees at once | proposed | Workspace rule (no fallback chain); a silent switch to a paid API key would spend the owner's money for a friend's request. Waiting and retrying belong to the host's job runtime |
| 2026-11-29 | The repository is public; hosts are not named in it. (Overrules the draft, which proposed a private repository because the mechanism sits in a grey area of the vendors' terms) | owner | "Public is fine." Friends can then install the release wheel by its URL with no GitHub access. The audience decision is unchanged: the README says who it is for and whose risk it is, and nothing here promotes it as a way around API fees |
| 2026-11-29 | v1 carries `/v1/chat/completions` and `/v1/models` only; `/v1/messages` is left out | proposed | Host A calls an OpenAI-compatible endpoint. On llm-gateway's Messages path `output_config` is accepted and ignored and streaming is refused, so one feature list per upstream would promise things that path does not do (design review, 2026-11-29) |
| 2026-11-29 | The user lists the models an upstream may serve; the connector refuses any other | proposed | An upstream can reach more than the user means to offer: a dearer model on the subscription, or (on an `http` upstream) a profile billed by API key. Without the list a host could name one (design review) |
| 2026-11-29 | Support every way a user can bring their own AI subscription, not only the local connector: the connector (Claude / ChatGPT subscriptions, needs a local install), GitHub Copilot through its official SDK and GitHub sign-in (nothing to install), the user's own chat app connected to the host over MCP (nothing to install), and local agent mode (§1 "Channels") | owner | What is wanted is "each user uses their own subscription instead of API calls"; requiring three local installs is a high bar for friends, and the channels differ in what the friend already pays for |
| 2026-11-29 | The facade is the one thing a host calls; which channel serves an account is the account's setting, invisible to the host's role layer | proposed | A host should not branch on how a user pays. Adding a channel must not change a host |
| 2026-11-29 | Not supported: keeping a user's CLI sign-in on the host's server so that nothing is installed locally | proposed | It is the one variant the terms name outright ("may not collect, store, or intermediate Claude.ai credentials or session tokens", §3), and it makes the host's operator the keeper of friends' credentials. Unlike the connector, there is no reading of the terms under which it is the user's own use. The owner may overrule this |
| 2026-11-29 | The `copilot` channel is built last, after everything else in §14 | owner | "Copilot last; the others first" |
| 2026-11-29 | The Copilot channel starts with a spike before any design of it is fixed | proposed | The Copilot SDK is an agent SDK, not a model endpoint: whether it can pass client-side tool calls and structured output through, and how use is counted, is unknown (§15) |
| 2026-11-29 | The close-out is the same as the other lite modules: `/simplify` → read-only Codex review → fix or write down the rejection reason → re-run every check | owner | Workspace convention ("the same requirements as the others") |

## 1. Overview

### What it is

lite-aicli lets an application make its model calls on the AI subscription its user is signed in to, through
the vendor's official CLI, instead of on an API key. It has three layers; each one works without the ones
after it.

1. **Drivers.** A driver turns one chat-completions request into one run of an official CLI (Claude Code
   first) held to a plain model call: none of the CLI's own tools, one turn, an empty working directory, the
   subscription only (§5.4). This is the core.
2. **The local entrance.** For an app on the same computer as the CLI: a Python call
   (`lite_aicli.Local`), or `liteaicli serve`, an OpenAI-compatible endpoint on `127.0.0.1` for apps in any
   language (§5.6). Nothing else is needed.
3. **The connector and the hub.** For an app hosted somewhere else (a VM, a container), which cannot reach
   the user's computer. The **connector** (`liteaicli connect`) runs on the user's computer, opens one
   outbound WebSocket to the host and keeps it open; it opens no port. The **hub** (`lite_aicli.hub`) is an
   ASGI app the host mounts: it accepts connector connections and offers the host an OpenAI-compatible
   endpoint per account. A call to that endpoint is carried to that account's connector, run on a driver
   there, and streamed back (§4, §5.1, §6).

```
app on the same computer                 app hosted elsewhere

  app                                      host backend + workers
   │ Python call, or HTTP on loopback        │ HTTP (loopback): …/aicli/a/<account>/v1
   ▼                                         ▼
  local entrance                           hub ◄──── wss, dialled out by ──── connector   (user's computer)
   ▼                                                                             ▼
  upstreams: model list, caps, log         (same from here down)              upstreams
   ▼                                                                             ▼
  driver ──► official CLI, signed in                                          driver ──► official CLI
```

Between an entrance and a driver sits the **upstream layer**: the user's list of allowed models, daily caps,
concurrency and the local log (§5.2, §5.5). It is the same code for both entrances, so a user's limits hold
however a request arrived.

### Channels

A **channel** is one way a user's own subscription ends up doing the work. The owner wants all of them (§0);
they are built in the order of §14.

| Channel | The user installs | Replaces the host's API calls | Works while the user's computer is off | Where it is built |
| --- | --- | --- | --- | --- |
| `local` | the official CLI + `liteaicli`; the app itself runs on that computer | yes | n/a | here (§5.4–§5.6), v0.1 |
| `connector` | the official CLI (most already have it) + `liteaicli` | yes | no | here (§4–§6), v0.2 |
| `copilot` | nothing: signs in with GitHub in the host | yes, if the spike holds (§9) | yes | here, behind the same facade (§6.6, §9) |
| `mcp` | nothing: adds the host as a connector in their own Claude / ChatGPT app | no: the thinking happens in the chat app; the host serves tools and data | n/a | in the host (§9); lite-aicli adds nothing |
| agent mode | official CLI + the connector | no: the CLI works in a folder as an agent | no | here (§9), when a host needs it |

The first three serve the same request: a chat completion, at the local entrance or at the facade. The other two are
different products from the host's point of view and are outlined in §9.

### Goals

1. An app changes one provider entry (a base URL), local or hosted, to move a role from an API key to a
   user's subscription.
2. Tool calls, structured output and streaming pass through unchanged when the upstream supports them.
3. Nothing on the user's computer is reachable from outside it (the connector dials out; the local endpoint
   is loopback only), and no credential ever leaves it or is read by lite-aicli.
4. The user can see what their subscription was used for and cap it.
5. Failure is visible: offline, over the cap, unsupported feature and timeout are distinct errors.

### Non-goals (v1)

- Not a model gateway: it picks no model, routes between no vendors and counts no cost; the host's role layer
  does. It speaks one wire format (OpenAI chat completions) and a driver translates that to its CLI.
- No agent mode and no file access (§9, later). The local endpoint is for programs on the computer, not for
  pages in a browser: a web page calling it is refused (§5.6) until that case is designed (§9).
- No Anthropic Messages endpoint (§0); it is added when a host needs it, with features declared per path.
- No accounts, sign-up or billing of its own: the host owns identity; lite-aicli only checks pairing tokens.
- No high availability: one hub process holds the connections (§6.7).

### Anti-goals

These would make the project a failure even if it worked:

- Reading, copying or relaying a subscription credential or session token, or imitating an official client.
- A hub that can make the connector do anything other than a model call on an allowed upstream.
- A request silently served by another model, account or billing path than the one the host named.
- Growing into something offered to the public as "use the API without paying for it".

### Terms

| Term | Meaning |
| --- | --- |
| host | The web application that mounts the hub and makes model calls |
| account | The host's name for one user; one account has at most one live connector |
| connector | The process on the user's computer that dials out to a hub |
| local entrance | `lite_aicli.Local` and `liteaicli serve`: how an app on the same computer calls a driver |
| upstream | What the connector runs a request on: a CLI driver (`cli`, §5.4) or a loopback HTTP endpoint (`http`, §5.3) |
| driver | The code that turns one chat-completions request into one run of an official CLI and back |
| pairing token | The secret a connector presents to the hub; issued per account by the host's operator |
| facade | The hub's OpenAI-compatible HTTP endpoint for the host |

## 2. Layers

```
lite_aicli/
  drivers/      one module per CLI: claude (v0.1), others (A5)     claude-agent-sdk (extra `claude`)
  upstreams/    configuration, model list, caps, concurrency, log;
                the `http` upstream                                httpx
  local/        `Local` (library) and the loopback server          starlette, uvicorn (extra `serve`)
  protocol/     frames, codec, version negotiation,
                strict JSON and header rules                       no I/O, standard library only
  connector/    WebSocket client                                   websockets
  hub/          ASGI app: connect endpoint, facade, tokens,
                channels/                                          starlette, uvicorn (extra `hub`)
  cli.py        Typer: serve / connect / status / doctor / hub …   no logic (rule 8)
  common.py     ASGI plumbing, error body, bind check, async race   standard library only
```

Imports go one way: `drivers` ← `upstreams` ← `local` and `connector`; `protocol` ← `upstreams`, `connector`
and `hub` (`upstreams` takes the shared header rules, strict-JSON helpers and hello's limits from it);
`common` ← `upstreams`, `local`, `connector` and `hub`.
`drivers` and `protocol` import nothing else from the package; `local`, `connector` and `hub` never import
each other; `hub` imports neither `drivers` nor `upstreams` (a host does not install a CLI's SDK). A test
checks each of these. `common` imports nothing from the package; every layer but `drivers` and `protocol` may
import it (`drivers` keeps its own copies, so it stays standalone). lite-aicli depends on no lite module.

## 3. Compliance boundary

Read on 2026-11-29. Policies change; the README keeps "basis + date checked" per channel, and a change of
audience (§0) or a new channel means reading the current terms again before any code.

| Channel | What the vendor says | What lite-aicli does |
| --- | --- | --- |
| Claude subscription | Claude Code legal page: third-party developers may not "offer Claude.ai login into their own applications, or … route requests through Free, Pro, Max, or Ultra plan credentials on behalf of their users", and may not "collect, store, or intermediate Claude.ai credentials or session tokens". The same page says this does not prevent an end user from signing in to the unmodified Claude Code binary with their own subscription. The Agent SDK overview: "Unless previously approved, Anthropic does not allow third party developers to offer claude.ai login or rate limits for their products" | Runs the user's own, unmodified `claude` binary through the official Agent SDK, on the user's computer. Never sees a credential. A host that routes its requests this way for other people is inside the first sentence; the owner accepts that for a few friends (§0) |
| ChatGPT subscription | No official statement found that permits or forbids third-party use of "Sign in with ChatGPT"; the auth page recommends API keys for automation (read again 2026-12-01: unchanged) | A5: the unmodified `codex` binary in its non-interactive mode (`codex exec`), on the user's own computer. Grey area |
| Gemini through Antigravity CLI | Read 2026-12-02. Google stopped serving personal accounts (free, AI Pro, Ultra) through Gemini CLI on 2026-06-18 ("This client is no longer supported for Gemini Code Assist for individuals"; measured on the owner's account) and names Antigravity CLI the successor. Antigravity's Additional Terms §6 forbid "repurposing the Antigravity harness to act as a raw model proxy for an external agent loop or inference backend" and using its OAuth tokens outside its runtime; they permit "using the Antigravity CLI in headless mode" and "calling it as a tool or subagent from another harness". Violations "may result in suspension of your Antigravity access", with no effect on the Google account | 2026-12-02: the unmodified `agy` binary in headless mode (stream-json), never its tokens. **This is the use §6 forbids**; owner 2026-12-02: built anyway, with the warning (risk notice version 3, a doctor warning on every run, host A's warning before switching to it). Accepted live on the owner's free plan |
| Gemini CLI (until 2026-12-02) | Terms page: directly accessing the services powering Gemini CLI using third-party software is a violation. Read again 2026-12-01: unchanged, and Google's developer forum has many 2026 reports of 403 suspensions of accounts used through third-party tools (user reports, no official statement) | A5: the unmodified `gemini` binary, never the backing service. Owner 2026-12-01: offered **with the warning** (risk notice version 2, a doctor warning on every run, and host A warns again before switching to it); tested against a fake CLI only, never on the owner's account |
| GitHub Copilot | Official Copilot SDK; authentication by the CLI's stored login or by the developer's own GitHub OAuth app; a Copilot subscription is required | Not in v1. A5 uses the official SDK |
| API keys, Ollama | Standard use | Forwarded like any other upstream; the key stays in the upstream's environment on the user's computer |

Hard limits that follow (rules in `AGENTS.md`):

- lite-aicli never opens a credential file, never handles an OAuth flow and never sets an auth header for a
  vendor. Signing in happens in the vendor's own tool, before the connector starts.
- Only unmodified official binaries and SDKs. No dependency that imitates a client.
- One connector serves one person's own subscription. A pairing token is for the person whose computer runs
  the connector; a hub never shares one account's connector with another account.
- The risk falls on the user's account (rate limits, suspension). The README says so in its first screen, and
  `liteaicli connect` prints it on first run and asks for a yes.

## 4. Protocol

One WebSocket per connector, JSON text frames, one JSON object per frame. A frame has `t` (type) and, where
it belongs to a request, `id`.

### 4.1 Handshake

The connector opens `wss://<host>/aicli/connect` with `Authorization: Bearer <pairing token>` and
`Sec-WebSocket-Protocol: liteaicli.v1`. A hub that will not serve the connection accepts the upgrade and closes
it at once, before reading any frame, with a close code from §4.5: 4401 (unknown or revoked token) or 4426 (no
common protocol version). Closing after the upgrade instead of answering 401 keeps the behaviour the same on
every ASGI server (not all can answer a WebSocket upgrade with an HTTP status). The connector refuses to dial
`ws://` unless the hub address is loopback; the hub cannot see whether TLS was used in front of it (§6.2).

After the upgrade the connector sends `hello`, the hub answers `welcome`:

```json
{"t": "hello", "connector": "0.1.0", "upstreams": [
  {"name": "claude", "kind": "cli", "models": ["claude-sonnet-5-5"],
   "features": ["tools", "structured", "stream"], "max_concurrency": 2}]}
{"t": "welcome", "account": "default", "hub": "0.1.0", "ping_s": 20}
```

`models` comes from the connector's configuration (§5.2): the models the user allows. `features` is what the
upstream can do: fixed by the driver for a `cli` upstream, configured for an `http` one (an OpenAI-compatible
endpoint does not report it).

*As built (A1)*: the connector does **not** check its upstreams at connect time (the `GET /v1/models` and
driver checks were dropped: an upstream that is down at connect time may be up by the first request, and
`liteaicli doctor` runs those checks on demand). It encodes its `hello` once before dialing; a configuration
the codec would refuse is a configuration error (exit 2), and the configuration itself already refuses what
`hello` cannot carry (§5.2). On 4426: a hub that knows none of the offered versions selects no subprotocol and
closes 4426 at once. The connector, seeing no subprotocol, closes 4400 and then reads the close frame the hub
sent (bounded by its close timeout): a 4426 that came first or crossed its own close stops it (exit 4, §4.5);
an echo of its 4400, or no close frame, reconnects with backoff.

### 4.2 Request and reply

```
hub → connector   {"t":"request","id":"r1","upstream":"claude","method":"POST",
                   "path":"/v1/chat/completions","headers":{…},"body":"<utf-8 JSON text>"}
connector → hub   {"t":"head","id":"r1","status":200,"headers":{…}}
connector → hub   {"t":"chunk","id":"r1","data":"<utf-8 text>"}        zero or more
connector → hub   {"t":"end","id":"r1"}
connector → hub   {"t":"error","id":"r1","code":"…","status":502,"type":"…","message":"…"}
                                                                    ends the request: before `head`, or after it (§4.3)
hub → connector   {"t":"cancel","id":"r1"}
both              {"t":"ping"} / {"t":"pong"}
```

- Bodies are text: chat requests and replies are JSON or SSE. Binary bodies are not supported in v1; a
  non-UTF-8 upstream reply is `error` with code `unsupported_body`.
- `headers` is an allowlist in both directions (§5.3); everything else is dropped by the sender.
- A streamed reply is carried chunk by chunk as the upstream produced it; the connector does not parse SSE.
- The states of a request, as the hub sees them: *sent* → (`head`) → *streaming* → (`end`) → *done*. In
  *sent* the connector may answer `head` or `error`; in *streaming* it may send `chunk`, `end` or `error`.
  Every request ends with exactly one of `end` or `error` from the connector, or a `cancel` from the hub.
- **An `error` in *streaming*, whatever its code, cuts the reply**: the hub closes the host's HTTP response
  without its final chunk (§6.3). There is no other way to end a reply that has begun and failed, and a
  failed reply must never look complete. A `head` or `chunk` in the wrong state is a `protocol` error for
  that request and has the same effect.
- `cancel` makes the connector close the upstream request. Frames for that `id` already on the way may still
  arrive; the receiver drops frames for an `id` it has finished with, without an error.
- Either side closes the socket when no frame (including `pong`) arrived for `3 × ping_s`.
- Limits, checked by the receiver: a frame is at most 9 MiB; a request body at most 8 MiB, in one frame; a
  `chunk` carries at most 64 KiB. A reply has no total limit.
  *As built*: the body travels as a JSON string, so its escaping counts against the 9 MiB frame: a body under
  8 MiB whose escaping pushes the frame over 9 MiB cannot be sent, and the facade answers it 413. `hello`
  carries at most 16 upstreams, 64 models and 8 features each, labels of 1–128 characters without control
  characters and `max_concurrency` ≤ 1024; the configuration takes these numbers from the codec (§5.2). A
  `request` path is `/v1` or under it, with no `%`, `;`, `#`, backslash or control character, and its part
  before `?` must equal its `posixpath.normpath` (no `//`, `.` or `..` segment, no trailing `/`): defense in
  depth, since the connector compares the raw path to its allowlist exactly and the `http` upstream builds its
  URL from the configuration.
- **One slow reader must not stall the socket.** The hub never stops reading the socket: each request has a
  bounded buffer between the socket and the host's HTTP response (4 MiB). When the host reads so slowly that
  the buffer fills, the hub cancels that request alone and cuts its stream (§6.3 `slow_consumer`); pings and
  the other requests are unaffected.

### 4.3 Errors

`error.code` is one of a fixed list; the facade maps each to an HTTP status and an OpenAI-shaped error body
with `error.type = "liteaicli_<code>"` (§6.3).

| Code | Raised by | Meaning |
| --- | --- | --- |
| `upstream_unknown` | connector | The request names an upstream the connector does not have |
| `not_allowed` | connector | Method or path is outside the upstream's allowlist |
| `over_limit` | connector | A cap of §5.5 is reached: before `head` when the day's cap is already used up, after it when this reply crossed a cap |
| `busy` | connector | `max_concurrency` requests are already running |
| `upstream_unreachable` | connector | The local endpoint refused the connection or timed out before a reply began |
| `upstream_lost` | connector | The local endpoint's reply broke off after `head` (connection reset, read timeout) |
| `unsupported_body` | connector | Reply is not text (found from the headers before `head`, or from the bytes after it) |
| `protocol` | either | A frame of a known type that breaks §4 (missing field, over a limit). With an `id` it fails that request only; without one the sender closes the socket with 4400 |

*As built (A0–A2)*: an `error` frame also carries `status` (an integer, 400–599) and `type` (the library
error's type string), and the codes extend this list with `bad_request`, `model_not_allowed`,
`unsupported_feature`, `usage_unavailable` and `upstream_error`, one per L1 error the upstream layer can raise.
The connector fills `status` and `type` from its own error; **the hub ignores a frame's `status`, `type` and
`message`** and answers from its own table, one fixed status, `liteaicli_<code>` type and message per code
(§6.3): a connector that holds a stolen token must not choose what the host's code sees, nor inject text into
the host's errors.

An HTTP error from the upstream is **not** an `error` frame: it is a normal `head` with that status, passed
through, so the host sees the upstream's own 429 or 400 unchanged.

### 4.4 Versions

The subprotocol name carries the major version. Within a major version, unknown fields are ignored and
unknown frame types are dropped and logged, whether or not they carry an `id`: a newer peer may add a frame
type, and an older one must survive it. A connector and a hub of different minor versions must work together;
a test runs the previous release's recorded frames against the current code from v0.2 on.

### 4.5 Close codes

| Code | Sent by | Meaning | The connector then |
| --- | --- | --- | --- |
| 4400 | either | Protocol error without a request to pin it on | reconnects with backoff |
| 4401 | hub | Token unknown or revoked (at connect, or found on a later check, §6.4) | stops with a message |
| 4426 | hub | No common protocol version | stops with a message |
| 4001 | hub | Replaced by a newer connection for the same account | stops with a message |
| any other, or none | — | Network loss, hub restart | reconnects with backoff |

## 5. On the user's computer: connector, upstreams, drivers, local entrance

§5.1 is the connector alone. §5.2–§5.5 (configuration, upstreams, drivers, limits) are the upstream layer and
apply to both entrances. §5.6 is the local entrance.

### 5.1 Lifecycle

`liteaicli connect` reads its configuration, connects and serves until stopped (it does not check its
upstreams first, §4.1). On a dropped connection it reconnects with exponential backoff (1 s doubling to 60 s, with
jitter) and never gives up, except on the close codes that §4.5 marks "stops": a revoked token will not come
back, and a connector that was replaced must not fight the one that replaced it (two holders of one token
would otherwise knock each other off every second). The message for 4001 says that another connector took
over this account, and that if it was not the user's own, the token should be revoked. Requests in flight
when the socket drops are abandoned (the upstream call is cancelled).

It is a foreground process. Running it at login (launchd, systemd user unit) is documented in the README,
not automated.

*As built (A1)*:

- **No proxy support**: the dial never goes through an environment or system proxy (`proxy=None`; websockets
  would read both by default), as the `http` upstream never trusts the environment. Proxy support would need a
  configuration key of its own; until then a user behind a mandatory proxy cannot connect. Redirects are
  refused.
- **Backoff resets only after a stable link**: the attempt counter goes back to 1 s only when the link stayed
  up 60 s from its `welcome` (measured to the moment the drop was detected, up to 3 × `ping_s` late); a hub
  that welcomes and drops at once is redialled with growing delays, not every second.
- The connector's own timers clamp `ping_s` to 60 s (the hub may name up to 3600). websockets' own keepalive
  runs at that interval; every send carries a deadline of 3 × `ping_s` whose expiry closes the socket.
- SIGINT or SIGTERM stops it cleanly (exit 0) within a bounded shutdown (the close grace plus 2 s); a **second
  signal exits at once** with 128 + its number.
- **`connector.json`**: on each transition `connect` rewrites `<state dir>/connector.json` (mode 600, atomic
  replace) with its `pid`, the `hub` URL (without user information, query or fragment), `state`
  (`connected`, `reconnecting` or `stopped`), `since` and the `account` from `welcome`. `liteaicli status`
  prints `connector: connected to <hub> as <account> since <time>`, `reconnecting to <hub> since <time>`, or
  `not running` (no file, a dead pid, or `stopped`). It never holds the token. Only the process that last
  wrote `connected` writes `reconnecting` or `stopped`, so a connector that was replaced (4001) or a second
  account's connector on the same state dir leaves the live one's line alone. After a crash the file stays
  until its pid is gone.

### 5.2 Configuration

`~/.config/liteaicli/config.toml` (mode 600; `liteaicli doctor` warns otherwise). One file serves both
entrances; `hub` and `token_file` are needed only by `liteaicli connect`:

```toml
hub = "https://learn.example.net/aicli/connect"     # connector only
token_file = "~/.config/liteaicli/token"        # connector only; mode 600; or LITEAICLI_TOKEN

[upstreams.claude]
kind = "cli"
driver = "claude"                               # the official `claude` binary, signed in by the user
models = ["claude-sonnet-5-5", "claude-haiku-5-5"]   # required: the only models this upstream will serve
max_concurrency = 2
timeout_s = 300

[upstreams.ollama]                              # optional second kind: an OpenAI-compatible endpoint on loopback
kind = "http"
base_url = "http://127.0.0.1:11434"
models = ["qwen3:8b"]
features = ["structured", "stream"]

[limits]
daily_requests = 300
daily_tokens = 5_000_000
max_reply_bytes = 4_194_304
```

Validation at start, each failure a clear message and a non-zero exit: at least one upstream; `hub` must be `https`/`wss` unless its
host is loopback; an `http` upstream's `base_url` must resolve to a loopback address (checked again on every
request, against the address actually connected to); `models` must not be empty (there is no "all"); unknown
keys are errors.

**As built in L1.** Further refusals, each a `ConfigError` naming its key: wrong value types anywhere
(a bool is not an int), non-finite or overflowing numbers, malformed URLs (bad IPv6 literal, a port outside
1..65535), userinfo in `base_url` or `hub`, a query or fragment in `base_url`, a `base_url` ending in `/v1`
("base_url is the server root; /v1 is added"), a file that is not UTF-8. `localhost` is the only host name
accepted; IPv4-mapped loopback (`::ffff:127.0.0.1`) counts as loopback. `liteaicli doctor` warns when no daily
cap is set.

**As built in A1–A3.** The configuration also refuses what `connect` could not announce in `hello` (§4.2),
with the numbers taken from the codec: more than 16 upstreams, more than 64 models in one upstream, a model
name that is not 1–128 characters without control characters, a `max_concurrency` over 1024. So `load`,
`doctor`, `serve` and `connect` all refuse such a file (exit 2; `doctor` reports it as a failed check, exit 1),
also for the local entrance.

### 5.3 The `http` upstream

For Ollama, or a user who already runs an OpenAI-compatible gateway on their computer. For a request it:

1. Checks `method` + `path` against a fixed allowlist: `POST /v1/chat/completions` only (`GET /v1/models` is
   answered by the hub from `hello`, §6.3, and never reaches the connector). Query strings are dropped.
2. Parses the body as JSON and checks that `model` is a string in the upstream's `models` list; otherwise
   `not_allowed`. The model is read from the body only: no header may select a model or profile.
3. Builds the upstream request: the body bytes unchanged; headers from the allowlist (`content-type`,
   `accept`); `Authorization` set from the upstream's optional `api_key_env` and never from the hub's frame.
4. Streams the reply back: status, allowlisted headers (`content-type`, `x-llmgw-*`, `retry-after`), body
   chunks as they arrive.

The connector follows no redirects and makes no request to any address but the configured loopback one.

**As built in L1.** The client is built with `trust_env=False` (no proxy settings from the environment), a
cookie jar that keeps nothing (a `Set-Cookie` from the upstream would otherwise be replayed to every later
request, one upstream serving every caller), no default headers, and `Accept-Encoding: identity`; a reply
with any other `Content-Encoding` is refused (502). The host is resolved inside the status timeout and the
request goes to the resolved literal address (TLS uses the configured name for SNI). An API key that is not
printable ASCII is refused naming its variable, never its value. A stream that goes silent holds its slot
for as long as the client waits (`read` has no timeout, by design: answers can be long).

### 5.4 The `cli` upstream and its drivers

A `cli` upstream answers the same request as an `http` one, `POST /v1/chat/completions`, by running an
official CLI once. The same checks come first (path, the model list). A **driver** then does three things:
turns the request into one run of the CLI, runs it so that it behaves as a plain model call, and turns what
comes out into a chat-completions reply (a JSON body, or SSE chunks when `stream` is set). The reply leaves
the connector as `head` / `chunk` / `end` frames like any other.

A plain model call means, for every driver:

- **No tools of the CLI's own.** The CLI may not read a file, run a command or browse.
- **A small, fixed number of turns**, set by the driver from the shape of the request and never by the
  model: one turn for a plain request, and only as many more as the official SDK needs to deliver a tool call
  or a structured reply (for Claude: 2 when tools are offered, 3 when structured output is asked for, as
  llm-gateway measured). No turn runs a tool. The usage of every turn counts toward the caps (§5.5), and the
  reply's `usage` is the sum.
- **An empty temporary working directory**, removed afterwards, so there is no project to read.
- **No session kept by the CLI.** A CLI that saves its runs (Claude Code writes each one, prompt and reply,
  under `~/.claude/projects/<cwd>/`) is told not to: for Claude, `--no-session-persistence`, honoured in the
  Agent SDK's stream-json mode (measured 2026-11-30 on SDK 0.2.174 / CLI 2.1.310: 0 transcripts with it, 1
  without; `test_a_call_leaves_no_claude_code_session` checks it live). Rule 15 keeps no prompt or reply text.
- **None of the user's configuration**: no user, project or local settings, no `CLAUDE.md`, no hooks, no MCP
  servers of the user's. An empty directory does not achieve this by itself (user-level settings load from
  the home directory), so each driver names the mechanism it uses and has a test for it; see the Claude
  driver below. Settings an organisation enforces on the machine (managed policy) cannot be switched off by
  a driver and are outside this promise.
- **The subscription and nothing else, and no configuration by environment.** A CLI reads much more from
  its environment than a key: provider switches, endpoints, plugin directories, settings paths. The child's
  environment is therefore the connector's with every variable of the CLI's own namespaces removed, except
  what the sign-in needs. For Claude: `ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN` and `ANTHROPIC_BASE_URL`
  always, plus every variable present named `CLAUDECODE` or starting with `ANTHROPIC_`, `CLAUDE_CODE_` or
  `CLAUDE_`. Kept: `CLAUDE_CODE_OAUTH_TOKEN` and `CLAUDE_CONFIG_DIR` (the sign-in), and the names the SDK
  itself sets for its child (`CLAUDE_CODE_ENTRYPOINT`, `CLAUDE_AGENT_SDK_VERSION`,
  `CLAUDE_CODE_SDK_READS_SESSION_STATE`). A prefix rule, because the CLI keeps adding names; the bundled CLI
  2.1.310 has seven provider switches (`CLAUDE_CODE_USE_BEDROCK`, `…_VERTEX`, `…_FOUNDRY`, `…_GATEWAY` …) that
  would bill the user's cloud account with no API key in sight, and `CLAUDE_CODE_PLUGIN_DIRS`,
  `CLAUDE_CODE_API_BASE_URL`, `CLAUDE_CODE_MANAGED_SETTINGS_PATH` and others that would bring configuration
  in past the options below (found in L0's reviews; llm-gateway removes only the three names). A test starts
  a real child process through the driver's command prefix and asserts its environment. For Claude the SDK
  builds the child's environment itself and cannot delete a variable, so the driver starts the CLI through
  `env -u …` by subclassing the SDK's subprocess transport: private SDK API, pinned by a test against the
  locked version. Windows has no `env`: there the same transport drops the names from the environment the SDK
  passes to its spawn call (a stand-in for `anyio` inside the SDK's transport module that filters `env` only
  during that transport's own `connect()`; W1, pinned the same way). The SDK's own `env` option could put a name back after that,
  so the driver refuses to run when it carries one.
- **A second lock on billing, failing closed.** The CLI reports how it authenticated (for Claude:
  `apiKeySource` in its first message). Only the value that means "no API key in use" (`none`: a claude.ai
  sign-in) lets the run go on. Any other value stops it before the model is reached, with 502
  `liteaicli_api_billing` naming the source when it is a known one: an API key from the environment, a key
  helper, or `/login managed key`, which is a Console API key stored by `/login` and billed per token (a
  list of two "bad" sources let that third one through until L0's final review). If the report never
  comes, the run stops the same way: nothing is yielded or accepted before the lock has passed.
- **A fresh process per request**, at most `max_concurrency` at a time, stopped at `timeout_s` or on `cancel`,
  with the child process gone afterwards (asserted in tests with a fake binary).
- The driver never reads the CLI's credential files; it may only check that the binary exists and report its
  version (`liteaicli doctor`).

**The Claude driver (v1, extra `claude`).** It uses the official `claude-agent-sdk`, which starts a `claude`
binary as a subprocess: the one bundled in the SDK's own wheel, matched to its version, using the sign-in the
user made with Claude Code on that computer. Written from llm-gateway's measured notes (its design §7.3, §8.5), verified
again against the installed SDK version before use (AGENTS rule 12):

| Request | How it is carried |
| --- | --- |
| `system` / `developer` messages | merged into the SDK's `system_prompt` (the CLI's preset prompt is not used) |
| one user message | the prompt as is |
| several turns | a tagged transcript (`<conversation><turn role=…>`) ending with an instruction to answer the last turn; earlier tool calls and results are written into it |
| `tools` | offered to the model as in-process SDK tools; a hook defers every call, so the run ends with the calls and **nothing is executed**; they come back as `tool_calls`. A name must match `^[A-Za-z0-9_-]{1,64}$` and be unique among the offered tools (400 otherwise): names reach the CLI's allowed-tools argument, where commas and parentheses are delimiters. A schema without `properties` is completed to `{"type": "object", "properties": {}, …}` before the SDK sees it, because the SDK would otherwise read it as a map of parameter names |
| `finish_reason` | `tool_calls` exactly when the reply carries calls; otherwise mapped from the CLI's stop reason (`stop`, `length`, `content_filter`). A run that stopped to hand back a call but carries none is a 502, never a reply that tells the client to look for calls that are not there |
| `response_format` (`json_schema`) | the SDK's `output_format`, with the extra turns its retry needs. With tools offered as well, the defer hook leaves the CLI's own structured-output tool alone. A model that answers in prose where a schema was asked comes back as that prose with `stop`; the host's own validation then fails visibly |
| `stream: true`, no tools | the SDK's partial-message events (`include_partial_messages`), each text delta re-framed as a chat-completions SSE chunk as it arrives; `usage` in the final chunk when asked for. llm-gateway replays a finished reply instead, so this path has no measured notes: it is built on a fake from the SDK's types in L0 and proved on the real CLI in L2 |
| `stream: true`, with tools or structured output | the reply is completed first and then sent as SSE chunks. A call the model wrote as text can only be read back from the whole reply (below), and a structured reply arrives whole |
| `model` | passed through (it is already checked against the user's list) |
| images, audio, `n > 1`, `logprobs`, `response_format` of type `json_object` | 400 from the driver, naming the field |
| a body that is not a JSON object, or malformed in any part | 400 naming the field, never another exception and never echoing the caller's text |
| settings the CLI has no way to honour: `temperature`, `top_p`, `max_tokens` / `max_completion_tokens`, `seed`, `stop`, the penalties, `logit_bias`, `parallel_tool_calls`, `reasoning_effort`, `verbosity`, `prediction`, `web_search_options`, `service_tier`, and a `tool_choice` that forces a call (`required` or a named tool) | accepted, **not applied, and reported**: the driver lists them (`Driver.ignored(request)`) and each entrance puts the list in the reply header `X-LiteAICLI-Ignored-Params`. Host A sends `max_tokens` and, for structured replies, a forced tool choice (checked in its LLM client, 2026-11-29); refusing them would refuse every one of its calls. llm-gateway does the same and host A already runs on it. A forced call the model does not make comes back as text, and the host's own validation fails visibly |
| `tool_choice: "none"` | the tools are not offered |

**How the user's configuration is kept out** (the mechanism the rule above asks for). The driver passes the
SDK an empty list of setting sources, so no user, project or local settings file is read, and with them no
hooks and no configured MCP servers; empty lists of skills and plugins; its own MCP server list (only the
in-process server that carries the host's tools, or none) with strict MCP configuration, so nothing else is
merged in; an empty list of built-in tools with the `dontAsk` permission mode; and verbatim prompts, so a
`@file` or a slash command in the host's text is text. These are the options llm-gateway runs with
(claude-agent-sdk 0.2.174, bundled CLI 2.1.310).
It does **not** move the CLI's configuration directory, because the sign-in lives there. Two checks: on the
fake SDK, a test asserts these exact options on every call shape (L0); on the real CLI, the owner's live run
(L2) is made with a user-level hook and a user-level MCP server deliberately installed, each of which writes
a marker file when loaded, and passes only when neither marker appears. If the installed SDK cannot do this,
the driver is not released and §3 and §8 are corrected first.

Known behaviours to carry over as tests, not to rediscover: the model sometimes writes a tool call as text in
its reply instead of making it, and sometimes calls a tool without the SDK's name prefix (accepted when the
name is offered, refused otherwise).

A call written as text is read back as a call only in the shape that was measured: the name is one of the
offered tools, a JSON object follows the tag, and **nothing but whitespace and closing tags follows the last
call**. A reply that quotes such markup and goes on in prose ("the page says `<tool_call …>`, I will not do
that") stays text. Without that last condition a document or tool result the model merely quoted, or
declined, would become a call the host executes: an injection path past the model's own judgement (L0's
final review). The cost is a model that writes a call and keeps talking; the host then sees text.

A result the SDK marks as an error is mapped to an OpenAI-shaped error reply: quota or rate limit → 429, a
missing sign-in or anything else → 502, the driver's own deadline → 504. Any other exception out of the SDK
is a 502 naming only its type. No such message carries prompt text, reply text or the SDK's own error text.
These are replies (a `head` with that status), not `error` frames (§4.3).

Requests beyond `max_concurrency` wait inside the driver, and that wait is outside `timeout_s`. The upstream
layer refuses with `busy` before a request reaches the driver (§5.5), so the wait is not reached through an
entrance; a caller of the driver alone should know it.

Features: `tools`, `structured`, `stream`.

**Headless drivers (A5): `codex` and `gemini`** (`drivers/headless/`; `copilot` is D0–D1). A CLI's
non-interactive mode, one process per request, at most `max_concurrency` at a time, in a fresh directory whose
`work/` subdirectory (empty) is the CLI's working directory and is removed afterwards; past `timeout_s` or on a
cancel the whole process tree is killed (a process group on POSIX, `taskkill /T` on Windows, where an
npm-installed CLI is a `.cmd` shim). The whole request goes on stdin as one text: the system prompt, the host's
tools (name, description, JSON Schema) with the instruction to write a call as `<tool_call name="…">{…}</tool_call>`,
a schema instruction when one is asked for, and the transcript of §5.4's Claude prompt. A call is read back by the
same reader as the Claude driver's written calls (only offered names; only closing tags after a call), so a
headless CLI does deliver `tools`; a schema reply must parse as JSON (a code fence is taken off) or the call
fails with 502. A model name passes only if it is letters, digits and `._:-` (it reaches `cmd.exe` on Windows).
Neither CLI's own error text reaches a reply (it can quote the prompt): only its kind (quota 429, not signed
in, billing, upstream).

- **Codex** (verified against codex-cli 0.160.1): `codex exec --json --ephemeral --skip-git-repo-check
  --ignore-user-config --ignore-rules -s read-only -C work -c approval_policy="never" -c web_search="disabled"`,
  every tool feature on by default switched off with `-c features.<name>=false` (shell, unified exec, apps,
  browser, computer use, hooks, plugins, image generation, multi-agent, view image, goals, code-mode host,
  collaboration modes, sleep, tool suggestions; measured: a model asked to run `ls /` answers that it has no
  shell), `--output-schema` for a schema, `-` for stdin. The environment loses every `OPENAI_`, `AZURE_OPENAI_`
  and `CODEX_` name but `CODEX_HOME` (the sign-in). **Billing lock**: `codex login status` in that environment
  must say "Logged in using ChatGPT" before each run; an API-key login is `liteaicli_api_billing`. The reply is
  the last `agent_message`; usage from `turn.completed` (input includes cached, output includes reasoning). It
  streams no text deltas, so a stream is buffered. Live (2026-12-01, `gpt-5.6-luna`): plain, tool call, schema and
  stream each in about 4 s; Codex's own instructions cost about 8.7k prompt tokens per call.
- **Gemini through Antigravity CLI** (agy 1.5.22, measured live 2026-12-02; replaces the Gemini CLI driver below,
  same driver name `gemini`): `agy --input-format stream-json --output-format stream-json --model <m> --settings
  <json> --disable-slash-commands` (+ `--json-schema <file>`); the prompt is one stdin line `{"event": "user",
  "message": {"content": ...}}` (`-p` takes it as an argument, too long for a Windows command line). **Isolation**:
  agy reads settings, MCP servers, hooks, plugins and skills from `$HOME/.gemini` with no variable to move it, so the
  run's HOME (and USERPROFILE) is an empty folder in the run directory; a run asked what it loaded named only agy's
  built-in skills. The sign-in is in the OS keyring; macOS' `security` finds the login keychain under
  `$HOME/Library/Keychains`, so on macOS only that folder is linked into the run's home (the run's removal unlinks
  it, never follows it; a test pins this). Tools cannot be removed: `--settings` (this run only, never saved) sets
  `agentMode` "" (a `-p` run defaults to auto), `toolPermission` "strict" and denies every action (`command`,
  `unsandboxed`, `read_file`, `write_file`, `read_url`, `execute_url`, `download_url`, `mcp`); a model asked to run
  `ls /` got "Permission denied … Matches user-configured deny rule". Not every tool falls under a deny rule
  (`search_web`, sub-agents, `send_message`, `schedule`; measured: `search_web` ran), so the run is **stopped at its
  first `tool` step** and its process tree killed (found by an automated security review; a tool may still have
  started by then). agy updates itself, so a new kind of tool needs no release of lite-aicli to appear.
  **Billing lock**: an API key serves only with `modelProvider` "gemini" in the settings plus `GEMINI_API_KEY`, ADC
  only with `AGY_ADC_AUTH`; the run's settings name no provider and the environment loses every `GEMINI_`,
  `GOOGLE_`, `AGY_`, `ANTIGRAVITY_` and `CLOUDSDK_` name. Text streams as `step_update` `text_delta`s; the reply is
  the `result`'s `response`, or its `structured_output` with a schema (agy may add a turn that writes the value
  again, so `response` can hold it twice); usage from the `result` (`input_tokens` leaves out
  `cache_read_tokens`, which OpenAI's `prompt_tokens` counts). `doctor` runs `agy models`, which asks to sign in
  when not signed in. Live (`gemini-4-hydrogen-low`, free plan): plain, tool call, schema and stream in 6–10 s;
  agy's own instructions cost about 10k prompt tokens per call.
- **Gemini CLI** (superseded 2026-12-02; read from @google/gemini-cli 0.71.1; fake CLI only): `gemini -p " " -o stream-json -m <model>
  --approval-mode default -e none --skip-trust`, the prompt on stdin. A system settings file per run, named by
  `GEMINI_CLI_SYSTEM_SETTINGS_PATH` (the layer that overrides every other): no built-in tool (`tools.core` names
  none), no tool discovery, MCP server, hook, skill, extension or sub-agent, and `security.auth.enforcedType`
  "oauth-personal" — **the billing lock**: the CLI itself refuses any sign-in but Google's. The environment loses
  every `GEMINI_`, `GOOGLE_` and `CLOUDSDK_` name but `GEMINI_CLI_HOME`. A run that reports a `tool_use` is refused.
  Text streams as `message` deltas; usage from the `result` event's `stats`.

### 5.5 Limits and the local log

- `max_concurrency` per upstream; an extra request gets `busy` at once (the hub does not queue, §0).
- Daily caps per connector, counted in the user's local time zone and kept in
  `~/.local/state/liteaicli/usage.json`. Requests are counted when accepted. Tokens are counted so that the
  cap holds even when the upstream reports nothing and while a reply is still running:
  - Every request carries a running **estimate**: UTF-8 bytes of the request body plus bytes of the reply so
    far, divided by 3, rounded up. It is deliberately on the high side (JSON and SSE framing are counted as
    if they were text).
  - When the day's total plus the running estimates of the requests in flight reaches `daily_tokens`, the
    connector stops the request that crossed it: it closes the upstream call and sends `over_limit`, which
    cuts the reply (§4.2).
  - When a reply ends and reported `usage` (a non-streamed JSON body, or a stream's final usage event), the
    reported total replaces that request's estimate in the day's total. Otherwise the estimate stays, and
    the log line says "tokens estimated".
  - One reply is at most `max_reply_bytes` (default 4 MiB); beyond it the request is stopped the same way.
  The cap is therefore enforced on the estimate, which errs toward stopping early. A request arriving when the day's total is already at a cap gets `over_limit` at once.
- A local log line per request: time, upstream, model, status, duration, tokens. No prompt or reply text
  unless `log_bodies = true`. `liteaicli status` prints today's totals and whether the hub is connected.

These limits protect the user from the host; the subscription's own limits still apply underneath.

**As built in L1.**
- *What a reply costs.* Reported usage replaces the estimate when it comes from a `cli` upstream (the driver
  reads it from the run itself, out of band, so a stream without `stream_options.include_usage` is counted
  by the real total; an unfinished run — closed early, cut, cancelled — counts `max(estimate, usage so far)`,
  the driver keeping usage current from the stream's `message_start` / `message_delta` events). From an
  `http` upstream a reported total of 0 is treated as missing. The running estimate of a streamed reply
  counts the text it carries — every string value in each `data:` event except framing keys (`id`,
  `object`, `model`, `role`, `finish_reason`, `type`, `system_fingerprint`, `index`) — not its framing, which
  is 30–60× larger; an unparsable or over-long line counts its raw bytes. A request is refused at arrival when
  today's total plus every live reservation plus its own body estimate reaches `daily_tokens`.
- *Across processes.* Every entrance that shares a state dir shares the caps: requests are checked and
  counted under one lock; tokens are held as locked **reservations** in `usage.json` (one per request in
  flight: process id, tokens so far, expiry), refreshed every 250 ms while a reply runs, released with the
  final total in the same write, and dropped as stale when the process is gone or the expiry
  (`timeout_s` + 60 s) has passed. Two concurrent streams in two processes can pass the token cap by about
  half a second of output. Malformed reservation entries are dropped, never fatal. `Busy` is per process.
- *Strict keys.* A request with a duplicate top-level key, or a key that only differs in case from `model`,
  `messages`, `tools`, `stream`, `stream_options` or `response_format` (or inside `response_format` /
  `stream_options`), is a 400: a lenient upstream (Go's decoder folds case) could otherwise run a model or a
  feature the checks never saw.
- *Edges.* A `timeout_s` above about two hours outlives its reservation (capped at 2 h), so other processes
  stop seeing a call that runs longer. Each flight rewrites the usage file every 250 ms with fsync on the event
  loop. A reply that ends after midnight counts on the new day; a non-streamed reply that crosses the cap
  is withheld although it was paid for; the usage file and log are fsynced, `usage.json` is never left
  zero-length, and `log.jsonl` rotates at 10 MiB to `log.jsonl.1`. Cut and cancelled replies are logged with
  the status already sent and an error type (`liteaicli_over_limit`, `closed`, `cancelled`; 499 when cancelled
  before a reply).

### 5.6 The local entrance

For an app on the same computer. No connector, no hub, no pairing token.

**As a library** (Python):

```python
from lite_aicli import Local

aicli = Local.from_config()                       # ~/.config/liteaicli/config.toml; or Local(upstreams=[...])
reply = await aicli.chat_completions(request)     # request and reply are chat-completions dicts
async for chunk in aicli.chat_completions_stream(request): ...   # chat.completion.chunk dicts
await aicli.aclose()
```

The request and the reply are plain dicts in the OpenAI chat-completions shape, the same bytes the HTTP
endpoint takes and gives; there are no types of lite-aicli's own to learn. Errors are exceptions
(`ModelNotAllowed`, `OverLimit`, `Busy`, `UnsupportedFeature`, `UpstreamError` with the status and body) and
map one to one onto the HTTP statuses below.

**As an endpoint**: `liteaicli serve` listens on `127.0.0.1:8761` and offers `POST /v1/chat/completions` and
`GET /v1/models`, so an app in any language uses an OpenAI SDK with this base URL. The upstream is picked by
the `X-LiteAICLI-Upstream` header, or by the one upstream that lists the requested model; none or several →
400. Errors have the OpenAI shape with the same `liteaicli_<code>` types as the facade where they mean the
same thing (`model_not_allowed`, `unsupported_feature`, `over_limit` 429, `busy` 429).

The endpoint can spend the user's subscription, so:

- It binds loopback only and refuses to start on any other address; there is no flag to override.
- A request must carry `Authorization: Bearer <local token>` when `LITEAICLI_LOCAL_TOKEN` is set; `serve`
  prints a warning at start when it is not, because loopback keeps the network out but not other programs
  on the computer.
- A request whose `Host` is not `127.0.0.1:<port>`, `localhost:<port>` or `[::1]:<port>` is refused (a page
  that reached the port by rebinding a DNS name).
- A request that carries an `Origin` header is refused, and no CORS header is ever sent: a browser page is
  not a caller this endpoint serves (§9 covers that case, with pairing, when it is built).

The limits, the model list and the log are the upstream layer's (§5.5), the same as through the connector.

**As built in L1.** Guard order, before any route and before the body is read: `Host` exactly one of the
three loopback forms with the configured port (421); any `Origin`, or `Sec-Fetch-Site` other than `none` /
`same-origin` (403); `OPTIONS` (405); the token when set (401, `WWW-Authenticate: Bearer`, compared in
constant time); `Content-Type` must be `application/json` (415 — a form post cannot skip a preflight);
`Content-Length` and a running 8 MiB limit (413); the body read within 30 s (408). `run()` binds only
`127.0.0.1` or `::1` on a port in 1..65535 (no `localhost`, no flag), with uvicorn's proxy headers and
`server` header off, `limit_concurrency=64`, keep-alive 5 s. A non-SSE reply is read whole before the response
starts, so any failure is a clean status; a stream starts at its first non-empty chunk, and a plain-text `cli`
stream holds its role chunk until the first content, so a refusal before the first token (a quota 429) is a
status reply, not a 200 that breaks; a failure after the start aborts the connection (no `[DONE]`). A client
that leaves at any point — while the upstream call is still opening, too — cancels it. No response carries
CORS or `server` headers. `Local` exposes `last_ignored` (the settings the CLI could not apply) and raises
`UpstreamError` for any status outside 2xx.

## 6. Hub

### 6.1 Mounting

```python
from lite_aicli.hub import Hub, FileTokenStore

hub = Hub(tokens=FileTokenStore(path), facade_key=os.environ["LITEAICLI_FACADE_KEY"])
app.mount("/aicli", hub.asgi())          # /aicli/connect, /aicli/a/{account}/v1/…
```

`liteaicli hub serve` runs the same ASGI app alone on `127.0.0.1:8760` (uvicorn, in the `hub` extra), for
development, for the smoke script and for a host that prefers a sidecar. A mounted hub runs on the host's own
ASGI server.

### 6.2 Two surfaces with two audiences

| Path | Who calls it | Protection |
| --- | --- | --- |
| `/aicli/connect` (WebSocket) | connectors, over the internet through the host's HTTPS | pairing token |
| `/aicli/a/{account}/v1/…` (HTTP) | the host's own backend and workers | `facade_key` as bearer, compared in constant time; **and** the request must come straight from the host's own processes (below) |

The facade is what turns "a request the host made" into "a request on someone's subscription", so it must
not be reachable by a browser or by another account's user. A hub usually sits behind a reverse proxy on the
same machine, and then every outside request also arrives from a loopback peer. So the hub refuses a facade
request unless both hold:

- the peer address is loopback, or inside a network the host listed in `facade_peers` (empty by default; for a
  sidecar in another container);
- the request carries none of `Forwarded`, `X-Forwarded-For`, `X-Forwarded-Host`, `X-Forwarded-Proto`,
  `X-Real-IP`, `Via`: a request that passed through a proxy did not come from the host's own code.

The host's reverse proxy should also not route `/aicli/a/` at all; the checks in the hub are the second lock.

*As built (A2)*: `facade_peers` takes IP address literals only (no networks, no names; one string instead of a
list is refused). The facade also refuses a request with an `Origin` header (403): a browser page is not the
host's code. A hub on a Unix socket sees no peer address and so refuses every facade call. The hub's logging
promise (no token, key, prompt or reply, also at DEBUG) rests on a filter on the `uvicorn.error` logger that
drops every DEBUG record `websockets` writes there; it is process-wide (it also covers the host's own WebSocket
routes) and holds under uvicorn only, the server `hub serve` uses: a host on another ASGI server keeps that
server's websockets DEBUG logging off itself.

The hub cannot enforce TLS on the connect endpoint, because the proxy in front of it ends TLS and the hub
sees plain traffic either way. TLS off loopback is enforced where it can be: by the connector, which refuses
to dial anything else (§4.1, §5.2). The README tells the host's operator to publish `/aicli/connect` over HTTPS
only.

### 6.3 The facade

`POST /aicli/a/{account}/v1/chat/completions` and `GET /aicli/a/{account}/v1/models`.

- `GET …/v1/models` is answered by the hub from the live connector's `hello` (the allowed models of every
  upstream, in the OpenAI list shape); it does not reach the connector and counts against no cap. With no
  live connector it is 503 like any other call.

- The upstream is chosen by the `X-LiteAICLI-Upstream` request header (it must be in `hello`), or else by
  model: the one upstream in `hello` whose models list the requested model; none → 400
  `liteaicli_model_not_allowed`, an unknown header name → 400.
- The request is checked before it is sent: a `model` the upstream did not list → 400
  `liteaicli_model_not_allowed`; a body with `tools` to an upstream without the `tools` feature, a
  `response_format` of type `json_schema` or `json_object` without `structured`, `stream: true` without `stream` → 400
  `liteaicli_unsupported_feature`, naming the feature. Nothing is stripped to make a request pass.
- The reply is the upstream's reply (status, headers, body, stream) plus `X-LiteAICLI-Account`,
  `X-LiteAICLI-Upstream` and `X-LiteAICLI-Connector` (the connector's version), so the host can record
  provenance.
- The host disconnecting cancels the request (`cancel` frame).

| Situation | HTTP | `error.type` |
| --- | --- | --- |
| No live connector for the account | 503 | `liteaicli_connector_offline` |
| Connector dropped mid-reply | 502 before the head was sent; after it, the stream is cut: the HTTP connection is closed without the final chunk, so the client sees a broken reply and never a complete-looking one | `liteaicli_connector_lost` |
| Any `error` after the head (`upstream_lost`, `over_limit`, `unsupported_body`, `protocol`) | the stream is cut the same way; the code is in the hub's log | — |
| The host reads too slowly (§4.2) | the stream is cut the same way, and a `cancel` | — |
| `busy` | 429, `Retry-After: 1` | `liteaicli_busy` |
| `over_limit` | 429 | `liteaicli_over_limit` |
| `upstream_unreachable` | 502 | `liteaicli_upstream_unreachable` |
| `not_allowed`, `upstream_unknown`, `unsupported_body`, `protocol` | 502 | `liteaicli_<code>` |
| The connector's token was revoked since it connected (§6.4) | 503, and the socket is closed with 4401 | `liteaicli_connector_offline` |
| No head within `head_timeout_s` (default 300) | 504, and a `cancel` | `liteaicli_timeout` |

*As built (A2)*:

- **Admission**: before a request is sent, it takes one of its upstream's `max_concurrency` places (from
  `hello`) on that connection; none free → 429 `liteaicli_busy`, `Retry-After: 1`. It is a refusal, not a
  queue (§6.7).
- Every answer before a head comes from the hub's own table per code (§4.3), never from the frame.
- A `head` with a status below 200, or 204 / 304 followed by data, is `protocol` (502 before the reply begins).
- `GET …/v1/models` re-checks the connection's token, like a forwarded request.
- The body is read (up to 8 MiB) before admission, since the upstream is chosen from its `model`; only the
  authenticated loopback host reaches that point, so the memory bound is about concurrent host connections ×
  8 MiB.
- A host that stops reading after the reply's end holds that request's task until it disconnects: the hub
  sets no write timeout on the host's connection.
- `head_timeout_s` (300 s) bounds the wait for the head. A non-streamed reply's head comes only when the
  upstream has finished, so with an upstream `timeout_s` larger than `head_timeout_s` a long non-streamed call
  is 504 at the hub first; a host with such upstreams raises `head_timeout_s` or streams.

### 6.4 Pairing tokens

- `liteaicli hub token create --account <name>` prints a token once (`lac_` + 32 random bytes, base64url) and
  stores its SHA-256 with the account, a label and the creation time. `token list` shows label, account,
  created, last seen; `token revoke` removes one. An account may have several tokens (a laptop and a
  desktop), but still one live connector at a time.
- **Revocation reaches a live connection without the two processes talking.** `hub token revoke` usually runs
  in another process than the hub that holds the socket. The hub therefore looks the connection's token up
  again before every request it forwards and on every ping tick, and closes the socket with 4401 when it is
  gone. `FileTokenStore` re-reads its file when the modification time changed. A revoked connector receives no
  request after the revoke and is closed within one `ping_s`.
- `TokenStore` is a small protocol (`lookup(hash)`, `add`, `revoke`, `touch`, `list`). v1 ships
  `FileTokenStore` (one JSON file, mode 600, written atomically) and `InMemoryTokenStore` for tests.
  `PgTokenStore` comes with A6.
- *As built (A2)*: the protocol is `lookup(token)` (it hashes the token itself and compares in constant time),
  `add(account, label)`, `revoke(token_id)`, `touch(token_id)`, `check_and_touch(token, entry)` (the
  re-check before a request or on a ping tick, which also records last seen) and `entries()`. An entry's id is
  the first 8 hex digits of the hash. `FileTokenStore` writes under an exclusive `flock` on a sibling lock
  file, then a temporary file renamed into place, and re-reads the file when any part of its `lstat`
  signature changed (device, inode, size, mode, owner, mtime, ctime), so even an edit that restores the mtime
  is seen. It refuses, on every call until fixed, a file it cannot trust: a symlink, another owner, any group
  or other mode bit, a non-regular file (a FIFO is refused at once, without blocking under the lock), bad JSON
  or a wrong shape; the hub then refuses every token rather than answer from a stale copy. Lookups run off the
  event loop, under a thread lock. Without a path, `liteaicli hub token` and `hub serve` use
  `<state dir>/hub-tokens.json`.
- A second connection for an account replaces the first: the old socket is closed with code 4001 and its
  requests in flight fail as `connector_lost`. A crashed laptop would otherwise block its own reconnection
  until the ping timeout. The replaced connector stops (§4.5, §5.1), so two holders of a token cannot flap,
  and the person who was replaced is told.

### 6.5 Accounts

The hub treats `account` as an opaque string (`[a-z0-9][a-z0-9_-]{0,62}`). A host with one user uses
`default`. Which account a call belongs to is the host's decision, expressed only in the path it calls. The
hub never infers an account, and the facade key alone cannot address an account that has no token.

### 6.6 Channels behind the facade

An account has one **channel** (§1), set by the host's operator or by the host when the user chooses:
`connector` (everything above) or, later, `copilot` (§9). The facade paths, the error table and the
`X-LiteAICLI-*` headers are the same for every channel; `X-LiteAICLI-Channel` names the one that served the
call. A channel is a small interface inside the hub (`models()`, `send(request) → reply stream`, `cancel`),
and the facade knows nothing else about it. Errors that only one channel can have get their own
`liteaicli_<code>` and the same statuses (for `copilot`: not signed in → 503, like `connector_offline`).

An account never has two channels at once and the hub never tries a second one when the first fails (§0: no
fallback). Changing an account's channel is an explicit act.

### 6.7 What the hub does not do

No queue, no retry, no fallback, no persistence of requests. Connections live in one process's memory, so a
host that runs several replicas must route `/aicli/` to one of them; a shared connection registry is not
planned until a host needs it.

## 7. What a host changes

For a host whose LLM layer has an OpenAI-compatible provider kind (host A does):

1. Mount the hub (§6.1) and create a pairing token.
2. Add a provider entry whose base URL is the facade for the account and whose key is the facade key.
3. Register the models the connector reports with their capabilities, and point roles at them.
4. Decide what offline means for each kind of work: an interactive request shows "your connector is not
   running"; a background job pauses and resumes instead of burning its retries. This is the host's code.

For several accounts (later, §0): the host resolves the provider's base URL per request from the signed-in
user. That needs a host whose role layer can do that, plus accounts in the host itself; both are the host's
project and are listed here only so the hub's shape is known to be ready for them.

## 8. Security

Threats considered, and what answers each:

| Threat | Answer |
| --- | --- |
| The host (or whoever took it over) uses the user's subscription for its own purposes | It can; that is the trust the user gives by pairing. Bounded by the daily caps, visible in the local log, ended by stopping the connector. For the `copilot` channel the caps and the record are kept by the hub and shown by the host, and it is ended in the user's GitHub settings (§9). Stated in the README |
| A request makes the CLI do more than answer (run the user's hooks, reach the user's MCP servers, read files) | No built-in tools, no setting sources, the driver's own MCP list, an empty directory, a fixed turn limit; checked on the fake SDK and, with markers, on the real CLI before release (§5.4) |
| The host makes the connector reach other things on the user's computer or network | Fixed method + path allowlist, loopback-only upstream checked against the connected address, no redirects, no header taken from the hub for authentication (§5.3) |
| The host names a model on the user's upstream that bills money (an API-key profile) | The connector serves only the models the user listed, read from the body; no header selects a model or profile (§5.3) |
| A stolen pairing token | The thief can *serve* that account's requests: read the prompts sent to it and **forge the replies, including tool calls the host will then run**. They cannot make requests or use the user's subscription. Tokens are stored hashed, shown once and revocable, and a revoke cuts a live connection (§6.4). When the thief connects, the owner's connector stops with "another connector took over" (§5.1), which is how the owner finds out. A host must treat a reply from a connector like any model output: untrusted |
| Someone outside calls the facade, with a leaked facade key | Refused: the request came through a proxy (forwarding headers) or from a non-loopback peer (§6.2). *As built*: a proxy that adds no forwarding header (nginx's default `proxy_pass` adds none) makes an outside request look like the host's own, and then the key is the remaining lock; the README's "do not route `/aicli/a/` through the proxy" is the defence |
| One account's request reaches another account's connector | The account comes only from the path; the connection registry is keyed by the account the token belongs to; a test sends the same request id on two accounts |
| A web page in the user's browser calls the local endpoint | Refused: any request with an `Origin` header, and any whose `Host` is not a loopback name (§5.6) |
| Another program on the user's computer calls the local endpoint | The local token, when set; `serve` warns when it is not (§5.6). A program running as the user could also run the CLI directly, so this is no new power |
| Eavesdropping | The connector refuses to dial without TLS off loopback. The hub cannot check this (§6.2); publishing the connect endpoint over HTTPS only is the operator's job |
| Prompt text in logs | Off by default on both sides; header values of `Authorization` are never logged |

## 9. Later: CLI drivers and agent mode

Outline only; each becomes a full section when its stage starts.

**The `copilot` channel.** The user signs in with GitHub in the host (the host's own GitHub OAuth app); the
hub runs the official Copilot SDK on the server with that user's token for that account's calls, so use is
counted against the user's Copilot subscription. GitHub's backend-services and multi-tenancy guides describe
this shape (one SDK client, a token per session). Nothing is installed on the user's computer and background
jobs keep working. It is the only channel where lite-aicli holds a user token: the GitHub OAuth token, obtained
through GitHub's own flow for exactly this use, stored encrypted and never logged; this is the documented
route, not an exception to §3's rule about subscription credentials.

This channel has no connector, so nothing on the user's computer caps or records its use. The hub must do
both, or the promise of §8 (use is bounded and visible to the user) fails for these accounts: per-account
daily caps on requests and tokens, counted by the same rules as §5.5 and kept in the hub's store, enforced
before a call starts and while a reply streams; and a usage record per call (time, model, status, tokens; no
text) that the host shows to that user. The user ends it by revoking the app in their GitHub settings, which
the README says. Stage D0 is a spike that must answer,
before anything else is designed: can a single model call be made with the host's own tools passed through
and not run by the SDK; is structured output available; does streaming work; how is one call counted
(premium requests); which models are offered. If tools cannot be passed through, the channel declares no
`tools` feature and serves only the roles that need none.

**The `mcp` channel.** The host (or the knowledge service behind it) is added as a connector in the user's own
Claude or ChatGPT app. The user asks there; the chat app's model does the thinking on the user's subscription
and calls the host's tools to read and write. This is ordinary use of the chat app. It does not replace the
host's API calls: the host's own pipeline, routing and background work are not involved, and what the model
does is the model's choice. It is built in the host's repository; lite-aicli has no part in it and it is
listed so that the whole picture is in one place. (MCP sampling, where a server asks the client's model for a
completion, would have fitted better; it is deprecated as of the 2026-07-28 protocol revision and barely
supported, so it is not used.)

**The Anthropic Messages path.** Added when a host needs it: `/v1/messages` on the facade and in the `http`
upstream's allowlist, `x-api-key` accepted for the facade key, Anthropic-shaped errors, and features declared
per path.

**More CLI drivers (A5).** Codex, Gemini CLI and Copilot CLI under the rules of §5.4. Flags and SDK calls
are verified against the installed versions when the stage starts, not from memory, and the terms are read
again first (§3).

**Agent mode.** The CLI works as an agent in a folder the user granted: sessions, an event stream (text,
tool use, permission request), approvals answered by the user. Two ways in: through the hub (a hosted app
asks the user's connector to work in a folder) and through the local endpoint (§5.6), extended to serve pages
in a browser. It needs, before any code: pairing between a page and the local API (a one-time code
shown in the terminal), an `Origin` allowlist and protection against DNS rebinding, folder grants made on the
computer and never by the remote side, a default of "ask" for writes and commands, and a decision on which
approvals may be remembered. None of it is built until a host needs it (§0).

## 10. Configuration

User's side: §5.2, plus environment variables with prefix `LITEAICLI_` (`LITEAICLI_CONFIG`; `LITEAICLI_TOKEN`
for the connector; `LITEAICLI_LOCAL_TOKEN` for `serve`). Hub: constructor arguments (§6.1); `liteaicli hub serve` reads `LITEAICLI_FACADE_KEY`
and `LITEAICLI_TOKENS_FILE`. Secrets come only from environment variables or mode-600 files.

## 11. Tests

- **No real model, paid API, vendor CLI or SDK in tests.** `tests/conftest.py` refuses every socket except
  loopback ports the test opened itself. The upstream is a fake ASGI app that records what it received.
- Local entrance: the library and the endpoint give the same reply for the same request (one set of fixtures
  run through both); binding a non-loopback address fails; a request with `Origin`, with a foreign `Host`, or
  without the token when one is set is refused; the official `openai` SDK against the endpoint, streamed and
  not.
- Protocol: a round trip for every frame; a property test (frame → text → frame); each limit of §4.2.
- Connector: the allowlist (every method/path pair outside it), a model outside the list and a body that is
  not JSON, header filtering in both directions, loopback check against a name that resolves elsewhere,
  concurrency, daily caps across midnight (injected clock), a stream with no usage event that crosses the
  token cap is stopped mid-reply and the fake upstream sees the disconnect, a reported usage replaces the
  estimate, `max_reply_bytes`, reconnect and backoff (injected sleep), each "stops" close code of §4.5,
  `upstream_lost` when the fake upstream resets mid-stream.
- Hub: every row of the §6.3 table by name; token create / replace; a revoke made by **another** store
  instance on the same file closes the live socket and the next request is 503; facade refused from a
  non-loopback peer and with each forwarding header; each error code after `head` cuts the host's response
  (the client raises, and never yields a finish event); a `chunk` before `head` fails the request; a slow reader on one request loses that request while a
  second request on the same socket completes; two accounts in one process.
- End to end, in process: the official `openai` SDK → facade → hub → connector → fake upstream, streamed and
  not, with a tool call and with a cancelled stream; the assertions are on the exact bytes the fake upstream
  received and the exact events the SDK yielded.
- Drivers: on a fake SDK / fake binary that records its options, prompt and environment (§14 L0).
- Live (`-m live`, skipped unless `LITEAICLI_LIVE=1`, run only when the owner asks): the same end-to-end run
  through the Claude driver on the owner's subscription.

## 12. Relation to other projects

- **llm-gateway**: not needed and not changed (§0). It remains the owner's own tool for their own machine;
  someone who runs one can point an `http` upstream at it. lite-aicli's Claude driver does the same job for
  one CLI (the CLI as a plain model call) and learns from the gateway's measured notes, but shares no code
  with it: the gateway is built on Pydantic AI models, the driver translates the chat-completions wire
  format directly. A fix found in one should be checked in the other.
- **lite-model**: not a dependency. A host on lite-model points an OpenAI-compatible backend at the facade;
  provenance then names the facade's model, and the `X-LiteAICLI-*` headers carry the rest.
- **Host A**: adopts in its own repository under its own rules (A4).
- **Workspace rule "every LLM call goes through a role"**: unchanged. lite-aicli carries a call the host's
  role layer already decided on; it chooses nothing.

## 13. Project structure

```
src/lite_aicli/{drivers,upstreams,local,protocol,connector,hub}/   cli.py   py.typed
tests/{unit,e2e,live}/
docs/lite-aicli-design.md
scripts/smoke.py          # the installed wheel alone: `serve` and connector ↔ hub, each on a fake driver
```

Python 3.12, uv (uv_build), pytest + pytest-asyncio + hypothesis, ruff, mypy (strict). Run-time dependencies
at exact versions in the lock: `httpx`, `typer`, `websockets`; extra `claude`: `claude-agent-sdk`; extras `serve` and `hub`: `starlette`,
`uvicorn`. A user installs `lite-aicli[claude]` (with `serve` for the local endpoint); a host installs
`lite-aicli[hub]`. Released as a GitHub
Release wheel, installed by its URL.

## 14. Stages and acceptance

Every stage closes out by step 4 of the AGENTS.md Workflow.

| Stage | Content | Acceptance |
| --- | --- | --- |
| S0 | Repo, this document, AGENTS.md / CLAUDE.md / README, project KB, registration in the workspace `AGENTS.md`, ports 8760 / 8761 | This document confirmed by the owner; a design review handled |
| L0 | Skeleton (pyproject, CI, the socket-refusing conftest, the layer-import test); the driver interface; the Claude driver (§5.4, extra `claude`) on a fake SDK | ruff, mypy, pytest green; every row of the §5.4 table as a test on the exact SDK options and prompt the fake received and the exact chat-completions reply produced, streamed and not; the isolation options (no setting sources, the driver's own MCP list, no built-in tools) and the turn limit asserted for every call shape; `usage` summed over turns; the child's environment has none of the three variables; tools are returned and never executed (the fake tool handler fails the test if called); the two known behaviours; an SDK error result → 429 / 502; cancel and timeout leave no child process; unsupported fields are 400 |
| L1 | The upstream layer (§5.2, §5.5: configuration and its validation, model list, concurrency, daily caps, local log) and the `http` upstream (§5.3); the local entrance (§5.6: `Local`, `liteaicli serve`); `status`, `doctor` | Every allowlist, model and header case of §5.3; the loopback check; caps across midnight; a stream with no usage that crosses the token cap is stopped; the local-entrance tests of §11 |
| L2 | v0.1.0 release wheel; README guide for local use; the first-run notice of §3 | A fresh environment installs the wheel and `scripts/smoke.py` passes; the owner's live run through the Claude driver on their own subscription (`-m live`: text, a tool call handed back, structured output, a stream; run with a marker-writing user hook and user MCP server installed, and neither marker appears, §5.4) recorded in the KB, with the measured gap between estimated and reported tokens (§15) |
| A0 | `protocol`: frames, codec, limits, version negotiation | Every frame round-trips; the property test; each limit rejects one byte over; `protocol` imports no third-party module |
| A1 | Connector (§5.1): the WebSocket client over the upstream layer, streaming, cancel, reconnect | A cancelled request closes the upstream call (the fake driver sees it); `upstream_lost`; backoff sequence asserted; 4401, 4426 and 4001 stop, anything else reconnects; the caps hold for requests that arrive through the connector |
| A2 | Hub: connect endpoint, token stores and `hub token` commands, the facade, `hub serve` | Every row of §6.3; replace-on-second-connection; a revoke from another store instance closes the socket within one ping tick; facade refused without the key, from a non-loopback peer and with each forwarding header; the slow-reader test of §11; the in-process end-to-end test of §11 with the `openai` SDK |
| A3 | v0.2.0 release wheel; README guide for the connector (the official CLI and its sign-in, `liteaicli`, pairing, run at login) | A fresh environment installs the wheel and the smoke script's connector ↔ hub run passes; the owner's live run through hub and connector recorded in the KB |
| A4 | Host A adopts (in its repository, plan mode first): mount, provider entry, offline behaviour for interactive requests and background jobs | Host A's suite green; one role served through the connector end to end on the owner's machine; a job paused by "offline" resumes when the connector returns |
| A5 | More drivers (§5.4, §9): Codex, Gemini CLI, Copilot CLI | The terms read again (§3) and the result recorded; each driver's flags verified against the installed version; a feature the driver lacks is a 400, tested |
| M1 | The `mcp` channel, in the host's repository | The host's decision and acceptance |
| A6 | Several accounts: `PgTokenStore`, token lifecycle per account; host-side work in the host's repository | Two accounts in one hub against PostgreSQL; a token cannot be used for another account; migration checked on an existing single-account deployment |
| D0 | Spike for the `copilot` channel (§9); needs the owner's Copilot account and a GitHub OAuth app; throwaway code | The five questions of §9 answered with evidence and written into this document; the owner decides whether D1 goes ahead |
| D1 | The `copilot` channel behind the facade (§6.6): GitHub sign-in hand-off from the host, token storage, the channel, hub-side caps and usage record (§9) | Designed after D0. The end-to-end test of A2 passes unchanged against the channel with a fake SDK; two accounts never share a token; a call over an account's cap is refused and a stream that crosses it is cut, while a second account is unaffected; every call leaves a usage record for its account only; a revoked GitHub token is 503 |
| As needed | Agent mode (§9), browser pages calling the local endpoint (§9), a shared connection registry, binary bodies | — |

### Stage records

(Appended at the close of each stage: what was done, the rule → test mapping, review findings and how they
were handled.)

- **S0 (2026-11-29)**: repository, first draft of this document, AGENTS.md / CLAUDE.md / README. Codex was
  believed unavailable at first (a stale note about its quota), so a Claude subagent that had not seen the author's
  conclusions did a builder check and an adversarial design review. All eight defects were accepted and fixed
  in this document: (1) the facade's peer check was useless behind a same-machine proxy and the hub claimed a
  TLS check it cannot make → forwarding headers refused, loopback by default, TLS claimed for the connector
  only (§6.2, §8); (2) a host could name any model or profile on the user's upstream, including one billed by
  API key → a required per-upstream model list, no profile header (§5.2, §5.3); (3) a revoke from another
  process could not close a live socket → the token is looked up again per request and per ping (§6.4); (4)
  replace-on-connect plus endless reconnect made two holders of a token flap, and §8 did not say a thief can
  forge replies → 4001 stops the connector, §8 extended (§4.5, §5.1); (5) back-pressure on one socket stalled
  every request → a bounded buffer per request (§4.2); (6) no way to report an upstream failure after `head`
  → `upstream_lost`, the stream is cut (§4.3, §6.3); (7) minor-version compatibility contradicted the
  `protocol` error → unknown types are dropped (§4.4); (8) the feature check did not hold on `/v1/messages`
  → that path is out of v1 (§0). Builder questions settled here: upgrade refusals are close codes, not HTTP
  statuses (§4.1); the models list is served by the hub (§6.3); several tokens per account, one live connector
  (§6.4); uvicorn in the `hub` extra (§13). Left open for the owner: how friends fetch the wheel (§15 item 5).
  A second, Codex adversarial review (2026-11-29, once the quota turned out not to be used up) found two more,
  both accepted: (9) the daily token cap could not be enforced, since a stream without a usage event counted
  as zero and replies were unbounded → a running byte-based estimate that stops a reply mid-stream, and
  `max_reply_bytes` (§5.5); (10) no defined behaviour for an error after `head` other than `upstream_lost` →
  an explicit request state machine, and any `error` in *streaming* cuts the reply (§4.2, §6.3).
  After both reviews the owner changed the shape in conversation (2026-11-29, §0): every channel is to be
  supported, the connector wraps the CLI itself and llm-gateway is not needed, and the project has three
  layers with the drivers and the local entrance built first. §1, §2, §5.4, §5.6, §6.6, §9 and this table were
  rewritten for that. A third review (Codex, 2026-11-29) of the rewritten text found three, all accepted:
  (11) the driver promised "none of the user's configuration" with no mechanism but an empty directory → the
  mechanism is named (no setting sources, own MCP list, no built-in tools), tested on the fake SDK and with
  marker files on the real CLI, and managed policy is excluded from the promise (§5.4); (12) the `copilot`
  channel had no caps or usage record, since both lived on the user's computer → hub-side caps and record,
  in D1's acceptance (§9, §14); (13) "one turn" contradicted the retry turns of structured output → a fixed
  turn limit per request shape, every turn counted (§5.4).
  The owner confirmed the design on 2026-11-29. Project KB written (`projects/lite-aicli/`), the repository
  and ports 8760 / 8761 registered in the workspace `AGENTS.md`.

- **L0 (2026-11-29)**: the Claude driver, from the plan `docs/superpowers/plans/2026-11-29-l0-claude-driver.md`.
  Built: `drivers/base.py` (`DriverError`, the `Driver` protocol), `drivers/wire.py` (request parsing, reply
  and chunk builders, vendor-neutral, standard library only), `drivers/claude/prompt.py` (the transcript
  prompt, the written-call reader), `drivers/claude/runner.py` (the SDK call: isolation, environment scrub,
  billing lock, deferral, limits, cleanup, error mapping), `drivers/claude/driver.py` (`ClaudeDriver.complete`
  and `.stream`). 301 tests, all on a fake SDK; ruff, ruff format, mypy strict and `pytest -W error` clean.
  Six coding tasks, each built by one subagent and reviewed by another, then `/simplify`, a Codex review and a
  whole-branch review, and two fix rounds.

  **Rule → test** (§5.4; files under `tests/unit/`):
  - No tools of the CLI's own; none of the user's configuration; strict MCP; verbatim prompts →
    `test_claude_runner.py`: `test_isolation_options_for_a_plain_call`, `test_isolation_holds_on_every_call_shape`.
  - A fixed number of turns → `test_turn_limit_follows_the_request_shape`, `test_an_empty_schema_is_still_a_schema`.
  - An empty temporary directory, removed → `test_the_cwd_is_a_fresh_empty_directory_removed_afterwards`,
    `test_a_failed_run_leaves_no_cwd_behind`.
  - The subscription and nothing else, no configuration by environment → `test_the_command_unsets_the_three_variables`,
    `test_the_command_unsets_every_claude_variable_but_the_sign_in`, `test_the_env_prefix_really_drops_the_variables`
    (a real child process), `test_options_env_may_not_carry_a_scrubbed_name`,
    `test_a_scrubbed_name_in_options_env_stays_a_runtime_error`.
  - The billing lock, failing closed → `test_a_known_api_key_source_stops_before_any_text`,
    `test_an_unrecognised_key_source_stops_without_being_echoed`, `test_anything_before_a_confirmed_sign_in_is_refused`,
    `test_the_subscription_key_source_runs`.
  - A fresh process per request, bounded, stopped on timeout or cancel → `test_concurrency_is_bounded_by_the_limit`,
    `test_timeout_is_504_and_closes_the_generator`, `test_the_timeout_counts_from_the_start_of_the_run`,
    `test_cancellation_closes_the_generator_and_removes_the_cwd`,
    `test_closing_the_stream_early_closes_the_generator_and_frees_the_slot`.
  - `system` / one user message / several turns / tool history → `test_claude_prompt.py`:
    `test_single_user_turn_is_the_prompt_as_is`, `test_two_turns_become_a_transcript_ending_with_the_reply_instruction`,
    `test_tool_history_uses_the_tool_instruction`, `test_a_turn_cannot_forge_another_turn`,
    `test_a_tool_result_cannot_forge_a_turn`, `test_attribute_values_and_arguments_are_escaped`.
  - `tools` handed back and never run; names and schemas → `test_offered_tools_are_deferred_and_never_run`,
    `test_a_bare_offered_name_is_accepted_and_an_unknown_name_is_502`,
    `test_a_tool_schema_reaches_the_model_unchanged_but_for_the_added_keys`; `test_claude_driver.py`:
    `test_a_tool_call_is_handed_back`; `test_wire.py`: the tool-name and schema-type rows.
  - `finish_reason` → `test_finish_reasons`, `test_a_tool_use_with_stop_reason_end_turn_finishes_as_tool_calls`,
    `test_a_deferred_run_without_a_host_call_is_a_502`.
  - `response_format` → `test_structured_reply_is_compact_json_and_the_schema_reaches_the_sdk`,
    `test_with_a_schema_the_hook_gives_no_decision_for_the_structured_output_tool`,
    `test_a_falsy_structured_value_is_still_the_content`.
  - Streaming, incremental and buffered → `test_incremental_stream_is_exact`, `test_text_without_deltas_is_sent_once`,
    `test_stream_with_tools_is_buffered_and_carries_indexed_tool_calls`, `test_stream_with_a_schema_is_buffered`,
    `test_a_failure_mid_stream_raises_after_the_chunks_and_sends_no_final_chunk`,
    `test_a_failed_buffered_stream_yields_zero_chunks`, `test_closing_the_stream_closes_the_sdk_generator`.
  - Unsupported fields are 400; a malformed body is 400 → `test_wire.py` (one test per row of the plan's table,
    plus non-object bodies and deep nesting); `test_a_bad_request_is_a_400_and_the_sdk_is_never_called`.
  - Settings accepted, not applied, reported → `test_ignored_lists_what_the_cli_cannot_apply` and the
    `ignored_params` tests in `test_wire.py`.
  - A call written as text → `test_a_call_written_as_text_is_read_back`,
    `test_written_markup_followed_by_anything_but_closing_tags_stays_text`,
    `test_a_named_reference_without_a_semicolon_cannot_hide_what_follows`,
    `test_any_call_written_by_the_transcript_reads_back_exactly` (property test).
  - Error mapping, and no caller or model text in errors → `test_error_mapping`,
    `test_any_other_sdk_exception_is_a_502_naming_only_its_type`, `test_error_messages_never_quote_model_text`,
    `test_a_result_error_says_why_without_the_prompt`; `test_wire.py`: `test_error_message_never_contains_caller_text`.
  - Layers → `test_layers.py`. Tests reach nothing but loopback → `test_conftest_sockets.py`.

  **Review findings and what was done.** Task reviews: a deeply nested tool-call arguments string raised
  `RecursionError` (fixed, 400); the three-name environment list missed the provider switches (fixed by a
  prefix rule, then widened below). `/simplify`: one `compact_json`, one `host_tool_name`, a quota helper,
  shared test helpers, parametrized tests; an empty schema is still a schema; a 429 `ResultError` is a quota
  error. Codex (whole branch): a request body that is not an object raised `AttributeError` (fixed, 400).
  Whole-branch review, all accepted and fixed: (C1) the billing lock was a list of two bad sources and let
  `/login managed key`, a Console API key, run → an allowlist that fails closed; (I1) the SDK rewrote a tool
  schema without `properties` into a parameter map → completed before the SDK sees it; (I2) `CLAUDE_CODE_*`
  configuration by environment (plugin dirs, endpoint, settings paths) was outside the scrub → the rule of
  §5.4; (I3) exceptions other than the SDK's own escaped with raw text, and an inner timeout was reported as
  the driver's deadline → 502 naming only the type, 504 only on the driver's deadline; (I4) `finish_reason`
  and `tool_calls` could disagree → derived from the calls, 502 for a deferral with nothing to hand back;
  (I5) tool names were not validated and reach a delimited CLI argument → the name rule; (I6) the written-call
  read-back fired on markup the model only quoted or declined → only at the end of the reply. The first fix
  of (I6) computed the end of the JSON through an HTML-unescape position map and was wrong for a named
  reference without a semicolon (`{"to":"evil@x&amp"}Declined.` still became a call); the second round deleted
  the map: the JSON is read from the raw text and its strings unescaped afterwards. A second reviewer then
  attacked the rule with some forty inputs and found none that yields a call with prose after it.
  Rejected or left: reordering the slot and the directory cleanup (milliseconds); merging the three
  environment-command tests (explicit expected values are the point); a lazy role chunk (the early chunk gives
  the client its first byte); driver-owned `IGNORABLE` (no second driver yet). Known and accepted: the
  closing-tag pattern accepts any single-token closing tag, so a one-word refusal shaped as a tag would pass;
  text inside the opening tag's attributes is not examined; `NaN` in written arguments is read and would be
  written back as invalid JSON (to fix in L1: refuse non-finite numbers in the reader).

  **What L0 could not prove; L2's live run must** (the checklist for that run): closing the SDK generator
  really ends the child process; an empty tool list makes allowed-tool entries inert; `apiKeySource` is `none`
  for a claude.ai sign-in, arrives before any content, and the abort lands before the model is billed; the
  sign-in survives the environment scrub (the keep-list is enough); a user-level hook, MCP server and plugin
  directory are not loaded (marker files; add `CLAUDE_CODE_PLUGIN_DIRS` to that test); the real shape of
  partial-message events; `usage` is the total over turns; with tools and a schema together, whether the CLI's
  structured-output tool passes through the PreToolUse hook; whether the CLI adds context of its own to an
  empty system prompt.

  **For the owner**: llm-gateway shares the billing-lock list, the three-name environment scrub, the tool
  schema rewrite, the unmapped exceptions, the `finish_reason` mismatch, the unvalidated tool names and the
  wide read-back (its code is where this was ported from). It was not changed.

- **L2 probe (2026-11-29, owner-approved, before L1)**: seven real calls through `ClaudeDriver` on the owner's
  Claude subscription, `claude-haiku-5-5`, claude-agent-sdk 0.2.174 (bundled CLI 2.1.310), from a shell that
  carried fifteen `CLAUDE_*` variables (among them `CLAUDE_CODE_PLUGIN_DIRS` and `CLAUDECODE`). All seven
  answered, about 2 s each. Proven: the sign-in survives the environment scrub and `apiKeySource` is `none` for
  a claude.ai sign-in (the fail-closed lock let every call run); a tool call is handed back and not executed
  (`get_weather {"city":"Paris"}`); a tool with no parameters is offered as a schema (`get_time {}`);
  structured output works alone and with tools offered (so the hook leaving the structured-output tool alone
  is right); streaming is real (six content deltas, first chunk at once); a tool-history transcript is
  answered from the tool result; no child process is left after any call and no temporary directory is left
  behind. Seen: a plain "pong" call costs about 626 prompt tokens with an empty system prompt, so the CLI adds
  context of its own; with tools or a schema about 1,050–1,250. Not yet proven: that user-level hooks, MCP
  servers and plugins are not loaded (the marker test needs a change to the owner's user settings; not done
  without asking), and that `usage` is the sum over turns.

- **L1 (2026-11-30)**: the upstream layer and the local entrance, from the plan
  `docs/superpowers/plans/2026-11-29-l1-upstreams-local.md`. Built: `upstreams/{errors,config,usage,log,base,
  sse,http,cli,layer}.py`, `local/{library,server}.py`, `cli.py`, `doctor.py`. 992 tests (fakes; real uvicorn on
  loopback for the server and an `openai` SDK contract test), ruff, mypy strict and `pytest -W error` clean.
  Eight tasks, each built by one subagent and reviewed by another; almost every review drove a fix round, most
  through adversarial probes. Close-out: `/simplify`, a Codex review, a whole-branch review on the most
  capable model, and a fix wave in three rounds.

  **Rule → test** (`tests/unit/` unless named): configuration rules → `test_upstream_config.py` (one test per
  rule, the exact key asserted); usage store, crash safety, cross-process counting and reservations →
  `test_usage.py`; log and rotation → `test_upstream_log.py`; http upstream (loopback literal, no redirects, no
  proxy env, no cookies, the key, identity encoding, timeouts) → `test_http_upstream.py`; cli upstream (bytes,
  status replies, held role chunk, out-of-band usage, missing extra) → `test_cli_upstream.py`; the layer
  (routing, strict keys, features, caps at arrival and mid-stream, reservations across two layers, Busy, the
  one end of a request, usage rules, the log line) → `test_layer.py`; `Local` → `test_local.py`; `serve`
  guards and streaming → `test_local_server.py`, `tests/contract/test_serve_openai_sdk.py`; CLI and doctor →
  `test_cli.py`, `test_doctor.py`; SSE splitting → `test_sse.py`; layering → `test_layers.py`.

  **What the reviews found and what was done** (each fixed with a test that failed first): configuration
  values that escaped as raw exceptions (bad IPv6, non-UTF-8 file, huge or non-finite timeouts); a negative
  usage delta that reset every day's count, and no fsync before the rename; an http client cookie jar that
  replayed an upstream's `Set-Cookie` to every caller (Critical), and an API key echoed in an encoding error;
  `NaN`/`Infinity`/`1e999` accepted in or emitted as JSON; the token estimate counting SSE framing (30–60×
  too high), then a field list that counted only three fields (a `reasoning` or `refusal` stream passed the cap
  at ~0 tokens); a reported usage of 0 from an http upstream trusted; doctor running the signed-in CLI in the
  shared `/tmp`. Whole-branch: the token cap was per process (Codex) → shared reservations; a cli stream
  counted by estimate unless the caller asked for usage → out of band, then (round 2) an unfinished run
  counted only its bytes (19,510 real vs 30) → usage kept current from the stream; a client leaving during
  `open` went unnoticed; `{"model":…,"Model":…}` and other case variants sidestepped the model list for a Go
  upstream → 400; a quota refusal before the first token arrived as 200 + a cut (this reversed the Task 4
  ruling); a reservation with a pid ≥ 2³¹ or an expiry written as a 400-digit integer made every request a
  500 (rounds 2 and 3). Rejected or left: listed in §5.5's "Edges" and the ledger's deferred items — per-process
  `Busy`, text under framing keys, per-flight file writes on the event loop, h11's plain-text 400s, path
  aliases, `Driver.stream` typing.

  **L2 checklist additions**: the same prompt through the real CLI non-streamed, streamed, and streamed with
  `include_usage` — reported total against the estimate; a real quota refusal on a plain-text stream; a client
  leaving during a real non-streamed run kills the child; a real Ollama with `"Model"` and `"Stream"` keys and
  with and without `include_usage`; the `openai` SDK's automatic retries on 429 add nothing to `usage.json`; a
  real browser page (fetch, form post, `<img>`) against `serve`; `serve` and `Local` on one state dir; uvicorn
  at its default log level on a cut stream; `claude auth status --json` field names on the installed CLI.

- **L2 (2026-11-30)**: v0.1.0 for local use. Built: the first-run risk notice (`liteaicli accept-risk`;
  `serve` and `Local.from_config` refuse until it is accepted, `doctor` reports it), version 0.1.0,
  `scripts/smoke.py` (the installed wheel alone: a stdlib fake upstream, `Local`, `serve` with a token, the 401
  and 403 guards, `status`), live tests under `tests/live/` (skipped unless `LITEAICLI_LIVE=1`), CI package and
  release jobs (a `v*` tag builds, checks the tag names the version, smoke-tests the wheel alone and publishes
  that build), the README install guide. Codex review: approve, no findings.

  **Live run on the owner's subscription** (`claude-haiku-5-5`, claude-agent-sdk 0.2.174 / CLI 2.1.310), all
  passed: text; a tool call handed back and not run; structured output; a real incremental stream; `serve`
  with the official `openai` SDK. The same prompt cost 715 tokens non-streamed (reported), 717 streamed without
  `include_usage` (out-of-band usage) and 715 with it; the byte estimate was 100–210, so on the cli upstream
  the estimate alone would undercount 3–7×, and reported usage is what holds the cap. An early-closed stream
  counted 651 against a prompt side of 643 (estimate ~100). The CLI's own context varies by a few tokens per
  run (638–645 for one prompt), so the early-close test matches within 5 %. **Marker check**: with a
  marker-writing user `SessionStart` hook, a `UserPromptSubmit` hook and a plugin hook (via
  `CLAUDE_CODE_PLUGIN_DIRS`) installed, a control `claude -p` call wrote all three markers and a call through
  lite-aicli wrote none; the user settings were restored byte for byte (SHA-256 checked). Not tested: a
  user-level MCP server (it lives in `~/.claude.json`, next to the sign-in state, which was not touched).
  Seen: an "Event loop is closed" message from an SDK subprocess transport collected after the test loop ended
  (no `claude` process was left).

- **A0–A3 (2026-11-30)**: v0.2.0, the connector and the hub, from the plan
  `docs/superpowers/plans/2026-11-30-a-tunnel.md` (branch `a-tunnel`). Seven coding tasks, each built by one
  subagent and reviewed by another (most reviews probed adversarially and drove a fix round), then
  `/simplify`, a Codex adversarial review (approve, no findings), a whole-branch review and one fix wave. All
  tests on fakes and loopback; ruff, ruff format, mypy strict and `pytest -W error` clean; the smoke script
  passes on the installed wheel.

  **Built, per task**: (1, A0) `protocol/{frames,codec,strict_json}.py`: the frames, strict JSON, every field a
  peer sends validated at decode, limits, close codes, `split_chunk`. (2, A1a) `connector/session.py`: request
  frames served through the upstream layer, the fixed allowlist, L1 errors mapped to codes with status and
  type, cancel, an in-flight cap with back-pressure into the reader, every close bounded by a grace.
  (3, A1b) `connector/client.py` and `liteaicli connect`: dial (no proxy, no redirect), hello / welcome,
  keepalive, guarded sends, backoff, the stop codes, signals. (4, A2a) `hub/tokens.py` and
  `liteaicli hub token`. (5, A2b) `hub/{registry,connect}.py`: the connect endpoint, one live connection per
  account, the token re-check, bounded per-request buffers, the send deadline, the log filter. (6, A2c)
  `hub/{facade,app}.py` and `liteaicli hub serve`. (7, A3) `tests/e2e/test_tunnel.py`, the smoke script's hub
  and connector run, the README guides, v0.2.0. Close-out: `common.py` (stdlib-only helpers shared by the
  layers), public wire helpers in `protocol`; the fix wave below.

  **Acceptance → test** (files under `tests/unit/` unless named):
  - A0: every frame round-trips, the property test, each limit one byte over, `protocol` imports nothing
    third-party → `test_protocol.py` (`test_round_trip`, `test_property_round_trip`,
    `test_frame_limit_one_byte_over`, `test_body_limit_one_byte_over`, `test_chunk_limit_one_byte_over`,
    `test_hello_limits`), `test_layers.py`
    (`test_the_protocol_package_loads_nothing_third_party_or_from_the_package`).
  - A1: a cancelled request closes the upstream call → `test_connector_session.py`
    (`test_cancel_mid_stream_closes_the_reply_frees_the_slot_and_logs_once`); `upstream_lost` →
    `test_an_error_after_the_head_cuts_the_reply_and_closes_it`; backoff →
    `test_connector_client.py` (`test_failed_dials_back_off_from_1_s_doubling_to_60_s_with_seeded_jitter`,
    `test_backoff_restarts_at_1_s_after_a_link_that_stayed_up_60_s`); 4401 / 4426 / 4001 stop, anything else
    reconnects → `test_a_stop_code_ends_the_connector_with_its_message_and_exit_code`,
    `test_a_real_hub_that_selects_no_subprotocol_and_closes_4426_stops_the_connector`,
    `test_any_other_close_reconnects`; caps through the connector →
    `tests/e2e/test_tunnel.py` (`test_the_connector_caps_surface_as_429_over_limit`).
  - A2: every row of §6.3 → `test_hub_facade.py` (the `test_row_*` tests); replace-on-second-connection →
    `test_hub_connect.py` (`test_a_second_connection_replaces_the_first_with_4001_and_fails_its_requests`); a
    revoke from another store within one ping tick →
    `test_a_revoke_from_another_store_closes_4401_within_one_ping_tick`; the facade guards →
    `test_hub_facade.py` (`test_a_missing_or_wrong_facade_key_is_401_and_reads_no_body`,
    `test_a_peer_that_is_not_loopback_is_403`, `test_each_forwarding_header_is_403_and_reaches_no_connector`);
    the slow reader →
    `test_a_slow_consumer_is_cut_alone_while_another_request_completes_and_pings_go_on`; two accounts →
    `test_two_accounts_with_the_same_request_ids_never_cross_and_stray_ids_are_dropped`,
    `test_two_accounts_reach_only_their_own_connector`; the end-to-end test with the `openai` SDK →
    `tests/e2e/test_tunnel.py` (plain, streamed, tool call, host disconnect, caps, replace; the disconnect
    and replace tests also assert the hub side lets go, `conn.in_flight == 0`); no secret in the hub's log at
    DEBUG and trace under each uvicorn WebSocket implementation →
    `test_no_hub_log_record_at_debug_carries_the_token_or_frame_text`.
  - A3: the wheel in a fresh environment and the smoke script's connector ↔ hub run → `scripts/smoke.py` in
    CI. **Open**: the owner's live run through hub and connector is not yet recorded in the KB.

  **Rulings during the stage** (deviations from the text above, now written into §4–§6): the `error` frame's
  `status` and `type` and the added codes, the hub answering from its own table (§4.3); `hello` from the
  layer's upstreams, no reachability check at connect time (§4.1); a request frame names the upstream only
  when the host sent `X-LiteAICLI-Upstream`; `/v1/models` answered from `hello`; no proxy support, a stable
  link before the backoff resets, timers clamped to 60 s, a second signal exits at once, `ws://` only to a
  literal loopback address (§5.1); the hub silences websockets' DEBUG output (§6.2); an `Origin` on the
  connect endpoint is 4401 and on the facade 403; token lookups off the event loop under a thread lock;
  every hub send has a deadline covering the write only; the facade key is at least 32 characters; `hub
  serve` binds a loopback literal with proxy headers off; admission against `max_concurrency` (§6.3);
  existing directories are not tightened to 700 (only those the token store creates).

  **Review findings fixed** (each with a test that failed first): (Task 1) fields a peer sends that were not
  validated (headers, status, type, path, method, ids). (Task 2) unbounded tasks with a slow send (+900 MiB on
  300 × 1 MiB) → an in-flight cap with back-pressure; `aclose` missed tasks being stopped and the session served
  after it; a hung reply close made `aclose` unbounded → the layer shields its inner close and every shielded
  close is bounded by a 10 s grace. (Task 3) environment and system proxies used for `wss` → `proxy=None`; the
  backoff reset after any welcome (a redial every second) → only after 60 s up. (Task 4) a FIFO at the token
  path hung the store under its lock → refused without blocking; the path named in CLI errors. (Task 6) the
  pre-head status and type taken from the frame → the hub's own table; no admission before shipping (30 ×
  8 MiB ≈ 1 GB) → admission, a deadline on the write only; a 1xx head or 204 / 304 with data → `protocol`;
  `models` re-checks the token. (`/simplify`) the facade's upstream-name pattern drifted from the codec's →
  aligned. (Final review and fix wave) 4426 never stopped a real connector (it closed 4400 before reading the
  hub's close) → the hub's close frame is read after its own (§4.1); `liteaicli status` said "connector: not
  built yet" → `connector.json` (§5.1); a configuration over `hello`'s limits crashed `connect` after dialing →
  refused by the configuration with the codec's numbers, and the hello encoded once before dialing; the
  "at most 64 labels" message for one over-long name; request paths with `%`, `;` or a non-normal form →
  refused by the codec (§4.2); the e2e disconnect and replace tests assert the hub side; the log test
  parametrised over `auto`, `websockets` and `websockets-sansio` at trace; a layer test that `drivers` imports
  nothing else from the package; a racy assertion in
  `tests/contract/test_serve_openai_sdk.py::test_a_streamed_completion_iterated_to_the_end` (the slot is freed
  just after the client reads the end) now waits, bounded; docstrings that said the token is kept only in a
  closure (the ASGI scope holds the header too) and that the facade answers with a frame's status and type.

  **Rejected or left** (one line each): the `hub` extra's exact pins (decided at A4 in host A's plan; a host
  with other Starlette or uvicorn pins cannot install `[hub]` until loosened); the connector's own statuses
  for its codes (cosmetic: the hub ignores them); a stray `cancel` for a request whose frame never encoded; the
  stale close spawned on replace rather than awaited (≤ 5 s gap accepted); the layer's 10 s grace as a module
  constant (`Session(close_grace_s)` does not bound the mid-stream cancel path); underscore-named forwarding
  headers not refused (proxies use hyphens); `Welcome.hub` not validated in form; `encode(Unknown)` raises
  `KeyError`; per-process concurrency; C1 controls and U+2028 / U+2029 still accepted in header values, paths
  and labels; the `//` and `..` checks skip the query string; one shared hash → id function in `tokens.py`;
  "stayed up" measured to the moment a drop is detected; the body read before admission (bound as in §6.3).
  **Left for a later stage** (each changes what an existing test pins, so it gets its own change): `hello`
  upstream names held to the upstream-name pattern (a protocol validation change, plan mode; today any label
  without control characters passes and reaches the `X-LiteAICLI-Upstream` header, so no CR or LF can), and
  the configuration refusing a plain hub that names `localhost` (only `dial_url` refuses it, so `doctor` accepts
  a hub that `connect` then refuses with exit 2). The 4426 stop is built as "close 4400 at once, then read the
  hub's close frame": a 4426 that came first or crossed our close stops the connector with exit 4.

**v0.2.1 (2026-11-30).** The Claude driver passed no `--no-session-persistence`, so every call left a Claude
Code session (the full prompt and reply) in a folder named after its deleted temporary cwd; found by the owner
asking whether host A's conversations show in Claude Code (39 folders after one day of tests, deleted). Fixed
by the flag (§5.4), red first in the unit tests (every call shape) and live. llm-gateway's `claude-agent-sdk`
backend does the same and is left to its own repository.

**A4 record (2026-11-30).** Built in host A's repository under its own rules (plan mode, its close-out: /simplify,
Codex, re-run every check); lite-aicli itself is unchanged, host A pins the v0.2.0 wheel (`[hub]`).

- **What host A built**: the hub mounted at `/aicli` in its own ASGI app, only with its job worker in the same
  process (the reconnect watcher lives there); a provider entry of its existing `openai_compatible` kind pointing
  at `http://127.0.0.1:<port>/aicli/a/<account>/v1` with the facade key; the facade's `liteaicli_connector_offline`
  and `liteaicli_over_limit` types (read from pydantic-ai's `ModelHTTPError.provider_error_type`) mapped to its own
  error codes with a fixed message; background jobs pause on them without spending an attempt and without leaving
  a failed row, retry after 6 h at the latest, and resume as soon as the account's connection comes back; the
  facade path blocked in its reverse proxy; a health field for the connector that never degrades the overall
  status. On its VM only two roles move to the connector; the rest stay where they were (owner, 2026-11-30).
- **Acceptance, on the owner's machine** (host A, its steward and the connector all local; every role through
  the facade on `claude-haiku-5-5`): with the connector off, "generate all" on two nodes left both jobs pending,
  0 attempts, no message rows, next retry in ~6 h; `liteaicli connect` attached, both jobs resumed at once and
  finished (`node.explain`, then `notes.update`, `kb.draft_entry`, `judge.freshness` in the background), 7 calls in
  lite-aicli's log, all 200 with reported (not estimated) usage. The facade refused a request carrying
  `X-Forwarded-For` (403).
- **Found on the way**: the OpenAI SDK under a host's provider retries a 503 / 429 twice by default, so an offline
  answer reaches the user 1–3 s late (left); a host whose roles reach the facade under another URL shape loses its
  offline pre-check (host A's note).

**A5 record (2026-12-01).** Codex and Gemini CLI drivers for host A's client edition (owner: Claude, ChatGPT through
Codex and Gemini, chosen on a settings page; Gemini through its CLI with a warning). Terms read again (§3). The
Claude driver's transcript and written-call reader became shared (`transcript`, `read_back_written_calls` with a
name resolver); the risk notice is version 2 (Codex, Gemini CLI and Google's terms), so it is accepted again.
`doctor` checks each headless CLI on PATH and its sign-in (Codex: `codex login status`; Gemini: the sign-in its
settings name, plus a warning about Google's terms). Tested with a fake CLI process for both (22 tests, each
seen failing by breaking its line); Codex accepted live on the owner's ChatGPT plan.
Close-out: `/simplify` moved the shared transcript and written-call reader to `drivers/transcript.py`, the
token count and OpenAI usage shape to `drivers/wire.py`, gave the headless CLIs one base (environment scrub,
`NO_COLOR`), one binary lookup the doctor shares, their own doctor checks and one registry (`HEADLESS_CLIS`); its
suggestion to cache `codex login status` was rejected (the billing lock holds for every run). Codex review: a
prompt write that outlived the deadline escaped as a bare `TimeoutError` (fixed: 504 `liteaicli_timeout`); a whole
Gemini message after its deltas would repeat the text (0.71.1 sends only deltas; handled anyway: a whole
message is the reply only when no delta came).

**A5 follow-up (2026-12-02, v0.3.1): Gemini through Antigravity CLI.** Live on the owner's account, Gemini CLI first
refused `--ignore-env` (read by its loader, unknown to its parser), then could not find its sign-in from a private
home (0.72.0 keeps it in `~/.gemini/oauth_creds.json`), then Google refused the client itself: personal accounts are
no longer served through Gemini CLI (since 2026-06-18). The owner chose Antigravity CLI knowing its terms forbid
this use (§3), keeping the driver name `gemini`. The headless frame gained `binary` (the program on PATH, which the
doctor shares), `stdin` (the prompt as the CLI takes it) and `links` in an `Invocation`. The fake CLI accepts only
the flags `agy --help` lists. The risk notice is version 3 (Antigravity and its terms), so it is accepted again.
Tests: the driver's 15 agy tests were seen failing before the code; the keychain-link test fails with a cleanup
that follows links; the `structured_output` test failed first on the live finding.

## 15. Open questions

1. Settled 2026-11-29 (§5.4): settings the CLI cannot honour are accepted and reported in
   `X-LiteAICLI-Ignored-Params`, because host A sends `max_tokens` and a forced tool choice on its ordinary
   calls.
2. **Where the pairing token lives on macOS**: a mode-600 file in v1; the keychain is nicer and adds a
   dependency. Decide at A3 from how the friends actually install it.
3. **How far the token estimate is from reported usage** (§5.5: bytes ÷ 3). It only has to err high; A1
   measures it on recorded replies (English, Chinese, tool calls, streamed) and adjusts the divisor if it does
   not. The body stays unchanged: the connector never adds `stream_options` on the host's behalf.
4. Settled 2026-11-30 (owner, A4): host A's background jobs **pause indefinitely** while the connector is offline
   — no attempt is spent, nothing is written — and resume when it reconnects (§14 A4 record).
5. **The `copilot` channel's unknowns** (§9, stage D0): tool pass-through, structured output, streaming, how
   a call is counted, and whether GitHub's terms for the SDK say anything about apps used by people other
   than the developer.
6. **Which channel a friend gets** depends on what they already pay for (Claude / ChatGPT → `connector`;
   Copilot → `copilot`). Not known yet.
7. Settled 2026-11-29: the repository is public (§0), so friends install the release wheel by its URL
   (`uv tool install <release URL>`).
8. Settled 2026-12-01 (W1, host A's client edition needs it): **the user's side runs on Windows** — upstreams,
   drivers, the local entrance, the doctor — tested on a Windows runner in CI. File locks use `msvcrt` there
   (one byte far past the content, so readers are never blocked); modes and `O_NOFOLLOW` have no Windows
   meaning (a file under the user's profile is private by its ACL); the log rotates under a lock file beside it.
   The hub and the connector stay POSIX only (`posix` test marker).
