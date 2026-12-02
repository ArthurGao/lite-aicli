# lite-aicli

Lets an application make its model calls on the AI subscription you are signed in to, through the vendor's
official CLI, instead of on an API key.

- **Drivers**: run the official CLI (Claude Code first) as one plain model call: none of its own tools, an
  empty working directory, your subscription only.
- **Local entrance**: for an app on the same computer. A Python call, or `liteaicli serve`, an
  OpenAI-compatible endpoint on `127.0.0.1`.
- **Connector + hub**: for an app hosted elsewhere. `liteaicli connect` runs on your computer, dials out to the
  app and opens no port; the hub (`lite_aicli.hub`) is mounted in the app.

**Status: v0.2.0 (2026-11-30).** The Claude driver, the local entrance (`Local`, `liteaicli serve`), the
connector (`liteaicli connect`) and the hub (`lite_aicli.hub`, `liteaicli hub serve`, `liteaicli hub token`)
are built and tested on fakes, end to end (stages L0–L2, A0–A3). See `docs/lite-aicli-design.md`.

## Read this first

- This is for its owner and a few friends, each using **their own** subscription from **their own** computer.
- The vendors' terms restrict products that run on consumer subscriptions. Using your subscription this way may
  get it rate-limited or suspended. That risk is yours; the basis for each channel and the date it was last
  checked are in the design, §3.
- Pairing with an app lets that app spend your subscription, within the daily caps you set. Stop the connector
  to end it.
- lite-aicli never reads or sends your credentials. You sign in with each vendor's own tool.
- It keeps no copy of what you send or receive: no prompt or reply text in its log, and the CLI is told to save
  no session (Claude Code otherwise keeps every run under `~/.claude/projects/`).

## Channels: basis and date checked

| Channel | Route | Checked |
| --- | --- | --- |
| Claude subscription | official Claude Agent SDK → your `claude` binary | 2026-11-29 |
| ChatGPT (Codex) | `driver = "codex"`: the unmodified `codex exec` on your ChatGPT sign-in; no statement permits or forbids it (grey area) | 2026-12-01 |
| Gemini (Antigravity CLI) | `driver = "gemini"`: the unmodified `agy` in headless mode on your Google sign-in (install: `curl -fsSL https://antigravity.google/cli/install.sh \| bash`, then run `agy` once to sign in). **Antigravity's terms forbid using it as a raw model proxy or inference backend, which is what this does; Google may suspend your Antigravity access.** Gemini CLI no longer serves personal accounts (since 2026-06-18) | 2026-12-02 |
| GitHub Copilot | not built (design §9) | 2026-11-29 |

## Install and use

Which extras to install depends on the role:

| Role | Extras | Commands |
| --- | --- | --- |
| A program on this computer | `[claude,serve]` | `liteaicli serve`, or `Local` in Python |
| Your computer, paired with an app hosted elsewhere | `[claude,connect]` | `liteaicli connect` |
| The host that runs the app | `[hub]` | the mounted hub, `liteaicli hub serve`, `liteaicli hub token` |

The steps below are for a program on this computer; the connector and the hub follow.

1. Install the official Claude Code and sign in with your subscription (`claude`, then `/login`;
   `claude auth status` shows the login). lite-aicli uses that sign-in and never reads it.
2. Install lite-aicli from its release wheel:

   ```sh
   uv tool install "lite-aicli[claude,serve] @ https://github.com/ArthurGao/lite-aicli/releases/download/v0.2.0/lite_aicli-0.2.0-py3-none-any.whl"
   ```

3. Write `~/.config/liteaicli/config.toml` (mode 600: `chmod 600 ~/.config/liteaicli/config.toml`). Only
   the models you list are served; set daily caps:

   ```toml
   [upstreams.claude]
   kind = "cli"
   driver = "claude"                     # the official `claude` binary, signed in by you
   models = ["claude-sonnet-5-5", "claude-haiku-5-5"]
   max_concurrency = 2
   timeout_s = 300

   [upstreams.ollama]                    # optional: an OpenAI-compatible server on loopback
   kind = "http"
   base_url = "http://127.0.0.1:11434"   # the server root; /v1 is added
   models = ["qwen3:8b"]
   features = ["structured", "stream"]

   [limits]
   daily_requests = 300
   daily_tokens = 5_000_000
   ```

4. Read and accept the risk notice once: `liteaicli accept-risk`. Until then `liteaicli serve` and
   `Local.from_config()` refuse to start.
5. Check the setup: `liteaicli doctor` (the configuration, file modes, the notice, the Claude login, each
   `http` upstream's model list). It makes no model call.
6. Serve the OpenAI-compatible endpoint on `127.0.0.1:8761`. Set a token first: any program on this
   computer can reach the port.

   ```sh
   export LITEAICLI_LOCAL_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
   liteaicli serve                       # --port to change it; loopback only
   ```

   Call it with any OpenAI SDK, the token as the API key:

   ```python
   import os
   from openai import OpenAI

   client = OpenAI(base_url="http://127.0.0.1:8761/v1", api_key=os.environ["LITEAICLI_LOCAL_TOKEN"])
   reply = client.chat.completions.create(
       model="claude-haiku-5-5", messages=[{"role": "user", "content": "Say hello"}]
   )
   print(reply.choices[0].message.content)
   ```

7. Or call it from Python in your own process, without a server:

   ```python
   import asyncio
   from lite_aicli import Local

   async def main() -> None:
       aicli = Local.from_config()       # ~/.config/liteaicli/config.toml, or $LITEAICLI_CONFIG
       try:
           request = {"model": "claude-haiku-5-5", "messages": [{"role": "user", "content": "Say hello"}]}
           reply = await aicli.chat_completions(request)
           print(reply["choices"][0]["message"]["content"])
           async for chunk in aicli.chat_completions_stream(request):
               for choice in chunk["choices"]:
                   print(choice["delta"].get("content") or "", end="")
       finally:
           await aicli.aclose()

   asyncio.run(main())
   ```

8. `liteaicli status` prints today's requests and tokens against the caps and the last requests
   (no prompt or reply text is logged).

Running `liteaicli serve` at login is not automated; start it yourself when a program needs it.

An app built on lite-model (the lite-ai stack) needs no code change: point its backend at the endpoint with
lite-model's `openai` type, the token in the variable it names, and the channel set to `subscription`.
Checked 2026-11-30 with glassdesk end to end (its agent loop with tool calls, a knowledge-base search and a cited
answer) on `claude-haiku-5-5`:

```sh
LITEAICLI_LOCAL_TOKEN=…                  # the token `liteaicli serve` was started with
GLASSDESK_LLM__BACKENDS='{"aicli": {"type": "openai", "base_url": "http://127.0.0.1:8761/v1", "api_key_env": "LITEAICLI_LOCAL_TOKEN", "channel": "subscription"}}'
GLASSDESK_LLM__BACKEND=aicli
GLASSDESK_LLM__MODEL=claude-haiku-5-5    # one of the models in your configuration
```

The endpoint binds loopback only, so an app in a container on this computer cannot reach it (the container's
`127.0.0.1` is its own): run the app on the computer itself.

## Connect to an app hosted elsewhere (your computer)

`liteaicli connect` dials out to the app's hub over a WebSocket and serves the hub's requests on your
subscription, within your configuration's models and daily caps. It opens no port.

1. Steps 1, 3, 4 and 5 above (Claude Code signed in, the configuration, `liteaicli accept-risk`,
   `liteaicli doctor`), with the `connect` extra instead of `serve`:

   ```sh
   uv tool install "lite-aicli[claude,connect] @ https://github.com/ArthurGao/lite-aicli/releases/download/v0.2.0/lite_aicli-0.2.0-py3-none-any.whl"
   ```

2. Get a pairing token from the app's operator (they create it with `liteaicli hub token create`, below; it is
   shown once). Save it in a file only you can read:

   ```sh
   (umask 077 && printf '%s\n' 'lac_…' > ~/.config/liteaicli/token)
   chmod 600 ~/.config/liteaicli/token     # connect refuses a token file with any other mode
   ```

   `LITEAICLI_TOKEN` in the environment works too, when no `token_file` is configured.

3. Add the hub and the token file to the top of `~/.config/liteaicli/config.toml` (before any `[table]`):

   ```toml
   hub = "https://app.example.net/aicli/connect"
   token_file = "~/.config/liteaicli/token"
   ```

   The hub must be `https://` or `wss://`. Plain `http://` or `ws://` is accepted only for a literal loopback
   address (`127.0.0.1` or `[::1]`, not `localhost`), for a hub on this computer.

4. Run it in a terminal and leave it running while the app needs it:

   ```sh
   liteaicli connect
   ```

   It prints its state to stderr (connecting, connected as an account, lost and reconnecting). A dropped
   connection is retried with backoff, without end. It stops on its own when the hub refuses the token (exit 3;
   ask for a new one), has no common protocol version (exit 4), or when another connector took over the same
   account (exit 5; if that was not you, have the token revoked). Ctrl-C (or SIGTERM) stops it cleanly; a
   second Ctrl-C exits at once.

- `liteaicli connect` uses no proxy: `HTTPS_PROXY` and the other proxy variables are ignored. A network that
  only reaches the internet through a proxy is not supported yet.
- Running it at login is not automated: start it yourself, or write your own launchd agent or systemd user
  unit that runs `liteaicli connect`.
- `liteaicli status` shows the connector too: `connector: connected to <hub> as <account> since <time>`,
  `reconnecting to <hub> since <time>`, or `not running` (it reads `connector.json` in the state directory,
  which `connect` rewrites on each change; it never holds the token).
- Requests from the app count against the same daily caps and appear in `liteaicli status` and the local log
  like local ones. Stopping the connector ends the pairing until you start it again; revoking the token on the
  hub ends it for good.

## Host the hub (the app's server)

The hub gives the app one OpenAI-compatible endpoint per account (the facade) and accepts the connectors.
Install `lite-aicli[hub] @ https://github.com/ArthurGao/lite-aicli/releases/download/v0.2.0/lite_aicli-0.2.0-py3-none-any.whl`.

1. Pick a facade key of at least 32 characters, kept in the environment or a mode-600 file, never in code:

   ```sh
   export LITEAICLI_FACADE_KEY="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
   ```

2. Create a pairing token per account (an account is `[a-z0-9][a-z0-9_-]{0,62}`; one user: `default`) and
   hand it to that user. Only its SHA-256 is stored; the token is printed once:

   ```sh
   liteaicli hub token create --account default --label "laptop" --file /srv/app/hub-tokens.json
   liteaicli hub token list --file /srv/app/hub-tokens.json
   liteaicli hub token revoke <id> --file /srv/app/hub-tokens.json   # a live connector is closed within one ping
   ```

   Without `--file` the tokens live in `~/.local/state/liteaicli/hub-tokens.json`.

3. Mount the hub in the app's ASGI application:

   ```python
   import os
   from lite_aicli.hub import FileTokenStore, Hub

   hub = Hub(tokens=FileTokenStore("/srv/app/hub-tokens.json"), facade_key=os.environ["LITEAICLI_FACADE_KEY"])
   app.mount("/aicli", hub.asgi())     # /aicli/connect (WebSocket), /aicli/a/{account}/v1/...
   ```

   Or run it alone on loopback, next to the app: `liteaicli hub serve --tokens /srv/app/hub-tokens.json`
   (`127.0.0.1:8760`; `--host ::1`, `--port`). It reads `LITEAICLI_FACADE_KEY` and stops on SIGTERM: after
   its graceful shutdown it ends by that signal itself (uvicorn re-raises it), so a supervisor sees exit status
   143 (killed by SIGTERM). Under systemd add `SuccessExitStatus=143` if the unit counts that as a failure.

4. Publish `/aicli/connect` to the internet over HTTPS only (the reverse proxy ends TLS; the hub cannot see
   it). Do not route `/aicli/a/` through the proxy at all.

5. Point the app's OpenAI-compatible provider at the facade, with the facade key as its API key:

   ```python
   from openai import OpenAI

   client = OpenAI(base_url="http://127.0.0.1:8760/a/default/v1", api_key=os.environ["LITEAICLI_FACADE_KEY"])
   ```

   (for a mounted hub, `http://127.0.0.1:<app port>/aicli/a/<account>/v1`). `GET …/v1/models` lists the
   models the live connector reported. Replies carry `X-LiteAICLI-Account`, `X-LiteAICLI-Upstream` and
   `X-LiteAICLI-Connector`.

What the host should know:

- The facade answers only the host's own processes: the peer must be loopback (or one of `facade_peers`, a list
  of IP addresses passed to `Hub`, for a sidecar in another container), and a request with `Forwarded`,
  `X-Forwarded-*`, `X-Real-IP`, `Via` or `Origin` is refused. A hub mounted on a Unix socket sees no peer
  address and so refuses every facade call: serve the facade on loopback TCP.
- No connector online is 503 `liteaicli_connector_offline`; decide what that means for each kind of work
  (tell an interactive user; pause a background job instead of burning its retries).
- A request body may be up to 8 MiB, but it travels inside one frame of at most 9 MiB as a JSON string: a
  body whose JSON escaping (quotes, backslashes, control characters, `\u` escapes) pushes the frame over that
  is refused 413 below 8 MiB.
- `Hub(head_timeout_s=300)` bounds the wait for a reply to begin. A non-streamed reply begins only when the
  upstream has finished, so when the user's upstream `timeout_s` is larger, a long non-streamed call is 504
  `liteaicli_timeout` at the hub first: raise `head_timeout_s`, or stream.
- Beyond the connector's `max_concurrency` for an upstream the facade answers 429 `liteaicli_busy` with
  `Retry-After: 1`; there is no queue. The user's daily caps answer 429 `liteaicli_over_limit`.
- A reply that breaks off after it started (the connector went away or was replaced, an error mid-stream) is
  cut: the HTTP connection closes without the final chunk, so the client sees an error, never a reply that
  looks complete.
- The hub never logs a token, the facade key, a prompt or a reply, also at DEBUG, when it runs under uvicorn
  (as `liteaicli hub serve` does). That holds through a log filter on the `uvicorn.error` logger, which is
  process-wide: it drops every DEBUG record `websockets` writes there, the host's own WebSocket routes'
  included. It holds under uvicorn only; a host on another ASGI server must keep that server's websockets
  DEBUG logging off itself.
- Connections live in one process's memory: with several replicas, route `/aicli/` to one of them.
