# lite-aicli

Lets an application make its model calls on the AI subscription you are signed in to, through the vendor's
official CLI, instead of on an API key.

- **Drivers**: run the official CLI (Claude Code first) as one plain model call: none of its own tools, an
  empty working directory, your subscription only.
- **Local entrance**: for an app on the same computer. A Python call, or `liteaicli serve`, an
  OpenAI-compatible endpoint on `127.0.0.1`.
- **Connector + hub**: for an app hosted elsewhere. `liteaicli connect` runs on your computer, dials out to the
  app and opens no port; the hub (`lite_aicli.hub`) is mounted in the app.

**Status: v0.1.0 (2026-11-30), for local use.** The Claude driver, the local entrance (`Local`,
`liteaicli serve`) and the CLI (`accept-risk`, `serve`, `status`, `doctor`) are built and tested on fakes
(stages L0–L2); the connector and the hub are not built yet. See `docs/lite-aicli-design.md`.

## Read this first

- This is for its owner and a few friends, each using **their own** subscription from **their own** computer.
- The vendors' terms restrict products that run on consumer subscriptions. Using your subscription this way may
  get it rate-limited or suspended. That risk is yours; the basis for each channel and the date it was last
  checked are in the design, §3.
- Pairing with an app lets that app spend your subscription, within the daily caps you set. Stop the connector
  to end it.
- lite-aicli never reads or sends your credentials. You sign in with each vendor's own tool.

## Channels: basis and date checked

| Channel | Route | Checked |
| --- | --- | --- |
| Claude subscription | official Claude Agent SDK → your `claude` binary | 2026-11-29 |
| ChatGPT (Codex), Gemini CLI, GitHub Copilot | not built (design §5.4, §9) | 2026-11-29 |

## Install and use

For a program on this computer (the connector for an app hosted elsewhere comes later).

1. Install the official Claude Code and sign in with your subscription (`claude`, then `/login`;
   `claude auth status` shows the login). lite-aicli uses that sign-in and never reads it.
2. Install lite-aicli from its release wheel:

   ```sh
   uv tool install "lite-aicli[claude,serve] @ https://github.com/ArthurGao/lite-aicli/releases/download/v0.1.0/lite_aicli-0.1.0-py3-none-any.whl"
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
