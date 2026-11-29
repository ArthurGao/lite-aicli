# lite-aicli

Lets an application make its model calls on the AI subscription you are signed in to, through the vendor's
official CLI, instead of on an API key.

- **Drivers**: run the official CLI (Claude Code first) as one plain model call: none of its own tools, an
  empty working directory, your subscription only.
- **Local entrance**: for an app on the same computer. A Python call, or `liteaicli serve`, an
  OpenAI-compatible endpoint on `127.0.0.1`.
- **Connector + hub**: for an app hosted elsewhere. `liteaicli connect` runs on your computer, dials out to the
  app and opens no port; the hub (`lite_aicli.hub`) is mounted in the app.

**Status (2026-11-30): the Claude driver, the local entrance (`Local`, `liteaicli serve`) and the CLI
(`serve`, `status`, `doctor`) are built and tested on fakes (stages L0, L1). No release yet; the install guide
and the live checks come with L2.** See `docs/lite-aicli-design.md`.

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

To be written at stage A3.
