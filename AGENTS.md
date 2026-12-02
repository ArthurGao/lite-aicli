# lite-aicli — Agent Guide

lite-aicli lets an application make its model calls on the AI subscription its user is signed in to, through
the vendor's official CLI, instead of on an API key. Three layers, each usable without the next: **drivers** (an
official CLI run as one plain model call; Claude Code first), the **local entrance** (a Python call or an
OpenAI-compatible endpoint on loopback, for an app on the same computer), and the **connector + hub** (for an
app hosted elsewhere: the connector on the user's computer dials out to a hub mounted in the host, which gives
the host an OpenAI-compatible endpoint per account). It carries calls; it chooses no model and reads no
credential. llm-gateway is not needed.

This file is the shared guide for every coding agent. `CLAUDE.md` imports it.

Naming: repo `lite-aicli`, Python package `lite_aicli`, CLI `liteaicli`, env prefix `LITEAICLI_`.

## Sources of truth (highest first)

1. `docs/lite-aicli-design.md` — the design. Its first line is the project status; §0 the decisions (who made
   each one); §3 the compliance boundary; §4 the protocol; §5 the user's side (connector, upstreams, drivers §5.4, local entrance §5.6); §6 hub; §8 security; §14 the stages and
   their acceptance; §15 open questions.
2. Project KB: `/Users/arthurgao/Docs/Knowledgebase/projects/lite-aicli/` — owner decisions, which host is
   host A, measured results, lessons. Write with the `kb-maintain` skill.

If a change must contradict the design, update the design in the same change and say why in the commit.

## Current stage

**S0, L0, L1 done 2026-11-29/30; L2 done 2026-11-30: v0.1.0** for local use (the Claude driver, the upstream
layer, `Local`, `liteaicli serve` / `status` / `doctor` / `accept-risk`). **A0–A3 done 2026-11-30: v0.2.0** —
the protocol, the connector (`liteaicli connect`) and the hub (connect endpoint, pairing tokens and
`liteaicli hub token`, the OpenAI-compatible facade, `liteaicli hub serve`), end to end on fakes and loopback
(design §14). **A4 done 2026-11-30**: host A mounts the hub and serves roles through the connector, accepted on
the owner's machine. **W1 and A5 done 2026-12-01: v0.3.0** — the user's side on Windows (CI on a Windows runner; the hub and
the connector stay POSIX) and the headless drivers `codex` and `gemini` (design §5.4, §14 A5 record; Codex
accepted live). **v0.3.1 (2026-12-02)**: the `gemini` driver runs Antigravity CLI (`agy`), accepted live; its terms
forbid this use and the owner chose it knowing that (design §3, §14 A5 follow-up). Next: A6 (several accounts in one host), then
D0–D1 (Copilot).

## Rules

1. **Never touch a credential.** No code opens a vendor's credential file, handles a vendor's sign-in flow, sets
   a vendor auth header, or logs an `Authorization` value. Signing in happens in the vendor's own tool. A user's CLI
   sign-in is never kept on a host's server (design §0). The one token lite-aicli may hold is the GitHub OAuth
   token of the `copilot` channel, obtained through GitHub's own flow (design §9), stored encrypted.
2. **Official binaries and SDKs only**, unmodified. No dependency that imitates a client or replays a token. If
   a task seems to need one, stop and ask.
3. **The connector does model calls and nothing else.** A fixed method + path allowlist per upstream; only the
   models the user listed, read from the body (there is no "all", and no header selects a model or profile); an
   `http` upstream must be loopback, checked against the address actually connected to; no redirects; no header
   from the hub is used for authentication (design §5.3). Widening any of these is a design change.
   A driver runs the CLI with none of its own tools, a fixed turn limit, in an empty temporary directory, saving no
   session of its own, with
   none of the user's configuration (no setting sources, the driver's own MCP list: an empty directory alone
   does not do this), and with the variables that would switch billing removed from the child's environment
   (design §5.4). Tool calls from the model are handed back to the host and never executed here.
4. **Nothing on the user's computer is reachable from outside it.** The connector opens no port and only dials
   out. `liteaicli serve` binds loopback only with no override, refuses any request with an `Origin` header or
   a non-loopback `Host`, and sends no CORS header (design §5.6). Serving browser pages is a later stage with
   its own design.
5. **TLS off loopback is the connector's check**: it refuses to dial `ws://` or `http://` anywhere but loopback.
   The hub sits behind a proxy and cannot see TLS, so it never claims to. The facade is refused unless the peer
   is loopback (or in `facade_peers`) **and** the request carries no forwarding header (design §6.2).
6. **No fallback, no queue, no silent change.** Offline, busy, over the cap and unsupported feature are distinct
   errors (design §4.3, §6.3). Nothing is stripped from a request to make it pass; a call is never served by
   another account, upstream or billing path than the one named. A reply that broke off is cut, never ended
   cleanly: a truncated reply must not look complete.
7. **Accounts never mix.** The account comes only from the facade path and from the token a connector presented.
   Every hub feature has a test with two accounts.
8. **The CLI holds no logic**: it parses input, calls the library and prints.
9. **Layers** (design §2): `drivers` and `protocol` import nothing else from the package; `local`, `connector`
   and `hub` never import each other; `hub` imports neither `drivers` nor `upstreams`; `common` (stdlib-only
   helpers) imports nothing from the package, and every layer but `drivers` and `protocol` may use it; the model
   list, caps and log live in `upstreams` so they hold for both entrances; no lite module is a dependency. Tests
   check each.
10. **Tests never call a real model, a paid API, a vendor CLI or SDK, or llm-gateway.** `tests/conftest.py` refuses every
    socket except loopback ports the test opened. Live runs are `-m live`, need `LITEAICLI_LIVE=1`, and happen
    only when the owner asks (they spend subscription quota that Claude Code shares).
11. **Assert content, not success**: the exact bytes the fake upstream received, the exact frames and events.
12. **Verify third-party behaviour before using it**: websockets, httpx, Starlette, each vendor CLI's flags and
    SDK — read the installed source or `--help`, note the verified version where it matters.
13. **Before a new channel or a wider audience, read the vendor's current terms** and record the result with the
    date in design §3 and the README. The audience is the owner and a few friends (design §0).
14. **Secrets only from environment variables or mode-600 files.** Never commit `.env*` except `.env.example`.
    Pairing tokens are stored hashed and shown once.
15. **No prompt or reply text in logs by default**, on either side.
16. **Hosts are not named in this repository.** The design calls the first host "host A".

## Tech stack

Python 3.12, uv (uv_build), pytest (+ pytest-asyncio, hypothesis), ruff, mypy (strict). Run-time: websockets,
httpx, typer; extra `claude`: claude-agent-sdk; extras `serve` and `hub`: starlette, uvicorn. Exact versions in the lock.

## Commands


```
uv sync --all-extras                            # once
uv run pytest -q && uv run pytest -q -W error   # every test, no network, no real CLI
uv run ruff check && uv run ruff format --check && uv run mypy   # run each and read its exit status; do not pipe through tail
uv run liteaicli doctor                         # configuration, file modes, upstreams reachable
uv run liteaicli serve                          # the local endpoint, loopback :8761 (extra `serve`)
uv run liteaicli connect                        # the connector (dials out; opens no port)
uv run liteaicli hub serve                      # the hub alone, loopback :8760 (extra `hub`)
LITEAICLI_LIVE=1 uv run pytest -m live          # the real CLI on a real subscription — ONLY when the owner asks
```

## Workflow

1. Work stage by stage (design §14). Each stage ends with every check green; every new test seen red once
   (write it first, or break the line under test and watch it fail).
2. Definition of done: ruff, ruff format, mypy, tests pass; acceptance items covered by tests; design updated
   if behaviour changed.
3. Conventional Commits (`feat(hub): …`). All code-facing text and docs in English; Chinese only as examples or
   test data. No commit without the owner's go-ahead for that commit; `git add <paths>` only.
4. **Stage close-out — every stage, after its code passes the checks, before its commit and before the next
   stage starts:**
   1. **Simplify**: run `/simplify` on the stage's full diff and apply its fixes.
   2. **Codex review**, read-only, on the same diff, from the repo root:
      ```
      node "$(ls -d ~/.claude/plugins/cache/openai-codex/codex/*/ | sort -V | tail -1)/scripts/codex-companion.mjs" \
        review --wait --scope working-tree        # or --base <commit before the stage>
      ```
      For focus text use `adversarial-review --wait --scope working-tree "<focus>"`. Fallback without the
      plugin: `codex exec -s read-only -o <out.md> "<prompt>" < /dev/null`. If Codex is unavailable (check by
      running it, not from memory), say so and use a subagent that has not seen the author's conclusions;
      never skip silently.
   3. **Fix what holds up**: verify each finding before acting; a bug gets a failing regression test first. A
      rejected finding is written down with a one-line reason (design §14 "Stage records").
   4. **Re-run every check** (step 2) so they cover the final code. If step 3 changed code substantially, run
      steps 1 and 2 once more.
   5. Report the checks' output, the review's findings and what was fixed or rejected; propose the commit.
5. Host adoption (A4) happens in the host's repository under its own rules; a
   change lite-aicli needs from it comes back here first (library → release → the host's pin).
