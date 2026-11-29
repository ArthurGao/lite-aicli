@AGENTS.md

# Claude Code notes

- At the start of a session: read the status line, §14 (the current stage and its acceptance) and §15 (open
  questions) of `docs/lite-aicli-design.md`, and skim the project KB at
  `/Users/arthurgao/Docs/Knowledgebase/projects/lite-aicli/`.
- Plan mode before: any change to the protocol (design §4), the connector's allowlist or loopback check (§5.3),
  the facade's protection (§6.2), anything in §3, the rules of a plain model call (§5.4), the local endpoint's protections (§5.6), and work in a host repository (A4).
- Load `web-authz` before touching the hub's connect endpoint, the facade or pairing tokens, and
  `secrets-hygiene` before touching token or configuration files. `llm-app-architecture` covers why there is
  no fallback; `testing-and-ci` the fakes and the socket-refusing conftest; `backend-reliability` reconnect,
  cancellation and "an error must not come back as an empty result".
- Stage close-out is AGENTS.md Workflow step 4: `/simplify` through the Skill tool, then the Codex review
  command there (foreground, it waits). Do not start the next stage before it is done.
- **Shared quota.** Claude Code and the Claude driver draw on the same Claude subscription. Never run
  `-m live` or `liteaicli connect` against a real hub on your own initiative.
- Before writing the Claude driver, read llm-gateway's design §7.3 and §8.5 (measured notes on the Agent SDK:
  deferring tool calls, the transcript prompt, calls written as text) and check each against the installed SDK.
- Never start long-lived services unasked (`liteaicli serve`, `liteaicli hub serve`, `liteaicli connect`); check a port's owner
  before using it (`lsof -ti:<port>` + `ps -o command= -p <pid>`).
- Other relevant user-level skills: `dev-machine` (ports, local services), `kb-maintain`.
