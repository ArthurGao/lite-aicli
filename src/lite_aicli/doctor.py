"""Diagnostics behind `liteaicli doctor` and `liteaicli status` (design §5.5).

`doctor` never makes a model call and never prints account details: of the CLI's login answer it
keeps only logged-in yes/no, `authMethod` and `subscriptionType`. The Claude driver is imported
lazily, so the checks run without the `claude` extra.
"""

from __future__ import annotations

import asyncio
import json
import re
import stat
import subprocess
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from lite_aicli.common import WINDOWS
from lite_aicli.upstreams import connector_state, layer, notice
from lite_aicli.upstreams.config import (
    CliUpstreamConfig,
    Config,
    HttpUpstreamConfig,
    default_path,
    load,
)
from lite_aicli.upstreams.errors import AicliError, ConfigError
from lite_aicli.upstreams.log import read_tail
from lite_aicli.upstreams.usage import UsageStore

STATUS_TIMEOUT_S = 15
MODELS_TIMEOUT_S = 5
_STATUS_LIMIT = 65_536
# `claude auth status` authMethod values that are the subscription (bundled CLI 2.1.310): a
# claude.ai login, or CLAUDE_CODE_OAUTH_TOKEN (`claude setup-token`). The others bill per token.
SUBSCRIPTION_AUTH_METHODS = frozenset({"claude.ai", "oauth_token"})
_PLAIN = re.compile(r"^[A-Za-z0-9_.:+-]{1,64}$")
_LABEL = re.compile(r"^[A-Za-z0-9_.-]{1,32}$")  # what a method or plan name looks like
_NO_EXTRA = "claude extra not installed"


@dataclass(frozen=True)
class Check:
    name: str
    status: Literal["ok", "warn", "fail"]
    detail: str


def _mode(path: Path, expected: int, name: str, missing: str | None = None) -> Check:
    if WINDOWS:  # no POSIX modes: a file under the user's profile is private by its ACL
        return Check(name, "ok", "private by the user's profile (Windows)")
    try:
        mode = stat.S_IMODE(path.stat().st_mode)
    except FileNotFoundError:
        return Check(name, "ok", missing or "not found")
    except OSError as exc:
        return Check(name, "warn", f"cannot read the mode ({type(exc).__name__})")
    if mode == expected:
        return Check(name, "ok", f"mode is {mode:o}")
    return Check(name, "warn", f"mode is {mode:o}, expected {expected:o}")


def _cli_path() -> str | None:
    """The CLI the driver spawns, found by the SDK's own lookup (bundled copy first).

    Raises ModuleNotFoundError (name `claude_agent_sdk`) without the `claude` extra.
    `_find_cli` is private (claude-agent-sdk 0.2.174); the driver already subclasses this
    transport, so the doctor shares its resolver instead of copying it.
    """
    from claude_agent_sdk import ClaudeAgentOptions, CLINotFoundError

    from lite_aicli.drivers.claude.runner import ScrubbedEnvTransport

    try:
        return str(ScrubbedEnvTransport("", ClaudeAgentOptions())._find_cli())
    except CLINotFoundError:
        return None


def _auth_status(cli: str, environ: Mapping[str, str]) -> Any:
    from lite_aicli.drivers.claude.runner import scrubbed_env

    # The same scrubbed environment the driver's child gets, so the answer matches it. The child
    # runs in a fresh private directory: it reads project settings from its working directory.
    with tempfile.TemporaryDirectory(prefix="liteaicli-doctor-") as cwd:
        done = subprocess.run(
            [cli, "auth", "status", "--json"],
            env=scrubbed_env(environ),
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=STATUS_TIMEOUT_S,
            check=False,
        )
    out = done.stdout if isinstance(done.stdout, str) else ""
    if len(out) > _STATUS_LIMIT:
        raise ValueError("unexpected output")
    return json.loads(out)


def _label(value: object) -> str:
    return value if isinstance(value, str) and _LABEL.fullmatch(value) else "?"


def _headless_checks(up: CliUpstreamConfig, environ: Mapping[str, str]) -> list[Check]:
    """Codex / Antigravity CLI: the binary the driver would run, then the CLI's own checks."""
    from lite_aicli.drivers.headless.clis import HEADLESS_CLIS
    from lite_aicli.drivers.headless.driver import find_binary

    cli = HEADLESS_CLIS[up.driver]()
    cli_name = f"{up.name}: {cli.binary} CLI"
    found = find_binary(cli.binary, environ.get("PATH"))
    if found is None:
        return [Check(cli_name, "fail", "not found on PATH: install it and sign in")]
    checks = cli.doctor_checks(found, environ)
    return [Check(cli_name, "ok", found), *(Check(f"{up.name}: {w}", s, d) for w, s, d in checks)]


def _cli_checks(up: CliUpstreamConfig, environ: Mapping[str, str]) -> list[Check]:
    if up.driver != "claude":
        return _headless_checks(up, environ)
    cli_name, login_name = f"{up.name}: claude CLI", f"{up.name}: claude login"
    try:
        cli = _cli_path()
    except ModuleNotFoundError as exc:
        if (exc.name or "").split(".")[0] != "claude_agent_sdk":
            raise
        return [Check(cli_name, "fail", _NO_EXTRA)]
    if cli is None:
        return [Check(cli_name, "fail", "not found: reinstall claude-agent-sdk (`uv sync`)")]
    checks = [Check(cli_name, "ok", cli)]
    try:
        status = _auth_status(cli, environ)
    except (OSError, subprocess.SubprocessError, ValueError, RecursionError) as exc:
        detail = f"`claude auth status` failed ({type(exc).__name__})"
        return [*checks, Check(login_name, "fail", detail)]
    if not isinstance(status, dict):
        detail = "`claude auth status` failed (unexpected answer)"
        return [*checks, Check(login_name, "fail", detail)]
    if status.get("loggedIn") is not True:
        return [*checks, Check(login_name, "fail", "not logged in: run `claude auth login`")]
    method = status.get("authMethod")
    if isinstance(method, str) and method in SUBSCRIPTION_AUTH_METHODS:
        plan = _label(status.get("subscriptionType"))
        return [*checks, Check(login_name, "ok", f"logged in via {method} ({plan})")]
    detail = "this login bills per token; the driver will refuse it"
    return [*checks, Check(login_name, "warn", detail)]


def _scrubbed_env_checks(environ: Mapping[str, str]) -> list[Check]:
    try:
        from lite_aicli.drivers.claude.runner import scrubbed_env
    except ModuleNotFoundError as exc:
        if (exc.name or "").split(".")[0] != "claude_agent_sdk":
            raise
        return []
    detail = (
        "set in this environment; the driver strips it, but other Claude tools would use it "
        "(API billing, another endpoint or other settings)"
    )
    kept = scrubbed_env(environ)
    return [
        Check(f"env {n}", "warn", detail) for n in sorted(environ) if environ[n] and n not in kept
    ]


def _fetch_models(up: HttpUpstreamConfig) -> list[str]:
    """The model ids `GET /v1/models` lists, reached as a request would reach the server."""
    return asyncio.run(_probe(up))


async def _probe(up: HttpUpstreamConfig) -> list[str]:
    from lite_aicli.upstreams.http import HttpUpstream

    upstream = HttpUpstream(up)
    try:
        return await upstream.probe_models(MODELS_TIMEOUT_S)
    finally:
        await upstream.aclose()


def _http_check(up: HttpUpstreamConfig, models: Callable[[HttpUpstreamConfig], list[str]]) -> Check:
    name = f"{up.name}: /v1/models"
    try:
        listed = set(models(up))
    except AicliError as exc:
        return Check(name, "fail", f"GET /v1/models failed: {exc.message}")
    except Exception as exc:  # the message may echo upstream text: name the type only
        return Check(name, "fail", f"GET /v1/models failed ({type(exc).__name__})")
    missing = [m for m in up.models if m not in listed]
    if missing:
        return Check(name, "warn", f"does not list: {', '.join(missing)}")
    return Check(name, "ok", f"lists {len(up.models)} of {len(up.models)} models")


def _notice_check(state_dir: Path) -> Check:
    when = notice.accepted_on(state_dir)
    if when is None:
        return Check("risk notice", "fail", "not accepted: run `liteaicli accept-risk`")
    return Check("risk notice", "ok", f"accepted on {when}")


def run_checks(
    config_path: Path | None,
    *,
    environ: Mapping[str, str],
    state_dir: Path | None = None,
    models: Callable[[HttpUpstreamConfig], list[str]] | None = None,
) -> list[Check]:
    path = config_path if config_path is not None else default_path()
    try:
        config = load(path)
    except ConfigError as exc:
        return [Check("config", "fail", str(exc))]
    state = state_dir if state_dir is not None else layer.default_state_dir()
    checks = [
        Check("config", "ok", str(path)),
        _mode(path, 0o600, "config file mode"),
        _mode(state, 0o700, "state dir mode", "not created yet (created on first use)"),
        _notice_check(state),
    ]
    if config.limits.daily_requests is None and config.limits.daily_tokens is None:
        checks.append(Check("daily caps", "warn", "no daily cap set"))
    fetch = models if models is not None else _fetch_models
    has_cli = False
    for up in config.upstreams:
        if isinstance(up, CliUpstreamConfig):
            has_cli = True
            checks += _cli_checks(up, environ)
        else:
            checks.append(_http_check(up, fetch))
    if has_cli:
        checks += _scrubbed_env_checks(environ)
    return checks


def _safe(value: object) -> str:
    """A log field as printed: only plain tokens, never control or escape characters."""
    text = str(value) if isinstance(value, int) and not isinstance(value, bool) else value
    return text if isinstance(text, str) and _PLAIN.fullmatch(text) else "?"


def _cap(value: int | None) -> str:
    return "no cap" if value is None else str(value)


def status_report(config: Config, state_dir: Path, clock: Callable[[], datetime]) -> list[str]:
    """Today's requests and tokens against the caps, the last five log lines, and the
    connector's state."""
    day = UsageStore(state_dir, clock).today()
    lines = [
        f"today {day.date}: requests {day.requests} of {_cap(config.limits.daily_requests)}, "
        f"tokens {day.tokens} of {_cap(config.limits.daily_tokens)}"
    ]
    tail = read_tail(state_dir, 5)
    if not tail:
        lines.append("last requests: none")
    else:
        lines.append("last requests:")
        for e in tail:
            tokens = _safe(e.tokens)
            if e.tokens_estimated and tokens != "?":
                tokens = f"~{tokens}"
            fields = (e.time, e.upstream, e.model, e.status)
            shown = "  ".join(_safe(f) for f in fields)
            lines.append(f"  {shown}  {tokens} tokens")
    lines.append(connector_state.status_line(state_dir))
    return lines
