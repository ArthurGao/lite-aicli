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

from lite_aicli.upstreams.config import (
    CliUpstreamConfig,
    Config,
    HttpUpstreamConfig,
    default_path,
    load,
    url_parts,
)
from lite_aicli.upstreams.errors import AicliError, ConfigError
from lite_aicli.upstreams.layer import default_state_dir
from lite_aicli.upstreams.log import read_tail
from lite_aicli.upstreams.usage import UsageStore

STATUS_TIMEOUT_S = 15
MODELS_TIMEOUT_S = 5
_MODELS_LIMIT = 1_048_576
# `claude auth status` authMethod values that are the subscription (bundled CLI 2.1.310): a
# claude.ai login, or CLAUDE_CODE_OAUTH_TOKEN (`claude setup-token`). The others bill per token.
SUBSCRIPTION_AUTH_METHODS = frozenset({"claude.ai", "oauth_token"})
_LABEL = re.compile(r"^[A-Za-z0-9_.-]{1,32}$")  # what a method or plan name looks like
_NO_EXTRA = "claude extra not installed"


@dataclass(frozen=True)
class Check:
    name: str
    status: Literal["ok", "warn", "fail"]
    detail: str


class FetchError(Exception):
    """The `/v1/models` answer was unusable; the message is ours and carries no upstream text."""


def _mode(path: Path, expected: int, name: str, missing: str | None = None) -> Check:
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
    from lite_aicli.drivers.claude.runner import _scrubbed

    # The same scrubbed environment the driver's child gets, so the answer matches it.
    env = {k: v for k, v in environ.items() if not _scrubbed(k)}
    done = subprocess.run(
        [cli, "auth", "status", "--json"],
        env=env,
        cwd=tempfile.gettempdir(),
        capture_output=True,
        text=True,
        timeout=STATUS_TIMEOUT_S,
        check=False,
    )
    return json.loads(done.stdout)


def _label(value: object) -> str:
    return value if isinstance(value, str) and _LABEL.fullmatch(value) else "?"


def _cli_checks(up: CliUpstreamConfig, environ: Mapping[str, str]) -> list[Check]:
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
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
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
        from lite_aicli.drivers.claude.runner import _scrubbed
    except ModuleNotFoundError as exc:
        if (exc.name or "").split(".")[0] != "claude_agent_sdk":
            raise
        return []
    detail = (
        "set in this environment; the driver strips it, but other Claude tools would use it "
        "(API billing, another endpoint or other settings)"
    )
    names = [n for n in sorted(environ) if environ[n] and _scrubbed(n)]
    return [Check(f"env {n}", "warn", detail) for n in names]


def _fetch_models(up: HttpUpstreamConfig) -> list[str]:
    """`GET {base_url}/v1/models` through the `http` upstream's loopback rules; the model ids."""
    return asyncio.run(_fetch_models_async(up))


async def _fetch_models_async(up: HttpUpstreamConfig) -> list[str]:
    # The upstream's private resolver and header builder are shared on purpose: the doctor must
    # reach the server exactly as a request would (verified: lite_aicli.upstreams.http).
    from lite_aicli.upstreams.http import HttpUpstream

    upstream = HttpUpstream(up)
    try:
        async with asyncio.timeout(MODELS_TIMEOUT_S):
            parts = url_parts(up.base_url, "base_url")
            address = await upstream._resolve()
            literal = f"[{address}]" if ":" in address else address
            port = parts.port or (443 if parts.scheme == "https" else 80)
            url = f"{parts.scheme}://{literal}:{port}{parts.path.rstrip('/')}/v1/models"
            headers = upstream._headers({})
            extensions: dict[str, Any] = {}
            if parts.scheme == "https":
                extensions["sni_hostname"] = parts.hostname
            request = upstream._client.build_request(
                "GET", url, headers=headers, extensions=extensions
            )
            response = await upstream._client.send(request, stream=True)
            try:
                if response.status_code != 200:
                    raise FetchError(f"answered status {response.status_code}")
                body = bytearray()
                async for chunk in response.aiter_raw():
                    body += chunk
                    if len(body) > _MODELS_LIMIT:
                        raise FetchError("answered more than 1 MiB")
            finally:
                await response.aclose()
    finally:
        await upstream.aclose()
    return _model_ids(bytes(body))


def _model_ids(body: bytes) -> list[str]:
    try:
        data = json.loads(body)["data"]
        ids = [item["id"] for item in data]
    except (ValueError, KeyError, TypeError, RecursionError):
        raise FetchError("answered something that is not a model list") from None
    if not all(isinstance(i, str) for i in ids):
        raise FetchError("answered something that is not a model list")
    return ids


def _http_check(up: HttpUpstreamConfig, models: Callable[[HttpUpstreamConfig], list[str]]) -> Check:
    name = f"{up.name}: /v1/models"
    try:
        listed = set(models(up))
    except FetchError as exc:
        return Check(name, "fail", f"GET /v1/models {exc}")
    except AicliError as exc:
        return Check(name, "fail", f"GET /v1/models failed: {exc.message}")
    except Exception as exc:  # the message may echo upstream text: name the type only
        return Check(name, "fail", f"GET /v1/models failed ({type(exc).__name__})")
    missing = [m for m in up.models if m not in listed]
    if missing:
        return Check(name, "warn", f"does not list: {', '.join(missing)}")
    return Check(name, "ok", f"lists {len(up.models)} of {len(up.models)} models")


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
    checks = [
        Check("config", "ok", str(path)),
        _mode(path, 0o600, "config file mode"),
        _mode(
            state_dir if state_dir is not None else default_state_dir(),
            0o700,
            "state dir mode",
            "not created yet (created on first use)",
        ),
    ]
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


def _cap(value: int | None) -> str:
    return "no cap" if value is None else str(value)


def status_report(config: Config, state_dir: Path, clock: Callable[[], datetime]) -> list[str]:
    """Today's requests and tokens against the caps, and the last five log lines."""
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
            tokens = f"~{e.tokens}" if e.tokens_estimated else str(e.tokens)
            lines.append(f"  {e.time}  {e.upstream}  {e.model}  {e.status}  {tokens} tokens")
    lines.append("connector: not built yet")
    return lines
