"""`liteaicli doctor` checks and the status report (design §5.5); no real CLI, no network."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest

from lite_aicli import doctor
from lite_aicli.doctor import Check, run_checks
from lite_aicli.upstreams.config import HttpUpstreamConfig
from tests.layer_fakes import at
from tests.serve_helpers import serve_on_loopback

CLI_PATH = "/fake/bin/claude"
CLI_TOML = """
[upstreams.sub]
kind = "cli"
driver = "claude"
models = ["sonnet"]
"""
HTTP_TOML = """
[upstreams.local]
kind = "http"
base_url = "http://127.0.0.1:11434"
models = ["m1", "m2"]
"""


def write_config(tmp_path: Path, text: str, mode: int = 0o600) -> Path:
    path = tmp_path / "config.toml"
    path.write_text(text)
    path.chmod(mode)
    return path


def state_dir(tmp_path: Path, mode: int = 0o700) -> Path:
    path = tmp_path / "state"
    path.mkdir()
    path.chmod(mode)
    return path


def by_name(checks: list[Check]) -> dict[str, Check]:
    assert len({c.name for c in checks}) == len(checks)
    return {c.name: c for c in checks}


class Runs:
    def __init__(self, stdout: str, raises: BaseException | None = None) -> None:
        self.stdout = stdout
        self.raises = raises
        self.calls: list[tuple[list[str], dict[str, Any]]] = []

    def __call__(self, args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        self.calls.append((args, kwargs))
        if self.raises is not None:
            raise self.raises
        return subprocess.CompletedProcess(args, 0, stdout=self.stdout, stderr="")


@pytest.fixture
def cli_found(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(doctor, "_cli_path", lambda: CLI_PATH)


def auth(monkeypatch: pytest.MonkeyPatch, status: Mapping[str, Any] | str, **kw: Any) -> Runs:
    runs = Runs(status if isinstance(status, str) else json.dumps(status), **kw)
    monkeypatch.setattr(subprocess, "run", runs)
    return runs


def test_a_clean_setup_is_all_ok(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_found: None
) -> None:
    auth(monkeypatch, {"loggedIn": True, "authMethod": "claude.ai", "subscriptionType": "max"})
    cfg = write_config(tmp_path, CLI_TOML)
    checks = run_checks(cfg, environ={"PATH": "/bin"}, state_dir=state_dir(tmp_path))
    assert [(c.name, c.status) for c in checks] == [
        ("config", "ok"),
        ("config file mode", "ok"),
        ("state dir mode", "ok"),
        ("sub: claude CLI", "ok"),
        ("sub: claude login", "ok"),
    ]
    assert by_name(checks)["sub: claude login"].detail == "logged in via claude.ai (max)"
    assert by_name(checks)["sub: claude CLI"].detail == CLI_PATH


def test_a_bad_config_fails_with_its_message_and_stops(tmp_path: Path) -> None:
    cfg = write_config(tmp_path, '[upstreams.a]\nkind = "x"\n')
    checks = run_checks(cfg, environ={}, state_dir=state_dir(tmp_path))
    assert checks == [Check("config", "fail", "upstreams.a.kind must be 'cli' or 'http'")]


def test_a_missing_config_fails(tmp_path: Path) -> None:
    checks = run_checks(tmp_path / "nope.toml", environ={}, state_dir=tmp_path)
    assert [(c.name, c.status) for c in checks] == [("config", "fail")]
    assert "cannot read configuration file" in checks[0].detail


def test_loose_modes_warn(tmp_path: Path) -> None:
    cfg = write_config(tmp_path, HTTP_TOML, mode=0o644)
    checks = by_name(
        run_checks(cfg, environ={}, state_dir=state_dir(tmp_path, mode=0o755), models=lambda c: [])
    )
    assert checks["config file mode"].status == "warn"
    assert checks["config file mode"].detail == "mode is 644, expected 600"
    assert checks["state dir mode"].status == "warn"
    assert checks["state dir mode"].detail == "mode is 755, expected 700"


def test_a_state_dir_not_made_yet_is_ok(tmp_path: Path) -> None:
    cfg = write_config(tmp_path, HTTP_TOML)
    checks = by_name(
        run_checks(cfg, environ={}, state_dir=tmp_path / "later", models=lambda c: ["m1", "m2"])
    )
    assert checks["state dir mode"].status == "ok"
    assert "created on first use" in checks["state dir mode"].detail


def test_without_the_claude_extra_each_cli_upstream_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "claude_agent_sdk", None)
    runs = auth(monkeypatch, "{}")
    cfg = write_config(tmp_path, CLI_TOML + CLI_TOML.replace("sub", "sub2").replace("sonnet", "o"))
    checks = by_name(run_checks(cfg, environ={}, state_dir=state_dir(tmp_path)))
    for name in ("sub", "sub2"):
        assert checks[f"{name}: claude CLI"] == Check(
            f"{name}: claude CLI", "fail", "claude extra not installed"
        )
    assert runs.calls == []


def test_the_real_lookup_finds_the_bundled_cli_without_running_it() -> None:
    found = doctor._cli_path()
    assert found is not None
    assert os.path.isfile(found)


def test_cli_not_found_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(doctor, "_cli_path", lambda: None)
    runs = auth(monkeypatch, "{}")
    checks = by_name(
        run_checks(write_config(tmp_path, CLI_TOML), environ={}, state_dir=state_dir(tmp_path))
    )
    assert checks["sub: claude CLI"].status == "fail"
    assert "not found" in checks["sub: claude CLI"].detail
    assert runs.calls == []


def test_auth_status_runs_with_the_drivers_scrubbed_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_found: None
) -> None:
    runs = auth(monkeypatch, {"loggedIn": True, "authMethod": "oauth_token"})
    environ = {
        "PATH": "/bin",
        "HOME": "/h",
        "ANTHROPIC_API_KEY": "sk-secret",
        "ANTHROPIC_BASE_URL": "http://elsewhere",
        "CLAUDE_CODE_USE_BEDROCK": "1",
        "CLAUDECODE": "1",
        "CLAUDE_CODE_OAUTH_TOKEN": "tok",
        "CLAUDE_CONFIG_DIR": "/c",
    }
    run_checks(write_config(tmp_path, CLI_TOML), environ=environ, state_dir=state_dir(tmp_path))
    ((args, kwargs),) = runs.calls
    assert args == [CLI_PATH, "auth", "status", "--json"]
    assert kwargs["env"] == {
        "PATH": "/bin",
        "HOME": "/h",
        "CLAUDE_CODE_OAUTH_TOKEN": "tok",
        "CLAUDE_CONFIG_DIR": "/c",
    }
    assert kwargs["timeout"] == 15
    assert kwargs["cwd"] != os.getcwd()
    assert kwargs["capture_output"] is True


def test_scrubbed_variables_in_the_environment_warn_by_name_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_found: None
) -> None:
    auth(monkeypatch, {"loggedIn": True, "authMethod": "claude.ai"})
    environ = {"ANTHROPIC_API_KEY": "sk-secret", "CLAUDE_CODE_USE_VERTEX": "1", "EMPTY": ""}
    checks = run_checks(
        write_config(tmp_path, CLI_TOML), environ=environ, state_dir=state_dir(tmp_path)
    )
    warns = [c for c in checks if c.status == "warn"]
    assert [c.name for c in warns] == ["env ANTHROPIC_API_KEY", "env CLAUDE_CODE_USE_VERTEX"]
    assert all("sk-secret" not in c.detail for c in checks)


@pytest.mark.parametrize("method", ["api_key", "third_party", "api_key_helper", 7, None])
def test_a_login_that_bills_per_token_warns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_found: None, method: object
) -> None:
    auth(monkeypatch, {"loggedIn": True, "authMethod": method})
    checks = by_name(
        run_checks(write_config(tmp_path, CLI_TOML), environ={}, state_dir=state_dir(tmp_path))
    )
    assert checks["sub: claude login"] == Check(
        "sub: claude login", "warn", "this login bills per token; the driver will refuse it"
    )


def test_not_logged_in_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_found: None
) -> None:
    auth(monkeypatch, {"loggedIn": False})
    checks = by_name(
        run_checks(write_config(tmp_path, CLI_TOML), environ={}, state_dir=state_dir(tmp_path))
    )
    assert checks["sub: claude login"] == Check(
        "sub: claude login", "fail", "not logged in: run `claude auth login`"
    )


def test_account_details_are_never_shown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_found: None
) -> None:
    auth(
        monkeypatch,
        {
            "loggedIn": True,
            "authMethod": "claude.ai",
            "subscriptionType": "pro",
            "email": "me@example.com",
            "orgName": "Secret Org",
        },
    )
    checks = run_checks(write_config(tmp_path, CLI_TOML), environ={}, state_dir=state_dir(tmp_path))
    text = json.dumps([c.detail for c in checks])
    assert "me@example.com" not in text
    assert "Secret Org" not in text


@pytest.mark.parametrize(
    "bad",
    [
        Runs("{}", raises=subprocess.TimeoutExpired("claude", 15)),
        Runs("{}", raises=FileNotFoundError("claude")),
        Runs("not json"),
        Runs("[1]"),
    ],
)
def test_an_unusable_status_answer_fails_without_a_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_found: None, bad: Runs
) -> None:
    monkeypatch.setattr(subprocess, "run", bad)
    checks = by_name(
        run_checks(write_config(tmp_path, CLI_TOML), environ={}, state_dir=state_dir(tmp_path))
    )
    assert checks["sub: claude login"].status == "fail"
    assert checks["sub: claude login"].detail.startswith("`claude auth status` failed")


def http_checks(
    tmp_path: Path, models: Callable[[HttpUpstreamConfig], list[str]]
) -> dict[str, Check]:
    cfg = write_config(tmp_path, HTTP_TOML)
    return by_name(run_checks(cfg, environ={}, state_dir=state_dir(tmp_path), models=models))


def test_an_http_upstream_listing_every_model_is_ok(tmp_path: Path) -> None:
    checks = http_checks(tmp_path, lambda c: ["m2", "m1", "extra"])
    assert checks["local: /v1/models"] == Check("local: /v1/models", "ok", "lists 2 of 2 models")


def test_an_http_upstream_missing_a_model_warns(tmp_path: Path) -> None:
    checks = http_checks(tmp_path, lambda c: ["m1"])
    assert checks["local: /v1/models"] == Check("local: /v1/models", "warn", "does not list: m2")


def test_an_unreachable_http_upstream_fails_naming_the_error_type_only(tmp_path: Path) -> None:
    def boom(c: HttpUpstreamConfig) -> list[str]:
        raise ConnectionRefusedError("secret detail")

    check = http_checks(tmp_path, boom)["local: /v1/models"]
    assert check == Check(
        "local: /v1/models", "fail", "GET /v1/models failed (ConnectionRefusedError)"
    )


def models_app(status: int, payload: object, seen: list[dict[str, Any]]) -> Callable[[int], Any]:
    async def app(scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            return
        seen.append(
            {
                "method": scope["method"],
                "path": scope["path"],
                "auth": dict(scope["headers"]).get(b"authorization"),
            }
        )
        body = json.dumps(payload).encode()
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": [(b"content-type", b"application/json")],
            }
        )
        await send({"type": "http.response.body", "body": body})

    return lambda port: app


def test_the_real_fetch_gets_v1_models_over_loopback_with_the_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[dict[str, Any]] = []
    payload = {"data": [{"id": "m1"}, {"id": "m2"}]}
    monkeypatch.setenv("LOCAL_KEY", "k-1")
    with serve_on_loopback(models_app(200, payload, seen)) as port:
        cfg = HttpUpstreamConfig(
            "local", f"http://127.0.0.1:{port}", ("m1",), api_key_env="LOCAL_KEY"
        )
        assert doctor._fetch_models(cfg) == ["m1", "m2"]
    assert seen == [{"method": "GET", "path": "/v1/models", "auth": b"Bearer k-1"}]


def test_the_real_fetch_refuses_a_non_ok_status_and_a_bad_body() -> None:
    seen: list[dict[str, Any]] = []
    with serve_on_loopback(models_app(503, {"data": []}, seen)) as port:
        cfg = HttpUpstreamConfig("local", f"http://127.0.0.1:{port}", ("m1",))
        with pytest.raises(doctor.FetchError, match="status 503"):
            doctor._fetch_models(cfg)
    with serve_on_loopback(models_app(200, {"data": "x"}, seen)) as port:
        cfg = HttpUpstreamConfig("local", f"http://127.0.0.1:{port}", ("m1",))
        with pytest.raises(doctor.FetchError, match="not a model list"):
            doctor._fetch_models(cfg)


def test_the_real_fetch_resolves_through_the_loopback_rule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def not_loopback(self: Any) -> str:
        from lite_aicli.upstreams.errors import UpstreamUnreachable

        raise UpstreamUnreachable("refused: its host does not resolve to loopback only")

    from lite_aicli.upstreams.http import HttpUpstream

    monkeypatch.setattr(HttpUpstream, "_resolve", not_loopback)
    cfg = HttpUpstreamConfig("local", "http://127.0.0.1:9", ("m1",))
    with pytest.raises(Exception, match="loopback only"):
        doctor._fetch_models(cfg)


def test_status_report_shows_today_against_the_caps_and_the_last_five_lines(
    tmp_path: Path,
) -> None:
    from lite_aicli.upstreams.config import parse
    from lite_aicli.upstreams.log import LogEntry, UsageLog
    from lite_aicli.upstreams.usage import UsageStore

    cfg = parse(
        {
            "upstreams": {"a": {"kind": "http", "base_url": "http://127.0.0.1:1", "models": ["m"]}},
            "limits": {"daily_requests": 100},
        }
    )
    state = state_dir(tmp_path)
    clock = lambda: at(29)  # noqa: E731
    UsageStore(state, clock).add(requests=7, tokens=1234)
    log = UsageLog(state)
    for i in range(7):
        log.write(LogEntry(f"t{i}", "a", "m", 200 + i, 0.1, 10 * i, i % 2 == 1))
    assert doctor.status_report(cfg, state, clock) == [
        "today 2026-11-29: requests 7 of 100, tokens 1234 of no cap",
        "last requests:",
        "  t2  a  m  202  20 tokens",
        "  t3  a  m  203  ~30 tokens",
        "  t4  a  m  204  40 tokens",
        "  t5  a  m  205  ~50 tokens",
        "  t6  a  m  206  60 tokens",
        "connector: not built yet",
    ]


def test_status_report_with_nothing_used(tmp_path: Path) -> None:
    from lite_aicli.upstreams.config import parse

    cfg = parse(
        {
            "upstreams": {"a": {"kind": "http", "base_url": "http://127.0.0.1:1", "models": ["m"]}},
            "limits": {"daily_tokens": 500},
        }
    )
    assert doctor.status_report(cfg, tmp_path / "none", lambda: at(1)) == [
        "today 2026-11-01: requests 0 of no cap, tokens 0 of 500",
        "last requests: none",
        "connector: not built yet",
    ]
