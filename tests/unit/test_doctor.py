"""`liteaicli doctor` checks and the status report (design §5.5); no real CLI, no network."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest

from lite_aicli import doctor
from lite_aicli.doctor import Check, run_checks
from lite_aicli.upstreams import notice
from lite_aicli.upstreams.config import HttpUpstreamConfig
from tests.layer_fakes import at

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
    def __init__(
        self,
        stdout: str,
        raises: BaseException | None = None,
        stderr: str = "",
        returncode: int = 0,
    ) -> None:
        self.stdout = stdout
        self.returncode = returncode
        self.keychains: str | None = None
        self.stderr = stderr
        self.cwd_listing: list[str] | None = None
        self.raises = raises
        self.calls: list[tuple[list[str], dict[str, Any]]] = []

    def __call__(self, args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        self.calls.append((args, kwargs))
        cwd = kwargs["cwd"]
        self.cwd_listing = os.listdir(cwd) if os.path.isdir(cwd) else None
        link = Path(kwargs["env"].get("HOME", "")) / "Library" / "Keychains"
        self.keychains = os.readlink(link) if link.is_symlink() else None
        if self.raises is not None:
            raise self.raises
        return subprocess.CompletedProcess(
            args, self.returncode, stdout=self.stdout, stderr=self.stderr
        )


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
    # B5: a clean setup has a daily cap (without one, doctor warns)
    cfg = write_config(tmp_path, CLI_TOML + "[limits]\ndaily_requests = 100\n")
    state = state_dir(tmp_path)
    notice.accept(state, at(29).date())  # L2: a clean setup has accepted the risk notice
    checks = run_checks(cfg, environ={"PATH": "/bin"}, state_dir=state)
    assert [(c.name, c.status) for c in checks] == [
        ("config", "ok"),
        ("config file mode", "ok"),
        ("state dir mode", "ok"),
        ("risk notice", "ok"),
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


@pytest.mark.posix  # file modes
def test_loose_modes_warn(tmp_path: Path) -> None:
    cfg = write_config(tmp_path, HTTP_TOML, mode=0o644)
    checks = by_name(
        run_checks(cfg, environ={}, state_dir=state_dir(tmp_path, mode=0o755), models=lambda c: [])
    )
    assert checks["config file mode"].status == "warn"
    assert checks["config file mode"].detail == "mode is 644, expected 600"
    assert checks["state dir mode"].status == "warn"
    assert checks["state dir mode"].detail == "mode is 755, expected 700"


@pytest.mark.posix  # file modes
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
    assert kwargs["cwd"] != tempfile.gettempdir()
    assert Path(kwargs["cwd"]).name.startswith("liteaicli-doctor-")
    assert runs.cwd_listing == []  # fresh and empty when the child starts
    assert not Path(kwargs["cwd"]).exists()  # and gone afterwards
    assert kwargs["capture_output"] is True


def test_scrubbed_variables_in_the_environment_warn_by_name_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_found: None
) -> None:
    auth(monkeypatch, {"loggedIn": True, "authMethod": "claude.ai"})
    environ = {"ANTHROPIC_API_KEY": "sk-secret", "CLAUDE_CODE_USE_VERTEX": "1", "EMPTY": ""}
    capped = CLI_TOML + "[limits]\ndaily_tokens = 1000\n"  # B5: no "no daily cap" warning
    checks = run_checks(
        write_config(tmp_path, capped), environ=environ, state_dir=state_dir(tmp_path)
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


def test_fetch_models_is_the_upstreams_probe_with_a_five_second_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from lite_aicli.upstreams.http import HttpUpstream

    seen: list[tuple[str, float]] = []

    async def probe(self: HttpUpstream, timeout_s: float) -> list[str]:
        seen.append((self.name, timeout_s))
        return ["m1"]

    monkeypatch.setattr(HttpUpstream, "probe_models", probe)
    cfg = HttpUpstreamConfig("local", "http://127.0.0.1:9", ("m1",))
    assert doctor._fetch_models(cfg) == ["m1"]
    assert seen == [("local", 5)]


def test_an_upstream_error_message_is_shown_as_is(tmp_path: Path) -> None:
    from lite_aicli.upstreams.errors import UpstreamUnreachable

    def refused(c: HttpUpstreamConfig) -> list[str]:
        raise UpstreamUnreachable("upstream 'local' answered status 503")

    check = http_checks(tmp_path, refused)["local: /v1/models"]
    assert check == Check(
        "local: /v1/models", "fail", "GET /v1/models failed: upstream 'local' answered status 503"
    )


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
        "connector: not running",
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
        "connector: not running",
    ]


@pytest.mark.parametrize("plan", ["max\nOK", "pro\x1b[31m", "x" * 200, 5, None])
def test_a_plan_name_that_is_not_plain_prints_a_question_mark(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_found: None, plan: object
) -> None:
    auth(monkeypatch, {"loggedIn": True, "authMethod": "claude.ai", "subscriptionType": plan})
    checks = by_name(
        run_checks(write_config(tmp_path, CLI_TOML), environ={}, state_dir=state_dir(tmp_path))
    )
    assert checks["sub: claude login"].detail == "logged in via claude.ai (?)"


def test_the_childs_stderr_is_never_echoed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_found: None
) -> None:
    runs = Runs('{"loggedIn": false}', stderr="SECRET-TOKEN-IN-STDERR")
    monkeypatch.setattr(subprocess, "run", runs)
    checks = run_checks(write_config(tmp_path, CLI_TOML), environ={}, state_dir=state_dir(tmp_path))
    assert "SECRET-TOKEN-IN-STDERR" not in json.dumps([(c.name, c.detail) for c in checks])


@pytest.mark.parametrize(
    "out",
    [
        "[" * 30000 + "]" * 30000,  # under the size cap, deep enough for RecursionError
        "[" * 100000 + "]" * 100000,
        "[" + "0," * 500_000 + "0]",
        " " * 70_000 + "{}",
    ],
    # Short ids: pytest puts the test id in PYTEST_CURRENT_TEST, and a Windows environment
    # variable holds at most 32767 characters.
    ids=["deep-30k", "deep-100k", "long-list", "padded"],
)
def test_a_hostile_status_output_fails_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_found: None, out: str
) -> None:
    monkeypatch.setattr(subprocess, "run", Runs(out))
    checks = by_name(
        run_checks(write_config(tmp_path, CLI_TOML), environ={}, state_dir=state_dir(tmp_path))
    )
    assert checks["sub: claude login"].status == "fail"
    assert checks["sub: claude login"].detail.startswith("`claude auth status` failed")


def test_status_report_prints_only_plain_log_fields(tmp_path: Path) -> None:
    from lite_aicli.upstreams.config import parse
    from lite_aicli.upstreams.log import LogEntry, UsageLog

    cfg = parse(
        {"upstreams": {"a": {"kind": "http", "base_url": "http://127.0.0.1:1", "models": ["m"]}}}
    )
    state = state_dir(tmp_path)
    UsageLog(state).write(LogEntry("t\nforged", "a\x1b[2J", "m" * 65, 200, 0.1, 5, False))
    with (state / "log.jsonl").open("a") as fh:
        fh.write(
            '{"time":"ok","upstream":"a","model":"m","status":"x\\ny","duration_s":0,'
            '"tokens":"\\u001b[0m","tokens_estimated":true}\n'
        )
    lines = doctor.status_report(cfg, state, lambda: at(29))
    assert lines[2:4] == ["  ?  ?  ?  200  5 tokens", "  ok  a  m  ?  ? tokens"]
    assert all(line.isprintable() for line in lines)


# --- final fix wave B5 ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("limits", "warned"),
    [
        ("", True),
        ("[limits]\nmax_reply_bytes = 2048\n", True),
        ("[limits]\ndaily_requests = 10\n", False),
        ("[limits]\ndaily_tokens = 1000\n", False),
    ],
)
def test_no_daily_cap_warns(tmp_path: Path, limits: str, warned: bool) -> None:
    cfg = write_config(tmp_path, HTTP_TOML + limits)
    checks = run_checks(
        cfg, environ={}, state_dir=state_dir(tmp_path), models=lambda c: ["m1", "m2"]
    )
    caps = [c for c in checks if c.name == "daily caps"]
    assert caps == ([Check("daily caps", "warn", "no daily cap set")] if warned else [])


# --- the risk notice (L2) -------------------------------------------------------------------------


def test_the_notice_is_ok_once_accepted_and_names_the_date(tmp_path: Path) -> None:
    from datetime import date

    state = state_dir(tmp_path)
    notice.accept(state, date(2026, 11, 30))
    cfg = write_config(tmp_path, HTTP_TOML + "[limits]\ndaily_requests = 1\n")
    checks = by_name(run_checks(cfg, environ={}, state_dir=state, models=lambda c: ["m1", "m2"]))
    assert checks["risk notice"] == Check("risk notice", "ok", "accepted on 2026-11-30")


def test_the_notice_fails_until_accepted(tmp_path: Path) -> None:
    cfg = write_config(tmp_path, HTTP_TOML)
    checks = by_name(
        run_checks(cfg, environ={}, state_dir=state_dir(tmp_path), models=lambda c: ["m1", "m2"])
    )
    assert checks["risk notice"] == Check(
        "risk notice", "fail", "not accepted: run `liteaicli accept-risk`"
    )


# ---- headless drivers (A5) ----------------------------------------------------------------------


def headless_toml(driver: str) -> str:
    return f'[upstreams.{driver}]\nkind = "cli"\ndriver = "{driver}"\nmodels = ["m"]\n'


def run_headless(tmp_path: Path, driver: str, environ: dict[str, str]) -> dict[str, Check]:
    cfg = write_config(tmp_path, headless_toml(driver) + "[limits]\ndaily_requests = 1\n")
    state = state_dir(tmp_path)
    notice.accept(state, at(29).date())
    return by_name(run_checks(cfg, environ=environ, state_dir=state))


@pytest.fixture
def on_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda name, path=None: f"/bin/{name}")


def test_codex_signed_in_to_chatgpt_is_ok(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, on_path: None
) -> None:
    runs = Runs("Logged in using ChatGPT\n")
    monkeypatch.setattr(subprocess, "run", runs)

    checks = run_headless(tmp_path, "codex", {"OPENAI_API_KEY": "sk-x", "PATH": "/bin"})

    assert checks["codex: codex CLI"] == Check("codex: codex CLI", "ok", "/bin/codex")
    assert checks["codex: codex login"] == Check(
        "codex: codex login", "ok", "signed in with ChatGPT"
    )
    [(args, kwargs)] = runs.calls
    assert args == ["/bin/codex", "login", "status"]
    assert "OPENAI_API_KEY" not in kwargs["env"]  # the same environment the driver's child gets


def test_codex_with_an_api_key_login_warns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, on_path: None
) -> None:
    monkeypatch.setattr(subprocess, "run", Runs("Logged in using an API key - sk-***\n"))

    check = run_headless(tmp_path, "codex", {})["codex: codex login"]

    assert (check.status, check.detail) == (
        "warn",
        "this login bills per token; the driver will refuse it",
    )


def test_codex_not_signed_in_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, on_path: None
) -> None:
    monkeypatch.setattr(subprocess, "run", Runs("Not logged in\n"))

    check = run_headless(tmp_path, "codex", {})["codex: codex login"]

    assert (check.status, check.detail) == ("fail", "not signed in: run `codex login`")


def test_a_headless_cli_not_on_path_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda name, path=None: None)

    checks = run_headless(tmp_path, "gemini", {})

    # The `gemini` driver runs Antigravity CLI, so that is the binary looked for.
    assert checks["gemini: agy CLI"] == Check(
        "gemini: agy CLI", "fail", "not found on PATH: install it and sign in"
    )
    assert "gemini: agy login" not in checks


AGY_MODELS = "Fetching available models...\ngemini-4-hydrogen-high\tGemini 4 Hydrogen (High)\n"


def test_gemini_signed_in_with_google_is_ok_and_the_terms_always_warn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, on_path: None
) -> None:
    runs = Runs(AGY_MODELS)
    monkeypatch.setattr(subprocess, "run", runs)

    checks = run_headless(tmp_path, "gemini", {"GEMINI_API_KEY": "k", "PATH": "/bin"})

    assert checks["gemini: agy CLI"] == Check("gemini: agy CLI", "ok", "/bin/agy")
    assert checks["gemini: agy login"] == Check("gemini: agy login", "ok", "signed in with Google")
    terms = checks["gemini: Antigravity terms"]
    assert terms.status == "warn" and "suspended" in terms.detail
    [(args, kwargs)] = runs.calls
    assert args == ["/bin/agy", "models"]
    assert "GEMINI_API_KEY" not in kwargs["env"]  # the same environment the driver's child gets
    assert kwargs["timeout"] > 0


def test_gemini_not_signed_in_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, on_path: None
) -> None:
    said = "Fetching available models...\nError: Please sign in to view available models.\n"
    monkeypatch.setattr(subprocess, "run", Runs(said))

    check = run_headless(tmp_path, "gemini", {})["gemini: agy login"]

    assert (check.status, check.detail) == (
        "fail", "not signed in: run `agy` and sign in with Google"
    )  # fmt: skip


def test_gemini_sign_in_check_that_cannot_run_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, on_path: None
) -> None:
    monkeypatch.setattr(subprocess, "run", Runs("", raises=subprocess.TimeoutExpired("agy", 30)))

    check = run_headless(tmp_path, "gemini", {})["gemini: agy login"]

    assert (check.status, check.detail) == ("fail", "`agy models` failed (TimeoutExpired)")


def test_gemini_sign_in_check_that_errors_otherwise_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, on_path: None
) -> None:
    said = "Fetching available models...\nError: could not reach the server\n"
    monkeypatch.setattr(subprocess, "run", Runs(said))

    check = run_headless(tmp_path, "gemini", {})["gemini: agy login"]

    assert (check.status, check.detail) == ("fail", "`agy models` failed (it reported an error)")


def test_gemini_sign_in_check_runs_as_a_run_does_in_a_home_of_its_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, on_path: None
) -> None:
    runs = Runs(AGY_MODELS)
    monkeypatch.setattr(subprocess, "run", runs)

    run_headless(tmp_path, "gemini", {"HOME": str(tmp_path / "user")})

    # The user's own ~/.gemini settings (a model provider, an API key) do not decide the check.
    [(_, kwargs)] = runs.calls
    home = Path(kwargs["env"]["HOME"])
    assert home != tmp_path / "user" and home == Path(kwargs["cwd"]).parent / "home"
    assert kwargs["env"]["NO_COLOR"] == "1"


def test_gemini_sign_in_check_that_exits_with_an_error_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, on_path: None
) -> None:
    monkeypatch.setattr(subprocess, "run", Runs("something unexpected\n", returncode=3))

    check = run_headless(tmp_path, "gemini", {})["gemini: agy login"]

    assert (check.status, check.detail) == ("fail", "`agy models` failed (exit 3)")


@pytest.mark.posix  # the keychain link is made on macOS only
def test_gemini_sign_in_check_links_the_keychains_of_the_home_it_was_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, on_path: None
) -> None:
    from lite_aicli import common

    monkeypatch.setattr(common, "MACOS", True)
    runs = Runs(AGY_MODELS)
    monkeypatch.setattr(subprocess, "run", runs)

    run_headless(tmp_path, "gemini", {"HOME": str(tmp_path / "user")})

    assert runs.keychains == str(tmp_path / "user" / "Library" / "Keychains")
