"""`liteaicli serve | status | doctor`: exact output and exit codes on a tmp config and state."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from lite_aicli import cli, doctor
from lite_aicli.doctor import Check
from lite_aicli.local import server
from lite_aicli.upstreams import layer, notice
from lite_aicli.upstreams.log import LogEntry, UsageLog
from lite_aicli.upstreams.usage import UsageStore
from tests.layer_fakes import at

HTTP_TOML = """
[upstreams.local]
kind = "http"
base_url = "http://127.0.0.1:11434"
models = ["m1"]

[limits]
daily_requests = 50
"""
runner = CliRunner()


@pytest.fixture
def unaccepted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "state"
    monkeypatch.setattr(layer, "default_state_dir", lambda: path)
    monkeypatch.setattr(cli, "_now", lambda: at(29))
    monkeypatch.delenv("LITEAICLI_LOCAL_TOKEN", raising=False)
    monkeypatch.delenv("LITEAICLI_CONFIG", raising=False)
    return path


@pytest.fixture
def state(unaccepted: Path) -> Path:
    """A state dir where the risk notice (L2) was accepted, as it is on a set-up computer."""
    notice.accept(unaccepted, at(29).date())
    return unaccepted


@pytest.fixture
def cfg(tmp_path: Path) -> Path:
    path = tmp_path / "config.toml"
    path.write_text(HTTP_TOML)
    path.chmod(0o600)
    return path


class RunRecorder:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def __call__(self, upstreams: Any, **kwargs: Any) -> None:
        self.calls.append({"models": [m["id"] for m in upstreams.models()], **kwargs})


@pytest.fixture
def recorder(monkeypatch: pytest.MonkeyPatch) -> RunRecorder:
    rec = RunRecorder()
    monkeypatch.setattr(server, "run", rec)
    return rec


def test_serve_builds_the_layer_and_runs_on_the_default_port(
    state: Path, cfg: Path, recorder: RunRecorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITEAICLI_LOCAL_TOKEN", "t0k")
    result = runner.invoke(cli.app, ["serve", "--config", str(cfg)])
    assert result.exit_code == 0, result.output
    assert recorder.calls == [{"models": ["m1"], "port": 8761, "local_token": "t0k"}]


def test_the_default_port_is_the_servers(state: Path) -> None:
    assert cli.DEFAULT_PORT == server.DEFAULT_PORT


def test_serve_takes_a_port_and_treats_an_empty_token_as_unset(
    state: Path, cfg: Path, recorder: RunRecorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITEAICLI_LOCAL_TOKEN", "")
    result = runner.invoke(cli.app, ["serve", "--port", "9000", "--config", str(cfg)])
    assert result.exit_code == 0, result.output
    assert recorder.calls == [{"models": ["m1"], "port": 9000, "local_token": None}]


@pytest.mark.parametrize("port", ["0", "65536", "-1", "x"])
def test_serve_refuses_a_bad_port_with_exit_2(
    state: Path, cfg: Path, recorder: RunRecorder, port: str
) -> None:
    result = runner.invoke(cli.app, ["serve", "--port", port, "--config", str(cfg)])
    assert result.exit_code == 2
    assert recorder.calls == []


def test_serve_reads_the_config_from_the_environment_when_not_given(
    state: Path, cfg: Path, recorder: RunRecorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITEAICLI_CONFIG", str(cfg))
    assert runner.invoke(cli.app, ["serve"]).exit_code == 0
    assert recorder.calls[0]["models"] == ["m1"]


def test_a_config_error_prints_its_message_and_exits_2(
    state: Path, tmp_path: Path, recorder: RunRecorder
) -> None:
    bad = tmp_path / "bad.toml"
    bad.write_text("[upstreams.a]\nkind = 'x'\n")
    result = runner.invoke(cli.app, ["serve", "--config", str(bad)])
    assert result.exit_code == 2
    assert result.stderr == "upstreams.a.kind must be 'cli' or 'http'\n"
    assert result.stdout == ""
    assert result.exception is None or isinstance(result.exception, SystemExit)
    assert recorder.calls == []


def test_serve_without_the_serve_extra_exits_1_with_a_hint(
    state: Path, cfg: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "lite_aicli.local.server", None)
    result = runner.invoke(cli.app, ["serve", "--config", str(cfg)])
    assert result.exit_code == 1
    assert "lite-aicli[serve]" in result.stderr


def test_a_library_error_exits_1_with_its_message(
    state: Path, cfg: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(upstreams: Any, **kwargs: Any) -> None:
        raise OSError(98, "Address already in use")

    monkeypatch.setattr(server, "run", boom)
    result = runner.invoke(cli.app, ["serve", "--config", str(cfg)])
    assert result.exit_code == 1
    assert result.stderr == "liteaicli: Address already in use\n"


def test_status_prints_today_the_last_lines_and_the_connector(state: Path, cfg: Path) -> None:
    UsageStore(state, lambda: at(29)).add(requests=3, tokens=90)
    log = UsageLog(state)
    log.write(LogEntry("2026-11-29T12:00:00+10:00", "local", "m1", 200, 0.5, 30, False))
    result = runner.invoke(cli.app, ["status", "--config", str(cfg)])
    assert result.exit_code == 0, result.output
    assert result.stdout == (
        "today 2026-11-29: requests 3 of 50, tokens 90 of no cap\n"
        "last requests:\n"
        "  2026-11-29T12:00:00+10:00  local  m1  200  30 tokens\n"
        "connector: not running\n"
    )


def test_status_shows_a_running_connector_from_its_state_file(state: Path, cfg: Path) -> None:
    import json
    import os

    (state / "connector.json").write_text(
        json.dumps({"pid": os.getpid(), "hub": "wss://hub.example/aicli/connect",
                    "state": "connected", "since": "2026-11-29T12:00:00+10:00",
                    "account": "default"})
    )  # fmt: skip
    result = runner.invoke(cli.app, ["status", "--config", str(cfg)])
    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines()[-1] == (
        "connector: connected to wss://hub.example/aicli/connect as default "
        "since 2026-11-29T12:00:00+10:00"
    )


def test_status_contacts_no_upstream(
    state: Path, cfg: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(*a: Any, **k: Any) -> Any:
        raise AssertionError("status must not reach an upstream")

    monkeypatch.setattr(doctor, "_fetch_models", forbidden)
    monkeypatch.setattr(subprocess, "run", forbidden)
    assert runner.invoke(cli.app, ["status", "--config", str(cfg)]).exit_code == 0


def test_status_with_a_bad_config_exits_2(state: Path, tmp_path: Path) -> None:
    result = runner.invoke(cli.app, ["status", "--config", str(tmp_path / "missing.toml")])
    assert result.exit_code == 2
    assert result.stderr.startswith("cannot read configuration file")


def test_status_with_an_unreadable_usage_store_exits_1_without_a_traceback(
    state: Path, cfg: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*a: Any, **k: Any) -> Any:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(doctor, "status_report", boom)
    result = runner.invoke(cli.app, ["status", "--config", str(cfg)])
    assert result.exit_code == 1
    assert result.stderr == "liteaicli: Permission denied\n"


def test_doctor_prints_one_line_per_check_and_exits_0_unless_one_fails(
    state: Path, cfg: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}

    def fake(path: Path | None, *, environ: Any, **kw: Any) -> list[Check]:
        seen.update(path=path, environ=environ)
        return [Check("config", "ok", "fine"), Check("state dir mode", "warn", "mode is 755")]

    monkeypatch.setattr(doctor, "run_checks", fake)
    result = runner.invoke(cli.app, ["doctor", "--config", str(cfg)])
    assert result.exit_code == 0
    assert result.stdout == "[ok]   config: fine\n[warn] state dir mode: mode is 755\n"
    assert seen["path"] == cfg
    assert "PATH" in seen["environ"]


def test_doctor_exits_1_when_a_check_fails(
    state: Path, cfg: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        doctor,
        "run_checks",
        lambda path, *, environ, **kw: [Check("config", "fail", "bad"), Check("x", "ok", "y")],
    )
    result = runner.invoke(cli.app, ["doctor"])
    assert result.exit_code == 1
    assert result.stdout == "[fail] config: bad\n[ok]   x: y\n"


def test_the_console_script_target_exists() -> None:
    assert callable(cli.main)


def test_doctor_turns_an_expected_error_into_a_message_and_exit_1(
    state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(path: Path | None, *, environ: Any, **kw: Any) -> list[Check]:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(doctor, "run_checks", boom)
    result = runner.invoke(cli.app, ["doctor"])
    assert result.exit_code == 1
    assert result.stderr == "liteaicli: Permission denied\n"


@pytest.mark.posix  # file modes (and a Windows path is no TOML basic string)
def test_doctor_checks_the_state_dir_the_layer_names_at_run_time(
    unaccepted: Path, cfg: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = unaccepted  # not made yet: the test makes it with a loose mode
    monkeypatch.setattr(doctor, "_fetch_models", lambda up: list(up.models))
    state.mkdir(mode=0o755)
    state.chmod(0o755)
    result = runner.invoke(cli.app, ["doctor", "--config", str(cfg)])
    assert "[warn] state dir mode: mode is 755, expected 700" in result.stdout


# --- the first-run risk notice (L2) ---------------------------------------------------------------


def test_accept_risk_prints_the_notice_and_records_acceptance(unaccepted: Path) -> None:
    state = unaccepted
    result = runner.invoke(cli.app, ["accept-risk"])
    assert result.exit_code == 0, result.output
    assert result.stdout == (
        f"{notice.NOTICE}\naccepted: recorded in {state / 'accepted-notice'}\n"
    )
    assert (state / "accepted-notice").read_text() == "version 2\naccepted 2026-11-29\n"


def test_serve_before_acceptance_prints_the_notice_and_exits_2(
    unaccepted: Path, cfg: Path, recorder: RunRecorder
) -> None:
    result = runner.invoke(cli.app, ["serve", "--config", str(cfg)])
    assert result.exit_code == 2
    assert result.stderr == f"{notice.NOTICE}\n{notice.NOT_ACCEPTED}\n"
    assert "run `liteaicli accept-risk` first" in result.stderr
    assert result.stdout == ""
    assert recorder.calls == []
    assert not (unaccepted / "accepted-notice").exists()


def test_serve_runs_once_the_notice_is_accepted(
    unaccepted: Path, cfg: Path, recorder: RunRecorder
) -> None:
    assert runner.invoke(cli.app, ["accept-risk"]).exit_code == 0
    assert runner.invoke(cli.app, ["serve", "--config", str(cfg)]).exit_code == 0
    assert recorder.calls == [{"models": ["m1"], "port": 8761, "local_token": None}]


# ---- connect ------------------------------------------------------------------------------------

CONNECT_TOML = 'hub = "https://hub.example/aicli/connect"\n' + HTTP_TOML


class ConnectRecorder:
    def __init__(self, code: int = 0) -> None:
        self.code = code
        self.calls: list[dict[str, Any]] = []

    async def __call__(self, config: Any, **kwargs: Any) -> int:
        kwargs["on_status"]("connected to the hub as account default")
        self.calls.append(
            {
                "hub": config.hub,
                "token": kwargs["token"],
                "models": [m["id"] for m in kwargs["upstreams"].models()],
            }
        )
        return self.code


@pytest.fixture
def connector(monkeypatch: pytest.MonkeyPatch) -> ConnectRecorder:
    from lite_aicli.connector import client

    rec = ConnectRecorder()
    monkeypatch.setattr(client, "run_until_signalled", rec)
    monkeypatch.delenv("LITEAICLI_TOKEN", raising=False)
    return rec


def _connect_cfg(tmp_path: Path, extra: str = "", *, hub: bool = True) -> Path:
    path = tmp_path / "connect.toml"
    path.write_text(extra + (CONNECT_TOML if hub else HTTP_TOML))
    path.chmod(0o600)
    return path


def test_connect_reads_the_token_from_the_environment_and_runs(
    state: Path, tmp_path: Path, connector: ConnectRecorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITEAICLI_TOKEN", "pair-tok")
    result = runner.invoke(cli.app, ["connect", "--config", str(_connect_cfg(tmp_path))])
    assert result.exit_code == 0, result.output
    assert connector.calls == [
        {"hub": "https://hub.example/aicli/connect", "token": "pair-tok", "models": ["m1"]}
    ]
    assert result.output == "liteaicli: connected to the hub as account default\n"
    assert "pair-tok" not in result.output


def test_connect_records_its_state_in_the_state_dir(
    state: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lite_aicli.connector import client

    seen: list[object] = []

    async def rec(config: Any, **kwargs: Any) -> int:
        seen.append(kwargs.get("state_dir"))
        return 0

    monkeypatch.setattr(client, "run_until_signalled", rec)
    monkeypatch.setenv("LITEAICLI_TOKEN", "pair-tok")
    result = runner.invoke(cli.app, ["connect", "--config", str(_connect_cfg(tmp_path))])
    assert result.exit_code == 0, result.output
    assert seen == [state]


@pytest.mark.posix  # file modes (and a Windows path is no TOML basic string)
def test_connect_reads_a_mode_600_token_file(
    state: Path, tmp_path: Path, connector: ConnectRecorder
) -> None:
    token = tmp_path / "token"
    token.write_text("file-tok\n")
    token.chmod(0o600)
    cfg = _connect_cfg(tmp_path, f'token_file = "{token}"\n')
    result = runner.invoke(cli.app, ["connect", "--config", str(cfg)])
    assert result.exit_code == 0, result.output
    assert [c["token"] for c in connector.calls] == ["file-tok"]


@pytest.mark.posix  # the connector runs on POSIX only
@pytest.mark.parametrize("code", [3, 4, 5])
def test_connect_exits_with_the_connectors_code(
    state: Path,
    tmp_path: Path,
    connector: ConnectRecorder,
    monkeypatch: pytest.MonkeyPatch,
    code: int,
) -> None:
    connector.code = code
    monkeypatch.setenv("LITEAICLI_TOKEN", "pair-tok")
    result = runner.invoke(cli.app, ["connect", "--config", str(_connect_cfg(tmp_path))])
    assert result.exit_code == code


def test_connect_without_a_hub_is_a_usage_error(
    state: Path, tmp_path: Path, connector: ConnectRecorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITEAICLI_TOKEN", "pair-tok")
    result = runner.invoke(cli.app, ["connect", "--config", str(_connect_cfg(tmp_path, hub=False))])
    assert result.exit_code == 2
    assert result.output == "hub is required by `liteaicli connect`: set it in the configuration\n"
    assert connector.calls == []


@pytest.mark.posix  # file modes (and a Windows path is no TOML basic string)
def test_connect_refuses_a_token_file_others_can_read(
    state: Path, tmp_path: Path, connector: ConnectRecorder
) -> None:
    token = tmp_path / "token"
    token.write_text("file-tok\n")
    token.chmod(0o644)
    cfg = _connect_cfg(tmp_path, f'token_file = "{token}"\n')
    result = runner.invoke(cli.app, ["connect", "--config", str(cfg)])
    assert result.exit_code == 2
    assert result.output == f"token_file {token} must have mode 600 (it has 644)\n"
    assert connector.calls == []


def test_connect_without_any_token_is_a_usage_error(
    state: Path, tmp_path: Path, connector: ConnectRecorder
) -> None:
    result = runner.invoke(cli.app, ["connect", "--config", str(_connect_cfg(tmp_path))])
    assert result.exit_code == 2
    assert result.output == (
        "no pairing token: set token_file in the configuration or LITEAICLI_TOKEN\n"
    )
    assert connector.calls == []


def test_connect_requires_the_accepted_notice(
    unaccepted: Path, tmp_path: Path, connector: ConnectRecorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITEAICLI_TOKEN", "pair-tok")
    result = runner.invoke(cli.app, ["connect", "--config", str(_connect_cfg(tmp_path))])
    assert result.exit_code == 2
    assert result.output == f"{notice.NOTICE}\n{notice.NOT_ACCEPTED}\n"
    assert connector.calls == []


def test_connect_without_the_connect_extra_says_how_to_install_it(
    state: Path, tmp_path: Path, connector: ConnectRecorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delitem(sys.modules, "lite_aicli.connector.client", raising=False)
    for name in [m for m in sys.modules if m == "websockets" or m.startswith("websockets.")]:
        monkeypatch.setitem(sys.modules, name, None)  # as if the extra were not installed
    monkeypatch.setitem(sys.modules, "websockets", None)
    monkeypatch.setenv("LITEAICLI_TOKEN", "pair-tok")
    result = runner.invoke(cli.app, ["connect", "--config", str(_connect_cfg(tmp_path))])
    assert result.exit_code == 1
    assert result.output == (
        "the `connect` extra is not installed: install it with "
        "`uv tool install 'lite-aicli[connect]'` or `pip install 'lite-aicli[connect]'`\n"
    )
    assert connector.calls == []
