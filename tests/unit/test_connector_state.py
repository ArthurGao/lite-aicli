"""`connector.json`: written by the connector on each transition, read by `liteaicli status`."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from lite_aicli.upstreams.connector_state import ConnectorState, shown_hub, status_line

TZ = timezone(timedelta(hours=10))


class Clock:
    def __init__(self) -> None:
        self.now = datetime(2026, 11, 30, 9, 0, 0, tzinfo=TZ)

    def __call__(self) -> datetime:
        return self.now


def read(state: Path) -> dict[str, object]:
    data = json.loads((state / "connector.json").read_text())
    assert isinstance(data, dict)
    return data


def test_each_transition_rewrites_the_file_with_mode_600_and_no_credential(tmp_path: Path) -> None:
    state = tmp_path / "state"
    clock = Clock()
    file = ConnectorState(state, "wss://hub.example:8443/aicli/connect", now=clock, pid=4242)
    file.set("reconnecting")
    assert read(state) == {
        "pid": 4242,
        "hub": "wss://hub.example:8443/aicli/connect",
        "state": "reconnecting",
        "since": "2026-11-30T09:00:00+10:00",
        "account": None,
    }
    assert stat.S_IMODE((state / "connector.json").stat().st_mode) == 0o600
    assert stat.S_IMODE(state.stat().st_mode) == 0o700
    clock.now += timedelta(seconds=30)
    file.set("reconnecting")  # no transition: since stays the moment it began
    assert read(state)["since"] == "2026-11-30T09:00:00+10:00"
    clock.now += timedelta(seconds=30)
    file.set("connected", "alice")
    assert read(state) == {
        "pid": 4242,
        "hub": "wss://hub.example:8443/aicli/connect",
        "state": "connected",
        "since": "2026-11-30T09:01:00+10:00",
        "account": "alice",
    }
    file.set("stopped")
    assert read(state)["state"] == "stopped"
    assert read(state)["account"] is None
    assert sorted(p.name for p in state.iterdir()) == ["connector.json"]  # no temporary left


def test_the_hub_is_written_without_user_information_query_or_fragment() -> None:
    assert shown_hub("wss://u:pw@hub.example/aicli/connect?k=v#f") == (
        "wss://hub.example/aicli/connect"
    )


def test_a_write_that_fails_is_logged_and_does_not_raise(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("")
    ConnectorState(blocker / "state", "wss://hub.example/c").set("reconnecting")
    assert [r.levelname for r in caplog.records] == ["WARNING"]
    assert caplog.records[0].getMessage().startswith("could not write ")


def write(directory: Path, **fields: object) -> None:
    directory.mkdir(exist_ok=True)
    (directory / "connector.json").write_text(json.dumps(fields))


ALIVE = {"alive": lambda pid: pid == 4242}


def test_status_without_a_file_says_not_running(tmp_path: Path) -> None:
    assert status_line(tmp_path / "none", **ALIVE) == "connector: not running"


def test_status_of_a_connected_connector(tmp_path: Path) -> None:
    write(tmp_path, pid=4242, hub="wss://hub.example/c", state="connected",
          since="2026-11-30T09:01:00+10:00", account="alice")  # fmt: skip
    assert status_line(tmp_path, **ALIVE) == (
        "connector: connected to wss://hub.example/c as alice since 2026-11-30T09:01:00+10:00"
    )


def test_status_of_a_reconnecting_connector(tmp_path: Path) -> None:
    write(tmp_path, pid=4242, hub="wss://hub.example/c", state="reconnecting",
          since="2026-11-30T09:00:00+10:00", account=None)  # fmt: skip
    assert status_line(tmp_path, **ALIVE) == (
        "connector: reconnecting to wss://hub.example/c since 2026-11-30T09:00:00+10:00"
    )


def test_status_of_a_stopped_connector_says_not_running(tmp_path: Path) -> None:
    write(tmp_path, pid=4242, hub="wss://hub.example/c", state="stopped",
          since="2026-11-30T09:00:00+10:00", account=None)  # fmt: skip
    assert status_line(tmp_path, **ALIVE) == "connector: not running"


def test_status_of_a_connector_whose_process_is_gone_says_not_running(tmp_path: Path) -> None:
    write(tmp_path, pid=999, hub="wss://hub.example/c", state="connected",
          since="2026-11-30T09:00:00+10:00", account="alice")  # fmt: skip
    assert status_line(tmp_path, **ALIVE) == "connector: not running"


def test_the_default_liveness_check_sees_a_reaped_child_as_gone(tmp_path: Path) -> None:
    child = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"],
                           capture_output=True, text=True, check=True)  # fmt: skip
    dead = int(child.stdout)
    for pid, expected in ((os.getpid(), "connected"), (dead, "not running")):
        write(tmp_path, pid=pid, hub="wss://hub.example/c", state="connected",
              since="2026-11-30T09:00:00+10:00", account="alice")  # fmt: skip
        assert expected in status_line(tmp_path)


def test_fields_that_are_not_plain_print_a_question_mark(tmp_path: Path) -> None:
    write(tmp_path, pid=4242, hub="wss://hub.example/\x1b[31m", state="connected",
          since="now\nfake line", account=7)  # fmt: skip
    assert status_line(tmp_path, **ALIVE) == "connector: connected to ? as ? since ?"


@pytest.mark.parametrize("content", ["not json", "[]", '{"pid": "1", "state": "connected"}',
                                     '{"pid": 4242, "state": "flying"}'])  # fmt: skip
def test_a_file_this_version_did_not_write_is_unknown(tmp_path: Path, content: str) -> None:
    (tmp_path / "connector.json").write_text(content)
    assert status_line(tmp_path, **ALIVE) == (
        "connector: unknown (connector.json is not a state this version wrote)"
    )


def test_a_symlinked_file_is_not_followed(tmp_path: Path) -> None:
    target = tmp_path / "elsewhere.json"
    target.write_text(json.dumps({"pid": 4242, "state": "connected"}))
    state = tmp_path / "state"
    state.mkdir()
    (state / "connector.json").symlink_to(target)
    assert status_line(state, **ALIVE).startswith("connector: unknown (cannot read connector.json")
