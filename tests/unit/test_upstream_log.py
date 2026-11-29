import json
import os
import stat
from pathlib import Path

import pytest

from lite_aicli.upstreams.log import LogEntry, UsageLog, read_tail


def entry(**kw: object) -> LogEntry:
    base: dict[str, object] = {
        "time": "2026-11-29T12:00:00+10:00",
        "upstream": "claude",
        "model": "sonnet",
        "status": 200,
        "duration_s": 1.5,
        "tokens": 42,
        "tokens_estimated": True,
    }
    base.update(kw)
    return LogEntry(**base)  # type: ignore[arg-type]


def test_line_is_exact_json_without_bodies(tmp_path: Path) -> None:
    UsageLog(tmp_path / "s").write(entry(request="secret prompt", reply="secret reply"))
    line = (tmp_path / "s" / "log.jsonl").read_text()
    assert line.endswith("\n") and line.count("\n") == 1
    assert json.loads(line) == {
        "time": "2026-11-29T12:00:00+10:00",
        "upstream": "claude",
        "model": "sonnet",
        "status": 200,
        "duration_s": 1.5,
        "tokens": 42,
        "tokens_estimated": True,
        "error": None,
        "request": None,
        "reply": None,
    }
    assert "secret" not in line


def test_bodies_are_written_only_with_log_bodies(tmp_path: Path) -> None:
    UsageLog(tmp_path, log_bodies=True).write(entry(request="hi", reply="yo", error="boom"))
    got = json.loads((tmp_path / "log.jsonl").read_text())
    assert (got["request"], got["reply"], got["error"]) == ("hi", "yo", "boom")


def test_modes_and_lazy_creation(tmp_path: Path) -> None:
    state = tmp_path / "state"
    log = UsageLog(state)
    assert not state.exists()
    log.write(entry())
    assert stat.S_IMODE(state.stat().st_mode) == 0o700
    assert stat.S_IMODE((state / "log.jsonl").stat().st_mode) == 0o600


def test_read_tail_returns_last_n_in_order(tmp_path: Path) -> None:
    log = UsageLog(tmp_path)
    for i in range(5):
        log.write(entry(status=200 + i))
    assert [e.status for e in read_tail(tmp_path, 3)] == [202, 203, 204]
    assert [e.status for e in read_tail(tmp_path, 10)] == [200, 201, 202, 203, 204]
    assert read_tail(tmp_path, 0) == []
    assert read_tail(tmp_path / "missing", 3) == []


def test_read_tail_round_trips_an_entry(tmp_path: Path) -> None:
    e = entry(error="x", request="a", reply="b")
    UsageLog(tmp_path, log_bodies=True).write(e)
    assert read_tail(tmp_path, 1) == [e]


def test_read_tail_skips_lines_that_are_not_entries(tmp_path: Path) -> None:
    log = UsageLog(tmp_path)
    log.write(entry(status=201))
    with (tmp_path / "log.jsonl").open("a") as f:
        f.write("not json\n[1]\n" + json.dumps({"time": "x"}) + "\n\n")
    log.write(entry(status=202))
    assert [e.status for e in read_tail(tmp_path, 5)] == [201, 202]


def test_write_loops_over_short_writes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real = os.write
    monkeypatch.setattr(os, "write", lambda fd, data: real(fd, bytes(data[:7])))
    UsageLog(tmp_path).write(entry(status=203))
    assert [e.status for e in read_tail(tmp_path, 5)] == [203]


def test_log_file_mode_holds_under_a_strict_umask(tmp_path: Path) -> None:
    old = os.umask(0o277)
    try:
        UsageLog(tmp_path / "s").write(entry())
    finally:
        os.umask(old)
    assert stat.S_IMODE((tmp_path / "s" / "log.jsonl").stat().st_mode) == 0o600


def test_read_tail_survives_a_deeply_nested_line(tmp_path: Path) -> None:
    log = UsageLog(tmp_path)
    log.write(entry(status=201))
    with (tmp_path / "log.jsonl").open("a") as f:
        f.write("[" * 200000 + "\n")
    log.write(entry(status=202))
    assert [e.status for e in read_tail(tmp_path, 5)] == [201, 202]
