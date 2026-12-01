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


@pytest.mark.posix  # file modes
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


@pytest.mark.posix  # file modes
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


# --- final fix wave B3: rotation and a tail read from the end ------------------------------------


def _statuses(path: Path) -> list[int]:
    return [json.loads(line)["status"] for line in path.read_text().splitlines()]


@pytest.mark.posix  # file modes
def test_the_log_rotates_to_dot_one_once_it_passes_its_size(tmp_path: Path) -> None:
    from lite_aicli.upstreams import log as log_module

    assert log_module.ROTATE_BYTES == 10 * 1024 * 1024
    log = UsageLog(tmp_path, max_bytes=400)
    line_size = len(json.dumps(entry().__dict__, ensure_ascii=False)) + 1
    per_file = 400 // line_size + 1  # written until the file passes 400 bytes
    for i in range(per_file):
        log.write(entry(status=200 + i))
    assert not (tmp_path / "log.jsonl.1").exists()
    log.write(entry(status=300))  # the file has passed the size: it moves aside first
    old = (tmp_path / "log.jsonl.1").read_text().splitlines()
    assert [json.loads(line)["status"] for line in old] == [200 + i for i in range(per_file)]
    assert _statuses(tmp_path / "log.jsonl") == [300]
    assert stat.S_IMODE((tmp_path / "log.jsonl").stat().st_mode) == 0o600
    for i in range(per_file):
        log.write(entry(status=400 + i))
    rotated_again = (tmp_path / "log.jsonl.1").read_text()  # the older .1 is replaced
    assert '"status": 300' in rotated_again and '"status": 200' not in rotated_again


def test_two_logs_on_one_dir_rotate_once(tmp_path: Path) -> None:
    size = len(json.dumps(entry().__dict__, ensure_ascii=False)) * 3 // 2  # one and a half lines
    first, second = UsageLog(tmp_path, max_bytes=size), UsageLog(tmp_path, max_bytes=size)
    first.write(entry(status=201))
    first.write(entry(status=202))  # passes the size after this one
    second.write(entry(status=203))  # rotates
    first.write(entry(status=204))  # the new file is small: no second rotation
    assert _statuses(tmp_path / "log.jsonl") == [203, 204]
    old = (tmp_path / "log.jsonl.1").read_text()
    assert '"status": 201' in old and '"status": 202' in old


def test_read_tail_reads_from_the_end_not_the_whole_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lite_aicli.upstreams import log as log_module

    log = UsageLog(tmp_path)
    for i in range(50):
        log.write(entry(status=200 + i, model="模型" * (i % 3)))  # multi-byte text across blocks
    with (tmp_path / "log.jsonl").open("a") as f:
        f.write("not an entry\n")
    monkeypatch.setattr(log_module, "_BLOCK", 37)
    seen: list[int] = []
    real_read = log_module._read_at

    def counting(fd: int, size: int, offset: int) -> bytes:
        seen.append(size)
        return real_read(fd, size, offset)

    monkeypatch.setattr(log_module, "_read_at", counting)
    monkeypatch.setattr(
        Path, "read_text", lambda *a, **k: (_ for _ in ()).throw(AssertionError("whole file"))
    )
    tail = read_tail(tmp_path, 3)
    assert [e.status for e in tail] == [247, 248, 249]
    assert [e.model for e in tail] == ["模型" * (i % 3) for i in (47, 48, 49)]
    assert sum(seen) < (tmp_path / "log.jsonl").stat().st_size // 4
    monkeypatch.setattr(log_module, "_read_at", real_read)
    assert [e.status for e in read_tail(tmp_path, 100)] == list(range(200, 250))


def test_read_tail_continues_into_the_rotated_file(tmp_path: Path) -> None:
    """M-4: right after a rotation the current file is short; the tail goes on into .1."""
    size = len(json.dumps(entry().__dict__, ensure_ascii=False)) * 5 // 2  # two and a half lines
    log = UsageLog(tmp_path, max_bytes=size)
    for i in range(4):
        log.write(entry(status=200 + i))  # 200..202 in the file, 203 rotates them to .1
    assert (tmp_path / "log.jsonl.1").exists()
    assert [e.status for e in read_tail(tmp_path, 1)] == [203]
    assert [e.status for e in read_tail(tmp_path, 3)] == [201, 202, 203]
    assert [e.status for e in read_tail(tmp_path, 10)] == [200, 201, 202, 203]
    (tmp_path / "log.jsonl").unlink()
    assert [e.status for e in read_tail(tmp_path, 2)] == [201, 202]


def test_read_tail_joins_the_blocks_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from lite_aicli.upstreams import log as log_module

    log = UsageLog(tmp_path)
    for i in range(20):
        log.write(entry(status=200 + i))
    monkeypatch.setattr(log_module, "_BLOCK", 16)
    joins: list[int] = []
    real_join = log_module._join

    def counting(blocks: list[bytes]) -> bytes:
        joins.append(len(blocks))
        return real_join(blocks)

    monkeypatch.setattr(log_module, "_join", counting)
    assert [e.status for e in read_tail(tmp_path, 5)] == [215, 216, 217, 218, 219]
    assert len(joins) == 1 and joins[0] > 10  # many blocks, one join


def test_the_windows_path_appends_and_rotates_the_same_way(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Windows cannot rename an open file: there writers serialize on a lock file beside the log
    # and rotate with the file closed. Forced here so every platform runs that path.
    from lite_aicli.upstreams import log as log_module

    monkeypatch.setattr(log_module, "WINDOWS", True)
    log = UsageLog(tmp_path, max_bytes=400)
    line_size = len(json.dumps(entry().__dict__, ensure_ascii=False)) + 1
    per_file = 400 // line_size + 1
    for i in range(per_file):
        log.write(entry(status=200 + i))
    assert not (tmp_path / "log.jsonl.1").exists()
    log.write(entry(status=300))

    old = (tmp_path / "log.jsonl.1").read_text().splitlines()
    assert [json.loads(line)["status"] for line in old] == [200 + i for i in range(per_file)]
    assert _statuses(tmp_path / "log.jsonl") == [300]
    assert [e.status for e in read_tail(tmp_path, 2)] == [200 + per_file - 1, 300]
    assert (tmp_path / "log.jsonl.lock").exists()
