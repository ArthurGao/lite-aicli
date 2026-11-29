import fcntl
import json
import logging
import os
import stat
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from lite_aicli.upstreams.usage import DayUsage, UsageStore, estimate_tokens

TZ = timezone(timedelta(hours=10))


def at(day: int, hour: int = 12, minute: int = 0) -> datetime:
    return datetime(2026, 11, day, hour, minute, tzinfo=TZ)


class Clock:
    def __init__(self, now: datetime) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now


@pytest.mark.parametrize(
    ("n", "expected"), [(0, 0), (1, 1), (2, 1), (3, 1), (4, 2), (6, 2), (7, 3)]
)
def test_estimate_tokens_rounds_up_thirds(n: int, expected: int) -> None:
    assert estimate_tokens(n) == expected


def test_missing_file_is_zero_and_construction_creates_nothing(tmp_path: Path) -> None:
    state = tmp_path / "state"
    store = UsageStore(state, Clock(at(29)))
    assert store.today() == DayUsage("2026-11-29", 0, 0)
    assert not state.exists()


def test_empty_file_is_zero_without_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    (tmp_path / "usage.json").write_text("")
    with caplog.at_level(logging.WARNING):
        assert UsageStore(tmp_path, Clock(at(29))).today() == DayUsage("2026-11-29", 0, 0)
    assert caplog.records == []
    assert not [p for p in tmp_path.iterdir() if "corrupt" in p.name]


def test_add_accumulates_and_persists(tmp_path: Path) -> None:
    store = UsageStore(tmp_path / "state", Clock(at(29)))
    assert store.add(requests=1, tokens=10) == DayUsage("2026-11-29", 1, 10)
    assert store.add(tokens=5) == DayUsage("2026-11-29", 1, 15)
    assert UsageStore(tmp_path / "state", Clock(at(29))).today() == DayUsage("2026-11-29", 1, 15)
    data = json.loads((tmp_path / "state" / "usage.json").read_text())
    assert data == {"days": {"2026-11-29": {"requests": 1, "tokens": 15}}}


def test_midnight_rollover_uses_the_local_day_and_keeps_the_old_day(tmp_path: Path) -> None:
    clock = Clock(at(29, 23, 59))
    store = UsageStore(tmp_path, clock)
    store.add(requests=2, tokens=100)
    clock.now = at(30, 0, 1)
    assert store.today() == DayUsage("2026-11-30", 0, 0)
    assert store.add(requests=1, tokens=7) == DayUsage("2026-11-30", 1, 7)
    days = json.loads((tmp_path / "usage.json").read_text())["days"]
    assert days == {
        "2026-11-29": {"requests": 2, "tokens": 100},
        "2026-11-30": {"requests": 1, "tokens": 7},
    }


def test_day_is_the_local_date_not_utc(tmp_path: Path) -> None:
    # 00:30 on the 30th at UTC+10 is 14:30 UTC on the 29th; the local date is the 30th.
    store = UsageStore(tmp_path, Clock(at(30, 0, 30)))
    assert store.today().date == "2026-11-30"


def test_only_the_last_31_days_are_kept(tmp_path: Path) -> None:
    clock = Clock(datetime(2026, 1, 1, 12, tzinfo=TZ))
    store = UsageStore(tmp_path, clock)
    for i in range(40):
        clock.now = datetime(2026, 1, 1, 12, tzinfo=TZ) + timedelta(days=i)
        store.add(requests=1)
    days = json.loads((tmp_path / "usage.json").read_text())["days"]
    assert len(days) == 31
    assert min(days) == "2026-01-10"
    assert max(days) == "2026-02-09"


@pytest.mark.parametrize(
    "content",
    [
        "not json",
        "[1, 2]",
        '{"days": []}',
        '{"days": {"2026-11-29": {"requests": "x", "tokens": 1}}}',
        '{"other": 1}',
    ],
)
def test_corrupt_file_is_moved_aside_and_warned_once(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, content: str
) -> None:
    (tmp_path / "usage.json").write_text(content)
    store = UsageStore(tmp_path, Clock(at(29)))
    with caplog.at_level(logging.WARNING):
        assert store.today() == DayUsage("2026-11-29", 0, 0)
        assert store.add(requests=1, tokens=2) == DayUsage("2026-11-29", 1, 2)
        assert store.today() == DayUsage("2026-11-29", 1, 2)
    assert len(caplog.records) == 1
    aside = [p for p in tmp_path.iterdir() if p.name.startswith("usage.json.corrupt-")]
    assert len(aside) == 1
    assert aside[0].read_text() == content
    assert aside[0].name in caplog.records[0].getMessage()
    assert content not in caplog.records[0].getMessage()


def test_state_dir_and_files_are_private(tmp_path: Path) -> None:
    state = tmp_path / "state"
    UsageStore(state, Clock(at(29))).add(requests=1)
    assert stat.S_IMODE(state.stat().st_mode) == 0o700
    assert stat.S_IMODE((state / "usage.json").stat().st_mode) == 0o600
    assert stat.S_IMODE((state / "usage.json.lock").stat().st_mode) == 0o600


def test_two_stores_adding_from_threads_lose_nothing(tmp_path: Path) -> None:
    stores = [UsageStore(tmp_path, Clock(at(29))) for _ in range(2)]
    errors: list[BaseException] = []

    def work(store: UsageStore) -> None:
        try:
            for _ in range(50):
                store.add(requests=1, tokens=3)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(s,)) for s in stores for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert stores[0].today() == DayUsage("2026-11-29", 200, 600)


def test_a_second_corruption_in_the_same_store_is_moved_aside_but_not_warned_again(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    store = UsageStore(tmp_path, Clock(at(29)))
    with caplog.at_level(logging.WARNING):
        (tmp_path / "usage.json").write_text("bad one")
        store.today()
        (tmp_path / "usage.json").write_text("bad two")
        store.today()
    assert len(caplog.records) == 1
    assert len([p for p in tmp_path.iterdir() if "corrupt" in p.name]) == 2


@pytest.mark.parametrize(
    "kwargs",
    [{"tokens": -10}, {"requests": -1}, {"tokens": 1.5}, {"requests": True}, {"tokens": "3"}],
)
def test_add_rejects_bad_deltas_and_leaves_the_file_untouched(
    tmp_path: Path, kwargs: dict[str, object]
) -> None:
    store = UsageStore(tmp_path, Clock(at(29)))
    store.add(requests=1, tokens=5)
    before = (tmp_path / "usage.json").read_bytes()
    with pytest.raises(ValueError):
        store.add(**kwargs)  # type: ignore[arg-type]
    assert (tmp_path / "usage.json").read_bytes() == before
    assert store.today() == DayUsage("2026-11-29", 1, 5)
    assert not [p for p in tmp_path.iterdir() if "corrupt" in p.name]


def test_save_fsyncs_the_temp_file_and_the_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []
    real = os.fsync

    def spy(fd: int) -> None:
        calls.append(fd)
        real(fd)

    monkeypatch.setattr(os, "fsync", spy)
    UsageStore(tmp_path, Clock(at(29))).add(requests=1)
    assert len(calls) == 2


def test_leftover_temp_files_are_swept_on_save(tmp_path: Path) -> None:
    (tmp_path / "usage.json.abc123.tmp").write_text("half")
    (tmp_path / "other.tmp").write_text("keep")
    UsageStore(tmp_path, Clock(at(29))).add(requests=1)
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "other.tmp",
        "usage.json",
        "usage.json.lock",
    ]


def test_lock_fd_is_closed_when_flock_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened: list[int] = []
    closed: list[int] = []
    real_open, real_close = os.open, os.close

    def spy_open(*a: object, **k: object) -> int:
        fd = real_open(*a, **k)  # type: ignore[arg-type]
        opened.append(fd)
        return fd

    def spy_close(fd: int) -> None:
        closed.append(fd)
        real_close(fd)

    def boom(fd: int, op: int) -> None:
        raise OSError("flock failed")

    monkeypatch.setattr(os, "open", spy_open)
    monkeypatch.setattr(os, "close", spy_close)
    monkeypatch.setattr(fcntl, "flock", boom)
    with pytest.raises(OSError, match="flock failed"):
        UsageStore(tmp_path, Clock(at(29))).add(requests=1)
    lock_fds = opened[-1:]
    assert lock_fds and lock_fds[0] in closed


def test_modes_hold_under_a_strict_umask(tmp_path: Path) -> None:
    old = os.umask(0o277)
    try:
        UsageStore(tmp_path / "s", Clock(at(29))).add(requests=1)
    finally:
        os.umask(old)
    assert stat.S_IMODE((tmp_path / "s" / "usage.json.lock").stat().st_mode) == 0o600


def test_add_if_below_adds_until_the_limit(tmp_path: Path) -> None:
    store = UsageStore(tmp_path, Clock(at(29)))
    assert store.add_if_below(requests=1, limit=2) == DayUsage("2026-11-29", 1, 0)
    assert store.add_if_below(requests=1, limit=2) == DayUsage("2026-11-29", 2, 0)
    assert store.add_if_below(requests=1, limit=2) is None
    assert store.add_if_below(requests=2, limit=3) is None  # 2 + 2 would pass the limit
    assert store.today() == DayUsage("2026-11-29", 2, 0)


@pytest.mark.parametrize(("requests", "limit"), [(-1, 5), (1, -1), (True, 5), (1, 2.0)])
def test_add_if_below_rejects_bad_arguments(
    tmp_path: Path, requests: object, limit: object
) -> None:
    store = UsageStore(tmp_path, Clock(at(29)))
    with pytest.raises(ValueError):
        store.add_if_below(requests=requests, limit=limit)  # type: ignore[arg-type]
    assert not (tmp_path / "usage.json").exists()


def test_two_stores_racing_add_if_below_never_pass_the_limit(tmp_path: Path) -> None:
    stores = [UsageStore(tmp_path, Clock(at(29))) for _ in range(2)]
    accepted: list[DayUsage] = []
    errors: list[BaseException] = []

    def work(store: UsageStore) -> None:
        try:
            for _ in range(30):
                got = store.add_if_below(requests=1, limit=50)
                if got is not None:
                    accepted.append(got)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(s,)) for s in stores for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert len(accepted) == 50
    assert sorted(d.requests for d in accepted) == list(range(1, 51))
    assert stores[1].today() == DayUsage("2026-11-29", 50, 0)


def test_today_takes_a_shared_lock_so_readers_do_not_wait_on_readers(tmp_path: Path) -> None:
    store = UsageStore(tmp_path, Clock(at(29)))
    store.add(requests=1, tokens=2)
    fd = os.open(tmp_path / "usage.json.lock", os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_SH)  # another reader holds it
        result: list[DayUsage] = []
        reader = threading.Thread(target=lambda: result.append(store.today()), daemon=True)
        reader.start()
        reader.join(2)
        assert result == [DayUsage("2026-11-29", 1, 2)]
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def test_a_corrupt_file_read_under_the_shared_lock_is_still_moved_aside(tmp_path: Path) -> None:
    (tmp_path / "usage.json").write_text("{nope")
    store = UsageStore(tmp_path, Clock(at(29)))
    assert store.today() == DayUsage("2026-11-29", 0, 0)
    assert len([p for p in tmp_path.iterdir() if p.name.startswith("usage.json.corrupt-")]) == 1
