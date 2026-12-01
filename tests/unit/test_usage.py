import json
import logging
import os
import stat
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from lite_aicli import common
from lite_aicli.upstreams import usage
from lite_aicli.upstreams.usage import DayUsage, ReservationSnapshot, UsageStore, estimate_tokens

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


@pytest.mark.posix  # file modes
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


@pytest.mark.posix  # file modes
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

    def boom(fd: int, *, shared: bool = False) -> None:
        raise OSError("flock failed")

    monkeypatch.setattr(os, "open", spy_open)
    monkeypatch.setattr(os, "close", spy_close)
    monkeypatch.setattr(common, "lock_fd", boom)
    with pytest.raises(OSError, match="flock failed"):
        UsageStore(tmp_path, Clock(at(29))).add(requests=1)
    lock_fds = opened[-1:]
    assert lock_fds and lock_fds[0] in closed


@pytest.mark.posix  # file modes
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


@pytest.mark.posix  # Windows locks are exclusive only
def test_today_takes_a_shared_lock_so_readers_do_not_wait_on_readers(tmp_path: Path) -> None:
    import fcntl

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


# --- reservations (A1: the daily token cap across processes) --------------------------------------


def _file(path: Path) -> Any:
    return json.loads((path / "usage.json").read_text())


def test_reserve_records_the_pid_tokens_and_expiry(tmp_path: Path) -> None:
    clock = Clock(at(29))
    store = UsageStore(tmp_path, clock)
    assert store.reserve(key="k1", tokens=10, limit=None, ttl_s=60.0)
    assert _file(tmp_path)["reservations"] == {
        "k1": {"pid": os.getpid(), "tokens": 10, "expires": at(29).timestamp() + 60.0}
    }
    assert store.reserved_tokens() == 10
    assert store.today() == DayUsage("2026-11-29", 0, 0)  # a reservation is not usage


@pytest.mark.parametrize(("tokens", "accepted"), [(19, True), (20, False)])
def test_reserve_refuses_when_day_plus_live_reservations_reach_the_limit(
    tmp_path: Path, tokens: int, accepted: bool
) -> None:
    store = UsageStore(tmp_path, Clock(at(29)))
    store.add(tokens=50)
    assert store.reserve(key="other", tokens=30, limit=None, ttl_s=60.0)
    assert store.reserve(key="mine", tokens=tokens, limit=100, ttl_s=60.0) is accepted
    assert store.reserved_tokens() == 30 + (tokens if accepted else 0)


def test_update_reservation_refreshes_tokens_and_expiry_and_returns_the_snapshot(
    tmp_path: Path,
) -> None:
    clock = Clock(at(29))
    store = UsageStore(tmp_path, clock)
    store.add(tokens=7)
    store.reserve(key="a", tokens=1, limit=None, ttl_s=60.0)
    store.reserve(key="b", tokens=2, limit=None, ttl_s=60.0)
    clock.now = at(29) + timedelta(seconds=30)
    snap = store.update_reservation("a", 40, 60.0)
    assert snap == ReservationSnapshot(tokens=7, reservations={"a": 40, "b": 2})
    entry = _file(tmp_path)["reservations"]["a"]
    assert entry["expires"] == clock.now.timestamp() + 60.0
    assert store.reserved_tokens() == 42


def test_update_of_a_reservation_that_expired_records_it_again(tmp_path: Path) -> None:
    clock = Clock(at(29))
    store = UsageStore(tmp_path, clock)
    store.reserve(key="a", tokens=1, limit=None, ttl_s=10.0)
    clock.now = at(29) + timedelta(seconds=11)
    assert store.reserved_tokens() == 0
    assert store.update_reservation("a", 5, 10.0).reservations == {"a": 5}
    assert store.reserved_tokens() == 5


def test_release_removes_it_and_adds_the_final_tokens_in_one_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = UsageStore(tmp_path, Clock(at(29)))
    store.add(tokens=3)
    store.reserve(key="a", tokens=100, limit=None, ttl_s=60.0)
    store.reserve(key="b", tokens=4, limit=None, ttl_s=60.0)
    real_replace = os.replace
    writes: list[str] = []

    def counting(src: str, dst: str) -> None:
        writes.append(str(dst))
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", counting)
    assert store.release("a", add_tokens=25) == DayUsage("2026-11-29", 0, 28)
    assert writes == [str(tmp_path / "usage.json")]
    assert store.reserved_tokens() == 4
    assert store.release("a", add_tokens=0) == DayUsage("2026-11-29", 0, 28)  # once only
    assert store.today().tokens == 28


def test_release_rejects_bad_tokens(tmp_path: Path) -> None:
    store = UsageStore(tmp_path, Clock(at(29)))
    store.reserve(key="a", tokens=1, limit=None, ttl_s=60.0)
    with pytest.raises(ValueError):
        store.release("a", add_tokens=-1)
    assert store.reserved_tokens() == 1


def test_an_expired_reservation_is_ignored_and_dropped_on_the_next_write(tmp_path: Path) -> None:
    clock = Clock(at(29))
    store = UsageStore(tmp_path, clock)
    store.reserve(key="crashed", tokens=90, limit=None, ttl_s=60.0)
    assert not store.reserve(key="x", tokens=10, limit=100, ttl_s=60.0)
    clock.now = at(29) + timedelta(seconds=61)
    assert store.reserved_tokens() == 0
    assert store.reserve(key="x", tokens=10, limit=100, ttl_s=60.0)
    assert set(_file(tmp_path)["reservations"]) == {"x"}


def test_a_reservation_of_a_dead_process_is_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = UsageStore(tmp_path, Clock(at(29)))
    store.reserve(key="dead", tokens=90, limit=None, ttl_s=600.0)
    data = _file(tmp_path)
    data["reservations"]["dead"]["pid"] = 999_999
    (tmp_path / "usage.json").write_text(json.dumps(data))
    monkeypatch.setattr(usage, "pid_alive", lambda pid: pid != 999_999)
    assert store.reserved_tokens() == 0
    assert store.reserve(key="x", tokens=10, limit=100, ttl_s=60.0)
    assert set(_file(tmp_path)["reservations"]) == {"x"}


@pytest.mark.parametrize(
    ("error", "alive"), [(None, True), (ProcessLookupError, False), (PermissionError, True)]
)
@pytest.mark.posix  # Windows asks the OS instead (test_pid_alive_on_windows_never_signals)
def test_pid_alive_probes_with_signal_zero(
    monkeypatch: pytest.MonkeyPatch, error: type[OSError] | None, alive: bool
) -> None:
    seen: list[tuple[int, int]] = []

    def kill(pid: int, sig: int) -> None:
        seen.append((pid, sig))
        if error is not None:
            raise error

    monkeypatch.setattr(os, "kill", kill)
    assert usage.pid_alive(4242) is alive
    assert seen == [(4242, 0)]


def test_a_file_without_reservations_reads_as_none(tmp_path: Path) -> None:
    (tmp_path / "usage.json").write_text('{"days": {"2026-11-29": {"requests": 1, "tokens": 2}}}')
    store = UsageStore(tmp_path, Clock(at(29)))
    assert store.reserved_tokens() == 0
    assert store.reserve(key="a", tokens=1, limit=None, ttl_s=60.0)
    assert store.today() == DayUsage("2026-11-29", 1, 2)


@pytest.mark.parametrize(
    "bad",
    [
        "3",
        {"pid": "1", "tokens": 1, "expires": 1e12},
        {"pid": 1, "tokens": -1, "expires": 1e12},
        {"pid": 1, "tokens": True, "expires": 1e12},
        {"pid": 1, "tokens": 1, "expires": "soon"},
        {"pid": 0, "tokens": 1, "expires": 1e12},
        {"tokens": 1, "expires": 1e12},
        {"pid": 2**31, "tokens": 1, "expires": 1e12},  # os.kill would raise OverflowError
        {"pid": 10**30, "tokens": 1, "expires": 1e12},
        {"pid": -5, "tokens": 1, "expires": 1e12},
        {"pid": 1, "tokens": 1.0, "expires": 1e12},
        {"pid": 1, "tokens": 1, "expires": -1.0},
        {"pid": 1, "tokens": 1, "expires": float("inf")},  # json writes Infinity, reads it back
        {"pid": 1, "tokens": 1, "expires": float("nan")},
        {"pid": 1, "tokens": 1, "expires": True},
        {"pid": 1, "tokens": 1, "expires": 10**400},  # math.isfinite would raise OverflowError
        {"pid": 1, "tokens": 10**400, "expires": 1e12},
        {"pid": 1, "tokens": 10**12 + 1, "expires": 1e12},
        {"pid": 1, "tokens": 1, "expires": {"nested": [1, 2]}},
    ],
)
def test_a_corrupt_reservation_entry_is_dropped_not_the_file(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, bad: object
) -> None:
    good = {"pid": os.getpid(), "tokens": 5, "expires": at(29).timestamp() + 60}
    data = {
        "days": {"2026-11-29": {"requests": 1, "tokens": 2}},
        "reservations": {"bad": bad, "good": good},
    }
    (tmp_path / "usage.json").write_text(json.dumps(data))
    store = UsageStore(tmp_path, Clock(at(29)))
    with caplog.at_level(logging.WARNING):
        assert store.reserved_tokens() == 5
        assert store.today() == DayUsage("2026-11-29", 1, 2)
        store.add(tokens=1)
    assert caplog.records == []
    assert not [p for p in tmp_path.iterdir() if "corrupt" in p.name]
    assert set(_file(tmp_path)["reservations"]) == {"good"}


def test_reservations_that_are_not_a_table_read_as_none(tmp_path: Path) -> None:
    (tmp_path / "usage.json").write_text('{"days": {}, "reservations": [1, 2]}')
    store = UsageStore(tmp_path, Clock(at(29)))
    assert store.reserved_tokens() == 0
    assert not [p for p in tmp_path.iterdir() if "corrupt" in p.name]


def test_add_keeps_the_reservations(tmp_path: Path) -> None:
    store = UsageStore(tmp_path, Clock(at(29)))
    store.reserve(key="a", tokens=9, limit=None, ttl_s=60.0)
    store.add(requests=1, tokens=1)
    store.add_if_below(requests=1, limit=5)
    assert store.reserved_tokens() == 9


def test_two_stores_racing_reserve_never_pass_the_limit(tmp_path: Path) -> None:
    stores = [UsageStore(tmp_path, Clock(at(29))) for _ in range(2)]
    granted: list[bool] = []
    lock = threading.Lock()

    def work(store: UsageStore, n: int) -> None:
        for i in range(20):
            ok = store.reserve(key=f"{n}-{i}", tokens=10, limit=101, ttl_s=60.0)
            with lock:
                granted.append(ok)

    threads = [threading.Thread(target=work, args=(s, n)) for n, s in enumerate(stores)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert granted.count(True) == 10
    assert stores[0].reserved_tokens() == 100


@pytest.mark.posix
@pytest.mark.parametrize("error", [OverflowError, ValueError])
def test_pid_alive_is_false_for_a_pid_the_os_cannot_take(
    monkeypatch: pytest.MonkeyPatch, error: type[Exception]
) -> None:
    def kill(pid: int, sig: int) -> None:
        raise error

    monkeypatch.setattr(os, "kill", kill)
    assert usage.pid_alive(4242) is False
    monkeypatch.undo()
    assert usage.pid_alive(2**31) is False  # the real os.kill raises OverflowError here


def test_the_next_write_rewrites_the_file_without_the_bad_entry(tmp_path: Path) -> None:
    raw = '{"days":{},"reservations":{"k":{"pid":2147483648,"tokens":1,"expires":9e18}}}'
    (tmp_path / "usage.json").write_text(raw)
    store = UsageStore(tmp_path, Clock(at(29)))
    assert store.reserved_tokens() == 0
    assert (tmp_path / "usage.json").read_text() == raw  # a read changes nothing
    assert store.reserve(key="a", tokens=1, limit=10, ttl_s=60.0)
    assert set(_file(tmp_path)["reservations"]) == {"a"}
    assert not [p for p in tmp_path.iterdir() if "corrupt" in p.name]


# --- round 3 ---------------------------------------------------------------------------------


def test_a_huge_integer_expiry_is_dropped_by_the_next_write(tmp_path: Path) -> None:
    raw = '{"days":{},"reservations":{"k":{"pid":1,"tokens":1,"expires":1' + "0" * 400 + "}}}"
    (tmp_path / "usage.json").write_text(raw)
    store = UsageStore(tmp_path, Clock(at(29)))
    assert store.today() == DayUsage("2026-11-29", 0, 0)
    assert store.reserved_tokens() == 0
    assert store.reserve(key="a", tokens=1, limit=10, ttl_s=60.0)
    assert set(_file(tmp_path)["reservations"]) == {"a"}


def test_parse_reservations_never_raises_for_any_json_value() -> None:
    weird: list[object] = [
        None,
        3,
        "x",
        [1],
        {"k": None},
        {"k": []},
        {"k": {"pid": [], "tokens": {}, "expires": "x"}},
        {"k": {"pid": 10**400, "tokens": -(10**400), "expires": -(10**400)}},
    ]
    for raw in weird:
        assert usage._parse_reservations(raw) == {}


@pytest.mark.parametrize(
    "entry",
    [
        {"pid": os.getpid(), "tokens": 90, "expires": 1e308},  # our own pid: alive
        {"pid": 1, "tokens": 90, "expires": 9e18},  # pid 1 is alive (and not ours to signal)
    ],
    ids=["own-pid-1e308", "pid1-9e18"],
)
def test_a_reservation_expiring_implausibly_late_is_dropped(
    tmp_path: Path, entry: dict[str, object]
) -> None:
    assert usage.MAX_RESERVATION_S == 2 * 3600
    (tmp_path / "usage.json").write_text(json.dumps({"days": {}, "reservations": {"k": entry}}))
    store = UsageStore(tmp_path, Clock(at(29)))
    assert store.reserved_tokens() == 0
    assert store.reserve(key="a", tokens=10, limit=100, ttl_s=60.0)  # not refused
    assert set(_file(tmp_path)["reservations"]) == {"a"}


def test_huge_reserved_tokens_do_not_refuse_requests(tmp_path: Path) -> None:
    entry = {"pid": os.getpid(), "tokens": 0, "expires": at(29).timestamp() + 60}
    raw = json.dumps({"days": {}, "reservations": {"k": entry}})
    raw = raw.replace('"tokens": 0', '"tokens": 1' + "0" * 400)  # an integer json reads exactly
    (tmp_path / "usage.json").write_text(raw)
    store = UsageStore(tmp_path, Clock(at(29)))
    assert store.reserve(key="a", tokens=10, limit=100, ttl_s=60.0)


def test_a_ttl_longer_than_the_bound_is_clamped(tmp_path: Path) -> None:
    store = UsageStore(tmp_path, Clock(at(29)))
    store.reserve(key="a", tokens=1, limit=None, ttl_s=10 * 3600.0)
    entry = _file(tmp_path)["reservations"]["a"]
    assert entry["expires"] == at(29).timestamp() + usage.MAX_RESERVATION_S
    assert store.reserved_tokens() == 1  # its own entry is never implausible


def test_pid_alive_on_windows_never_signals(monkeypatch: pytest.MonkeyPatch) -> None:
    # On Windows os.kill(pid, 0) is not a probe: signal 0 is CTRL_C_EVENT, sent to every process
    # on the console (it interrupted the test run itself). There the OS is asked instead.
    from lite_aicli.upstreams import usage

    def no_signal(pid: int, sig: int) -> None:
        raise AssertionError("os.kill must not be used on Windows")

    asked: list[int] = []

    def ask(pid: int) -> bool:
        asked.append(pid)
        return True

    monkeypatch.setattr(usage, "WINDOWS", True)
    monkeypatch.setattr(os, "kill", no_signal)
    monkeypatch.setattr(usage, "_windows_pid_alive", ask)

    assert usage.pid_alive(4242) is True
    assert asked == [4242]


def test_pid_alive_finds_this_process_and_not_a_finished_one() -> None:
    import subprocess
    import sys

    from lite_aicli.upstreams.usage import pid_alive

    done = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"],
                          capture_output=True, text=True, check=True)  # fmt: skip
    assert pid_alive(os.getpid()) is True
    assert pid_alive(int(done.stdout)) is False
