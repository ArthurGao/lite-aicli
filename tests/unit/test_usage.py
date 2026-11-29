import json
import logging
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
    # 23:30 at UTC+10 on the 29th is the 29th 13:30 UTC; 00:30 on the 30th is the 29th 14:30 UTC.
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
