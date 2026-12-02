"""`lite_aicli.common`: the helpers every layer shares (ASGI, bind check, race, filters)."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import pytest

from lite_aicli import common
from lite_aicli.common import (
    BodyTooLarge,
    add_filter_once,
    check_bind,
    error_body,
    header_values,
    is_json,
    race,
    receive_body,
    send_json,
    watch_disconnect,
)


def test_error_body_is_openai_shaped() -> None:
    assert error_body("nope", "liteaicli_busy") == {
        "error": {"message": "nope", "type": "liteaicli_busy", "param": None, "code": None}
    }


async def test_send_json_sends_status_length_type_extra_then_the_whole_body() -> None:
    sent: list[dict[str, Any]] = []

    async def send(message: Any) -> None:
        sent.append(dict(message))

    await send_json(send, 429, {"a": "é"}, ((b"retry-after", b"1"),))
    body = b'{"a": "\\u00e9"}'
    assert sent == [
        {
            "type": "http.response.start",
            "status": 429,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
                (b"retry-after", b"1"),
            ],
        },
        {"type": "http.response.body", "body": body, "more_body": False},
    ]


def test_header_values_match_the_name_in_any_case_in_order() -> None:
    scope = {"headers": [(b"X-A", b"1"), (b"b", b"2"), (b"x-a", b"3")]}
    assert header_values(scope, b"x-a") == [b"1", b"3"]
    assert header_values(scope, b"c") == []


@pytest.mark.parametrize(
    ("values", "want"),
    [
        ([b"application/json"], True),
        ([b"Application/JSON; charset=utf-8"], True),
        ([b"text/plain"], False),
        ([], False),
        ([b"application/json", b"application/json"], False),
    ],
)
def test_is_json_wants_exactly_one_json_content_type(values: list[bytes], want: bool) -> None:
    assert is_json({"headers": [(b"content-type", v) for v in values]}) is want


def _receiver(messages: list[dict[str, Any]]) -> tuple[Any, list[int]]:
    taken = [0]

    async def receive() -> dict[str, Any]:
        taken[0] += 1
        return messages.pop(0)

    return receive, taken


async def test_receive_body_joins_the_parts_up_to_the_limit() -> None:
    receive, _ = _receiver(
        [
            {"type": "http.request", "body": b"ab", "more_body": True},
            {"type": "http.request", "body": b"cd", "more_body": False},
        ]
    )
    assert await receive_body(receive, 4) == b"abcd"


async def test_receive_body_is_none_on_a_disconnect() -> None:
    receive, _ = _receiver(
        [{"type": "http.request", "body": b"ab", "more_body": True}, {"type": "http.disconnect"}]
    )
    assert await receive_body(receive, 10) is None


async def test_receive_body_refuses_as_soon_as_it_passes_the_limit() -> None:
    receive, taken = _receiver(
        [
            {"type": "http.request", "body": b"abc", "more_body": True},
            {"type": "http.request", "body": b"de", "more_body": True},
            {"type": "http.request", "body": b"never read", "more_body": False},
        ]
    )
    with pytest.raises(BodyTooLarge):
        await receive_body(receive, 4)
    assert taken == [2]


class _Scope:
    def __init__(self) -> None:
        self.cancelled = 0

    def cancel(self) -> None:
        self.cancelled += 1


async def test_watch_disconnect_cancels_the_scope_once_the_client_leaves() -> None:
    receive, taken = _receiver(
        [
            {"type": "http.request", "body": b""},
            {"type": "http.request"},
            {"type": "http.disconnect"},
        ]
    )
    scope = _Scope()
    await watch_disconnect(receive, scope)
    assert (scope.cancelled, taken) == (1, [3])


def test_check_bind_accepts_loopback_literals_and_ports_in_range() -> None:
    check_bind("127.0.0.1", 1, "serve")
    check_bind("::1", 65535, "serve")
    assert common.LOOPBACK_HOSTS == ("127.0.0.1", "::1")


@pytest.mark.parametrize("host", ["localhost", "0.0.0.0", "::", "127.0.0.2", ""])
def test_check_bind_refuses_any_other_host_naming_the_command(host: str) -> None:
    with pytest.raises(ValueError) as raised:
        check_bind(host, 8760, "hub serve")
    assert str(raised.value) == "hub serve binds loopback only (127.0.0.1, ::1)"


@pytest.mark.parametrize("port", [0, 65536, -1, True])
def test_check_bind_refuses_a_port_out_of_range(port: int) -> None:
    with pytest.raises(ValueError) as raised:
        check_bind("127.0.0.1", port, "serve")
    assert str(raised.value) == "the port must be in 1..65535"


async def test_race_returns_the_work_when_it_finishes_first_and_cancels_the_other() -> None:
    other = asyncio.Event()

    async def rival() -> None:
        await other.wait()

    rival_task = asyncio.ensure_future(rival())
    done = await race(asyncio.sleep(0, "result"), rival_task)
    assert done is not None and done.result() == "result"
    await asyncio.sleep(0)
    assert rival_task.cancelled()


async def test_race_returns_none_and_cancels_the_work_when_the_other_finishes_first() -> None:
    work = asyncio.ensure_future(asyncio.Event().wait())
    assert await race(work, asyncio.sleep(0)) is None
    await asyncio.sleep(0)
    assert work.cancelled()


async def test_race_gives_a_tie_to_the_work() -> None:
    loop = asyncio.get_running_loop()
    work: asyncio.Future[str] = loop.create_future()
    other: asyncio.Future[None] = loop.create_future()
    work.set_result("w")
    other.set_result(None)
    done = await race(work, other)
    assert done is work


async def test_race_hands_back_a_failed_work_with_its_exception() -> None:
    async def boom() -> None:
        raise KeyError("k")

    done = await race(boom(), asyncio.Event().wait())
    assert done is not None
    with pytest.raises(KeyError):
        done.result()


async def test_a_cancelled_race_cancels_both() -> None:
    work = asyncio.ensure_future(asyncio.Event().wait())
    other = asyncio.ensure_future(asyncio.Event().wait())
    racing = asyncio.ensure_future(race(work, other))
    await asyncio.sleep(0)
    racing.cancel()
    with pytest.raises(asyncio.CancelledError):
        await racing
    await asyncio.sleep(0)
    assert work.cancelled() and other.cancelled()


def test_add_filter_once_installs_each_filter_one_time() -> None:
    logger = logging.getLogger("lite_aicli.test_common.filters")
    first, second = logging.Filter(), logging.Filter()
    try:
        add_filter_once(logger, first)
        add_filter_once(logger, first)
        add_filter_once(logger, second)
        assert logger.filters == [first, second]
    finally:
        logger.filters.clear()


# ---- files on every platform -------------------------------------------------------------------


def test_the_user_side_loads_where_fcntl_does_not_exist() -> None:
    # Windows has no fcntl: the layers a user's computer runs (upstreams, drivers, local entrance,
    # doctor) must still import there; only the hub, which runs on a POSIX host, may need it.
    import subprocess
    import sys

    script = """
import sys
class NoFcntl:  # only for lite_aicli's own imports: dependencies check sys.platform themselves
    def find_spec(self, name, path, target=None):
        if name != "fcntl":
            return None
        frame = sys._getframe(1)
        while frame is not None:
            name_ = frame.f_code.co_filename.replace("\\\\", "/")
            if "/lite_aicli/" in name_:
                raise ImportError("no fcntl here (as on Windows)")
            if "site-packages/" in name_ and "importlib" not in name_:  # a dependency's own import
                return None
            frame = frame.f_back
        return None
sys.meta_path.insert(0, NoFcntl())
import lite_aicli.upstreams.usage, lite_aicli.upstreams.log, lite_aicli.upstreams.notice
import lite_aicli.upstreams.connector_state, lite_aicli.upstreams.layer, lite_aicli.local.server
import lite_aicli.doctor, lite_aicli.drivers.claude.driver
print("ok")
"""
    run = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr[-2000:]
    assert run.stdout.strip() == "ok"


def test_locked_file_excludes_a_second_holder(tmp_path: Any) -> None:
    import threading
    import time

    from lite_aicli.common import locked_file

    order: list[str] = []
    path = tmp_path / "lock"
    with locked_file(path):
        t = threading.Thread(target=lambda: _hold(path, order))
        t.start()
        time.sleep(0.2)
        order.append("first done")
    t.join(5)
    assert order == ["first done", "second"]


def _hold(path: Any, order: list[str]) -> None:
    from lite_aicli.common import locked_file

    with locked_file(path):
        order.append("second")


@pytest.mark.posix  # file modes
def test_private_file_mode_on_posix(tmp_path: Any) -> None:
    import os
    import stat

    from lite_aicli.common import restrict_to_owner

    path = tmp_path / "f"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT, 0o644)
    try:
        restrict_to_owner(fd)
    finally:
        os.close(fd)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_a_windows_lock_waits_on_contention_but_not_on_a_real_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # msvcrt.locking(LK_LOCK) raises after about 10 s of contention (EDEADLOCK or EACCES): wait on;
    # any other error (a bad descriptor) is raised, never retried forever.
    import errno
    import os
    import sys
    import types

    attempts: list[int] = []
    outcomes = [errno.EDEADLK, errno.EACCES, None]

    def locking(fd: int, mode: int, nbytes: int) -> None:
        attempts.append(fd)
        code = outcomes.pop(0)
        if code is not None:
            raise OSError(code, "locked")

    fake = types.SimpleNamespace(locking=locking, LK_LOCK=1, LK_UNLCK=0)
    monkeypatch.setitem(sys.modules, "msvcrt", fake)
    monkeypatch.setattr(common, "WINDOWS", True)
    monkeypatch.setattr(os, "lseek", lambda fd, pos, how: 0)

    common.lock_fd(7)
    assert len(attempts) == 3

    outcomes[:] = [errno.EBADF]
    with pytest.raises(OSError):
        common.lock_fd(7)
