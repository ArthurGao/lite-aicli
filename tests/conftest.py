"""Test-wide guard: no test may open a connection beyond the loopback interface."""

from __future__ import annotations

import logging
import os
import socket
from collections.abc import Iterator
from typing import Any

import pytest

from tests.fakes import RecordingTransport

_LOOPBACK = {"127.0.0.1", "::1", "localhost"}


_LAYER_LOGGER = "lite_aicli.upstreams.layer"


@pytest.fixture(autouse=True)
def _no_unexpected_layer_warnings(
    request: pytest.FixtureRequest, caplog: pytest.LogCaptureFixture
) -> Iterator[None]:
    """Fails a test on a WARNING from the layer it did not expect: the layer's single end never
    raises, so a programming error there would otherwise pass silently. A test that expects one
    is marked `layer_warnings`."""
    yield
    if request.node.get_closest_marker("layer_warnings") is not None:
        return
    unexpected = [
        f"{r.levelname}: {r.getMessage()}"
        for r in caplog.get_records("call")
        if r.name == _LAYER_LOGGER and r.levelno >= logging.WARNING
    ]
    if unexpected:
        pytest.fail(f"unexpected warnings from the layer: {unexpected}", pytrace=False)


@pytest.fixture(autouse=True)
def _fresh_transport_log() -> Iterator[None]:
    RecordingTransport.made.clear()
    yield
    RecordingTransport.made.clear()


@pytest.fixture(autouse=True, scope="session")
def _loopback_only() -> Iterator[None]:
    real_connect = socket.socket.connect

    def guarded(self: socket.socket, address: Any) -> None:
        if isinstance(address, tuple) and address and address[0] not in _LOOPBACK:
            raise RuntimeError("tests may only connect to loopback")
        real_connect(self, address)

    socket.socket.connect = guarded  # type: ignore[assignment,method-assign]
    try:
        yield
    finally:
        socket.socket.connect = real_connect  # type: ignore[method-assign]


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    # The hub and the connector run on POSIX only (design §15 Windows); modes, signals and the
    # `/usr/bin/env` prefix have no Windows meaning. Windows has its own tests of what it does.
    if os.name != "nt":
        return
    skip = pytest.mark.skip(reason="POSIX behaviour (design §15 Windows)")
    for item in items:
        if item.get_closest_marker("posix") is not None:
            item.add_marker(skip)


# TEMPORARY diagnostic (W1): on the Windows runner a SIGINT reaches the test process. Record which
# test was running and where, instead of letting it end the session.
if os.name == "nt":
    import signal
    import sys
    import traceback

    _current: list[str] = ["(none)"]

    def _diagnose_sigint(signum: int, frame: Any) -> None:
        sys.__stderr__.write(f"\nLITEAICLI-DIAG SIGINT during {_current[0]}\n")
        sys.__stderr__.write("".join(traceback.format_stack(frame)) + "\n")
        sys.__stderr__.flush()

    signal.signal(signal.SIGINT, _diagnose_sigint)

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtest_setup(item: pytest.Item) -> None:
        _current[0] = item.nodeid
