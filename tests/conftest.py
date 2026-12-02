"""Test-wide guard: no test may open a connection beyond the loopback interface."""

from __future__ import annotations

import logging
import os
import socket
import zlib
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


def pytest_make_parametrize_id(config: pytest.Config, val: object, argname: str) -> str | None:
    """Short ids for long parameters: pytest puts the test id in PYTEST_CURRENT_TEST, and a
    Windows environment variable holds at most 32767 characters."""
    text = val.decode("latin-1") if isinstance(val, bytes) else val
    if isinstance(text, str) and len(text) > 40:
        # crc32, not hash(): the same id on every run (--lf, ids in CI logs)
        return f"{argname}-{len(text)}chars-{zlib.crc32(text.encode()) % 10_000:04d}"
    return None
