"""Test-wide guard: no test may open a connection beyond the loopback interface."""

from __future__ import annotations

import socket
from collections.abc import Iterator
from typing import Any

import pytest

from tests.fakes import RecordingTransport

_LOOPBACK = {"127.0.0.1", "::1", "localhost"}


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
