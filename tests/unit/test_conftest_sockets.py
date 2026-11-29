import socket

import pytest


def test_a_non_loopback_connection_is_refused() -> None:
    with (
        socket.socket() as sock,
        pytest.raises(RuntimeError, match="tests may only connect to loopback"),
    ):
        sock.connect(("192.0.2.1", 80))
