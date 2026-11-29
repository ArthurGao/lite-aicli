import socket

import pytest


def test_a_non_loopback_connection_is_refused() -> None:
    with pytest.raises(RuntimeError, match="tests may only connect to loopback"):
        socket.create_connection(("192.0.2.1", 80), timeout=0.1)
