"""The hub (design §6): mounted in a hosted app, it pairs connectors by token and gives the host an
OpenAI-compatible facade per account. Imports `protocol` only from the package.

Names load on first use, so `liteaicli hub token` (which needs only `tokens`) loads no server.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from lite_aicli.hub.app import Hub
    from lite_aicli.hub.connect import ConnectEndpoint, connect_route
    from lite_aicli.hub.facade import ReplyCut
    from lite_aicli.hub.registry import Connection, HubRequestError, Registry, RequestHandle
    from lite_aicli.hub.tokens import (
        FileTokenStore,
        InMemoryTokenStore,
        TokenEntry,
        TokenFileError,
        TokenInputError,
        TokenStore,
    )

_WHERE = {
    "Hub": "app",
    "ReplyCut": "facade",
    "ConnectEndpoint": "connect",
    "connect_route": "connect",
    "Connection": "registry",
    "HubRequestError": "registry",
    "Registry": "registry",
    "RequestHandle": "registry",
    "FileTokenStore": "tokens",
    "InMemoryTokenStore": "tokens",
    "TokenEntry": "tokens",
    "TokenFileError": "tokens",
    "TokenInputError": "tokens",
    "TokenStore": "tokens",
}

__all__ = [  # a literal list: static tools read it as the TYPE_CHECKING re-exports
    "ConnectEndpoint",
    "Connection",
    "FileTokenStore",
    "Hub",
    "HubRequestError",
    "InMemoryTokenStore",
    "Registry",
    "ReplyCut",
    "RequestHandle",
    "TokenEntry",
    "TokenFileError",
    "TokenInputError",
    "TokenStore",
    "connect_route",
]


def __getattr__(name: str) -> Any:
    module = _WHERE.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(f"lite_aicli.hub.{module}"), name)
