"""The Python entrance: `Local` makes chat-completions calls through the upstream layer."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from lite_aicli.local.library import Local, UpstreamError

__all__ = ["Local", "UpstreamError"]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from lite_aicli.local import library

        return getattr(library, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
