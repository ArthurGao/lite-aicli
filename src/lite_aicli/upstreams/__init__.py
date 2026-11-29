"""The upstream layer: configuration, errors, the model list, caps and log.

`Upstreams` is exported lazily, so importing `lite_aicli.upstreams.errors` (or `config`) stays
standard-library only.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from lite_aicli.upstreams.layer import Upstreams

__all__ = ["Upstreams"]


def __getattr__(name: str) -> Any:
    if name == "Upstreams":
        from lite_aicli.upstreams.layer import Upstreams

        return Upstreams
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
