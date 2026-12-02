"""lite-aicli: model calls on the user's own AI subscription through the vendor's official CLI.

`Local` and the error classes load on first use, so `import lite_aicli` imports nothing heavy.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from lite_aicli.local.library import Local, UpstreamError
    from lite_aicli.upstreams.errors import (
        AicliError,
        BadRequest,
        Busy,
        ConfigError,
        ModelNotAllowed,
        OverLimit,
        UnsupportedFeature,
        UpstreamLost,
        UpstreamUnreachable,
        UsageUnavailable,
    )

__version__ = "0.3.0"  # equals pyproject.toml and the installed metadata (a test pins it)

_LOCAL = {"Local", "UpstreamError"}
_ERRORS = {
    "AicliError",
    "BadRequest",
    "Busy",
    "ConfigError",
    "ModelNotAllowed",
    "OverLimit",
    "UnsupportedFeature",
    "UpstreamLost",
    "UpstreamUnreachable",
    "UsageUnavailable",
}
__all__ = [
    "AicliError",
    "BadRequest",
    "Busy",
    "ConfigError",
    "Local",
    "ModelNotAllowed",
    "OverLimit",
    "UnsupportedFeature",
    "UpstreamError",
    "UpstreamLost",
    "UpstreamUnreachable",
    "UsageUnavailable",
]


def __getattr__(name: str) -> Any:
    if name in _LOCAL:
        from lite_aicli.local import library

        return getattr(library, name)
    if name in _ERRORS:
        from lite_aicli.upstreams import errors

        return getattr(errors, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
