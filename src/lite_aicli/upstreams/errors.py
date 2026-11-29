"""Errors that leave the upstream layer (standard library only).

Messages never carry prompt, reply or upstream text. `code` is the protocol's error code a
connector sends for the error (design §4.3); None for one the protocol has no code for.
"""

from __future__ import annotations

from typing import Any

from lite_aicli.common import error_body

__all__ = [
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
    "error_body",
]


class AicliError(Exception):
    """A failure the entrances turn into an OpenAI-shaped error reply."""

    status: int = 500
    type: str = "liteaicli_error"
    code: str | None = None

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message

    def body(self) -> dict[str, Any]:
        return error_body(self.message, self.type)


class BadRequest(AicliError):
    status, type, code = 400, "invalid_request_error", "bad_request"


class ModelNotAllowed(AicliError):
    status, type, code = 400, "liteaicli_model_not_allowed", "model_not_allowed"


class UnsupportedFeature(AicliError):
    status, type, code = 400, "liteaicli_unsupported_feature", "unsupported_feature"


class Busy(AicliError):
    status, type, code = 429, "liteaicli_busy", "busy"


class OverLimit(AicliError):
    status, type, code = 429, "liteaicli_over_limit", "over_limit"


class UsageUnavailable(AicliError):
    """The day's usage could not be counted, so the request is not run."""

    status, type, code = 503, "liteaicli_usage_unavailable", "usage_unavailable"


class UpstreamUnreachable(AicliError):
    status, type, code = 502, "liteaicli_upstream_unreachable", "upstream_unreachable"


class UpstreamLost(AicliError):
    status, type, code = 502, "liteaicli_upstream_lost", "upstream_lost"


class ConfigError(Exception):
    """Bad configuration; `key` is the dotted config key at fault. Never an AicliError."""

    def __init__(self, message: str, key: str | None = None) -> None:
        super().__init__(message)
        self.key = key
