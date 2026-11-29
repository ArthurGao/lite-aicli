"""Errors that leave the upstream layer (standard library only).

Messages never carry prompt, reply or upstream text.
"""

from __future__ import annotations

from typing import Any


def error_body(message: str, type: str) -> dict[str, Any]:
    """The OpenAI-shaped error body every entrance answers with."""
    return {"error": {"message": message, "type": type, "param": None, "code": None}}


class AicliError(Exception):
    """A failure the entrances turn into an OpenAI-shaped error reply."""

    status: int = 500
    type: str = "liteaicli_error"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message

    def body(self) -> dict[str, Any]:
        return error_body(self.message, self.type)


class BadRequest(AicliError):
    status, type = 400, "invalid_request_error"


class ModelNotAllowed(AicliError):
    status, type = 400, "liteaicli_model_not_allowed"


class UnsupportedFeature(AicliError):
    status, type = 400, "liteaicli_unsupported_feature"


class Busy(AicliError):
    status, type = 429, "liteaicli_busy"


class OverLimit(AicliError):
    status, type = 429, "liteaicli_over_limit"


class UsageUnavailable(AicliError):
    """The day's usage could not be counted, so the request is not run."""

    status, type = 503, "liteaicli_usage_unavailable"


class UpstreamUnreachable(AicliError):
    status, type = 502, "liteaicli_upstream_unreachable"


class UpstreamLost(AicliError):
    status, type = 502, "liteaicli_upstream_lost"


class ConfigError(Exception):
    """Bad configuration; `key` is the dotted config key at fault. Never an AicliError."""

    def __init__(self, message: str, key: str | None = None) -> None:
        super().__init__(message)
        self.key = key
