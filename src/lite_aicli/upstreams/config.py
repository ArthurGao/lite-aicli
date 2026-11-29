"""Configuration of the user's side (design §5.2): parsing and validation."""

from __future__ import annotations

import ipaddress
import os
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from lite_aicli.upstreams.errors import ConfigError

FEATURES = frozenset({"tools", "structured", "stream"})
_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
_TOP_KEYS = {"upstreams", "limits", "log_bodies", "hub", "token_file"}
_COMMON_KEYS = {"kind", "models", "max_concurrency", "timeout_s"}
_CLI_KEYS = _COMMON_KEYS | {"driver"}
_HTTP_KEYS = _COMMON_KEYS | {"base_url", "features", "api_key_env"}
_LIMIT_KEYS = {"daily_requests", "daily_tokens", "max_reply_bytes"}


@dataclass(frozen=True)
class CliUpstreamConfig:
    name: str
    driver: Literal["claude"]
    models: tuple[str, ...]
    max_concurrency: int = 2
    timeout_s: float = 300.0


@dataclass(frozen=True)
class HttpUpstreamConfig:
    name: str
    base_url: str
    models: tuple[str, ...]
    features: frozenset[str] = frozenset()
    max_concurrency: int = 2
    timeout_s: float = 300.0
    api_key_env: str | None = None


@dataclass(frozen=True)
class Limits:
    daily_requests: int | None = None
    daily_tokens: int | None = None
    max_reply_bytes: int = 4_194_304


@dataclass(frozen=True)
class Config:
    upstreams: tuple[CliUpstreamConfig | HttpUpstreamConfig, ...]
    limits: Limits
    log_bodies: bool = False
    hub: str | None = None
    token_file: str | None = None
    path: Path | None = None


def default_path() -> Path:
    env = os.environ.get("LITEAICLI_CONFIG")
    if env:
        return Path(env)
    return Path.home() / ".config" / "liteaicli" / "config.toml"


def load(path: Path | None = None) -> Config:
    path = path if path is not None else default_path()
    try:
        with path.open("rb") as fh:
            data = tomllib.load(fh)
    except OSError as exc:
        raise ConfigError(f"cannot read configuration file {path}: {exc.strerror}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"configuration file {path} is not valid TOML: {exc}") from exc
    return parse(data, path=path)


def loopback_host(url: str) -> bool:
    try:
        host = urlsplit(url).hostname
    except ValueError:
        return False
    if not host:
        return False
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _unknown(data: Mapping[str, Any], allowed: set[str], prefix: str) -> None:
    for key in data:
        if key not in allowed:
            raise ConfigError(f"unknown key: {prefix}{key}")


def _int_at_least(value: Any, minimum: int, key: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ConfigError(f"{key} must be an integer >= {minimum}")
    return int(value)


def _str(value: Any, key: str) -> str:
    if not isinstance(value, str) or not value:
        raise ConfigError(f"{key} must be a non-empty string")
    return value


def _models(body: Mapping[str, Any], key: str) -> tuple[str, ...]:
    raw = body.get("models")
    if not isinstance(raw, list) or not raw:
        raise ConfigError(f"{key} must be a non-empty list of model names")
    models = tuple(_str(m, key) for m in raw)
    if len(set(models)) != len(models):
        raise ConfigError(f"{key} lists a model twice")
    return models


def _upstream(name: str, body: Any) -> CliUpstreamConfig | HttpUpstreamConfig:
    prefix = f"upstreams.{name}"
    if not _NAME.fullmatch(name):
        raise ConfigError(f"{prefix}: name must match {_NAME.pattern}")
    if not isinstance(body, Mapping):
        raise ConfigError(f"{prefix} must be a table")
    kind = body.get("kind")
    if kind not in ("cli", "http"):
        raise ConfigError(f"{prefix}.kind must be 'cli' or 'http'")
    _unknown(body, _CLI_KEYS if kind == "cli" else _HTTP_KEYS, f"{prefix}.")
    models = _models(body, f"{prefix}.models")
    concurrency = _int_at_least(body.get("max_concurrency", 2), 1, f"{prefix}.max_concurrency")
    timeout = body.get("timeout_s", 300.0)
    if isinstance(timeout, bool) or not isinstance(timeout, int | float) or timeout <= 0:
        raise ConfigError(f"{prefix}.timeout_s must be a number > 0")
    if kind == "cli":
        if body.get("driver") != "claude":
            raise ConfigError(f"{prefix}.driver must be 'claude'")
        return CliUpstreamConfig(
            name=name,
            driver="claude",
            models=models,
            max_concurrency=concurrency,
            timeout_s=float(timeout),
        )
    base_url = body.get("base_url")
    if not isinstance(base_url, str) or urlsplit(base_url).scheme not in ("http", "https"):
        raise ConfigError(f"{prefix}.base_url must be an http or https URL")
    if not loopback_host(base_url):
        raise ConfigError(f"{prefix}.base_url must point to a loopback host")
    raw_features = body.get("features", [])
    if not isinstance(raw_features, list) or not all(isinstance(f, str) for f in raw_features):
        raise ConfigError(f"{prefix}.features must be a list of feature names")
    features = frozenset(raw_features)
    if not features <= FEATURES:
        raise ConfigError(f"{prefix}.features must be a subset of {sorted(FEATURES)}")
    api_key_env = body.get("api_key_env")
    if api_key_env is not None:
        api_key_env = _str(api_key_env, f"{prefix}.api_key_env")
    return HttpUpstreamConfig(
        name=name,
        base_url=base_url,
        models=models,
        features=features,
        max_concurrency=concurrency,
        timeout_s=float(timeout),
        api_key_env=api_key_env,
    )


def _limits(body: Any) -> Limits:
    if not isinstance(body, Mapping):
        raise ConfigError("limits must be a table")
    _unknown(body, _LIMIT_KEYS, "limits.")
    kwargs: dict[str, int] = {}
    for key in ("daily_requests", "daily_tokens"):
        if key in body:
            kwargs[key] = _int_at_least(body[key], 1, f"limits.{key}")
    if "max_reply_bytes" in body:
        kwargs["max_reply_bytes"] = _int_at_least(
            body["max_reply_bytes"], 1024, "limits.max_reply_bytes"
        )
    return Limits(**kwargs)


def parse(data: Mapping[str, Any], *, path: Path | None = None) -> Config:
    _unknown(data, _TOP_KEYS, "")
    raw = data.get("upstreams")
    if not isinstance(raw, Mapping) or not raw:
        raise ConfigError("upstreams: at least one upstream is required")
    upstreams = tuple(_upstream(str(name), body) for name, body in raw.items())
    owner: dict[str, str] = {}
    for up in upstreams:
        for model in up.models:
            if model in owner:
                raise ConfigError(
                    f"upstreams.{up.name}.models: model {model!r} is already listed by "
                    f"upstreams.{owner[model]}"
                )
            owner[model] = up.name
    log_bodies = data.get("log_bodies", False)
    if not isinstance(log_bodies, bool):
        raise ConfigError("log_bodies must be true or false")
    hub = data.get("hub")
    if hub is not None:
        if not isinstance(hub, str):
            raise ConfigError("hub must be a URL string")
        scheme = urlsplit(hub).scheme
        if not (
            urlsplit(hub).hostname
            and (scheme in ("https", "wss") or (scheme in ("http", "ws") and loopback_host(hub)))
        ):
            raise ConfigError("hub must be https or wss unless its host is loopback")
    token_file = data.get("token_file")
    if token_file is not None:
        token_file = _str(token_file, "token_file")
    return Config(
        upstreams=upstreams,
        limits=_limits(data.get("limits", {})),
        log_bodies=log_bodies,
        hub=hub,
        token_file=token_file,
        path=path,
    )
