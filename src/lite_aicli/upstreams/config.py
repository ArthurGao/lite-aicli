"""Configuration of the user's side (design §5.2): parsing and validation."""

from __future__ import annotations

import ipaddress
import math
import os
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, get_args
from urllib.parse import SplitResult, urlsplit

from lite_aicli.protocol import MAX_CONCURRENCY, MAX_LABEL, MAX_MODELS, MAX_UPSTREAMS, label_ok
from lite_aicli.upstreams.errors import ConfigError

FEATURES = frozenset({"tools", "structured", "stream"})
_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
_TOP_KEYS = {"upstreams", "limits", "log_bodies", "hub", "token_file"}
_COMMON_KEYS = {"kind", "models", "max_concurrency", "timeout_s"}
_CLI_KEYS = _COMMON_KEYS | {"driver"}
CliDriver = Literal["claude", "codex", "gemini"]
CLI_DRIVERS: tuple[CliDriver, ...] = get_args(CliDriver)
_HTTP_KEYS = _COMMON_KEYS | {"base_url", "features", "api_key_env"}
_LIMIT_KEYS = {"daily_requests", "daily_tokens", "max_reply_bytes"}


@dataclass(frozen=True)
class CliUpstreamConfig:
    name: str
    driver: CliDriver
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
        raise ConfigError(
            f"cannot read configuration file {path}: {exc.strerror or type(exc).__name__}"
        ) from exc
    except UnicodeDecodeError as exc:
        raise ConfigError(f"configuration file {path} is not valid UTF-8") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"configuration file {path} is not valid TOML: {exc}") from exc
    return parse(data, path=path)


def _fail(key: str, problem: str) -> ConfigError:
    return ConfigError(f"{key} {problem}", key=key)


def url_parts(value: str, key: str) -> SplitResult:
    """Split a URL; a malformed one (bad IPv6, bad port) or one with userinfo is a ConfigError."""
    try:
        parts = urlsplit(value)
        parts.port  # noqa: B018 - reading it validates the port
    except ValueError as exc:
        raise _fail(key, "is not a valid URL") from exc
    if "@" in parts.netloc:
        raise _fail(key, "must not carry user information")
    return parts


def ip_is_loopback(text: str) -> bool:
    """Whether `text` is a loopback IP address (an IPv6 zone is ignored; an IPv4-mapped address is
    judged by its IPv4 part). Anything that is not an IP address is False."""
    try:
        ip = ipaddress.ip_address(text.split("%", 1)[0])
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.is_loopback


def _loopback(parts: SplitResult) -> bool:
    host = parts.hostname
    if not host:
        return False
    return host == "localhost" or ip_is_loopback(host)


def loopback_host(url: str) -> bool:
    try:
        return _loopback(url_parts(url, "url"))
    except ConfigError:
        return False


def _unknown(data: Mapping[str, Any], allowed: set[str], prefix: str) -> None:
    for key in data:
        if key not in allowed:
            raise _fail(f"{prefix}{key}", "is not a known key")


def _int_at_least(value: Any, minimum: int, key: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise _fail(key, f"must be an integer >= {minimum}")
    return int(value)


def _str(value: Any, key: str) -> str:
    if not isinstance(value, str) or not value:
        raise _fail(key, "must be a non-empty string")
    return value


def _timeout(value: Any, key: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise _fail(key, "must be a number > 0")
    try:
        number = float(value)
    except OverflowError as exc:
        raise _fail(key, "is too large") from exc
    if not math.isfinite(number) or number <= 0:
        raise _fail(key, "must be a finite number > 0")
    return number


def _models(body: Mapping[str, Any], key: str) -> tuple[str, ...]:
    raw = body.get("models")
    if not isinstance(raw, list) or not raw:
        raise _fail(key, "must be a non-empty list of model names")
    models = tuple(_str(m, key) for m in raw)
    if len(set(models)) != len(models):
        raise _fail(key, "lists a model twice")
    # hello's limits (design §4.2): `connect` must be able to announce every upstream
    if len(models) > MAX_MODELS:
        raise _fail(key, f"lists {len(models)} models; at most {MAX_MODELS} are allowed")
    if not all(label_ok(m) for m in models):
        raise _fail(
            key, f"has a model name that is not 1-{MAX_LABEL} characters without control characters"
        )
    return models


def _upstream(name: str, body: Any) -> CliUpstreamConfig | HttpUpstreamConfig:
    prefix = f"upstreams.{name}"
    if not _NAME.fullmatch(name):
        raise _fail(prefix, f"is not a valid name (must match {_NAME.pattern})")
    if not isinstance(body, Mapping):
        raise _fail(prefix, "must be a table")
    kind = body.get("kind")
    if kind not in ("cli", "http"):
        raise _fail(f"{prefix}.kind", "must be 'cli' or 'http'")
    _unknown(body, _CLI_KEYS if kind == "cli" else _HTTP_KEYS, f"{prefix}.")
    models = _models(body, f"{prefix}.models")
    concurrency = _int_at_least(body.get("max_concurrency", 2), 1, f"{prefix}.max_concurrency")
    if concurrency > MAX_CONCURRENCY:
        raise _fail(f"{prefix}.max_concurrency", f"must be an integer in 1..{MAX_CONCURRENCY}")
    timeout = _timeout(body.get("timeout_s", 300.0), f"{prefix}.timeout_s")
    if kind == "cli":
        driver = body.get("driver")
        if driver not in CLI_DRIVERS:
            names = ", ".join(f"'{d}'" for d in CLI_DRIVERS)
            raise _fail(f"{prefix}.driver", f"must be one of {names}")
        return CliUpstreamConfig(
            name=name,
            driver=driver,
            models=models,
            max_concurrency=concurrency,
            timeout_s=timeout,
        )
    base_url = body.get("base_url")
    if not isinstance(base_url, str):
        raise _fail(f"{prefix}.base_url", "must be an http or https URL")
    parts = url_parts(base_url, f"{prefix}.base_url")
    if parts.scheme not in ("http", "https"):
        raise _fail(f"{prefix}.base_url", "must be an http or https URL")
    if not _loopback(parts):
        raise _fail(f"{prefix}.base_url", "must point to a loopback host")
    if parts.query or parts.fragment or "?" in base_url or "#" in base_url:
        raise _fail(f"{prefix}.base_url", "must not carry a query or a fragment")
    if parts.path.rstrip("/").lower().endswith("/v1"):
        raise _fail(
            f"{prefix}.base_url", "must not end in /v1 (base_url is the server root; /v1 is added)"
        )
    raw_features = body.get("features", [])
    if not isinstance(raw_features, list) or not all(isinstance(f, str) for f in raw_features):
        raise _fail(f"{prefix}.features", "must be a list of feature names")
    features = frozenset(raw_features)
    if not features <= FEATURES:
        raise _fail(f"{prefix}.features", f"must be a subset of {sorted(FEATURES)}")
    api_key_env = body.get("api_key_env")
    if api_key_env is not None:
        api_key_env = _str(api_key_env, f"{prefix}.api_key_env")
    return HttpUpstreamConfig(
        name=name,
        base_url=base_url,
        models=models,
        features=features,
        max_concurrency=concurrency,
        timeout_s=timeout,
        api_key_env=api_key_env,
    )


def _limits(body: Any) -> Limits:
    if not isinstance(body, Mapping):
        raise _fail("limits", "must be a table")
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
        raise _fail("upstreams", "needs at least one upstream")
    if len(raw) > MAX_UPSTREAMS:
        raise _fail("upstreams", f"lists {len(raw)} upstreams; at most {MAX_UPSTREAMS} are allowed")
    upstreams = tuple(_upstream(str(name), body) for name, body in raw.items())
    owner: dict[str, str] = {}
    for up in upstreams:
        for model in up.models:
            if model in owner:
                raise _fail(
                    f"upstreams.{up.name}.models",
                    f"lists model {model!r}, already listed by upstreams.{owner[model]}",
                )
            owner[model] = up.name
    log_bodies = data.get("log_bodies", False)
    if not isinstance(log_bodies, bool):
        raise _fail("log_bodies", "must be true or false")
    hub = data.get("hub")
    if hub is not None:
        if not isinstance(hub, str):
            raise _fail("hub", "must be a URL string")
        parts = url_parts(hub, "hub")
        secure = parts.scheme in ("https", "wss")
        local = parts.scheme in ("http", "ws") and _loopback(parts)
        if not parts.hostname or not (secure or local):
            raise _fail("hub", "must be https or wss unless its host is loopback")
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
