"""The `http` upstream (design §5.3): an OpenAI-compatible server on this computer."""

from __future__ import annotations

import asyncio
import http.cookiejar
import json
import os
import socket
from collections.abc import AsyncIterator, Mapping
from typing import Any

import httpx

from lite_aicli.drivers.wire import compact_json
from lite_aicli.upstreams.base import UpstreamReply, reply_header_allowed
from lite_aicli.upstreams.config import HttpUpstreamConfig, ip_is_loopback, url_parts
from lite_aicli.upstreams.errors import UpstreamLost, UpstreamUnreachable, error_body

_PATH = "/v1/chat/completions"
_PROBE_LIMIT = 1_048_576


def _model_ids(name: str, body: bytes) -> list[str]:
    try:
        ids = [item["id"] for item in json.loads(body)["data"]]
    except (ValueError, KeyError, TypeError, RecursionError):
        ids = None
    if ids is None or not all(isinstance(i, str) for i in ids):
        raise UpstreamUnreachable(f"upstream {name!r} answered something that is not a model list")
    return ids


async def _one(chunk: bytes) -> AsyncIterator[bytes]:
    yield chunk


def _error_reply(message: str) -> UpstreamReply:
    body = error_body(message, "liteaicli_upstream_error")
    return UpstreamReply(
        502, {"content-type": "application/json"}, _one(compact_json(body).encode())
    )


class _NoCookies(http.cookiejar.CookieJar):
    """A jar that keeps nothing: one upstream serves every caller, so no reply may plant state."""

    def set_cookie(self, cookie: http.cookiejar.Cookie) -> None:
        return None

    def extract_cookies(self, response: Any, request: Any) -> None:
        return None


def _valid_key(key: str) -> bool:
    return key.isascii() and key.isprintable()


class HttpUpstream:
    """Sends the caller's bytes to the configured loopback server and streams the answer back."""

    def __init__(
        self, config: HttpUpstreamConfig, *, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        self.name = config.name
        self.models = config.models
        self.features = config.features
        self.max_concurrency = config.max_concurrency
        self.trust_reported_usage = False  # some local servers report 0 when they do not count
        self._config = config
        parts = url_parts(config.base_url, "base_url")
        self._scheme = parts.scheme
        self._host = parts.hostname or ""
        self._port = parts.port or (443 if parts.scheme == "https" else 80)
        self._host_header = parts.netloc  # as configured, without userinfo (config forbids it)
        self._path = parts.path.rstrip("/") + _PATH
        timeout = config.timeout_s
        # The wait for the status is bounded in `open`; a stream may stay silent between chunks.
        self._client = httpx.AsyncClient(
            transport=transport,
            follow_redirects=False,
            trust_env=False,
            cookies=_NoCookies(),
            timeout=httpx.Timeout(connect=timeout, read=None, write=timeout, pool=timeout),
        )
        self._client.headers.clear()  # nothing but what `open` sets goes out

    async def _resolve(self) -> str:
        """Resolve the host now; every address must be loopback. Returns the one to connect to."""
        try:
            infos = await asyncio.get_running_loop().getaddrinfo(
                self._host, self._port, type=socket.SOCK_STREAM
            )
        except OSError as exc:
            raise UpstreamUnreachable(
                f"upstream {self.name!r} unreachable (host not resolvable: {type(exc).__name__})"
            ) from exc
        addresses = [str(info[4][0]) for info in infos]
        if not addresses or not all(ip_is_loopback(a) for a in addresses):
            raise UpstreamUnreachable(
                f"upstream {self.name!r} refused: its host does not resolve to loopback only"
            )
        v4 = [a for a in addresses if ":" not in a]
        return (v4 or addresses)[0]

    def _headers(self, parsed: Mapping[str, Any]) -> dict[str, str]:
        streaming = parsed.get("stream") is True
        headers = {
            "Host": self._host_header,
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if streaming else "application/json",
            # The reply is passed on raw and `content-encoding` is not forwarded: ask for no coding.
            "Accept-Encoding": "identity",
        }
        env = self._config.api_key_env
        if env is not None:
            key = os.environ.get(env)
            if not key:
                raise UpstreamUnreachable(
                    f"upstream {self.name!r} needs the environment variable {env}, which is not set"
                )
            if not _valid_key(key):
                raise UpstreamUnreachable(
                    f"upstream {self.name!r} refused: {env} holds an invalid value"
                )
            headers["Authorization"] = f"Bearer {key}"
        return headers

    def _unreachable(self, exc: BaseException) -> UpstreamUnreachable:
        # the message names the type only: the exception's text may echo header values
        return UpstreamUnreachable(f"upstream {self.name!r} unreachable ({type(exc).__name__})")

    async def _send(
        self,
        method: str,
        path: str,
        headers: dict[str, str],
        content: bytes | None,
        timeout_s: float,
    ) -> httpx.Response:
        """Resolve (loopback only), connect to the address and send; the response once its status
        arrived, within `timeout_s`. Every failure is an `UpstreamUnreachable`."""
        # A literal address cannot match a certificate issued to a name: for https the original
        # host name is passed as the TLS server name (httpcore's `sni_hostname` extension, which
        # httpcore 1.0.9 uses as `server_hostname` for the handshake and the name check).
        extensions: dict[str, Any] = {}
        if self._scheme == "https":
            extensions["sni_hostname"] = self._host
        try:
            async with asyncio.timeout(timeout_s):
                address = await self._resolve()
                literal = f"[{address}]" if ":" in address else address
                url = f"{self._scheme}://{literal}:{self._port}{path}"
                request = self._client.build_request(
                    method, url, headers=headers, content=content, extensions=extensions
                )
                return await self._client.send(request, stream=True)
        except UpstreamUnreachable:
            raise
        except Exception as exc:
            raise self._unreachable(exc) from None

    async def open(self, body: bytes, parsed: Mapping[str, Any]) -> UpstreamReply:
        headers = self._headers(parsed)
        response = await self._send("POST", self._path, headers, body, self._config.timeout_s)
        coding = response.headers.get("content-encoding")
        if coding is not None and coding.strip().lower() != "identity":
            # `Accept-Encoding: identity` was asked for; a coded body would reach the caller
            # without its `content-encoding` header, so it is never passed on.
            await response.aclose()
            return _error_reply(
                f"upstream {self.name!r} answered with a content coding; only identity is accepted"
            )
        return UpstreamReply(
            status=response.status_code,
            headers={k.lower(): v for k, v in response.headers.items() if reply_header_allowed(k)},
            chunks=self._chunks(response),
            _close=response.aclose,
        )

    async def probe_models(self, timeout_s: float) -> list[str]:
        """`GET {base_url}/v1/models` under the same loopback rules as `open`; the model ids.

        The reply is read to at most 1 MiB, all within `timeout_s`. Every failure is an
        `UpstreamUnreachable` whose message carries no upstream text.
        """
        headers = self._headers({})
        headers["Accept"] = "application/json"
        path = self._path[: -len(_PATH)] + "/v1/models"
        deadline = asyncio.get_running_loop().time() + timeout_s
        response = await self._send("GET", path, headers, None, timeout_s)
        body = bytearray()
        try:
            try:
                async with asyncio.timeout_at(deadline):
                    if response.status_code != 200:
                        raise UpstreamUnreachable(
                            f"upstream {self.name!r} answered status {response.status_code}"
                        )
                    async for chunk in response.aiter_raw():
                        body += chunk
                        if len(body) > _PROBE_LIMIT:
                            raise UpstreamUnreachable(
                                f"upstream {self.name!r} answered more than 1 MiB"
                            )
            finally:
                await response.aclose()
        except UpstreamUnreachable:
            raise
        except Exception as exc:
            raise self._unreachable(exc) from None
        return _model_ids(self.name, bytes(body))

    async def _chunks(self, response: httpx.Response) -> AsyncIterator[bytes]:
        try:
            async for chunk in response.aiter_raw():
                if chunk:
                    yield chunk
        except (httpx.HTTPError, httpx.StreamError, OSError) as exc:
            await response.aclose()
            raise UpstreamLost(
                f"upstream {self.name!r} lost mid-reply ({type(exc).__name__})"
            ) from exc
        else:
            await response.aclose()

    async def aclose(self) -> None:
        await self._client.aclose()
