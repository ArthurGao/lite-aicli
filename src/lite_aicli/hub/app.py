"""`Hub` (design §6.1): the connect endpoint and the facade as one ASGI app, and `run` for
`liteaicli hub serve`.

```python
hub = Hub(tokens=FileTokenStore(path), facade_key=os.environ["LITEAICLI_FACADE_KEY"])
app.mount("/aicli", hub.asgi())          # /aicli/connect, /aicli/a/{account}/v1/…
```
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, MutableMapping, Sequence
from pathlib import Path
from typing import Any

from starlette.applications import Starlette
from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from lite_aicli.hub.connect import connect_route
from lite_aicli.hub.facade import DEFAULT_HEAD_TIMEOUT_S, Facade, error_body
from lite_aicli.hub.registry import DEFAULT_PING_S, Registry
from lite_aicli.hub.tokens import FileTokenStore, TokenStore
from lite_aicli.protocol import MAX_FRAME

ASGIApp = Callable[
    [
        MutableMapping[str, Any],
        Callable[[], Awaitable[MutableMapping[str, Any]]],
        Callable[[MutableMapping[str, Any]], Awaitable[None]],
    ],
    Awaitable[None],
]

DEFAULT_PORT = 8760
LOOPBACK_HOSTS = ("127.0.0.1", "::1")  # literals only: a name may resolve anywhere
MIN_FACADE_KEY = 32  # characters `hub serve` asks of LITEAICLI_FACADE_KEY


class Hub:
    """Pairs connectors by token and gives the host an OpenAI-compatible facade per account."""

    def __init__(
        self,
        tokens: TokenStore,
        facade_key: str,
        *,
        facade_peers: Sequence[str] = (),
        ping_s: int = DEFAULT_PING_S,
        head_timeout_s: float = DEFAULT_HEAD_TIMEOUT_S,
    ) -> None:
        if isinstance(ping_s, bool) or not isinstance(ping_s, int) or not 1 <= ping_s <= 3600:
            raise ValueError("ping_s must be 1 to 3600")
        self.registry = Registry()
        self._tokens = tokens
        self._ping_s = ping_s
        self._facade = Facade(
            self.registry,
            facade_key,
            facade_peers=facade_peers,
            head_timeout_s=head_timeout_s,
        )

    def asgi(self) -> ASGIApp:
        """`/connect` (WebSocket), `POST /a/{account}/v1/chat/completions` and
        `GET /a/{account}/v1/models`; any other path or method is an OpenAI-shaped 404 / 405."""
        app = Starlette(
            routes=[
                connect_route(self.registry, self._tokens, ping_s=self._ping_s),
                Route(
                    "/a/{account}/v1/chat/completions",
                    _AsgiEndpoint(self._facade.chat),
                    methods=["POST"],
                ),
                Route(
                    "/a/{account}/v1/models", _AsgiEndpoint(self._facade.models), methods=["GET"]
                ),
            ],
            exception_handlers={404: _http_error, 405: _http_error},
        )
        app.router.redirect_slashes = False
        return app


class _AsgiEndpoint:
    """A bound method as a plain ASGI app: Starlette's `Route` treats a function or a method as a
    request handler, any other callable as an ASGI app (verified in 1.10.0)."""

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(
        self,
        scope: MutableMapping[str, Any],
        receive: Callable[[], Awaitable[MutableMapping[str, Any]]],
        send: Callable[[MutableMapping[str, Any]], Awaitable[None]],
    ) -> None:
        await self._app(scope, receive, send)


async def _http_error(request: Request, exc: Exception) -> Response:
    assert isinstance(exc, HTTPException)
    message = {404: "not found", 405: "method not allowed"}.get(exc.status_code, "refused")
    return JSONResponse(error_body(message, "invalid_request_error"), status_code=exc.status_code)


def check_serve(host: str, port: int, facade_key: str | None) -> str:
    """The facade key once `hub serve`'s inputs are acceptable; ValueError (no secret in it)
    otherwise: a host other than 127.0.0.1 or ::1, a port outside 1..65535, a missing key or one
    shorter than `MIN_FACADE_KEY` characters."""
    if host not in LOOPBACK_HOSTS:
        raise ValueError(f"hub serve binds loopback only ({', '.join(LOOPBACK_HOSTS)})")
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise ValueError("the port must be in 1..65535")
    if not facade_key:
        raise ValueError("LITEAICLI_FACADE_KEY is not set: hub serve needs a facade key")
    if len(facade_key) < MIN_FACADE_KEY:
        raise ValueError(
            f"LITEAICLI_FACADE_KEY is shorter than {MIN_FACADE_KEY} characters: use a longer one"
        )
    return facade_key


def run(
    tokens_path: Path,
    *,
    facade_key: str | None,
    host: str = "127.0.0.1",
    port: int = DEFAULT_PORT,
) -> None:
    """Serve the hub alone on loopback until stopped (see `check_serve` for what is refused)."""
    key = check_serve(host, port, facade_key)
    import uvicorn

    hub = Hub(FileTokenStore(tokens_path), key)
    del key
    config = uvicorn.Config(
        hub.asgi(),
        host=host,
        port=port,
        proxy_headers=False,
        forwarded_allow_ips=[],
        server_header=False,
        ws_max_size=MAX_FRAME,
        # uvicorn's default logging: startup lines and one access line per request
        # (method, path, status); never a header value or a body.
    )
    asyncio.run(uvicorn.Server(config).serve())


__all__ = ["DEFAULT_PORT", "Hub", "check_serve", "run"]
