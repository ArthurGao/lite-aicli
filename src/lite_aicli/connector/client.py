"""The connector's network lifecycle (design §4.1, §4.5, §5.1): dial out, keep alive, reconnect,
stop on revoke or replace.

Needs the `connect` extra (websockets). The pairing token goes only into the upgrade request's
`Authorization` header: it is never logged, never put in an exception message, and no object
here keeps it (websockets' own debug log, which prints the handshake headers, is switched off).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import random
import re
import signal
import stat
import sys
import time
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from websockets.asyncio.client import connect as _ws_connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

from lite_aicli.common import O_NOFOLLOW, open_to_others, race, retrieve
from lite_aicli.connector.session import Session
from lite_aicli.protocol import (
    CLOSE_BAD_TOKEN,
    CLOSE_GOING_AWAY,
    CLOSE_INTERNAL,
    CLOSE_PROTOCOL,
    CLOSE_REPLACED,
    CLOSE_VERSION,
    MAX_FRAME,
    SUBPROTOCOL,
    Frame,
    Ping,
    Pong,
    ProtocolError,
    Welcome,
    decode,
    encode,
)
from lite_aicli.upstreams.base import CLOSE_GRACE_S
from lite_aicli.upstreams.config import Config, ip_is_loopback, loopback_host, url_parts
from lite_aicli.upstreams.connector_state import ConnectorState
from lite_aicli.upstreams.errors import ConfigError

if TYPE_CHECKING:
    from lite_aicli.upstreams.layer import Upstreams

_log = logging.getLogger(__name__)

TOKEN_ENV = "LITEAICLI_TOKEN"
DEFAULT_PING_S = 20  # until the hub's welcome names its own interval (design §4.2)
MAX_PING_S = 60  # the hub may name up to 3600; the connector's own timers never wait that long
STABLE_S = 60.0  # a link up this long since its welcome restarts the backoff at 1 s
OPEN_TIMEOUT_S = 10.0
CLOSE_TIMEOUT_S = 5.0
BACKOFF_FIRST_S = 1.0
BACKOFF_MAX_S = 60.0
JITTER = 0.2
SHUTDOWN_BUDGET_S = CLOSE_GRACE_S + 2.0  # the session's close grace, plus room to finish

_STOPS: dict[int, tuple[int, str]] = {
    CLOSE_BAD_TOKEN: (
        3,
        "the hub refused the pairing token (unknown or revoked): "
        "create a new one on the hub and set it here",
    ),
    CLOSE_VERSION: (
        4,
        "the hub speaks no protocol version this connector knows: upgrade lite-aicli",
    ),
    CLOSE_REPLACED: (
        5,
        "another connector took over this account; "
        "if it was not yours, revoke its token on the hub",
    ),
}
_SCHEMES = {"http": "ws", "https": "wss", "ws": "ws", "wss": "wss"}
_TOKEN = re.compile(r"[\x21-\x7e]{1,4096}")

Sleep = Callable[[float], Awaitable[None]]


class Connection(Protocol):
    """The part of websockets' `ClientConnection` the connector uses."""

    ping_interval: float | None
    ping_timeout: float | None

    @property
    def subprotocol(self) -> str | None: ...

    async def recv(self) -> str | bytes: ...

    async def send(self, message: str) -> None: ...

    async def close(self, code: int = 1000, reason: str = "") -> None: ...


Connect = Callable[..., Awaitable[Connection]]


class _NoRedirect(_ws_connect):
    """websockets' `connect`, refusing redirects: a redirect could lead the connector to a host
    the user did not name (websockets drops the token across origins, but would still serve)."""

    def process_redirect(self, exc: Exception) -> Exception | str:
        return exc


class _QuietLogger(logging.LoggerAdapter[logging.Logger]):
    """websockets' logger with DEBUG switched off: at DEBUG it prints every handshake header."""

    def isEnabledFor(self, level: int) -> bool:
        return level > logging.DEBUG and self.logger.isEnabledFor(level)


def dial_url(hub: str | None) -> str:
    """The WebSocket URL to dial for `hub`: http→ws, https→wss; `ws` only to a loopback host."""
    if hub is None:
        raise ConfigError(
            "hub is required by `liteaicli connect`: set it in the configuration", key="hub"
        )
    parts = url_parts(hub, "hub")
    scheme = _SCHEMES.get(parts.scheme)
    if scheme is None or not parts.hostname or (scheme == "ws" and not loopback_host(hub)):
        raise ConfigError("hub must be https or wss unless its host is loopback", key="hub")
    if scheme == "ws" and not ip_is_loopback(parts.hostname):
        # A name could resolve elsewhere; plain text goes only to a literal loopback address.
        raise ConfigError(
            "hub over ws or http must name a literal loopback address, not localhost: "
            "use 127.0.0.1 or [::1]",
            key="hub",
        )
    return parts._replace(scheme=scheme).geturl()


def read_token(config: Config, environ: Mapping[str, str]) -> str:
    """The pairing token: from `token_file` when configured (mode 600), else `LITEAICLI_TOKEN`."""
    if config.token_file is None:
        token = environ.get(TOKEN_ENV, "").strip()
        if not token:
            raise ConfigError(
                f"no pairing token: set token_file in the configuration or {TOKEN_ENV}",
                key="token_file",
            )
        return token
    path = Path(config.token_file).expanduser()
    try:
        fd = os.open(path, os.O_RDONLY | O_NOFOLLOW)
    except OSError as exc:
        raise ConfigError(
            f"cannot read token_file {path}: {exc.strerror or type(exc).__name__}", key="token_file"
        ) from None
    try:
        mode = stat.S_IMODE(os.fstat(fd).st_mode)
        if open_to_others(mode):  # (S_IMODE again inside: harmless, and the message needs it)
            raise ConfigError(
                f"token_file {path} must have mode 600 (it has {mode:o})", key="token_file"
            )
        raw = os.read(fd, 8192)
    finally:
        os.close(fd)
    token = raw.decode("utf-8", "replace").strip()
    if not token:
        raise ConfigError(f"token_file {path} is empty", key="token_file")
    return token


def _check_token(token: str) -> None:
    if _TOKEN.fullmatch(token) is None:
        raise ConfigError(
            "the pairing token must be 1 to 4096 visible ASCII characters", key="token_file"
        )


async def _no_send(frame: Frame) -> None:
    pass


def _check_hello(upstreams: Upstreams) -> None:
    """Encode the hello once before any dial: what the hub would refuse is the user's to fix."""
    try:
        encode(Session(upstreams, _no_send).hello())
    except ProtocolError as exc:
        raise ConfigError(
            f"the upstreams cannot be announced to the hub: {exc}", key="upstreams"
        ) from None


def _backoff(attempt: int, rng: random.Random) -> float:
    base = min(BACKOFF_MAX_S, BACKOFF_FIRST_S * 2.0**attempt)
    return base * (1 + rng.uniform(-JITTER, JITTER))


def _why_not_connected(exc: Exception) -> str:
    """A dial failure by type (and HTTP status): never its message, which may echo the request."""
    if isinstance(exc, InvalidStatus):
        return f"InvalidStatus, HTTP {exc.response.status_code}"
    return type(exc).__name__


class _Timeout(Exception):
    pass


class _Down(Exception):
    """The link is closing: nothing more is sent on it."""


async def _within[T](aw: Awaitable[T], seconds: float, sleep: Sleep) -> T:
    """`aw`'s result, or `_Timeout` once `sleep(seconds)` returns first (the clock is injected)."""
    done = await race(aw, sleep(seconds))
    if done is None:
        raise _Timeout
    return done.result()


class _Link:
    """One connection to the hub: handshake, reader, keepalive, guarded sends, shutdown."""

    def __init__(
        self,
        ws: Connection,
        *,
        upstreams: Upstreams,
        sleep: Sleep,
        clock: Callable[[], float],
        on_status: Callable[[str], None],
        on_welcome: Callable[[str], None],
    ) -> None:
        self._ws = ws
        self._on_welcome = on_welcome
        self._sleep = sleep
        self._clock = clock
        self._on_status = on_status
        self._ping_s = DEFAULT_PING_S
        self._last_rx = clock()
        self._session = Session(upstreams, self._send, close_grace_s=CLOSE_GRACE_S)
        self._down = asyncio.Event()
        self.hub_code: int | None = None  # the close code the hub sent, when it closed first
        self.why = ""
        self.welcomed_at: float | None = None
        self.down_at: float | None = None
        self._closer: asyncio.Task[None] | None = None
        self._tasks: list[asyncio.Task[Any]] = []

    # -- ending the link (the first reason wins) --

    def _lost(self, exc: ConnectionClosed) -> None:
        if self._down.is_set():
            return
        if exc.sent is not None and exc.rcvd_then_sent is not True:
            # websockets closed it first (too big, ping timeout)
            reason = f": {exc.sent.reason}" if exc.sent.reason else ""
            self.why = f"the connector closed the connection, code {exc.sent.code}{reason}"
        elif exc.rcvd is not None:
            self.hub_code = exc.rcvd.code
            self.why = f"closed by the hub, code {exc.rcvd.code}"
        else:
            self.why = "the connection broke"
        self._went_down()

    def _went_down(self) -> None:
        self.down_at = self._clock()
        self._down.set()

    @property
    def stable(self) -> bool:
        """Whether the link stayed up `STABLE_S` from its welcome."""
        if self.welcomed_at is None:
            return False
        end = self.down_at if self.down_at is not None else self._clock()
        return end - self.welcomed_at >= STABLE_S

    def _kill(self, code: int, why: str) -> None:
        if not self._down.is_set():
            self.why = why
            self._went_down()
            self._closer = asyncio.create_task(self._ws.close(code, why))
            self._closer.add_done_callback(retrieve)

    # -- sending --

    async def _send(self, frame: Frame) -> None:
        if self._down.is_set():
            raise _Down
        text = encode(frame)
        deadline = 3 * self._ping_s
        try:
            await _within(self._ws.send(text), deadline, self._sleep)
        except _Timeout:
            self._kill(CLOSE_INTERNAL, f"a send to the hub took over {deadline} s")
            raise _Down from None
        except ConnectionClosed as exc:
            self._lost(exc)
            raise

    # -- running --

    async def run(self, stop: asyncio.Event) -> None:
        """Serve until the link goes down or `stop` is set; then `shutdown` must run."""
        if self._ws.subprotocol != SUBPROTOCOL:
            await self._unselected()
            return
        talk = asyncio.create_task(self._talk())
        down = asyncio.create_task(self._down.wait())
        stopping = asyncio.create_task(stop.wait())
        self._tasks += [talk, down, stopping]
        await asyncio.wait({talk, down, stopping}, return_when=asyncio.FIRST_COMPLETED)
        if stopping.done():
            self._kill(CLOSE_GOING_AWAY, "the connector is stopping")
        failure = talk.exception() if talk.done() and not talk.cancelled() else None
        if failure is not None:  # a bug: the caller's shutdown runs, then it surfaces
            self._kill(CLOSE_INTERNAL, "the connector failed")
            raise failure

    async def _unselected(self) -> None:
        """A hub that knows none of our versions accepts without a subprotocol and closes 4426 at
        once (design §4.1). Close 4400, then read the close frame the hub sent: a 4426 that
        crossed ours (or came first) reaches the caller as the hub's code; an echo of our 4400,
        or none within the close timeout, leaves a protocol failure that reconnects."""
        self._kill(CLOSE_PROTOCOL, f"the hub did not select the {SUBPROTOCOL} subprotocol")
        assert self._closer is not None
        # Real time, as in `shutdown`: websockets bounds the close by its own close_timeout.
        try:
            await asyncio.wait_for(asyncio.shield(self._closer), CLOSE_TIMEOUT_S + 1)
            await asyncio.wait_for(self._ws.recv(), CLOSE_TIMEOUT_S)
        except ConnectionClosed as exc:
            if exc.rcvd is not None and exc.rcvd.code != CLOSE_PROTOCOL:
                self.hub_code = exc.rcvd.code
        except TimeoutError:
            pass

    async def _talk(self) -> None:
        try:
            await self._send(self._session.hello())
            if not await self._welcome():
                return
            keepalive = asyncio.create_task(self._keepalive())
            self._tasks.append(keepalive)
            await self._read()
        except ConnectionClosed as exc:
            self._lost(exc)
        except _Down:
            pass

    async def _welcome(self) -> bool:
        deadline = 3 * DEFAULT_PING_S
        try:
            raw = await _within(self._ws.recv(), deadline, self._sleep)
        except _Timeout:
            self._kill(CLOSE_INTERNAL, f"no welcome from the hub within {deadline} s")
            return False
        try:
            frame = decode(raw) if isinstance(raw, str) else None
        except ProtocolError:
            frame = None
        if not isinstance(frame, Welcome):
            self._kill(CLOSE_PROTOCOL, "the hub's first frame was not welcome")
            return False
        self._ping_s = min(frame.ping_s, MAX_PING_S)
        self._last_rx = self.welcomed_at = self._clock()
        # websockets' own keepalive reads these on each round.
        self._ws.ping_interval = self._ping_s
        self._ws.ping_timeout = 2 * self._ping_s
        self._on_status(f"connected to the hub as account {frame.account}")
        self._on_welcome(frame.account)
        return True

    async def _read(self) -> None:
        """Ping and Cancel are handled at once; only a request may wait at the session's cap."""
        # One message at a time, held only while `_take` runs: a request waiting at the cap
        # does not keep the previous frame's text alive.
        while await self._take(await self._ws.recv()):
            pass

    async def _take(self, raw: str | bytes) -> bool:
        """Handle one message from the hub; False once reading must stop."""
        self._last_rx = self._clock()
        try:
            if not isinstance(raw, str):
                raise ProtocolError("frame must be text")
            frame = decode(raw)
        except ProtocolError as exc:
            if exc.frame_id is None:
                _log.info("the hub sent a frame that broke the protocol")
                self._kill(CLOSE_PROTOCOL, "the hub sent a frame that broke the protocol")
                return False
            _log.info("the hub sent a frame that broke the protocol (request %s)", exc.frame_id)
            await self._session.reject(exc.frame_id)
            return True
        del raw
        if isinstance(frame, Ping):
            await self._send(Pong())
        elif not isinstance(frame, Pong):
            await self._session.handle(frame)
        return True

    async def _keepalive(self) -> None:
        while True:
            await self._sleep(self._ping_s)
            idle = 3 * self._ping_s
            if self._clock() - self._last_rx >= idle:
                self._kill(CLOSE_INTERNAL, f"no frame read from the hub for {idle} s")
                return
            try:
                await self._send(Ping())
            except (_Down, ConnectionClosed):
                return

    async def shutdown(self) -> None:
        """Close the socket, stop the reader, then close every request (bounded)."""
        self._kill(CLOSE_GOING_AWAY, "the connector is stopping")
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        # Real time, not the injected clock: this bounds the shutdown itself.
        try:
            await asyncio.wait_for(self._session.aclose(), SHUTDOWN_BUDGET_S)
        except TimeoutError:
            _log.warning(
                "closing the requests took over %s s; they were abandoned", SHUTDOWN_BUDGET_S
            )
        if self._closer is not None:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(asyncio.shield(self._closer), CLOSE_TIMEOUT_S + 1)


def _dial(url: str, **options: Any) -> Awaitable[Connection]:
    return _NoRedirect(url, **options)


async def run_connector(
    config: Config,
    *,
    token: str,
    upstreams: Upstreams,
    on_status: Callable[[str], None],
    sleep: Sleep = asyncio.sleep,
    connect: Connect = _dial,
    clock: Callable[[], float] = time.monotonic,
    rng: random.Random | None = None,
    stop: asyncio.Event | None = None,
    state: ConnectorState | None = None,
) -> int:
    """Dial the hub and serve it until `stop` is set (0) or the hub closes with a stop code
    (3 token refused, 4 version, 5 replaced). Any other drop reconnects with backoff. `state`,
    when given, records each transition for `liteaicli status`."""
    url = dial_url(config.hub)
    _check_token(token)
    _check_hello(upstreams)
    rng = rng if rng is not None else random.Random()
    stop = stop if stop is not None else asyncio.Event()
    options: dict[str, Any] = {
        "additional_headers": {"Authorization": f"Bearer {token}"},
        "subprotocols": [SUBPROTOCOL],
        "ping_interval": DEFAULT_PING_S,
        "ping_timeout": 2 * DEFAULT_PING_S,
        "max_size": MAX_FRAME,
        "open_timeout": OPEN_TIMEOUT_S,
        "close_timeout": CLOSE_TIMEOUT_S,
        "logger": _QuietLogger(logging.getLogger("websockets.client")),
        # Never an environment or system proxy (websockets reads both by default), as the http
        # upstream never trusts the environment; proxy support would need its own config key.
        "proxy": None,
    }
    del token
    record = state.set if state is not None else _no_record
    record("reconnecting")
    try:
        return await _serve(
            url, options, upstreams, on_status, sleep, connect, clock, rng, stop, record
        )
    finally:
        record("stopped")


def _no_record(state: str, account: str | None = None) -> None:
    pass


async def _serve(
    url: str,
    options: dict[str, Any],
    upstreams: Upstreams,
    on_status: Callable[[str], None],
    sleep: Sleep,
    connect: Connect,
    clock: Callable[[], float],
    rng: random.Random,
    stop: asyncio.Event,
    record: Callable[..., None],
) -> int:
    attempt = 0
    while not stop.is_set():
        on_status(f"connecting to {url}")
        try:
            ws = await _until_stopped(connect(url, **options), stop)
        except _Stopped:
            break
        except Exception as exc:
            delay = _backoff(attempt, rng)
            attempt += 1
            on_status(f"could not connect ({_why_not_connected(exc)}); retrying in {delay:.1f} s")
        else:
            link = _Link(
                ws,
                upstreams=upstreams,
                sleep=sleep,
                clock=clock,
                on_status=on_status,
                on_welcome=lambda account: record("connected", account),
            )
            try:
                await link.run(stop)
            finally:
                await link.shutdown()
                record("reconnecting")
            if stop.is_set():
                break
            if link.hub_code in _STOPS:
                exit_code, message = _STOPS[link.hub_code]
                on_status(message)
                return exit_code
            if link.stable:
                attempt = 0
            delay = _backoff(attempt, rng)
            attempt += 1
            on_status(f"connection lost ({link.why}); reconnecting in {delay:.1f} s")
        if stop.is_set():
            break
        try:
            await _until_stopped(sleep(delay), stop)
        except _Stopped:
            break
    on_status("stopped")
    return 0


class _Stopped(Exception):
    pass


async def _until_stopped[T](aw: Awaitable[T], stop: asyncio.Event) -> T:
    done = await race(aw, stop.wait())
    if done is None:
        raise _Stopped
    return done.result()


def _exit_now(code: int) -> None:
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(Exception):
            stream.flush()
    os._exit(code)


async def run_until_signalled(
    config: Config,
    *,
    token: str,
    upstreams: Upstreams,
    on_status: Callable[[str], None],
    force_exit: Callable[[int], None] = _exit_now,
    state_dir: Path | None = None,
) -> int:
    """`run_connector` until SIGINT or SIGTERM, which stop it cleanly (exit code 0). A second
    signal during the shutdown exits the process at once with 128 + its number. With
    `state_dir`, each transition is recorded in its `connector.json`."""
    state = ConnectorState(state_dir, dial_url(config.hub)) if state_dir is not None else None
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    signals = (signal.SIGINT, signal.SIGTERM)

    def on_signal(sig: signal.Signals) -> None:
        if not stop.is_set():
            on_status("stopping; signal again to exit at once")
            stop.set()
            return
        on_status("a second signal cut the shutdown short; exiting now")
        force_exit(128 + sig)

    for sig in signals:
        loop.add_signal_handler(sig, on_signal, sig)
    try:
        return await run_connector(
            config, token=token, upstreams=upstreams, on_status=on_status, stop=stop, state=state
        )
    finally:
        for sig in signals:
            loop.remove_signal_handler(sig)
        await upstreams.aclose()
