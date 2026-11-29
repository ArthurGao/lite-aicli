"""Frame types of the protocol (design §4); plain frozen dataclasses."""

from __future__ import annotations

from dataclasses import dataclass

Headers = tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class UpstreamInfo:
    name: str
    kind: str
    models: tuple[str, ...]
    features: tuple[str, ...]
    max_concurrency: int


@dataclass(frozen=True)
class Hello:
    connector: str
    upstreams: tuple[UpstreamInfo, ...]


@dataclass(frozen=True)
class Welcome:
    account: str
    hub: str
    ping_s: int


@dataclass(frozen=True)
class Request:
    id: str
    upstream: str | None
    method: str
    path: str
    headers: Headers
    body: str


@dataclass(frozen=True)
class Head:
    id: str
    status: int
    headers: Headers


@dataclass(frozen=True)
class Chunk:
    id: str
    data: str


@dataclass(frozen=True)
class End:
    id: str


@dataclass(frozen=True)
class Error:
    id: str | None
    code: str
    status: int
    type: str
    message: str


@dataclass(frozen=True)
class Cancel:
    id: str


@dataclass(frozen=True)
class Ping:
    pass


@dataclass(frozen=True)
class Pong:
    pass


@dataclass(frozen=True)
class Unknown:
    """A frame type this version does not know: the receiver drops and logs it (design §4.4)."""

    t: str
    id: str | None


Frame = Hello | Welcome | Request | Head | Chunk | End | Error | Cancel | Ping | Pong
