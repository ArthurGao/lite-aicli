"""Encode and decode frames (design §4): strict JSON, limits checked by the receiver."""

from __future__ import annotations

import json
import math
from typing import Any

from lite_aicli.protocol.frames import (
    Cancel,
    Chunk,
    End,
    Error,
    Frame,
    Head,
    Headers,
    Hello,
    Ping,
    Pong,
    Request,
    Unknown,
    UpstreamInfo,
    Welcome,
)

SUBPROTOCOL = "liteaicli.v1"
MAX_FRAME = 9 * 1024 * 1024
MAX_BODY = 8 * 1024 * 1024
MAX_CHUNK = 64 * 1024
MAX_ID = 64

ERROR_CODES: frozenset[str] = frozenset(
    {
        "upstream_unknown",
        "not_allowed",
        "over_limit",
        "busy",
        "upstream_unreachable",
        "upstream_lost",
        "unsupported_body",
        "protocol",
        "bad_request",
        "model_not_allowed",
        "unsupported_feature",
        "usage_unavailable",
        "upstream_error",
    }
)

CLOSE_PROTOCOL = 4400
CLOSE_BAD_TOKEN = 4401
CLOSE_VERSION = 4426
CLOSE_REPLACED = 4001
STOP_CODES: frozenset[int] = frozenset({CLOSE_BAD_TOKEN, CLOSE_VERSION, CLOSE_REPLACED})


class ProtocolError(Exception):
    """A frame of a known type that breaks the protocol; `frame_id` pins it on a request."""

    def __init__(self, message: str, frame_id: str | None = None) -> None:
        super().__init__(message)
        self.frame_id = frame_id


def _refuse_constant(name: str) -> Any:
    raise ValueError(f"{name} is not JSON")


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):  # 1e999 overflows to infinity
        raise ValueError(f"{text} is not a finite number")
    return value


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("duplicate key")
        out[key] = value
    return out


_STRICT_JSON = json.JSONDecoder(
    parse_constant=_refuse_constant,
    parse_float=_finite_float,
    object_pairs_hook=_no_duplicates,
)


def _size(text: str) -> int:
    try:
        return len(text.encode("utf-8"))
    except UnicodeEncodeError:
        raise ProtocolError("text is not valid UTF-8") from None


# ---- decoding ---------------------------------------------------------------------------------


def _valid_id(value: Any) -> bool:
    return isinstance(value, str) and 0 < len(value) <= MAX_ID


def _str(obj: dict[str, Any], key: str, fid: str | None) -> str:
    value = obj.get(key)
    if not isinstance(value, str):
        raise ProtocolError(f"{key} must be a string", fid)
    return value


def _int(obj: dict[str, Any], key: str, fid: str | None, minimum: int) -> int:
    value = obj.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ProtocolError(f"{key} must be an integer >= {minimum}", fid)
    return value


def _strs(obj: dict[str, Any], key: str, fid: str | None) -> tuple[str, ...]:
    value = obj.get(key)
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ProtocolError(f"{key} must be a list of strings", fid)
    return tuple(value)


def _headers(obj: dict[str, Any], fid: str | None) -> Headers:
    value = obj.get("headers")
    if not isinstance(value, dict) or not all(isinstance(v, str) for v in value.values()):
        raise ProtocolError("headers must be an object of strings", fid)
    return tuple(value.items())


def _text_limited(obj: dict[str, Any], key: str, limit: int, fid: str | None) -> str:
    value = _str(obj, key, fid)
    try:
        if len(value.encode("utf-8")) > limit:
            raise ProtocolError(f"{key} is over {limit} bytes", fid)
    except UnicodeEncodeError:
        raise ProtocolError(f"{key} is not valid UTF-8", fid) from None
    return value


def _info(raw: Any) -> UpstreamInfo:
    if not isinstance(raw, dict):
        raise ProtocolError("upstreams entries must be objects")
    return UpstreamInfo(
        _str(raw, "name", None),
        _str(raw, "kind", None),
        _strs(raw, "models", None),
        _strs(raw, "features", None),
        _int(raw, "max_concurrency", None, 1),
    )


def _error_code(obj: dict[str, Any], fid: str | None) -> str:
    code = _str(obj, "code", fid)
    if code not in ERROR_CODES:
        raise ProtocolError("unknown error code", fid)
    return code


def decode(text: str) -> Frame | Unknown:
    """Parse one frame. Unknown types come back as `Unknown`; a broken known one raises."""
    if _size(text) > MAX_FRAME:
        raise ProtocolError(f"frame is over {MAX_FRAME} bytes")
    try:
        obj = _STRICT_JSON.decode(text)
    except (ValueError, RecursionError):
        raise ProtocolError("frame is not strict JSON") from None
    if not isinstance(obj, dict):
        raise ProtocolError("frame must be a JSON object")
    t = obj.get("t")
    if not isinstance(t, str):
        raise ProtocolError("frame has no string type")
    raw_id = obj.get("id")
    fid = raw_id if _valid_id(raw_id) else None
    needs_id = t in {"request", "head", "chunk", "end", "cancel"}
    if t not in {
        "hello",
        "welcome",
        "request",
        "head",
        "chunk",
        "end",
        "error",
        "cancel",
        "ping",
        "pong",
    }:
        return Unknown(t, fid)
    if needs_id and fid is None:
        raise ProtocolError("id must be a non-empty string of at most 64 characters")
    if t == "error" and "id" in obj and obj["id"] is not None and fid is None:
        raise ProtocolError("id must be a non-empty string of at most 64 characters")
    if t == "hello":
        ups = obj.get("upstreams")
        if not isinstance(ups, list):
            raise ProtocolError("upstreams must be a list")
        return Hello(_str(obj, "connector", None), tuple(_info(u) for u in ups))
    if t == "welcome":
        return Welcome(
            _str(obj, "account", None), _str(obj, "hub", None), _int(obj, "ping_s", None, 1)
        )
    if t == "ping":
        return Ping()
    if t == "pong":
        return Pong()
    assert fid is not None or t == "error"
    if t == "request":
        assert fid is not None
        upstream = obj.get("upstream")
        if upstream is not None and not isinstance(upstream, str):
            raise ProtocolError("upstream must be a string or null", fid)
        return Request(
            fid,
            upstream,
            _str(obj, "method", fid),
            _str(obj, "path", fid),
            _headers(obj, fid),
            _text_limited(obj, "body", MAX_BODY, fid),
        )
    if t == "head":
        assert fid is not None
        return Head(fid, _int(obj, "status", fid, 100), _headers(obj, fid))
    if t == "chunk":
        assert fid is not None
        return Chunk(fid, _text_limited(obj, "data", MAX_CHUNK, fid))
    if t == "end":
        assert fid is not None
        return End(fid)
    if t == "cancel":
        assert fid is not None
        return Cancel(fid)
    return Error(
        fid,
        _error_code(obj, fid),
        _int(obj, "status", fid, 100),
        _str(obj, "type", fid),
        _str(obj, "message", fid),
    )


# ---- encoding ---------------------------------------------------------------------------------


def _wire_headers(headers: Headers) -> dict[str, str]:
    out = dict(headers)
    if len(out) != len(headers):
        raise ProtocolError("duplicate header name")
    return out


def _body(frame: Frame) -> dict[str, Any]:
    match frame:
        case Hello():
            return {
                "connector": frame.connector,
                "upstreams": [
                    {
                        "name": u.name,
                        "kind": u.kind,
                        "models": list(u.models),
                        "features": list(u.features),
                        "max_concurrency": u.max_concurrency,
                    }
                    for u in frame.upstreams
                ],
            }
        case Welcome():
            return {"account": frame.account, "hub": frame.hub, "ping_s": frame.ping_s}
        case Request():
            return {
                "id": frame.id,
                "upstream": frame.upstream,
                "method": frame.method,
                "path": frame.path,
                "headers": _wire_headers(frame.headers),
                "body": frame.body,
            }
        case Head():
            return {"id": frame.id, "status": frame.status, "headers": _wire_headers(frame.headers)}
        case Chunk():
            return {"id": frame.id, "data": frame.data}
        case End() | Cancel():
            return {"id": frame.id}
        case Error():
            body: dict[str, Any] = {}
            if frame.id is not None:
                body["id"] = frame.id
            body.update(
                code=frame.code, status=frame.status, type=frame.type, message=frame.message
            )
            return body
        case Ping() | Pong():
            return {}
    raise ProtocolError("not a frame")


_NAMES: dict[type, str] = {
    Hello: "hello",
    Welcome: "welcome",
    Request: "request",
    Head: "head",
    Chunk: "chunk",
    End: "end",
    Error: "error",
    Cancel: "cancel",
    Ping: "ping",
    Pong: "pong",
}


def encode(frame: Frame) -> str:
    """Compact JSON text of a frame; refuses what `decode` would refuse."""
    text = json.dumps(
        {"t": _NAMES[type(frame)], **_body(frame)},
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    # Round-trip through the receiver's rules so a sender never emits a frame its peer refuses.
    decoded = decode(text)
    if decoded != frame:
        raise ProtocolError("frame does not survive the wire")
    return text


# ---- chunk splitting --------------------------------------------------------------------------


def _split(data: str, limit: int) -> list[str]:
    raw = data.encode("utf-8")
    parts: list[str] = []
    pos = 0
    while pos < len(raw):
        end = min(pos + limit, len(raw))
        while end < len(raw) and (raw[end] & 0xC0) == 0x80:  # never inside a code point
            end -= 1
        parts.append(raw[pos:end].decode("utf-8"))
        pos = end
    return parts


def split_chunk(data: str) -> list[str]:
    """Cut text into pieces of at most MAX_CHUNK UTF-8 bytes, never splitting a code point."""
    return _split(data, MAX_CHUNK)
