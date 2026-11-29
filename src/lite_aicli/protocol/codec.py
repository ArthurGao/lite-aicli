"""Encode and decode frames (design §4): strict JSON, limits checked by the receiver."""

from __future__ import annotations

import json
import posixpath
import re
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
from lite_aicli.protocol.strict_json import finite_float, no_duplicates, refuse_constant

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
# WebSocket's own codes (RFC 6455 section 7.4.1) that both sides close with.
CLOSE_GOING_AWAY = 1001
CLOSE_TOO_BIG = 1009
CLOSE_INTERNAL = 1011


class ProtocolError(Exception):
    """A frame of a known type that breaks the protocol; `frame_id` pins it on a request."""

    def __init__(self, message: str, frame_id: str | None = None) -> None:
        super().__init__(message)
        self.frame_id = frame_id


class FrameTooBig(ProtocolError):
    """A frame over `MAX_FRAME` bytes in UTF-8 (a receiver closes the socket with 1009)."""


_STRICT_JSON = json.JSONDecoder(
    parse_constant=refuse_constant,
    parse_float=finite_float,
    object_pairs_hook=no_duplicates,
)

_SURROGATE = re.compile("[\ud800-\udfff]")


def _surrogate_in(text: str) -> bool:
    return not text.isascii() and _SURROGATE.search(text) is not None


def _over(text: str, limit: int) -> bool:
    """Whether `text` is over `limit` bytes in UTF-8, a lone surrogate counted as 3 bytes
    (`surrogatepass`). Encoded only when the character count cannot decide it."""
    n = len(text)
    if n > limit:  # every character is at least one byte
        return True
    if n * 4 <= limit or text.isascii():  # at most four bytes each; exactly one when ASCII
        return False
    return len(text.encode("utf-8", "surrogatepass")) > limit


# ---- decoding ---------------------------------------------------------------------------------

_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")
HEADER_NAME = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]{1,64}")  # an HTTP token
_ERROR_TYPE = re.compile(r"[a-z][a-z0-9_]{0,63}")
_CONNECTOR = re.compile(r"[0-9A-Za-z.+-]{1,32}")
ACCOUNT = re.compile(r"[a-z0-9][a-z0-9_-]{0,62}")  # the one account-name rule (design §6.5)
UPSTREAM_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,31}")
_UNKNOWN_T = re.compile(r"[a-z_]{1,32}")

_FORBIDDEN_HEADERS: frozenset[str] = frozenset(
    {
        "transfer-encoding",
        "content-length",
        "connection",
        "keep-alive",
        "upgrade",
        "te",
        "trailer",
        "proxy-connection",
        "host",
    }
)
MAX_HEADERS = 64
MAX_HEADER_VALUE = 4096
MAX_HEADER_BYTES = 16 * 1024  # names and values together, counted in characters
_MAX_MESSAGE = 2048
# hello's limits, public so the configuration refuses what `connect` could not announce
MAX_LABEL = 128
MAX_UPSTREAMS = 16
MAX_MODELS = 64
MAX_CONCURRENCY = 1024
_MAX_FEATURES = 8
_NEEDS_ID = frozenset({"request", "head", "chunk", "end", "cancel"})


def _has_control(value: str, allow_tab: bool = False) -> bool:
    return any((ord(c) < 0x20 and not (allow_tab and c == "\t")) or ord(c) == 0x7F for c in value)


# The reply headers a head may carry to the host (design §5.3); anything else is dropped.
IGNORED_HEADER = "x-liteaicli-ignored-params"  # the request parameters an upstream ignored
REPLY_HEADERS = frozenset({"content-type", "retry-after", IGNORED_HEADER})
_REPLY_PREFIX = "x-llmgw-"


def reply_header_allowed(name: str) -> bool:
    lowered = name.lower()
    return lowered in REPLY_HEADERS or lowered.startswith(_REPLY_PREFIX)


def header_carried(name: str, value: str) -> bool:
    """Whether one header passes the codec's per-header rules: a token name that is not a
    hop-by-hop one, a value of at most `MAX_HEADER_VALUE` characters with no control character
    (tab allowed) and no lone surrogate. The count and total limits are the caller's."""
    return (
        HEADER_NAME.fullmatch(name) is not None
        and name.lower() not in _FORBIDDEN_HEADERS
        and len(value) <= MAX_HEADER_VALUE
        and not _has_control(value, allow_tab=True)
        and not _surrogate_in(value)
    )


def _has_surrogate(root: Any) -> bool:
    stack = [root]
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            if _surrogate_in(item):
                return True
        elif isinstance(item, dict):
            stack.extend(item.keys())
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)
    return False


def _valid_id(value: Any) -> bool:
    return isinstance(value, str) and _ID.fullmatch(value) is not None


def _str(obj: dict[str, Any], key: str, fid: str | None) -> str:
    value = obj.get(key)
    if not isinstance(value, str):
        raise ProtocolError(f"{key} must be a string", fid)
    return value


def _matching(obj: dict[str, Any], key: str, pattern: re.Pattern[str], fid: str | None) -> str:
    value = _str(obj, key, fid)
    if pattern.fullmatch(value) is None:
        raise ProtocolError(f"{key} is not in the allowed form", fid)
    return value


def label_ok(value: Any) -> bool:
    """Whether `value` is a hello label: 1 to `MAX_LABEL` characters, no control character."""
    return isinstance(value, str) and 0 < len(value) <= MAX_LABEL and not _has_control(value)


def _label(obj: dict[str, Any], key: str, fid: str | None) -> str:
    value = obj.get(key)
    if not label_ok(value):
        raise ProtocolError(
            f"{key} must be 1-{MAX_LABEL} characters without control characters", fid
        )
    assert isinstance(value, str)
    return value


def _int(obj: dict[str, Any], key: str, fid: str | None, low: int, high: int) -> int:
    value = obj.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ProtocolError(f"{key} must be an integer in {low}..{high}", fid)
    return value


def _labels(obj: dict[str, Any], key: str, fid: str | None, most: int) -> tuple[str, ...]:
    value = obj.get(key)
    if not isinstance(value, list) or len(value) > most:
        raise ProtocolError(f"{key} must be a list of at most {most} labels", fid)
    if not all(label_ok(v) for v in value):
        raise ProtocolError(
            f"each of {key} must be 1-{MAX_LABEL} characters without control characters", fid
        )
    return tuple(value)


def _headers(obj: dict[str, Any], fid: str | None) -> Headers:
    value = obj.get("headers")
    if not isinstance(value, dict) or len(value) > MAX_HEADERS:
        raise ProtocolError(f"headers must be an object of at most {MAX_HEADERS} entries", fid)
    seen: set[str] = set()
    total = 0
    for name, val in value.items():
        if not isinstance(val, str):
            raise ProtocolError("header values must be strings", fid)
        if HEADER_NAME.fullmatch(name) is None:
            raise ProtocolError("a header name is not a token", fid)
        lower = name.lower()
        if lower in _FORBIDDEN_HEADERS:
            raise ProtocolError("a header name is not allowed", fid)
        if lower in seen:
            raise ProtocolError("duplicate header name", fid)
        seen.add(lower)
        if len(val) > MAX_HEADER_VALUE or _has_control(val, allow_tab=True):
            raise ProtocolError("a header value is too long or has control characters", fid)
        total += len(name) + len(val)
    if total > MAX_HEADER_BYTES:
        raise ProtocolError("headers are over 16 KiB", fid)
    return tuple(value.items())


def _text_limited(obj: dict[str, Any], key: str, limit: int, fid: str | None) -> str:
    value = _str(obj, key, fid)
    if _over(value, limit):  # surrogates were refused before this point
        raise ProtocolError(f"{key} is over {limit} bytes", fid)
    return value


def _path(obj: dict[str, Any], fid: str | None) -> str:
    value = _str(obj, "path", fid)
    base = value.split("?", 1)[0]
    if (
        not (base == "/v1" or base.startswith("/v1/"))
        or _has_control(value)
        or "#" in value
        or "\\" in value
        or "%" in value  # no percent-encoding: what is checked is what an upstream would see
        or ";" in value  # no path parameters
        or posixpath.normpath(base) != base  # covers //, . and .. segments and a trailing /
    ):
        raise ProtocolError("path is not an allowed /v1 path", fid)
    return value


def _info(raw: Any) -> UpstreamInfo:
    if not isinstance(raw, dict):
        raise ProtocolError("upstreams entries must be objects")
    return UpstreamInfo(
        _label(raw, "name", None),
        _label(raw, "kind", None),
        _labels(raw, "models", None, MAX_MODELS),
        _labels(raw, "features", None, _MAX_FEATURES),
        _int(raw, "max_concurrency", None, 1, MAX_CONCURRENCY),
    )


def _error_code(obj: dict[str, Any], fid: str | None) -> str:
    code = _str(obj, "code", fid)
    if code not in ERROR_CODES:
        raise ProtocolError("unknown error code", fid)
    return code


def decode(text: str) -> Frame | Unknown:
    """Parse one frame. Unknown types come back as `Unknown`; a broken known one raises."""
    if not isinstance(text, str):
        raise ProtocolError("frame must be text")
    if _over(text, MAX_FRAME):
        raise FrameTooBig(f"frame is over {MAX_FRAME} bytes")
    if _surrogate_in(text):
        raise ProtocolError("text is not valid UTF-8")
    try:
        obj = _STRICT_JSON.decode(text)
    except (ValueError, RecursionError):
        raise ProtocolError("frame is not strict JSON") from None
    if not isinstance(obj, dict):
        raise ProtocolError("frame must be a JSON object")
    if _has_surrogate(obj):
        raise ProtocolError("frame has a lone surrogate")
    t = obj.get("t")
    if not isinstance(t, str):
        raise ProtocolError("frame has no string type")
    raw_id = obj.get("id")
    fid = raw_id if _valid_id(raw_id) else None
    if t not in _KNOWN:
        head = t[:32]
        return Unknown(head if _UNKNOWN_T.fullmatch(head) else "?", fid)
    if (t in _NEEDS_ID or (t == "error" and raw_id is not None)) and fid is None:
        raise ProtocolError("id must match [A-Za-z0-9._-]{1,64}")
    if t == "hello":
        ups = obj.get("upstreams")
        if not isinstance(ups, list) or len(ups) > MAX_UPSTREAMS:
            raise ProtocolError(f"upstreams must be a list of at most {MAX_UPSTREAMS}")
        return Hello(_matching(obj, "connector", _CONNECTOR, None), tuple(_info(u) for u in ups))
    if t == "welcome":
        return Welcome(
            _matching(obj, "account", ACCOUNT, None),
            _str(obj, "hub", None),
            _int(obj, "ping_s", None, 1, 3600),
        )
    if t == "ping":
        return Ping()
    if t == "pong":
        return Pong()
    if t == "error":
        return Error(
            fid,
            _error_code(obj, fid),
            _int(obj, "status", fid, 400, 599),
            _matching(obj, "type", _ERROR_TYPE, fid),
            _text_limited_chars(obj, "message", fid),
        )
    assert fid is not None
    if t == "request":
        upstream = obj.get("upstream")
        if upstream is not None:
            upstream = _matching(obj, "upstream", UPSTREAM_NAME, fid)
        method = _str(obj, "method", fid)
        if method not in ("GET", "POST"):
            raise ProtocolError("method must be GET or POST", fid)
        return Request(
            fid,
            upstream,
            method,
            _path(obj, fid),
            _headers(obj, fid),
            _text_limited(obj, "body", MAX_BODY, fid),
        )
    if t == "head":
        return Head(fid, _int(obj, "status", fid, 100, 599), _headers(obj, fid))
    if t == "chunk":
        return Chunk(fid, _text_limited(obj, "data", MAX_CHUNK, fid))
    if t == "end":
        return End(fid)
    return Cancel(fid)


def _text_limited_chars(obj: dict[str, Any], key: str, fid: str | None) -> str:
    value = _str(obj, key, fid)
    if len(value) > _MAX_MESSAGE:
        raise ProtocolError(f"{key} is over {_MAX_MESSAGE} characters", fid)
    return value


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
_KNOWN = frozenset(_NAMES.values())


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
    if data.isascii():  # one byte per character: slice the text itself
        return [data[i : i + limit] for i in range(0, len(data), limit)]
    if len(data) * 4 <= limit and not _surrogate_in(data):  # fits as it is
        return [data]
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
