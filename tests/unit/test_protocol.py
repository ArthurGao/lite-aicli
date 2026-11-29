import json
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from lite_aicli.protocol import (
    CLOSE_BAD_TOKEN,
    CLOSE_PROTOCOL,
    CLOSE_REPLACED,
    CLOSE_VERSION,
    ERROR_CODES,
    MAX_BODY,
    MAX_CHUNK,
    MAX_FRAME,
    STOP_CODES,
    SUBPROTOCOL,
    Cancel,
    Chunk,
    End,
    Error,
    Frame,
    Head,
    Hello,
    Ping,
    Pong,
    ProtocolError,
    Request,
    Unknown,
    UpstreamInfo,
    Welcome,
    decode,
    encode,
    split_chunk,
)

INFO = UpstreamInfo("claude", "cli", ("m1", "m2"), ("tools", "stream"), 2)
SAMPLES: list[Frame] = [
    Hello("0.1.0", (INFO,)),
    Welcome("default", "0.1.0", 20),
    Request("r1", "claude", "POST", "/v1/chat/completions", (("accept", "x"),), '{"a":1}'),
    Request("r2", None, "GET", "/v1/models", (), ""),
    Head("r1", 200, (("content-type", "text/event-stream"),)),
    Chunk("r1", "héllo 世界"),
    End("r1"),
    Error("r1", "busy", 429, "rate_limit_error", "busy"),
    Error(None, "protocol", 400, "invalid_request_error", "bad"),
    Cancel("r1"),
    Ping(),
    Pong(),
]


def raw(**fields: Any) -> str:
    return json.dumps(fields)


@pytest.mark.parametrize("frame", SAMPLES, ids=lambda f: type(f).__name__)
def test_round_trip(frame: Frame) -> None:
    text = encode(frame)
    assert decode(text) == frame
    assert " " not in text.replace("héllo 世界", "").replace("text/event-stream", "")


def test_encoding_is_compact_with_type_field() -> None:
    assert encode(Ping()) == '{"t":"ping"}'
    assert encode(Cancel("r1")) == '{"t":"cancel","id":"r1"}'
    assert json.loads(encode(Request("r", None, "GET", "/", (("a", "b"),), ""))) == {
        "t": "request",
        "id": "r",
        "upstream": None,
        "method": "GET",
        "path": "/",
        "headers": {"a": "b"},
        "body": "",
    }


def test_constants() -> None:
    assert SUBPROTOCOL == "liteaicli.v1"
    assert (MAX_FRAME, MAX_BODY, MAX_CHUNK) == (9 * 2**20, 8 * 2**20, 64 * 2**10)
    assert (CLOSE_PROTOCOL, CLOSE_BAD_TOKEN, CLOSE_VERSION, CLOSE_REPLACED) == (
        4400,
        4401,
        4426,
        4001,
    )
    assert STOP_CODES == frozenset({4401, 4426, 4001})
    assert ERROR_CODES == frozenset(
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


def test_unknown_type_is_unknown_with_id() -> None:
    assert decode(raw(t="future", id="r9", x=1)) == Unknown("future", "r9")
    assert decode(raw(t="future")) == Unknown("future", None)
    assert decode(raw(t="future", id=5)) == Unknown("future", None)


def test_unknown_field_is_ignored() -> None:
    assert decode(raw(t="end", id="r1", extra=[1])) == End("r1")
    assert decode(raw(t="ping", extra=1)) == Ping()


@pytest.mark.parametrize("bad", ["", "x" * 65, 5, None, ["a"]])
def test_id_must_be_a_short_non_empty_string(bad: Any) -> None:
    with pytest.raises(ProtocolError):
        decode(raw(t="end", id=bad))


def test_id_of_64_chars_is_fine() -> None:
    assert decode(raw(t="end", id="x" * 64)) == End("x" * 64)


def test_missing_id_and_field_errors_carry_the_frame_id() -> None:
    with pytest.raises(ProtocolError) as e:
        decode(raw(t="head", id="r1", status="200", headers={}))
    assert e.value.frame_id == "r1"
    with pytest.raises(ProtocolError) as e2:
        decode(raw(t="end"))
    assert e2.value.frame_id is None


@pytest.mark.parametrize(
    "text",
    [
        "not json",
        "[]",
        '"x"',
        "{}",
        '{"t":5}',
        '{"t":"end","id":"a","id":"b"}',
        '{"t":"head","id":"a","status":NaN,"headers":{}}',
        '{"t":"head","id":"a","status":1e999,"headers":{}}',
        '{"t":"head","id":"a","status":Infinity,"headers":{}}',
    ],
)
def test_strict_json(text: str) -> None:
    with pytest.raises(ProtocolError):
        decode(text)


def test_wrong_field_types() -> None:
    bad = [
        raw(t="hello", connector=1, upstreams=[]),
        raw(t="hello", connector="v", upstreams=[{"name": "a"}]),
        raw(t="welcome", account="a", hub="h", ping_s=True),
        raw(t="welcome", account="a", hub="h", ping_s=0),
        raw(t="request", id="r", method="GET", path="/", headers={"a": 1}, body=""),
        raw(t="request", id="r", upstream=3, method="GET", path="/", headers={}, body=""),
        raw(t="chunk", id="r", data=1),
        raw(t="head", id="r", status=True, headers={}),
        raw(t="error", id="r", code="nope", status=500, type="t", message="m"),
        raw(t="error", id="r", code="busy", status="5", type="t", message="m"),
    ]
    for text in bad:
        with pytest.raises(ProtocolError):
            decode(text)


def test_frame_limit_one_byte_over() -> None:
    pad = MAX_FRAME - len(raw(t="ping", p=""))
    assert decode(raw(t="ping", p="x" * pad)) == Ping()
    with pytest.raises(ProtocolError):
        decode(raw(t="ping", p="x" * (pad + 1)))


def test_frame_limit_counts_utf8_bytes() -> None:
    pad = MAX_FRAME - len(raw(t="ping", p="").encode())
    with pytest.raises(ProtocolError):
        decode(json.dumps({"t": "ping", "p": "é" * (pad // 2 + 1)}, ensure_ascii=False))


def test_body_limit_one_byte_over() -> None:
    def req(body: str) -> str:
        return raw(t="request", id="r", method="POST", path="/", headers={}, body=body)

    assert isinstance(decode(req("a" * MAX_BODY)), Request)
    with pytest.raises(ProtocolError) as e:
        decode(req("a" * (MAX_BODY + 1)))
    assert e.value.frame_id == "r"


def test_chunk_limit_one_byte_over() -> None:
    assert decode(raw(t="chunk", id="r", data="a" * MAX_CHUNK)) == Chunk("r", "a" * MAX_CHUNK)
    with pytest.raises(ProtocolError):
        decode(raw(t="chunk", id="r", data="a" * (MAX_CHUNK + 1)))
    with pytest.raises(ProtocolError):
        decode(json.dumps({"t": "chunk", "id": "r", "data": "é" * (MAX_CHUNK // 2 + 1)}))


def test_encode_refuses_what_decode_would() -> None:
    with pytest.raises(ProtocolError):
        encode(Chunk("r", "a" * (MAX_CHUNK + 1)))
    with pytest.raises(ProtocolError):
        encode(End(""))
    with pytest.raises(ProtocolError):
        encode(Error("r", "nope", 500, "t", "m"))
    with pytest.raises(ProtocolError):
        encode(Head("r", 200, (("a", "1"), ("a", "2"))))


def test_split_chunk_multibyte() -> None:
    assert split_chunk("") == []
    assert split_chunk("abc") == ["abc"]
    text = "世" * (MAX_CHUNK // 3 + 5) + "😀" * 40000 + "x"
    parts = split_chunk(text)
    assert "".join(parts) == text
    assert len(parts) > 1
    for p in parts:
        assert 0 < len(p.encode()) <= MAX_CHUNK
    assert len(parts[0].encode()) == MAX_CHUNK - MAX_CHUNK % 3


_id = st.text(min_size=1, max_size=64)
_s = st.text(max_size=30)
_hdrs = st.dictionaries(_s, _s, max_size=4).map(lambda d: tuple(d.items()))
_info = st.builds(
    UpstreamInfo,
    _s,
    _s,
    st.lists(_s, max_size=3).map(tuple),
    st.lists(_s, max_size=3).map(tuple),
    st.integers(1, 100),
)
_frames = st.one_of(
    st.builds(Hello, _s, st.lists(_info, max_size=3).map(tuple)),
    st.builds(Welcome, _s, _s, st.integers(1, 10_000)),
    st.builds(Request, _id, st.none() | _s, _s, _s, _hdrs, _s),
    st.builds(Head, _id, st.integers(100, 599), _hdrs),
    st.builds(Chunk, _id, _s),
    st.builds(End, _id),
    st.builds(
        Error, st.none() | _id, st.sampled_from(sorted(ERROR_CODES)), st.integers(100, 599), _s, _s
    ),
    st.builds(Cancel, _id),
    st.just(Ping()),
    st.just(Pong()),
)


@given(_frames)
def test_property_round_trip(frame: Frame) -> None:
    assert decode(encode(frame)) == frame


@given(st.text(max_size=3000), st.integers(8, 200))
def test_property_split_chunk(text: str, limit: int) -> None:
    import lite_aicli.protocol.codec as codec

    parts = codec._split(text, limit)
    assert "".join(parts) == text
    assert all(0 < len(p.encode()) <= limit for p in parts)
