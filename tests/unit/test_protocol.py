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
    assert json.loads(encode(Request("r", None, "GET", "/v1/x", (("a", "b"),), ""))) == {
        "t": "request",
        "id": "r",
        "upstream": None,
        "method": "GET",
        "path": "/v1/x",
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
        return raw(t="request", id="r", method="POST", path="/v1/x", headers={}, body=body)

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


_id = st.from_regex(r"[A-Za-z0-9._-]{1,64}", fullmatch=True)
_s = st.text(max_size=30)
_label = st.text(st.characters(blacklist_categories=("Cc", "Cs")), min_size=1, max_size=20)
_hdrs = (
    st.dictionaries(
        st.from_regex(r"[A-Za-z][A-Za-z0-9-]{0,20}", fullmatch=True).filter(
            lambda n: n.lower() not in {"te", "host", "upgrade", "trailer", "connection"}
        ),
        st.text(st.characters(blacklist_categories=("Cc", "Cs")), max_size=30),
        max_size=4,
        dict_class=dict,
    )
    .filter(lambda d: len({k.lower() for k in d}) == len(d))
    .map(lambda d: tuple(d.items()))
)
_info = st.builds(
    UpstreamInfo,
    _label,
    _label,
    st.lists(_label, max_size=3).map(tuple),
    st.lists(_label, max_size=3).map(tuple),
    st.integers(1, 1024),
)
_frames = st.one_of(
    st.builds(
        Hello,
        st.from_regex(r"[0-9A-Za-z.+-]{1,32}", fullmatch=True),
        st.lists(_info, max_size=3).map(tuple),
    ),
    st.builds(
        Welcome,
        st.from_regex(r"[a-z0-9][a-z0-9_-]{0,62}", fullmatch=True),
        _s,
        st.integers(1, 3600),
    ),
    st.builds(
        Request,
        _id,
        st.none() | st.from_regex(r"[a-z0-9][a-z0-9_-]{0,31}", fullmatch=True),
        st.sampled_from(["GET", "POST"]),
        st.from_regex(r"/v1(/[a-z0-9]{1,8}){0,3}(\?[a-z=&]{0,10})?", fullmatch=True),
        _hdrs,
        _s,
    ),
    st.builds(Head, _id, st.integers(100, 599), _hdrs),
    st.builds(Chunk, _id, _s),
    st.builds(End, _id),
    st.builds(
        Error,
        st.none() | _id,
        st.sampled_from(sorted(ERROR_CODES)),
        st.integers(400, 599),
        st.from_regex(r"[a-z][a-z0-9_]{0,63}", fullmatch=True),
        _s,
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


# ---- field-level validation (fix round 1) -------------------------------------------------------


def req(**over: Any) -> str:
    base: dict[str, Any] = {
        "t": "request",
        "id": "r",
        "upstream": None,
        "method": "GET",
        "path": "/v1/models",
        "headers": {},
        "body": "",
    }
    return json.dumps({**base, **over})


def head(**over: Any) -> str:
    return json.dumps({"t": "head", "id": "r", "status": 200, "headers": {}, **over})


def err(**over: Any) -> str:
    base: dict[str, Any] = {
        "t": "error",
        "id": "r",
        "code": "busy",
        "status": 429,
        "type": "rate_limit_error",
        "message": "m",
    }
    return json.dumps({**base, **over})


def hello(**over: Any) -> str:
    info = {"name": "a", "kind": "cli", "models": ["m"], "features": ["f"], "max_concurrency": 1}
    return json.dumps({"t": "hello", "connector": "0.1.0", "upstreams": [info], **over})


def refused(text: str) -> None:
    with pytest.raises(ProtocolError):
        decode(text)


@pytest.mark.parametrize(
    "headers",
    [
        {"bad name": "v"},
        {"": "v"},
        {"a" * 65: "v"},
        {"é": "v"},
        {"a:b": "v"},
        {"a": "x" * 4097},
        {"a": "x\ry"},
        {"a": "x\ny"},
        {"a": "x\x00y"},
        {"a": "x\x7fy"},
        {"a": "x\x1by"},
        {"A": "1", "a": "2"},
        {f"h{i}": "v" for i in range(65)},
        {f"h{i:02d}": "v" * 1000 for i in range(17)},
        {"Transfer-Encoding": "chunked"},
        {"content-length": "1"},
        {"Connection": "close"},
        {"keep-alive": "1"},
        {"Upgrade": "x"},
        {"TE": "trailers"},
        {"trailer": "x"},
        {"proxy-connection": "x"},
        {"Host": "evil"},
    ],
)
def test_bad_headers_refused_in_request_and_head(headers: dict[str, Any]) -> None:
    refused(req(headers=headers))
    refused(head(headers=headers))


def test_good_headers_pass_at_the_limits() -> None:
    ok = {"X-Tab": "a\tb", "a" * 64: "x" * 4096, "!#$%&'*+.^_`|~-09Az": ""}
    assert decode(head(headers=ok)) == Head("r", 200, tuple(ok.items()))
    assert isinstance(decode(req(headers={f"h{i}": "v" for i in range(64)})), Request)
    # 16 KiB in total: names plus values, one character over refused
    exact = {f"h{i:02d}": "v" * 1000 for i in range(16)}  # 16 * 1003 = 16048
    assert isinstance(decode(head(headers=exact)), Head)
    over = {**exact, "z": "v" * 336}  # 16048 + 1 + 336 = 16385
    refused(head(headers=over))
    assert isinstance(decode(head(headers={**exact, "z": "v" * 335})), Head)


@pytest.mark.parametrize("t", ["Rate", "1a", "a-b", "", "a" * 65, "a b", "é", "a\n"])
def test_error_type_form(t: str) -> None:
    refused(err(type=t))


def test_error_type_of_64_chars_ok() -> None:
    assert isinstance(decode(err(type="a" * 64)), Error)


@pytest.mark.parametrize("status", [99, 600, 0, -1, 200.5, "200", True, None])
def test_head_status_range(status: Any) -> None:
    refused(head(status=status))


def test_head_status_bounds_ok() -> None:
    assert decode(head(status=100)) == Head("r", 100, ())
    assert decode(head(status=599)) == Head("r", 599, ())


@pytest.mark.parametrize("status", [399, 200, 600, 99, True])
def test_error_status_range(status: Any) -> None:
    refused(err(status=status))


def test_error_status_bounds_ok() -> None:
    for s in (400, 599):
        assert isinstance(decode(err(status=s)), Error)


def test_error_message_limit() -> None:
    assert isinstance(decode(err(message="é" * 2048)), Error)
    refused(err(message="é" * 2049))


@pytest.mark.parametrize(
    "path",
    [
        "/",
        "",
        "v1/x",
        "/v10",
        "/v1x",
        "/V1/x",
        "/api/v1",
        "/v1/../x",
        "/v1/..",
        "/v1//x",
        "/v1/x#frag",
        "/v1/x?a#b",
        "/v1\\x",
        "/v1/x?a\\b",
        "/v1/x\ny",
        "/v1/x?a\x00",
        "http://evil/v1/x",
    ],
)
def test_path_refused(path: str) -> None:
    refused(req(path=path))


@pytest.mark.parametrize(
    "path", ["/v1", "/v1/models", "/v1/chat/completions", "/v1?x=1", "/v1/x?u=a//b"]
)
def test_path_allowed(path: str) -> None:
    decoded = decode(req(path=path))
    assert isinstance(decoded, Request) and decoded.path == path


@pytest.mark.parametrize("method", ["get", "PUT", "DELETE", "", "GET ", None, 1])
def test_method_refused(method: Any) -> None:
    refused(req(method=method))


def test_lone_surrogate_refused_in_any_string() -> None:
    s = "\\ud800"  # JSON escape of a lone surrogate
    refused('{"t":"chunk","id":"r","data":"' + s + '"}')
    refused('{"t":"chunk","id":"r","data":"x","extra":"' + s + '"}')
    refused('{"t":"ping","extra":["' + s + '"]}')
    refused('{"t":"ping","' + s + '":1}')
    refused('{"t":"future","x":{"y":"' + s + '"}}')
    refused(req(headers={"a": "\udfff"}))
    refused(err(message="a\udc00"))
    refused(
        hello(
            upstreams=[
                {"name": "\ud800", "kind": "k", "models": [], "features": [], "max_concurrency": 1}
            ]
        )
    )
    assert decode('{"t":"chunk","id":"r","data":"\\ud83d\\ude00"}') == Chunk("r", "\U0001f600")


@pytest.mark.parametrize("ping_s", [0, 3601, -1, True, 1.5])
def test_ping_s_range(ping_s: Any) -> None:
    refused(json.dumps({"t": "welcome", "account": "a", "hub": "h", "ping_s": ping_s}))


def test_ping_s_bounds_ok() -> None:
    for v in (1, 3600):
        assert decode(
            json.dumps({"t": "welcome", "account": "a", "hub": "h", "ping_s": v})
        ) == Welcome("a", "h", v)


@pytest.mark.parametrize("n", [0, 1025, True])
def test_max_concurrency_range(n: Any) -> None:
    info = {"name": "a", "kind": "k", "models": [], "features": [], "max_concurrency": n}
    refused(hello(upstreams=[info]))


def test_max_concurrency_bounds_ok() -> None:
    for n in (1, 1024):
        info: dict[str, Any] = {
            "name": "a",
            "kind": "k",
            "models": [],
            "features": [],
            "max_concurrency": n,
        }
        assert isinstance(decode(hello(upstreams=[info])), Hello)


@pytest.mark.parametrize("i", ["a b", "é", "a/b", "a\n", "x" * 65, "", "a:b"])
def test_id_form(i: str) -> None:
    refused(json.dumps({"t": "end", "id": i}))


def test_id_allowed_form() -> None:
    assert decode('{"t":"end","id":"A.b_c-9"}') == End("A.b_c-9")


def test_unknown_type_is_sanitised() -> None:
    assert decode('{"t":"future_thing","id":"r1"}') == Unknown("future_thing", "r1")
    assert decode(json.dumps({"t": "x" * 40})) == Unknown("x" * 32, None)
    assert decode(json.dumps({"t": "Future"})) == Unknown("?", None)
    assert decode(json.dumps({"t": "a b", "id": "bad id"})) == Unknown("?", None)
    assert decode(json.dumps({"t": "ab\u001b[31m"})) == Unknown("?", None)
    assert decode(json.dumps({"t": ""})) == Unknown("?", None)


def test_hello_limits() -> None:
    def info(**o: Any) -> dict[str, Any]:
        return {"name": "a", "kind": "k", "models": [], "features": [], "max_concurrency": 1, **o}

    assert isinstance(decode(hello(upstreams=[info()] * 16)), Hello)
    refused(hello(upstreams=[info()] * 17))
    assert isinstance(decode(hello(upstreams=[info(models=["m"] * 64)])), Hello)
    refused(hello(upstreams=[info(models=["m"] * 65)]))
    assert isinstance(decode(hello(upstreams=[info(features=["f"] * 8)])), Hello)
    refused(hello(upstreams=[info(features=["f"] * 9)]))
    for field in ("name", "kind"):
        assert isinstance(decode(hello(upstreams=[info(**{field: "n" * 128})])), Hello)
        refused(hello(upstreams=[info(**{field: "n" * 129})]))
        refused(hello(upstreams=[info(**{field: ""})]))
        refused(hello(upstreams=[info(**{field: "a\nb"})]))
    refused(hello(upstreams=[info(models=["m" * 129])]))
    refused(hello(upstreams=[info(models=[""])]))
    refused(hello(upstreams=[info(models=["a\x1b[0m"])]))
    refused(hello(upstreams=[info(features=["a\tb"])]))


@pytest.mark.parametrize("c", ["", "x" * 33, "a b", "a\n", "é", "1/2"])
def test_hello_connector_form(c: str) -> None:
    refused(hello(connector=c))


def test_hello_connector_ok() -> None:
    assert isinstance(decode(hello(connector="1.0.0+dev-1")), Hello)
    assert isinstance(decode(hello(connector="x" * 32)), Hello)


@pytest.mark.parametrize("a", ["", "A", "-a", "_a", "a b", "a" * 64, "é", "a.b"])
def test_account_form(a: str) -> None:
    refused(json.dumps({"t": "welcome", "account": a, "hub": "h", "ping_s": 20}))


def test_account_ok() -> None:
    for a in ("a", "0-x_y", "a" * 63):
        assert decode(
            json.dumps({"t": "welcome", "account": a, "hub": "h", "ping_s": 20})
        ) == Welcome(a, "h", 20)


@pytest.mark.parametrize("u", ["", "A", "-a", "a b", "a" * 33, "a.b", "é", "a\n"])
def test_request_upstream_form(u: str) -> None:
    refused(req(upstream=u))


def test_request_upstream_ok() -> None:
    for u in (None, "claude", "a" * 32, "0_x-y"):
        decoded = decode(req(upstream=u))
        assert isinstance(decoded, Request) and decoded.upstream == u


@pytest.mark.parametrize(
    "value", [None, b'{"t":"ping"}', bytearray(b"{}"), 5, {"t": "ping"}, ["x"]]
)
def test_decode_refuses_non_text(value: Any) -> None:
    with pytest.raises(ProtocolError):
        decode(value)


def test_encode_inherits_the_rules() -> None:
    for frame in (
        Request("r", None, "PUT", "/v1/x", (), ""),
        Request("r", None, "GET", "/etc", (), ""),
        Request("r", "Bad Name", "GET", "/v1/x", (), ""),
        Request("r", None, "GET", "/v1/x", (("Host", "x"),), ""),
        Head("r", 99, ()),
        Error("r", "busy", 200, "rate_limit_error", "m"),
        Error("r", "busy", 429, "Bad", "m"),
        Welcome("A", "h", 20),
        Welcome("a", "h", 3601),
        Chunk("r", "\ud800"),
        End("bad id"),
    ):
        with pytest.raises(ProtocolError):
            encode(frame)
