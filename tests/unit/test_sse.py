"""The one SSE line splitter shared by the layer's scan and `Local` (standard library only)."""

from __future__ import annotations

import pytest

from lite_aicli.upstreams.sse import DATA, DONE, LINE_LIMIT, LineSplitter


def split(*chunks: bytes, limit: int | None = LINE_LIMIT) -> tuple[list[bytes], LineSplitter]:
    lines = LineSplitter(limit)
    out = [line for chunk in chunks for line in lines.feed(chunk)]
    return out, lines


def test_the_constants() -> None:
    assert (DATA, DONE, LINE_LIMIT) == (b"data:", b"[DONE]", 65_536)


@pytest.mark.parametrize("end", [b"\n", b"\r\n", b"\r"])
def test_every_line_end_splits(end: bytes) -> None:
    out, lines = split(b"a" + end + b"b" + end + end + b"c")
    assert out == [b"a", b"b", b""]
    assert lines.pending == 1
    assert lines.flush() == [b"c"]
    assert lines.flush() == []


def test_a_crlf_split_across_chunks_is_one_line_end() -> None:
    out, _ = split(b"a\r", b"\nb\r", b"\r", b"\n")
    assert out == [b"a", b"b", b""]


def test_a_line_split_across_chunks_is_joined() -> None:
    out, lines = split(b"da", b"ta: x", b"y\n")
    assert out == [b"data: xy"]
    assert lines.pending == 0


def test_a_line_over_the_limit_is_dropped_and_its_bytes_counted() -> None:
    out, lines = split(b"ok\n", b"x" * 6, b"x" * 6, b"\nnext\n", limit=10)
    assert out == [b"ok", b"next"]
    assert lines.overflow == 12
    out, lines = split(b"x" * 11, limit=10)  # dropped as soon as it passes, not at its end
    assert (out, lines.pending, lines.overflow) == ([], 0, 11)
    assert lines.feed(b"yy\nz") == []
    assert (lines.pending, lines.overflow) == (1, 13)


def test_without_a_limit_any_line_is_kept() -> None:
    out, lines = split(b"x" * 100_000, b"\n", limit=None)
    assert out == [b"x" * 100_000]
    assert lines.overflow == 0
