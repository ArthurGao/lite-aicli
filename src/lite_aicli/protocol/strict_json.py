"""Strict JSON rules shared by every reader of untrusted JSON (standard library only).

The codec, the upstream layer, the facade and the token store parse with these hooks; each turns
a refusal into its own error type and message.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any

# Keys the hub, the layer or an upstream reads, at the top level and inside two of its objects: a
# key equal to one of these after casefold() but not exactly it would mean different things to
# different JSON readers, so it is refused, as is a repeated key in those objects.
READ_KEYS: tuple[str, ...] = (
    "model",
    "tools",
    "stream",
    "stream_options",
    "response_format",
    "messages",
)
NESTED_READ_KEYS: Mapping[str, tuple[str, ...]] = {
    "response_format": ("type",),
    "stream_options": ("include_usage",),
}


def refuse_constant(name: str) -> Any:
    """`parse_constant` hook: NaN, Infinity and -Infinity are not JSON."""
    raise ValueError(f"{name} is not JSON")


def finite_float(text: str) -> float:
    """`parse_float` hook: a number that overflows to infinity (1e999) is refused."""
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"{text} is not a finite number")
    return value


def no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """`object_pairs_hook`: the object as a dict; ValueError when a key repeats."""
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("duplicate key")
    return out


def ambiguous_key(keys: Iterable[str], read: Iterable[str]) -> str | None:
    """The key of `read` that one of `keys` equals after casefold() without being it, or None."""
    folded = {k.casefold(): k for k in read}
    for key in keys:
        name = folded.get(key.casefold())
        if name is not None and key != name:
            return name
    return None
