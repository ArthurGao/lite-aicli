"""The `cli` upstream (design §5.4): a driver run as one plain model call per request."""

from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator, Mapping
from typing import TYPE_CHECKING, Any

from lite_aicli.drivers.base import Driver, DriverError, StreamUsage
from lite_aicli.drivers.wire import compact_json
from lite_aicli.upstreams.base import IGNORED_HEADER, ReportedUsage, UpstreamReply
from lite_aicli.upstreams.config import CliUpstreamConfig
from lite_aicli.upstreams.errors import ConfigError, UpstreamLost, error_body
from lite_aicli.upstreams.sse import DATA, DONE

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

_DONE = DATA + b" " + DONE + b"\n\n"


def _build_driver(config: CliUpstreamConfig) -> Driver:
    if config.driver == "claude":
        return _build_claude_driver(config)
    from lite_aicli.drivers.headless.clis import HEADLESS_CLIS
    from lite_aicli.drivers.headless.driver import HeadlessDriver, HeadlessOptions

    cli = HEADLESS_CLIS[config.driver]()
    options = HeadlessOptions(max_concurrency=config.max_concurrency, timeout_s=config.timeout_s)
    return HeadlessDriver(cli, options=options)


def _build_claude_driver(config: CliUpstreamConfig) -> Driver:
    # Imported here only: the SDK must not load until a Claude upstream is built.
    try:
        from lite_aicli.drivers.claude.driver import ClaudeDriver
        from lite_aicli.drivers.claude.runner import ClaudeRunner, RunnerOptions
    except ImportError as exc:
        if not (
            isinstance(exc, ModuleNotFoundError)
            and (exc.name or "").split(".")[0] == "claude_agent_sdk"
        ):
            raise
        raise ConfigError(
            "the `claude` extra is not installed: install it with "
            "`uv tool install 'lite-aicli[claude]'` or `pip install 'lite-aicli[claude]'`",
            f"upstreams.{config.name}.driver",
        ) from None

    options = RunnerOptions(max_concurrency=config.max_concurrency, timeout_s=config.timeout_s)
    return ClaudeDriver(ClaudeRunner(options))


def _line(chunk: Mapping[str, Any]) -> bytes:
    return b"data: " + compact_json(chunk).encode() + b"\n\n"


async def _closed_after(
    stream: AsyncIterator[dict[str, Any]],
) -> AsyncGenerator[dict[str, Any], None]:
    async for item in stream:
        yield item


def _closable(stream: Any) -> AsyncGenerator[dict[str, Any], None]:
    """The stream itself when it can be closed, else a generator over it (which can)."""
    if hasattr(stream, "aclose"):
        return stream  # type: ignore[no-any-return]
    return _closed_after(stream)


async def _one(chunk: bytes) -> AsyncIterator[bytes]:
    yield chunk


def _substantive(item: Mapping[str, Any]) -> bool:
    """A chunk with content, a tool-call delta, a finish reason, or no choices (usage); also any
    chunk that is not shaped as a chat-completion chunk, which is passed on as it is."""
    choices = item.get("choices")
    if not isinstance(choices, list) or not choices:
        return True
    for choice in choices:
        if not isinstance(choice, Mapping):
            return True
        delta = choice.get("delta")
        if choice.get("finish_reason") is not None or not isinstance(delta, Mapping):
            return True
        if delta.get("content") or delta.get("tool_calls"):
            return True
    return False


class CliUpstream:
    """Serves requests through a driver; driver errors become replies, not exceptions."""

    def __init__(self, config: CliUpstreamConfig, *, driver: Driver | None = None) -> None:
        self.name = config.name
        self.models = config.models
        self.max_concurrency = config.max_concurrency
        self.trust_reported_usage = True  # the driver reports the CLI's own count
        self._driver = driver if driver is not None else _build_driver(config)
        self.features = self._driver.features

    def _headers(self, content_type: str, parsed: Mapping[str, Any]) -> dict[str, str]:
        headers = {"content-type": content_type}
        try:
            ignored = self._driver.ignored(parsed)
        except Exception:  # a header is not worth failing the call
            ignored = ()
        if ignored:
            headers[IGNORED_HEADER] = ",".join(ignored)
        return headers

    def _error_reply(self, status: int, body: dict[str, Any]) -> UpstreamReply:
        return UpstreamReply(
            status, {"content-type": "application/json"}, _one(compact_json(body).encode()), None
        )

    def _failure(self, exc: Exception) -> UpstreamReply:
        if isinstance(exc, DriverError):
            return self._error_reply(exc.status, exc.body())
        message = f"upstream {self.name!r} failed ({type(exc).__name__})"
        return self._error_reply(502, error_body(message, "liteaicli_upstream_error"))

    async def open(self, body: bytes, parsed: Mapping[str, Any]) -> UpstreamReply:
        if parsed.get("stream") is True:
            return await self._open_stream(parsed)
        try:
            data = compact_json(await self._driver.complete(parsed)).encode()
        except Exception as exc:
            return self._failure(exc)
        return UpstreamReply(200, self._headers("application/json", parsed), _one(data), None)

    async def _open_stream(self, parsed: Mapping[str, Any]) -> UpstreamReply:
        """Pull until the first chunk that carries something (see `_substantive`).

        The role chunk a plain-text stream sends before its run starts is held with it, so a run
        that fails before its first token (quota, the billing lock) is still a status reply.
        """
        gen: AsyncGenerator[dict[str, Any], None] | None = None
        usage = StreamUsage()
        held: list[bytes] = []
        try:
            gen = _closable(self._driver.stream(parsed, usage=usage))
            while True:
                try:
                    item = await gen.__anext__()
                except StopAsyncIteration:
                    if held:
                        break  # ended after chunks that carry nothing: they are the reply
                    raise RuntimeError("the stream ended before its first chunk") from None
                held.append(_line(item))
                if _substantive(item):
                    break
        except Exception as exc:
            if gen is not None:
                await gen.aclose()
            return self._failure(exc)
        except BaseException:
            if gen is not None:
                await gen.aclose()
            raise
        return UpstreamReply(
            200,
            self._headers("text/event-stream", parsed),
            self._chunks(gen, held),
            gen.aclose,
            usage=lambda: ReportedUsage(usage.total_tokens, usage.final),
        )

    async def _chunks(
        self, gen: AsyncGenerator[dict[str, Any], None], held: list[bytes]
    ) -> AsyncIterator[bytes]:
        async with contextlib.aclosing(gen):
            try:
                for line in held:
                    yield line
                async for item in gen:
                    yield _line(item)
            except DriverError as exc:
                raise UpstreamLost(f"upstream {self.name!r} lost mid-reply ({exc.type})") from exc
            except Exception as exc:
                raise UpstreamLost(
                    f"upstream {self.name!r} lost mid-reply ({type(exc).__name__})"
                ) from exc
            yield _DONE

    async def aclose(self) -> None:
        await self._driver.aclose()
