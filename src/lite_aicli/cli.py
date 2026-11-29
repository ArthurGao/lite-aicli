"""The `liteaicli` command line: `serve`, `connect`, `accept-risk`, `status`, `doctor`,
`hub token`, `hub serve`. No logic lives here."""

from __future__ import annotations

import asyncio
import importlib
import os
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import typer

from lite_aicli import doctor
from lite_aicli.upstreams import layer, notice
from lite_aicli.upstreams.config import load
from lite_aicli.upstreams.errors import AicliError, ConfigError

if TYPE_CHECKING:
    from lite_aicli.hub.tokens import FileTokenStore

DEFAULT_PORT = 8761  # equals lite_aicli.local.server.DEFAULT_PORT (a test pins it); the server
# module needs the `serve` extra, so `status` and `doctor` must not import it for a default.
_SERVER_MODULE = "lite_aicli.local.server"
_CLIENT_MODULE = "lite_aicli.connector.client"  # needs the `connect` extra (websockets)
_HUB_MODULE = "lite_aicli.hub.app"  # needs the `hub` extra (starlette, uvicorn, websockets)
HUB_PORT = 8760  # equals lite_aicli.hub.app.DEFAULT_PORT (a test pins it)


def _missing_extra(extra: str) -> str:
    return (
        f"the `{extra}` extra is not installed: install it with "
        f"`uv tool install 'lite-aicli[{extra}]'` or `pip install 'lite-aicli[{extra}]'`"
    )


app = typer.Typer(
    add_completion=False, no_args_is_help=True, help="Official AI CLIs as model calls"
)
ConfigOption = Annotated[
    Path | None,
    typer.Option("--config", help="Configuration file (default: $LITEAICLI_CONFIG or the user's)."),
]


def _now() -> datetime:
    return datetime.now().astimezone()


@contextmanager
def _expected_errors() -> Iterator[None]:
    """An expected failure prints its message and exits (2 bad configuration, 1 any other)."""
    try:
        yield
    except ConfigError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from None
    except AicliError as exc:
        typer.echo(f"liteaicli: {exc.message}", err=True)
        raise typer.Exit(1) from None
    except OSError as exc:
        typer.echo(f"liteaicli: {exc.strerror or type(exc).__name__}", err=True)
        raise typer.Exit(1) from None


@app.command()
def serve(
    port: Annotated[int, typer.Option(min=1, max=65535, help="Loopback port.")] = DEFAULT_PORT,
    config: ConfigOption = None,
) -> None:
    """Serve the OpenAI-compatible endpoint on this computer's loopback address."""
    with _expected_errors():
        cfg = load(config)
        _require_notice()
        server = _import_extra(_SERVER_MODULE, "serve", ("starlette", "uvicorn"))
        upstreams = layer.Upstreams(cfg)
        token = os.environ.get("LITEAICLI_LOCAL_TOKEN") or None
        server.run(upstreams, port=port, local_token=token)


@app.command()
def connect(config: ConfigOption = None) -> None:
    """Dial out to the hub and serve its requests until stopped (Ctrl-C). Opens no port."""
    with _expected_errors():
        cfg = load(config)
        _require_notice()
        client = _import_extra(_CLIENT_MODULE, "connect", ("websockets",))
        client.dial_url(cfg.hub)
        token = client.read_token(cfg, os.environ)
        upstreams = layer.Upstreams(cfg)
        code = asyncio.run(
            client.run_until_signalled(
                cfg,
                token=token,
                upstreams=upstreams,
                on_status=_status,
                state_dir=layer.default_state_dir(),
            )
        )
    raise typer.Exit(code)


def _status(line: str) -> None:
    typer.echo(f"liteaicli: {line}", err=True)


def _require_notice() -> None:
    if notice.accepted_on(layer.default_state_dir()) is None:
        typer.echo(f"{notice.NOTICE}\n{notice.NOT_ACCEPTED}", err=True)
        raise typer.Exit(2)


def _import_extra(module: str, extra: str, packages: tuple[str, ...]) -> Any:
    """Import a module that needs an extra; a missing extra is a message and exit 1."""
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        name = exc.name or ""
        if name.split(".")[0] not in packages and name != module:
            raise
        typer.echo(_missing_extra(extra), err=True)
        raise typer.Exit(1) from None


@app.command("accept-risk")
def accept_risk() -> None:
    """Print the risk notice and record that you accept it (needed once before first use)."""
    with _expected_errors():
        path = notice.accept(layer.default_state_dir(), _now().date())
    typer.echo(f"{notice.NOTICE}\naccepted: recorded in {path}")


@app.command()
def status(config: ConfigOption = None) -> None:
    """Today's requests and tokens against the caps, the last requests, and the connector."""
    with _expected_errors():
        cfg = load(config)
        for line in doctor.status_report(cfg, layer.default_state_dir(), _now):
            typer.echo(line)


@app.command("doctor")
def doctor_command(config: ConfigOption = None) -> None:
    """Check the configuration, the files' modes and each upstream; exit 1 if a check fails."""
    with _expected_errors():
        checks = doctor.run_checks(config, environ=os.environ)
    for check in checks:
        typer.echo(f"{f'[{check.status}]':<6} {check.name}: {check.detail}")
    if any(check.status == "fail" for check in checks):
        raise typer.Exit(1)


hub_app = typer.Typer(no_args_is_help=True, help="The hub that connectors dial out to.")
token_app = typer.Typer(no_args_is_help=True, help="Pairing tokens: create, list, revoke.")
hub_app.add_typer(token_app, name="token")
app.add_typer(hub_app, name="hub")
TokenFileOption = Annotated[
    Path | None,
    typer.Option("--file", help="Token file (default: hub-tokens.json in the state directory)."),
]


@contextmanager
def _token_store(file: Path | None) -> Iterator[FileTokenStore]:
    """The token file's store; its expected errors print and exit (2 bad input, 1 any other)."""
    from lite_aicli.hub import tokens  # not at import time: `liteaicli serve` never loads the hub

    path = file if file is not None else layer.default_state_dir() / tokens.DEFAULT_FILE
    try:
        yield tokens.FileTokenStore(path)
    except tokens.TokenInputError as exc:
        typer.echo(f"liteaicli: {exc}", err=True)
        raise typer.Exit(2) from None
    except tokens.TokenFileError as exc:
        typer.echo(f"liteaicli: {exc}", err=True)
        raise typer.Exit(1) from None
    except OSError as exc:
        where = f"{exc.filename}: " if exc.filename else ""
        typer.echo(f"liteaicli: {where}{exc.strerror or type(exc).__name__}", err=True)
        raise typer.Exit(1) from None


@token_app.command("create")
def token_create(
    account: Annotated[str, typer.Option("--account", help="The account the token pairs.")],
    label: Annotated[str, typer.Option("--label", help="A note, e.g. the computer.")] = "",
    file: TokenFileOption = None,
) -> None:
    """Create a pairing token for an account and print it (shown only this once)."""
    from lite_aicli.hub.tokens import token_id

    with _token_store(file) as store:
        token = store.add(account, label)
    typer.echo(token)
    typer.echo(
        f"liteaicli: created token {token_id(token)} for account {account}; it is shown only now "
        "and cannot be shown again",
        err=True,
    )


@token_app.command("list")
def token_list(file: TokenFileOption = None) -> None:
    """List the pairing tokens: id, account, label, created, last seen (never a secret)."""
    with _token_store(file) as store:
        entries = store.entries()
    if not entries:
        typer.echo("no pairing tokens")
        return
    rows = [("ID", "ACCOUNT", "LABEL", "CREATED", "LAST SEEN")] + [
        (
            e.id,
            e.account,
            e.label,
            e.created.isoformat(),
            "never" if e.last_seen is None else e.last_seen.isoformat(),
        )
        for e in entries
    ]
    widths = [max(len(v) for v in column) for column in zip(*rows, strict=True)]
    for row in rows:  # the last column is never empty, so rstrip() only drops its padding
        typer.echo("  ".join(v.ljust(w) for v, w in zip(row, widths, strict=True)).rstrip())


@token_app.command("revoke")
def token_revoke(
    token_id: Annotated[str, typer.Argument(metavar="ID", help="The id `list` shows.")],
    file: TokenFileOption = None,
) -> None:
    """Revoke a pairing token; a hub holding its connection closes it within one ping."""
    with _token_store(file) as store:
        removed = store.revoke(token_id)
    if not removed:
        typer.echo(f"liteaicli: no token with id {token_id}", err=True)
        raise typer.Exit(1)
    typer.echo(f"revoked {token_id}")


@hub_app.command("serve")
def hub_serve(
    host: Annotated[
        str, typer.Option("--host", help="Loopback address: 127.0.0.1 or ::1.")
    ] = "127.0.0.1",
    port: Annotated[int, typer.Option(min=1, max=65535, help="Loopback port.")] = HUB_PORT,
    tokens: Annotated[
        Path | None,
        typer.Option("--tokens", help="Token file (default: the one `hub token` uses)."),
    ] = None,
) -> None:
    """Serve the hub alone on loopback: /connect and the facade. The facade key comes from
    LITEAICLI_FACADE_KEY (at least 32 characters)."""
    hub = _import_extra(_HUB_MODULE, "hub", ("starlette", "uvicorn", "websockets", "anyio"))
    from lite_aicli.hub import tokens as token_module

    key = os.environ.get("LITEAICLI_FACADE_KEY") or None
    try:
        hub.check_serve(host, port, key)
    except ValueError as exc:
        typer.echo(f"liteaicli: {exc}", err=True)
        raise typer.Exit(2) from None
    path = tokens if tokens is not None else layer.default_state_dir() / token_module.DEFAULT_FILE
    with _expected_errors():
        hub.run(path, facade_key=key, host=host, port=port)


def main() -> None:
    app()
