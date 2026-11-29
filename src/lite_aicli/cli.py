"""The `liteaicli` command line: `serve`, `connect`, `accept-risk`, `status`, `doctor`. No logic
lives here."""

from __future__ import annotations

import asyncio
import importlib
import os
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any

import typer

from lite_aicli import doctor
from lite_aicli.upstreams import layer, notice
from lite_aicli.upstreams.config import load
from lite_aicli.upstreams.errors import AicliError, ConfigError

DEFAULT_PORT = 8761  # equals lite_aicli.local.server.DEFAULT_PORT (a test pins it); the server
# module needs the `serve` extra, so `status` and `doctor` must not import it for a default.
_SERVER_MODULE = "lite_aicli.local.server"
_CLIENT_MODULE = "lite_aicli.connector.client"  # needs the `connect` extra (websockets)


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
            client.run_until_signalled(cfg, token=token, upstreams=upstreams, on_status=_status)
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
    """Today's requests and tokens against the caps, and the last requests."""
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


def main() -> None:
    app()
