import subprocess
import sys

from lite_aicli.drivers.base import DriverError


def _run(code: str) -> str:
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    return out.stdout.strip()


def test_base_and_wire_load_only_the_standard_library() -> None:
    code = (
        "import lite_aicli.drivers.base, lite_aicli.drivers.wire, sys;"
        "print(sorted(m for m in sys.modules if m.split('.')[0] in "
        "{'claude_agent_sdk', 'anyio', 'httpx', 'pydantic', 'starlette', 'websockets'}))"
    )
    assert _run(code) == "[]"


def test_importing_the_drivers_package_does_not_load_the_sdk() -> None:
    code = "import lite_aicli.drivers, sys; print('claude_agent_sdk' in sys.modules)"
    assert _run(code) == "False"


def test_driver_error_body_is_openai_shaped() -> None:
    assert DriverError(400, "invalid_request_error", "bad").body() == {
        "error": {"message": "bad", "type": "invalid_request_error", "param": None, "code": None}
    }


def test_the_claude_prompt_module_does_not_load_the_sdk_or_anyio() -> None:
    code = (
        "import lite_aicli.drivers.claude.prompt, sys;"
        "print(sorted(m for m in sys.modules if m.split('.')[0] in {'claude_agent_sdk', 'anyio'}))"
    )
    assert _run(code) == "[]"


def test_importing_the_upstreams_package_loads_no_server_or_sdk() -> None:
    code = (
        "import lite_aicli.upstreams, lite_aicli.upstreams.config, "
        "lite_aicli.upstreams.errors, sys;"
        "print(sorted(m for m in sys.modules if m.split('.')[0] in "
        "{'claude_agent_sdk', 'starlette', 'uvicorn'}))"
    )
    assert _run(code) == "[]"


def test_upstream_errors_load_only_the_standard_library() -> None:
    code = (
        "import lite_aicli.upstreams.errors, sys;"
        "print(sorted(m for m in sys.modules if m.startswith('lite_aicli.drivers') "
        "or m.split('.')[0] in {'httpx', 'anyio', 'claude_agent_sdk'}))"
    )
    assert _run(code) == "[]"


def test_importing_the_cli_upstream_does_not_load_the_sdk_until_one_is_built() -> None:
    code = (
        "import lite_aicli.upstreams.cli as cli, sys;"
        "from lite_aicli.upstreams.config import CliUpstreamConfig;"
        "print('claude_agent_sdk' in sys.modules);"
        "cli.CliUpstream(CliUpstreamConfig(name='n', driver='claude', models=('m',)));"
        "print('claude_agent_sdk' in sys.modules)"
    )
    assert _run(code).split() == ["False", "True"]
