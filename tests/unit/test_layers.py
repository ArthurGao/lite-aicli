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


def test_importing_the_package_loads_nothing_heavy_and_exposes_local_lazily() -> None:
    code = (
        "import lite_aicli, sys;"
        "heavy = {'claude_agent_sdk', 'httpx', 'starlette', 'uvicorn', 'anyio'};"
        "print(sorted(m for m in sys.modules if m.split('.')[0] in heavy), "
        "'lite_aicli.local' in sys.modules);"
        "print(lite_aicli.Local.__name__, lite_aicli.UpstreamError.__name__, "
        "lite_aicli.BadRequest.__name__, lite_aicli.UpstreamLost.__name__);"
        "print(sorted(m for m in sys.modules if m.split('.')[0] in "
        "{'claude_agent_sdk', 'starlette', 'uvicorn'}))"
    )
    first, second, third = _run(code).splitlines()
    assert first == "[] False"
    assert second == "Local UpstreamError BadRequest UpstreamLost"
    assert third == "[]"


def test_from_import_local_works_and_unknown_names_raise() -> None:
    code = (
        "from lite_aicli import Local, AicliError;"
        "import lite_aicli;"
        "print(Local.__module__, AicliError.__module__);"
        "\ntry:\n    lite_aicli.Nope\nexcept AttributeError as e:\n    print(e)"
    )
    first, second = _run(code).splitlines()
    assert first == "lite_aicli.local.library lite_aicli.upstreams.errors"
    assert second == "module 'lite_aicli' has no attribute 'Nope'"


def test_local_may_import_upstreams_only() -> None:
    code = (
        "import lite_aicli.local.library, sys;"
        "print(sorted(m for m in sys.modules if m.startswith(('lite_aicli.connector', "
        "'lite_aicli.hub', 'lite_aicli.drivers')) or m.split('.')[0] in "
        "{'claude_agent_sdk', 'starlette', 'uvicorn'}))"
    )
    assert _run(code) == "[]"


def test_the_local_server_imports_no_other_entrance_or_driver() -> None:
    code = (
        "import lite_aicli.local.server, sys;"
        "print(sorted(m for m in sys.modules if m.startswith(('lite_aicli.connector', "
        "'lite_aicli.hub', 'lite_aicli.drivers')) "
        "or m.split('.')[0] in {'claude_agent_sdk', 'uvicorn'}))"
    )
    assert _run(code) == "[]"


def test_importing_the_local_package_does_not_load_the_server() -> None:
    code = (
        "import lite_aicli.local, lite_aicli.local.library, sys;"
        "print(sorted(m for m in sys.modules if m == 'lite_aicli.local.server' "
        "or m.split('.')[0] in {'starlette', 'uvicorn'}))"
    )
    assert _run(code) == "[]"


def test_the_cli_and_doctor_load_neither_the_sdk_nor_the_server() -> None:
    code = (
        "import lite_aicli.cli, lite_aicli.doctor, sys;"
        "print(sorted(m for m in sys.modules if m.startswith(('lite_aicli.local', "
        "'lite_aicli.connector', 'lite_aicli.hub', 'lite_aicli.drivers')) or "
        "m.split('.')[0] in {'claude_agent_sdk', 'starlette', 'uvicorn'}))"
    )
    assert _run(code) == "[]"


def test_the_protocol_package_loads_nothing_third_party_or_from_the_package() -> None:
    code = (  # modules loaded at interpreter start (pywin32 on Windows) are not the package's
        "import sys; base = set(sys.modules);"
        "import lite_aicli.protocol, sys;"
        "std = set(sys.stdlib_module_names);"
        "print(sorted(m for m in sys.modules if m.startswith('lite_aicli') and "
        "not m.startswith('lite_aicli.protocol') and m != 'lite_aicli'));"
        "print(sorted(m for m in sys.modules if m.split('.')[0] not in std and m not in base "
        "and not m.startswith(('lite_aicli', '_')) and m != 'lite_aicli'))"
    )
    first, second = _run(code).splitlines()
    assert first == "[]"
    assert second == "[]"


def test_the_connector_imports_only_protocol_and_upstreams_from_the_package() -> None:
    code = (
        "import lite_aicli.connector, lite_aicli.connector.session, sys;"
        "print(sorted(m for m in sys.modules if m.startswith(('lite_aicli.hub', "
        "'lite_aicli.local', 'lite_aicli.drivers')) or m.split('.')[0] in "
        "{'claude_agent_sdk', 'starlette', 'uvicorn', 'websockets'}))"
    )
    assert _run(code) == "[]"


def test_the_connector_client_imports_no_other_entrance_hub_or_driver() -> None:
    code = (
        "import lite_aicli.connector.client, sys;"
        "print(sorted(m for m in sys.modules if m.startswith(('lite_aicli.hub', "
        "'lite_aicli.local', 'lite_aicli.drivers')) or m.split('.')[0] in "
        "{'claude_agent_sdk', 'starlette', 'uvicorn'}))"
    )
    assert _run(code) == "[]"


def test_the_hub_imports_only_protocol_from_the_package() -> None:
    code = (
        "import lite_aicli.hub, lite_aicli.hub.tokens, sys;"
        "print(sorted(m for m in sys.modules if m.startswith('lite_aicli.') and not "
        "m.startswith(('lite_aicli.hub', 'lite_aicli.protocol', 'lite_aicli.common'))));"
        "print(sorted(m for m in sys.modules if m.split('.')[0] in "
        "{'claude_agent_sdk', 'httpx', 'anyio', 'websockets'}))"
    )
    first, second = _run(code).splitlines()
    assert first == "[]"
    assert second == "[]"


def test_the_hub_package_and_its_token_module_load_no_server() -> None:
    code = (
        "import lite_aicli.hub, lite_aicli.hub.tokens, sys;"
        "print(sorted(m for m in sys.modules if m in "
        "{'lite_aicli.hub.connect', 'lite_aicli.hub.registry'} or m.split('.')[0] in "
        "{'starlette', 'uvicorn', 'anyio', 'websockets'}));"
        "print(lite_aicli.hub.Registry.__module__, lite_aicli.hub.connect_route.__module__)"
    )
    first, second = _run(code).splitlines()
    assert first == "[]"
    assert second == "lite_aicli.hub.registry lite_aicli.hub.connect"


def test_the_hub_endpoint_and_registry_import_no_driver_upstream_entrance_or_connector() -> None:
    code = (
        "import lite_aicli.hub.connect, lite_aicli.hub.registry, sys;"
        "print(sorted(m for m in sys.modules if m.startswith('lite_aicli.') and not "
        "m.startswith(('lite_aicli.hub', 'lite_aicli.protocol', 'lite_aicli.common'))));"
        "print(sorted(m for m in sys.modules if m.split('.')[0] in {'claude_agent_sdk', 'httpx'}))"
    )
    first, second = _run(code).splitlines()
    assert first == "[]"
    assert second == "[]"


def test_the_hub_registry_loads_no_server_library() -> None:
    code = (
        "import lite_aicli.hub.registry, sys;"
        "print(sorted(m for m in sys.modules if m.split('.')[0] in "
        "{'starlette', 'uvicorn', 'anyio', 'websockets'}))"
    )
    assert _run(code) == "[]"


def test_the_facade_and_hub_app_import_only_hub_and_protocol_from_the_package() -> None:
    code = (
        "import lite_aicli.hub.app, lite_aicli.hub.facade, sys;"
        "print(sorted(m for m in sys.modules if m.startswith('lite_aicli.') and not "
        "m.startswith(('lite_aicli.hub', 'lite_aicli.protocol', 'lite_aicli.common'))));"
        "print(sorted(m for m in sys.modules if m.split('.')[0] in {'claude_agent_sdk', 'httpx'}));"
        "print(lite_aicli.hub.Hub.__module__)"
    )
    first, second, third = _run(code).splitlines()
    assert first == "[]"
    assert second == "[]"
    assert third == "lite_aicli.hub.app"


def test_the_hub_package_loads_neither_the_facade_nor_the_app_until_asked() -> None:
    code = (
        "import lite_aicli.hub, lite_aicli.hub.tokens, sys;"
        "print(sorted(m for m in sys.modules if m in "
        "{'lite_aicli.hub.app', 'lite_aicli.hub.facade'}))"
    )
    assert _run(code) == "[]"


def test_common_loads_nothing_third_party_or_from_the_package() -> None:
    code = (  # modules loaded at interpreter start (pywin32 on Windows) are not the package's
        "import sys; base = set(sys.modules);"
        "import lite_aicli.common, sys;"
        "std = set(sys.stdlib_module_names);"
        "print(sorted(m for m in sys.modules if m.startswith('lite_aicli.') "
        "and m != 'lite_aicli.common'));"
        "print(sorted(m for m in sys.modules if m.split('.')[0] not in std and m not in base "
        "and not m.startswith(('lite_aicli', '_'))))"
    )
    first, second = _run(code).splitlines()
    assert first == "[]"
    assert second == "[]"


def test_the_hub_exports_exactly_its_lazily_loaded_names() -> None:
    import lite_aicli.hub as hub

    assert hub.__all__ == sorted(hub._WHERE)


def test_the_drivers_import_nothing_else_from_the_package() -> None:
    code = (
        "import lite_aicli.drivers, lite_aicli.drivers.base, lite_aicli.drivers.wire, "
        "lite_aicli.drivers.claude, lite_aicli.drivers.claude.driver, "
        "lite_aicli.drivers.claude.prompt, lite_aicli.drivers.claude.runner, sys;"
        "print(sorted(m for m in sys.modules if m.startswith('lite_aicli') and "
        "m != 'lite_aicli' and not m.startswith('lite_aicli.drivers')))"
    )
    assert _run(code) == "[]"
