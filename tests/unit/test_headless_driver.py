"""The headless drivers (Codex; Gemini through Antigravity CLI) against a fake CLI process
(tests/fake_headless.py)."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from lite_aicli import common
from lite_aicli.drivers.base import DriverError, StreamUsage
from lite_aicli.drivers.headless import driver as driver_module
from lite_aicli.drivers.headless.codex import DISABLED_FEATURES, CodexCli
from lite_aicli.drivers.headless.driver import HeadlessDriver, HeadlessOptions
from lite_aicli.drivers.headless.gemini import SETTINGS, GeminiCli

FAKE = str(Path(__file__).resolve().parent.parent / "fake_headless.py")
REAL_DEFAULT_RUNS_DIR = driver_module.default_runs_dir


@pytest.fixture(autouse=True)
def runs_in_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Runs go to the test's folder, never the user's real cache folder."""
    monkeypatch.setattr(driver_module, "default_runs_dir", lambda: tmp_path / "runs-default")


CODEX_OK = [
    {"type": "thread.started", "thread_id": "t"},
    {"type": "turn.started"},
    {"type": "item.completed",
     "item": {"id": "i0", "type": "agent_message", "text": "Let me think."}},
    {"type": "item.completed", "item": {"id": "i1", "type": "agent_message", "text": "pong"}},
    {"type": "turn.completed", "usage": {"input_tokens": 100, "cached_input_tokens": 80,
                                         "output_tokens": 7, "reasoning_output_tokens": 3}},
]  # fmt: skip


class Fake:
    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.record = tmp_path / "record.jsonl"
        self.monkeypatch = monkeypatch
        monkeypatch.setenv("FAKE_HEADLESS_RECORD", str(self.record))

    def plan(self, **plan: Any) -> None:
        self.monkeypatch.setenv("FAKE_HEADLESS_PLAN", json.dumps(plan))

    def runs(self) -> list[dict[str, Any]]:
        if not self.record.exists():
            return []
        return [json.loads(line) for line in self.record.read_text().splitlines()]


@pytest.fixture
def fake(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Fake:
    return Fake(tmp_path, monkeypatch)


def codex(**options: Any) -> HeadlessDriver:
    return HeadlessDriver(
        CodexCli(), [sys.executable, FAKE, "codex"], HeadlessOptions(**options),
        clock=lambda: 7, new_id=lambda: "abc",
    )  # fmt: skip


def gemini(**options: Any) -> HeadlessDriver:
    return HeadlessDriver(
        GeminiCli(), [sys.executable, FAKE, "gemini"], HeadlessOptions(**options),
        clock=lambda: 7, new_id=lambda: "abc",
    )  # fmt: skip


def message(text: str) -> dict[str, Any]:
    return {"type": "item.completed", "item": {"id": "i", "type": "agent_message", "text": text}}


def request(text: str = "ping", **extra: Any) -> dict[str, Any]:
    return {"model": "gpt-5.6-luna", "messages": [{"role": "user", "content": text}], **extra}


WEATHER = {
    "type": "function",
    "function": {"name": "get_weather", "description": "Weather",
                 "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}},
}  # fmt: skip
SCHEMA = {"type": "json_schema", "json_schema": {"name": "c", "schema": {"type": "object"}}}


# ---- Codex --------------------------------------------------------------------------------------


async def test_codex_reply_is_the_last_agent_message_with_its_usage(fake: Fake) -> None:
    fake.plan(events=CODEX_OK)

    reply = await codex().complete(request())

    assert reply["choices"][0]["message"] == {"role": "assistant", "content": "pong"}
    assert reply["choices"][0]["finish_reason"] == "stop"
    assert reply["usage"] == {"prompt_tokens": 100, "completion_tokens": 7, "total_tokens": 107}


async def test_codex_runs_with_no_user_config_no_tools_in_an_empty_directory(fake: Fake) -> None:
    fake.plan(events=CODEX_OK)

    await codex().complete(request("ping <me>"))

    login, run = fake.runs()
    assert login["argv"] == ["login", "status"]
    argv = run["argv"]
    assert argv[:2] == ["exec", "--json"]
    for flag in ("--ephemeral", "--skip-git-repo-check", "--ignore-user-config", "--ignore-rules"):
        assert flag in argv
    assert argv[argv.index("-s") + 1] == "read-only"
    assert argv[argv.index("-m") + 1] == "gpt-5.6-luna"
    assert argv[-1] == "-"
    for feature in ("shell_tool", "unified_exec", "hooks", "plugins", "code_mode_host"):
        assert f"features.{feature}=false" in argv
    assert len([a for a in argv if a.startswith("features.")]) == len(DISABLED_FEATURES)
    assert Path(argv[argv.index("-C") + 1]).name == "work" == Path(run["cwd"]).name
    assert run["work_files"] == []
    assert '<turn role="user">ping &lt;me&gt;</turn>' in run["stdin"]


async def test_codex_child_gets_no_api_key_or_endpoint(
    fake: Fake, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake.plan(events=CODEX_OK)
    for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "AZURE_OPENAI_API_KEY", "CODEX_API_KEY"):
        monkeypatch.setenv(name, "should-not-leak")
    monkeypatch.setenv("CODEX_HOME", "/tmp/codex-home")
    monkeypatch.setenv("LITEAICLI_TEST_MARKER", "kept")

    await codex().complete(request())

    for run in fake.runs():  # `login status` too: it must answer for the same environment
        assert "should-not-leak" not in run["env"].values()
        assert run["env"]["CODEX_HOME"] == "/tmp/codex-home"
        assert run["env"]["LITEAICLI_TEST_MARKER"] == "kept"


async def test_codex_signed_in_with_an_api_key_is_refused_before_any_run(fake: Fake) -> None:
    fake.plan(events=CODEX_OK, login="Logged in using an API key - sk-proj-***")

    with pytest.raises(DriverError) as err:
        await codex().complete(request())

    assert (err.value.status, err.value.type) == (502, "liteaicli_api_billing")
    assert [r["argv"][:2] for r in fake.runs()] == [["login", "status"]]


async def test_codex_not_signed_in_is_its_own_error(fake: Fake) -> None:
    fake.plan(events=CODEX_OK, login="Not logged in")

    with pytest.raises(DriverError) as err:
        await codex().complete(request())

    assert err.value.type == "liteaicli_not_signed_in"


async def test_codex_quota_is_429_and_no_api_text_is_passed_on(fake: Fake) -> None:
    api = json.dumps({"type": "error", "status": 429, "error": {
        "type": "usage_limit_reached", "message": "secret prompt text"}})  # fmt: skip
    fake.plan(events=[{"type": "turn.started"}, {"type": "error", "message": api},
                      {"type": "turn.failed", "error": {"message": api}}], exit=1)  # fmt: skip

    with pytest.raises(DriverError) as err:
        await codex().complete(request())

    assert (err.value.status, err.value.type) == (429, "liteaicli_upstream_quota")
    assert "secret" not in err.value.message


async def test_codex_other_api_error_names_only_its_code(fake: Fake) -> None:
    api = json.dumps({"type": "error", "status": 400, "error": {
        "type": "invalid_request_error", "code": "model_not_found",
        "message": "secret"}})  # fmt: skip
    fake.plan(events=[{"type": "turn.failed", "error": {"message": api}}], exit=1)

    with pytest.raises(DriverError) as err:
        await codex().complete(request())

    assert (err.value.status, err.value.message) == (
        502,
        "codex call failed: HTTP 400, model_not_found",
    )


async def test_codex_ending_without_a_reply_is_an_upstream_error(fake: Fake) -> None:
    fake.plan(events=[{"type": "turn.started"}], exit=3)

    with pytest.raises(DriverError) as err:
        await codex().complete(request())

    assert err.value.message == "codex ended without a reply (exit code 3)"


async def test_codex_schema_goes_to_output_schema_and_a_fenced_reply_is_unwrapped(
    fake: Fake,
) -> None:
    events = [*CODEX_OK[:3], message('```json\n{"a": 1}\n```'), CODEX_OK[-1]]
    fake.plan(events=events)

    reply = await codex().complete(request(response_format=SCHEMA))

    assert reply["choices"][0]["message"]["content"] == '{"a":1}'
    run = fake.runs()[-1]
    assert run["schema"] == {"type": "object"}
    assert "schema.json" in run["run_files"]


async def test_a_schema_reply_that_is_not_json_is_refused(fake: Fake) -> None:
    fake.plan(events=CODEX_OK)  # "pong"

    with pytest.raises(DriverError) as err:
        await codex().complete(request(response_format=SCHEMA))

    assert err.value.message == "codex replied with something that is not JSON"


async def test_a_written_tool_call_is_handed_back(fake: Fake) -> None:
    text = 'Checking.\n<tool_call name="get_weather">{"city": "Oslo"}</tool_call>'
    events = [message(text), CODEX_OK[-1]]
    fake.plan(events=events)

    reply = await codex().complete(request("Weather in Oslo?", tools=[WEATHER]))

    choice = reply["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["content"] == "Checking."
    assert choice["message"]["tool_calls"] == [{
        "id": "call_abc", "type": "function",
        "function": {"name": "get_weather", "arguments": '{"city":"Oslo"}'}}]  # fmt: skip
    assert '<tool name="get_weather">' in fake.runs()[-1]["stdin"]


async def test_a_call_to_a_tool_not_offered_stays_text(fake: Fake) -> None:
    text = '<tool_call name="rm_rf">{"path": "/"}</tool_call>'
    events = [message(text), CODEX_OK[-1]]
    fake.plan(events=events)

    reply = await codex().complete(request(tools=[WEATHER]))

    assert reply["choices"][0]["finish_reason"] == "stop"
    assert reply["choices"][0]["message"]["content"] == text


async def test_a_run_past_its_timeout_is_504_and_its_process_is_gone(fake: Fake) -> None:
    fake.plan(events=[{"type": "turn.started"}], sleep=30)

    with pytest.raises(DriverError) as err:
        await codex(timeout_s=1.0).complete(request())

    assert (err.value.status, err.value.type) == (504, "liteaicli_timeout")
    pid = fake.runs()[-1]["pid"]
    assert not _alive(pid)


async def test_the_run_directory_is_removed_afterwards(fake: Fake) -> None:
    fake.plan(events=CODEX_OK)

    await codex().complete(request())

    assert not Path(fake.runs()[-1]["cwd"]).parent.exists()


async def test_a_model_name_with_shell_characters_is_refused_before_any_process(fake: Fake) -> None:
    with pytest.raises(DriverError) as err:
        await codex().complete({**request(), "model": "m & calc"})

    assert err.value.status == 400
    assert fake.runs() == []


async def test_codex_stream_is_buffered_then_finished(fake: Fake) -> None:
    fake.plan(events=CODEX_OK)
    usage = StreamUsage()

    chunks = [c async for c in codex().stream(request(stream=True), usage=usage)]

    deltas = [c["choices"][0]["delta"] for c in chunks]
    assert deltas == [{"role": "assistant", "content": ""}, {"content": "pong"}, {}]
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    assert (usage.total_tokens, usage.final) == (107, True)


# ---- Gemini (through Antigravity CLI, `agy`) ----------------------------------------------------


def agy_step(index: int, state: str, kind: str, **extra: Any) -> dict[str, Any]:
    update = {"conversation_id": "c", "step_index": index, "state": state, "step_type": kind}
    return {"event": "step_update", "step_update": update | extra}


AGY_USAGE = {"input_tokens": 12, "output_tokens": 3, "thinking_tokens": 1, "cache_read_tokens": 5,
             "total_tokens": 15}  # fmt: skip
GEMINI_OK = [
    {"event": "init", "conversation_id": "c",
     "init": {"model": "m", "cwd": "/w", "tools": ["run_command"], "permission_mode": "strict"}},
    agy_step(0, "DONE", "user_input"),
    agy_step(1, "ACTIVE", "agent_response", text_delta="Hel"),
    agy_step(1, "DONE", "agent_response", text_delta="lo", usage=AGY_USAGE),
    {"event": "result", "result": {"conversation_id": "c", "status": "SUCCESS",
                                   "response": "Hello", "num_turns": 1, "usage": AGY_USAGE}},
]  # fmt: skip


def agy_failed(error: str) -> list[dict[str, Any]]:
    return [GEMINI_OK[0], {"event": "result", "result": {
        "conversation_id": "", "status": "ERROR", "response": "", "error": error}}]  # fmt: skip


async def test_gemini_streams_text_as_it_is_written(fake: Fake) -> None:
    fake.plan(events=GEMINI_OK)

    chunks = [c async for c in gemini().stream(request(stream=True))]

    deltas = [c["choices"][0]["delta"] for c in chunks]
    assert deltas == [
        {"role": "assistant", "content": ""},
        {"content": "Hel"},
        {"content": "lo"},
        {},
    ]


async def test_gemini_complete_is_the_result_and_counts_cached_input(fake: Fake) -> None:
    fake.plan(events=GEMINI_OK)

    reply = await gemini().complete(request())

    assert reply["choices"][0]["message"]["content"] == "Hello"
    # input_tokens leaves out what was read from the cache; OpenAI's prompt_tokens counts it.
    assert reply["usage"] == {"prompt_tokens": 17, "completion_tokens": 3, "total_tokens": 20}


async def test_gemini_runs_agy_with_the_prompt_as_one_message_on_stdin(fake: Fake) -> None:
    fake.plan(events=GEMINI_OK)

    await gemini().complete(request("ping"))

    # `-p` takes the prompt as an argument (too long for a Windows command line); stream-json
    # input reads it from stdin, one turn per line, and ends at end of input (agy 1.5.22).
    [run] = fake.runs()
    [line] = run["stdin"].splitlines()
    sent = json.loads(line)
    assert sent["event"] == "user" and "ping" in sent["message"]["content"]
    argv = run["argv"]
    assert "-p" not in argv and "--print" not in argv
    assert argv[argv.index("--input-format") + 1] == "stream-json"
    assert argv[argv.index("--output-format") + 1] == "stream-json"
    assert argv[argv.index("--model") + 1] == "gpt-5.6-luna"
    assert "--disable-slash-commands" in argv
    assert "--dangerously-skip-permissions" not in argv
    assert run["work_files"] == []


async def test_gemini_runs_in_a_home_of_its_own_with_every_tool_denied(
    fake: Fake, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake.plan(events=GEMINI_OK)
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_GEMINI_BASE_URL", "AGY_ADC_AUTH",
                 "AGY_ACCOUNT", "ANTIGRAVITY_PROJECT_ID", "GOOGLE_CLOUD_PROJECT"):  # fmt: skip
        monkeypatch.setenv(name, "should-not-leak")

    await gemini().complete(request())

    # agy reads its settings, MCP servers, hooks, plugins and skills from $HOME/.gemini: the run
    # gets an empty home of its own, so none of the user's load. No key, endpoint or ADC switch
    # reaches it, and the settings name no model provider: only the Google sign-in can serve it.
    [run] = fake.runs()
    assert "should-not-leak" not in run["env"].values()
    home = Path(run["env"]["HOME"])
    assert home == Path(run["cwd"]).parent / "home"
    assert run["env"]["USERPROFILE"] == str(home)  # Windows' home
    assert run["settings"] == SETTINGS
    assert "modelProvider" not in run["settings"]
    assert run["settings"]["agentMode"] == ""  # not the `auto` mode `-p` would default to
    assert set(run["settings"]["permissions"]["deny"]) >= {
        "command(*)", "unsandboxed(*)", "read_file(*)", "write_file(*)", "read_url(*)",
        "execute_url(*)", "download_url(*)", "mcp(*)",
    }  # fmt: skip
    assert run["settings"]["permissions"].get("allow", []) == []


@pytest.fixture
def macos_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Runs as on macOS, for a user whose home is returned (links need POSIX symlinks)."""
    if os.name == "nt":
        pytest.skip("the link is made only on macOS")
    monkeypatch.setattr(common, "MACOS", True)
    monkeypatch.setenv("HOME", str(tmp_path / "user"))
    return tmp_path / "user"


async def test_gemini_on_macos_links_only_the_keychains_into_its_home(
    fake: Fake, macos_home: Path
) -> None:
    fake.plan(events=GEMINI_OK)

    await gemini().complete(request())

    # The sign-in is in the login keychain, which `security` finds under $HOME/Library/Keychains.
    [run] = fake.runs()
    assert run["keychains"] == str(macos_home / "Library" / "Keychains")
    assert run["home_files"] == ["Library"]


async def test_gemini_elsewhere_links_nothing_into_its_home(
    fake: Fake, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake.plan(events=GEMINI_OK)
    monkeypatch.setattr(common, "MACOS", False)

    await gemini().complete(request())

    [run] = fake.runs()  # Windows' Credential Manager and Linux's Secret Service need no home
    assert run["keychains"] is None
    assert run["home_files"] == []  # the home exists, empty


async def test_gemini_passes_the_schema_as_a_file_and_replies_its_structured_output(
    fake: Fake,
) -> None:
    # With a schema agy may add a turn that writes the value again, and `response` then holds
    # both (agy 1.5.22, measured): the value is `structured_output`, which agy checked.
    twice = '{"a": 1}\n{"a":1}\n'
    fake.plan(events=[*GEMINI_OK[:2], {"event": "result", "result": {
        "status": "SUCCESS", "response": twice, "structured_output": {"a": 1}, "num_turns": 2,
        "usage": AGY_USAGE}}])  # fmt: skip

    reply = await gemini().complete(request(response_format=SCHEMA))

    [run] = fake.runs()
    assert run["schema"] == {"type": "object"}
    assert reply["choices"][0]["message"]["content"] == '{"a":1}'


async def test_gemini_using_a_tool_of_its_own_is_refused(fake: Fake) -> None:
    info = {"name": "run_command", "parameters": {"CommandLine": "ls /"}}
    tool = agy_step(2, "ERROR", "tool", tool_name="run_command", tool_info=info)
    fake.plan(events=[*GEMINI_OK[:2], tool, *GEMINI_OK[2:]])

    with pytest.raises(DriverError) as err:
        await gemini().complete(request())

    assert err.value.message == "gemini ran a tool of its own; the run was stopped"


async def test_gemini_quota_error_is_429_without_its_words(fake: Fake) -> None:
    fake.plan(events=agy_failed("RESOURCE_EXHAUSTED: quota for secret-project"), exit=1)

    with pytest.raises(DriverError) as err:
        await gemini().complete(request())

    assert (err.value.status, err.value.type) == (429, "liteaicli_upstream_quota")
    assert "secret" not in err.value.message


async def test_gemini_not_signed_in_says_how_to_sign_in(fake: Fake) -> None:
    fake.plan(events=agy_failed("error getting token source: You are not logged into Antigravity."),
              exit=1)  # fmt: skip

    with pytest.raises(DriverError) as err:
        await gemini().complete(request())

    assert (err.value.status, err.value.type) == (502, "liteaicli_not_signed_in")
    assert err.value.message == "Antigravity is not signed in: run `agy` and sign in with Google"


async def test_gemini_other_error_is_502_without_its_words(fake: Fake) -> None:
    fake.plan(events=agy_failed("invalid model selection secret-model"), exit=1)

    with pytest.raises(DriverError) as err:
        await gemini().complete(request())

    assert (err.value.status, err.value.type) == (502, "liteaicli_upstream_error")
    assert "secret" not in err.value.message


async def test_gemini_ending_without_a_result_is_502(fake: Fake) -> None:
    fake.plan(events=GEMINI_OK[:3], exit=2)

    with pytest.raises(DriverError) as err:
        await gemini().complete(request())

    assert err.value.message == "gemini ended without a reply (exit 2)"


def _alive(pid: int) -> bool:
    if os.name == "nt":
        import subprocess

        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"], capture_output=True, text=True)
        return str(pid) in out.stdout
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


async def test_a_cli_that_never_reads_its_prompt_times_out_as_504(fake: Fake) -> None:
    fake.plan(ignore_stdin=True, sleep=30)
    big = "x" * 4_000_000  # far past any pipe buffer: writing it blocks until the deadline

    with pytest.raises(DriverError) as err:
        await codex(timeout_s=1.0).complete(request(big))

    assert (err.value.status, err.value.type) == (504, "liteaicli_timeout")


async def test_runs_live_in_a_private_folder_of_this_user(fake: Fake, tmp_path: Path) -> None:
    # Not the shared temp folder: a CLI that looks upward for configuration
    # must find nothing another user could have put there.
    fake.plan(events=CODEX_OK)
    runs = tmp_path / "runs"

    await codex(runs_dir=runs).complete(request())

    run_dir = Path(fake.runs()[-1]["cwd"]).parent
    assert run_dir.parent == runs
    if os.name != "nt":
        assert (runs.stat().st_mode & 0o777) == 0o700


def test_the_default_runs_folder_is_under_the_users_home() -> None:
    assert REAL_DEFAULT_RUNS_DIR().is_relative_to(Path.home())


async def test_removing_a_run_never_touches_what_its_links_point_to(
    fake: Fake, macos_home: Path
) -> None:
    fake.plan(events=GEMINI_OK)
    keychains = macos_home / "Library" / "Keychains"
    keychains.mkdir(parents=True)
    (keychains / "login.keychain-db").write_text("kept")

    await gemini().complete(request())

    [run] = fake.runs()
    assert not Path(run["cwd"]).parent.exists()  # the run is gone
    assert (keychains / "login.keychain-db").read_text() == "kept"  # the user's keychains are not


async def test_gemini_stops_the_run_at_its_first_tool_step(fake: Fake) -> None:
    # Some of agy's tools (search_web, send_message, schedule, ...) no deny rule covers; measured:
    # search_web ran. The run is stopped as soon as one starts, not when agy ends.
    tool = agy_step(2, "ACTIVE", "tool", tool_name="search_web")
    fake.plan(events=[*GEMINI_OK[:2], tool], sleep=30)

    started = time.monotonic()
    with pytest.raises(DriverError) as err:
        await gemini().complete(request())

    assert err.value.message == "gemini ran a tool of its own; the run was stopped"
    assert time.monotonic() - started < 10
    [run] = fake.runs()
    assert not _alive(run["pid"])
