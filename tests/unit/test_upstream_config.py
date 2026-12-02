from pathlib import Path
from typing import Any, Literal

import pytest

from lite_aicli.upstreams.config import (
    CliUpstreamConfig,
    Config,
    HttpUpstreamConfig,
    Limits,
    default_path,
    load,
    loopback_host,
    parse,
)
from lite_aicli.upstreams.errors import ConfigError

DESIGN_EXAMPLE = """
hub = "https://learn.example.net/aicli/connect"
token_file = "~/.config/liteaicli/token"

[upstreams.claude]
kind = "cli"
driver = "claude"
models = ["claude-sonnet-5-5", "claude-haiku-5-5"]
max_concurrency = 2
timeout_s = 300

[upstreams.ollama]
kind = "http"
base_url = "http://127.0.0.1:11434"
models = ["qwen3:8b"]
features = ["structured", "stream"]

[limits]
daily_requests = 300
daily_tokens = 5_000_000
max_reply_bytes = 4_194_304
"""


def good() -> dict[str, Any]:
    return {
        "upstreams": {
            "claude": {"kind": "cli", "driver": "claude", "models": ["m1"]},
        }
    }


def with_upstream(name: str, **body: Any) -> dict[str, Any]:
    data = good()
    data["upstreams"][name] = body
    return data


def bad(data: dict[str, Any], key: str) -> None:
    with pytest.raises(ConfigError) as ei:
        parse(data)
    assert ei.value.key == key
    assert str(ei.value).startswith(key)


def test_minimal_config_gets_defaults() -> None:
    assert parse(good()) == Config(
        upstreams=(CliUpstreamConfig(name="claude", driver="claude", models=("m1",)),),
        limits=Limits(),
    )


def test_design_example_parses(tmp_path: Path) -> None:
    f = tmp_path / "config.toml"
    f.write_text(DESIGN_EXAMPLE)
    assert load(f) == Config(
        upstreams=(
            CliUpstreamConfig(
                name="claude",
                driver="claude",
                models=("claude-sonnet-5-5", "claude-haiku-5-5"),
                max_concurrency=2,
                timeout_s=300.0,
            ),
            HttpUpstreamConfig(
                name="ollama",
                base_url="http://127.0.0.1:11434",
                models=("qwen3:8b",),
                features=frozenset({"structured", "stream"}),
            ),
        ),
        limits=Limits(daily_requests=300, daily_tokens=5_000_000, max_reply_bytes=4_194_304),
        log_bodies=False,
        hub="https://learn.example.net/aicli/connect",
        token_file="~/.config/liteaicli/token",
        path=f,
    )


def test_env_selects_the_config_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    f = tmp_path / "other.toml"
    f.write_text(DESIGN_EXAMPLE)
    monkeypatch.setenv("LITEAICLI_CONFIG", str(f))
    assert default_path() == f
    assert load().path == f


def test_default_path_without_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LITEAICLI_CONFIG", raising=False)
    assert default_path() == Path.home() / ".config" / "liteaicli" / "config.toml"


def test_load_missing_or_invalid_toml(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"config\.toml"):
        load(tmp_path / "config.toml")
    f = tmp_path / "bad.toml"
    f.write_text("this is = = not toml")
    with pytest.raises(ConfigError, match=r"bad\.toml"):
        load(f)


def test_log_bodies_flag() -> None:
    data = good()
    data["log_bodies"] = True
    assert parse(data).log_bodies is True
    data["log_bodies"] = "yes"
    bad(data, "log_bodies")


def test_unknown_keys_at_every_level() -> None:
    data = good()
    data["extra"] = 1
    bad(data, "extra")
    data = good()
    data["upstreams"]["claude"]["extra"] = 1
    bad(data, "upstreams.claude.extra")
    data = good()
    data["limits"] = {"extra": 1}
    bad(data, "limits.extra")


def test_needs_an_upstream() -> None:
    bad({}, "upstreams")
    bad({"upstreams": {}}, "upstreams")


@pytest.mark.parametrize("name", ["Claude", "-a", "", "a" * 33, "a b", "a.b"])
def test_upstream_names(name: str) -> None:
    bad(
        {"upstreams": {name: {"kind": "cli", "driver": "claude", "models": ["m"]}}},
        f"upstreams.{name}",
    )


def test_name_of_32_characters_is_fine() -> None:
    name = "a" * 32
    cfg = parse({"upstreams": {name: {"kind": "cli", "driver": "claude", "models": ["m"]}}})
    assert cfg.upstreams[0].name == name


def test_kind() -> None:
    bad({"upstreams": {"x": {"driver": "claude", "models": ["m"]}}}, "upstreams.x.kind")
    bad({"upstreams": {"x": {"kind": "ftp", "models": ["m"]}}}, "upstreams.x.kind")


def test_cli_rules() -> None:
    bad({"upstreams": {"x": {"kind": "cli", "models": ["m"]}}}, "upstreams.x.driver")
    bad(
        {"upstreams": {"x": {"kind": "cli", "driver": "copilot", "models": ["m"]}}},
        "upstreams.x.driver",
    )
    for key, value in [
        ("features", ["stream"]),
        ("base_url", "http://127.0.0.1"),
        ("api_key_env", "K"),
    ]:
        bad(
            {"upstreams": {"x": {"kind": "cli", "driver": "claude", "models": ["m"], key: value}}},
            f"upstreams.x.{key}",
        )


def test_http_upstream_fields() -> None:
    data = with_upstream(
        "o",
        kind="http",
        base_url="http://localhost:11434",
        models=["a", "b"],
        features=["tools"],
        max_concurrency=4,
        timeout_s=1.5,
        api_key_env="OLLAMA_KEY",
    )
    assert parse(data).upstreams[1] == HttpUpstreamConfig(
        name="o",
        base_url="http://localhost:11434",
        models=("a", "b"),
        features=frozenset({"tools"}),
        max_concurrency=4,
        timeout_s=1.5,
        api_key_env="OLLAMA_KEY",
    )


def test_http_needs_base_url() -> None:
    bad(with_upstream("o", kind="http", models=["a"]), "upstreams.o.base_url")
    bad(
        with_upstream("o", kind="http", base_url="ftp://127.0.0.1", models=["a"]),
        "upstreams.o.base_url",
    )
    bad(with_upstream("o", kind="http", base_url=5, models=["a"]), "upstreams.o.base_url")


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com",
        "https://10.0.0.5:11434",
        "http://localhost.evil.com",
        "http://",
        "http://[::1",
        "http://localhost:abc",
        "http://localhost:99999",
        "http://user@127.0.0.1",
        "http://localhost@evil.com",
        "http://evil.com\\@127.0.0.1",
    ],
)
def test_http_base_url_must_be_loopback(url: str) -> None:
    bad(with_upstream("o", kind="http", base_url=url, models=["a"]), "upstreams.o.base_url")


@pytest.mark.parametrize(
    "models",
    [[], "m", [1], ["a", "a"], [""]],
)
def test_models_rules(models: Any) -> None:
    data = good()
    data["upstreams"]["claude"]["models"] = models
    bad(data, "upstreams.claude.models")


def test_missing_models() -> None:
    bad({"upstreams": {"x": {"kind": "cli", "driver": "claude"}}}, "upstreams.x.models")


def test_a_model_belongs_to_one_upstream() -> None:
    data = with_upstream("o", kind="http", base_url="http://127.0.0.1:1", models=["m1"])
    with pytest.raises(ConfigError) as ei:
        parse(data)
    assert "m1" in str(ei.value)
    assert "upstreams.o.models" in str(ei.value)


def test_features_subset() -> None:
    bad(
        with_upstream(
            "o", kind="http", base_url="http://127.0.0.1:1", models=["a"], features=["x"]
        ),
        "upstreams.o.features",
    )
    bad(
        with_upstream(
            "o", kind="http", base_url="http://127.0.0.1:1", models=["a"], features="tools"
        ),
        "upstreams.o.features",
    )


@pytest.mark.parametrize("value", [0, -1, 1.5, True, "2"])
def test_max_concurrency_integer_at_least_one(value: Any) -> None:
    data = good()
    data["upstreams"]["claude"]["max_concurrency"] = value
    bad(data, "upstreams.claude.max_concurrency")


@pytest.mark.parametrize("value", [0, -1.0, True, "3"])
def test_timeout_positive(value: Any) -> None:
    data = good()
    data["upstreams"]["claude"]["timeout_s"] = value
    bad(data, "upstreams.claude.timeout_s")


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("daily_requests", 0),
        ("daily_requests", 1.5),
        ("daily_tokens", -5),
        ("max_reply_bytes", 1023),
        ("max_reply_bytes", True),
    ],
)
def test_limits_validation(key: str, value: Any) -> None:
    data = good()
    data["limits"] = {key: value}
    bad(data, f"limits.{key}")


def test_max_reply_bytes_floor_is_accepted() -> None:
    data = good()
    data["limits"] = {"max_reply_bytes": 1024}
    assert parse(data).limits.max_reply_bytes == 1024


@pytest.mark.parametrize(
    "hub",
    [
        "http://hub.example.net",
        "ftp://x",
        "hub.example.net",
        "https://",
        5,
        "",
        "https://[::1",
        "https://hub.example.net:abc",
        "https://user@hub.example.net",
        "ws://localhost@evil.com",
    ],
)
def test_hub_must_be_secure_unless_loopback(hub: Any) -> None:
    data = good()
    data["hub"] = hub
    bad(data, "hub")


@pytest.mark.parametrize(
    "hub", ["wss://hub.example.net/c", "https://h/c", "ws://127.0.0.1:8760/c", "http://localhost/c"]
)
def test_hub_good(hub: str) -> None:
    data = good()
    data["hub"] = hub
    assert parse(data).hub == hub


def test_token_file_must_be_a_string() -> None:
    data = good()
    data["token_file"] = 3
    bad(data, "token_file")


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://localhost:1", True),
        ("http://LOCALHOST", True),
        ("http://127.0.0.1", True),
        ("http://127.5.6.7:80/x", True),
        ("http://[::1]:8080", True),
        ("http://10.0.0.1", False),
        ("http://example.com", False),
        ("http://128.0.0.1", False),
        ("http://0.0.0.0", False),
        ("http://localhost.example.com", False),
        ("http://127.0.0.1.example.com", False),
        ("http://localhost./", False),
        ("http://[::ffff:127.0.0.1]", True),
        ("http://[::ffff:10.0.0.1]", False),
        ("http://localhost@evil.com", False),
        ("http://[::1", False),
        ("http://localhost:abc", False),
        ("not a url", False),
        ("http://", False),
    ],
)
def test_loopback_host(url: str, expected: bool) -> None:
    assert loopback_host(url) is expected


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_timeout_must_be_finite(value: float) -> None:
    data = good()
    data["upstreams"]["claude"]["timeout_s"] = value
    bad(data, "upstreams.claude.timeout_s")


def test_huge_timeout_is_a_config_error() -> None:
    data = good()
    data["upstreams"]["claude"]["timeout_s"] = 10**400
    bad(data, "upstreams.claude.timeout_s")


def test_non_utf8_file_names_the_file(tmp_path: Path) -> None:
    f = tmp_path / "latin.toml"
    f.write_bytes(b'hub = "\xff\xfe"\n')
    with pytest.raises(ConfigError, match=r"latin\.toml"):
        load(f)


def test_unreadable_path_names_the_file(tmp_path: Path) -> None:
    (tmp_path / "isdir").mkdir()
    with pytest.raises(ConfigError, match=r"isdir"):
        load(tmp_path / "isdir")


@pytest.mark.parametrize(
    ("body", "key"),
    [
        ({"kind": 5, "models": ["m"]}, "upstreams.x.kind"),
        ({"kind": ["cli"], "models": ["m"]}, "upstreams.x.kind"),
        ({"kind": "cli", "driver": 5, "models": ["m"]}, "upstreams.x.driver"),
        ({"kind": "cli", "driver": ["claude"], "models": ["m"]}, "upstreams.x.driver"),
        (
            {"kind": "http", "base_url": "http://127.0.0.1:1", "models": ["m"], "api_key_env": 5},
            "upstreams.x.api_key_env",
        ),
        (
            {"kind": "http", "base_url": "http://127.0.0.1:1", "models": ["m"], "api_key_env": ""},
            "upstreams.x.api_key_env",
        ),
        (
            {"kind": "http", "base_url": "http://127.0.0.1:1", "models": ["m"], "features": [1]},
            "upstreams.x.features",
        ),
        ("not a table", "upstreams.x"),
    ],
)
def test_wrong_types(body: Any, key: str) -> None:
    bad({"upstreams": {"x": body}}, key)


def test_limits_must_be_a_table() -> None:
    data = good()
    data["limits"] = 5
    bad(data, "limits")


def test_empty_token_file_is_refused() -> None:
    data = good()
    data["token_file"] = ""
    bad(data, "token_file")


# --- final fix wave B6 ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("url", "problem"),
    [
        ("http://127.0.0.1:1/?key=1", "must not carry a query or a fragment"),
        ("http://127.0.0.1:1?", "must not carry a query or a fragment"),
        ("http://127.0.0.1:1/#top", "must not carry a query or a fragment"),
        ("http://127.0.0.1:1/v1", "base_url is the server root; /v1 is added"),
        ("http://127.0.0.1:1/v1/", "base_url is the server root; /v1 is added"),
        ("http://127.0.0.1:1/proxy/V1", "base_url is the server root; /v1 is added"),
    ],
)
def test_base_url_refuses_a_query_a_fragment_or_a_v1_path(url: str, problem: str) -> None:
    with pytest.raises(ConfigError) as info:
        parse(with_upstream("o", kind="http", base_url=url, models=["a"]))
    assert info.value.key == "upstreams.o.base_url"
    assert problem in str(info.value)


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:1",
        "http://127.0.0.1:1/",
        "http://127.0.0.1:1/proxy",
        "http://127.0.0.1:1/v1x",
    ],
)
def test_base_url_with_a_root_or_a_prefix_path_is_fine(url: str) -> None:
    ups = parse(with_upstream("o", kind="http", base_url=url, models=["a"])).upstreams
    [up] = [u for u in ups if u.name == "o"]
    assert isinstance(up, HttpUpstreamConfig) and up.base_url == url


# ---- what `connect` must be able to announce in hello (final wave) ------------------------------


def _message(data: dict[str, Any]) -> str:
    with pytest.raises(ConfigError) as ei:
        parse(data)
    return str(ei.value)


def _http(**body: Any) -> dict[str, Any]:
    return {"kind": "http", "base_url": "http://127.0.0.1:1", "models": ["m"], **body}


def test_more_upstreams_than_hello_carries_are_refused() -> None:
    from lite_aicli.protocol import MAX_UPSTREAMS

    ups = {f"u{i}": _http(models=[f"m{i}"]) for i in range(MAX_UPSTREAMS)}
    assert len(parse({"upstreams": ups}).upstreams) == 16
    ups["u16"] = _http(models=["m16"])
    assert _message({"upstreams": ups}) == "upstreams lists 17 upstreams; at most 16 are allowed"


def test_more_models_than_hello_carries_are_refused() -> None:
    models = [f"m{i}" for i in range(65)]
    assert len(parse({"upstreams": {"a": _http(models=models[:64])}}).upstreams[0].models) == 64
    assert _message({"upstreams": {"a": _http(models=models)}}) == (
        "upstreams.a.models lists 65 models; at most 64 are allowed"
    )


@pytest.mark.parametrize("model", ["m" * 129, "a\x1b[31m", "a\nb", "a\x7f"])
def test_a_model_name_hello_cannot_carry_is_refused(model: str) -> None:
    assert _message({"upstreams": {"a": _http(models=[model])}}) == (
        "upstreams.a.models has a model name that is not 1-128 characters "
        "without control characters"
    )


def test_a_model_name_of_128_characters_is_kept() -> None:
    assert parse({"upstreams": {"a": _http(models=["m" * 128])}}).upstreams[0].models == (
        "m" * 128,
    )


def test_max_concurrency_over_what_hello_carries_is_refused() -> None:
    assert parse({"upstreams": {"a": _http(max_concurrency=1024)}}).upstreams[
        0
    ].max_concurrency == (1024)
    assert _message({"upstreams": {"a": _http(max_concurrency=2000)}}) == (
        "upstreams.a.max_concurrency must be an integer in 1..1024"
    )


def test_the_hello_limits_refuse_at_load_with_a_config_error(tmp_path: Path) -> None:
    path = tmp_path / "c.toml"
    path.write_text('[upstreams.a]\nkind = "http"\nbase_url = "http://127.0.0.1:1"\n'
                    'models = ["m"]\nmax_concurrency = 2000\n')  # fmt: skip
    with pytest.raises(ConfigError) as ei:
        load(path)
    assert ei.value.key == "upstreams.a.max_concurrency"


@pytest.mark.parametrize("driver", ["claude", "codex", "gemini"])
def test_each_cli_driver_is_accepted(driver: Literal["claude", "codex", "gemini"]) -> None:
    cfg = parse({"upstreams": {"x": {"kind": "cli", "driver": driver, "models": ["m"]}}})

    assert cfg.upstreams == (CliUpstreamConfig(name="x", driver=driver, models=("m",)),)
