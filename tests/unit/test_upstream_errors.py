import pytest

from lite_aicli.upstreams import errors

CASES = [
    (errors.BadRequest, 400, "invalid_request_error"),
    (errors.ModelNotAllowed, 400, "liteaicli_model_not_allowed"),
    (errors.UnsupportedFeature, 400, "liteaicli_unsupported_feature"),
    (errors.Busy, 429, "liteaicli_busy"),
    (errors.OverLimit, 429, "liteaicli_over_limit"),
    (errors.UsageUnavailable, 503, "liteaicli_usage_unavailable"),
    (errors.UpstreamUnreachable, 502, "liteaicli_upstream_unreachable"),
    (errors.UpstreamLost, 502, "liteaicli_upstream_lost"),
]


@pytest.mark.parametrize(("cls", "status", "type_"), CASES)
def test_status_type_and_body(cls: type[errors.AicliError], status: int, type_: str) -> None:
    err = cls("nope")
    assert isinstance(err, errors.AicliError)
    assert (err.status, err.type, err.message, str(err)) == (status, type_, "nope", "nope")
    assert err.body() == {"error": {"message": "nope", "type": type_, "param": None, "code": None}}


def test_config_error_is_not_an_aicli_error() -> None:
    assert not issubclass(errors.ConfigError, errors.AicliError)
    assert issubclass(errors.ConfigError, Exception)


def test_base_class_defaults() -> None:
    err = errors.AicliError("x")
    assert (err.status, err.type, err.message) == (500, "liteaicli_error", "x")
    assert err.body()["error"]["type"] == "liteaicli_error"


def test_config_error_carries_its_key() -> None:
    assert errors.ConfigError("m", key="a.b").key == "a.b"
    assert errors.ConfigError("m").key is None
