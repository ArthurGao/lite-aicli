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


def test_each_library_error_carries_the_protocol_code_a_connector_sends() -> None:
    from lite_aicli.protocol import ERROR_CODES

    codes = {cls: cls.code for cls, _, _ in CASES}
    assert codes == {
        errors.BadRequest: "bad_request",
        errors.ModelNotAllowed: "model_not_allowed",
        errors.UnsupportedFeature: "unsupported_feature",
        errors.Busy: "busy",
        errors.OverLimit: "over_limit",
        errors.UsageUnavailable: "usage_unavailable",
        errors.UpstreamUnreachable: "upstream_unreachable",
        errors.UpstreamLost: "upstream_lost",
    }
    assert set(codes.values()) <= ERROR_CODES
    assert errors.AicliError.code is None  # no code: the connector sends upstream_error
