"""The first-run risk notice (design §3, as adapted for the local entrance in L2)."""

from __future__ import annotations

import stat
from datetime import date
from pathlib import Path

import pytest

from lite_aicli.upstreams import notice
from lite_aicli.upstreams.errors import ConfigError

DAY = date(2026, 11, 30)


@pytest.mark.posix  # file modes
def test_accept_records_the_version_and_the_date_in_a_mode_600_file(tmp_path: Path) -> None:
    state = tmp_path / "state"
    path = notice.accept(state, DAY)
    assert path == state / "accepted-notice"
    assert path.read_text() == "version 3\naccepted 2026-11-30\n"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(state.stat().st_mode) == 0o700
    assert notice.accepted_on(state) == "2026-11-30"
    assert [p.name for p in state.iterdir()] == ["accepted-notice"]  # no temporary file left


@pytest.mark.posix  # file modes
def test_accept_tightens_an_existing_file_and_overwrites_it(tmp_path: Path) -> None:
    path = tmp_path / "accepted-notice"
    path.write_text("version 0\naccepted 2020-01-01\n")
    path.chmod(0o644)
    notice.accept(tmp_path, DAY)
    assert path.read_text() == "version 3\naccepted 2026-11-30\n"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_nothing_recorded_is_not_accepted(tmp_path: Path) -> None:
    assert notice.accepted_on(tmp_path / "missing") is None


@pytest.mark.parametrize(
    "text",
    [
        "",
        "version 1\naccepted 2026-11-30\n",  # an earlier notice must be accepted again (A5)
        "version 2\naccepted 2026-11-30\n",  # Gemini CLI, before Antigravity: accepted again
        "version 4\naccepted 2026-11-30\n",  # another notice version must be accepted again
        "version 0\naccepted 2026-11-30\n",
        "version 3\n",
        "version 3\naccepted yesterday\n",
        "accepted 2026-11-30\n",
        "yes\n",
        "\xff\xfe",
    ],
)
def test_a_file_that_does_not_name_this_version_and_a_date_is_not_accepted(
    tmp_path: Path, text: str
) -> None:
    (tmp_path / "accepted-notice").write_bytes(text.encode("latin-1"))
    assert notice.accepted_on(tmp_path) is None


def test_a_directory_in_place_of_the_file_is_not_accepted(tmp_path: Path) -> None:
    (tmp_path / "accepted-notice").mkdir()
    assert notice.accepted_on(tmp_path) is None


def test_require_accepted_raises_a_config_error_naming_the_notice(tmp_path: Path) -> None:
    with pytest.raises(ConfigError) as caught:
        notice.require_accepted(tmp_path)
    assert caught.value.key == "notice"
    assert str(caught.value) == notice.NOT_ACCEPTED
    assert "run `liteaicli accept-risk` first" in str(caught.value)
    notice.accept(tmp_path, DAY)
    notice.require_accepted(tmp_path)  # no raise


def test_the_notice_says_what_runs_whose_risk_who_can_spend_and_no_credentials() -> None:
    text = notice.NOTICE
    assert "version 3" in text
    assert "Antigravity" in text and "suspend your" in text  # the channel its terms forbid (§3)
    assert "signed-in AI CLIs" in text
    assert "for programs on this computer" in text
    assert "your subscription" in text
    assert "rate-limit or suspend" in text
    assert "README" in text and "channel table" in text
    assert "127.0.0.1:8761" in text
    assert "LITEAICLI_LOCAL_TOKEN" in text
    assert "daily caps" in text
    assert "never reads your credentials" in text
    assert text.isascii()


def test_the_notice_names_antigravity_and_what_its_terms_forbid() -> None:
    # The `gemini` driver runs Antigravity CLI, whose terms forbid this very use (design §3).
    assert notice.NOTICE_VERSION == 3
    assert "Antigravity CLI" in notice.NOTICE
    assert "raw model proxy" in notice.NOTICE
    assert "Gemini CLI" not in notice.NOTICE
