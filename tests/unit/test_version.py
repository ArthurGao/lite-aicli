"""One version: the package's `__version__`, the installed metadata and pyproject.toml agree."""

from __future__ import annotations

import tomllib
from importlib.metadata import version
from pathlib import Path

import lite_aicli

PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"


def test_the_version_is_0_2_0_everywhere() -> None:
    declared = tomllib.loads(PYPROJECT.read_text())["project"]["version"]
    assert (lite_aicli.__version__, version("lite-aicli"), declared) == ("0.2.1",) * 3
