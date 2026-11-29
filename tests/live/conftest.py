"""Live tests: the real `claude` CLI on the owner's subscription (design §11, §14 L2).

Deselected by default (`addopts` in pyproject.toml) and skipped unless `LITEAICLI_LIVE=1`.
They spend subscription quota that Claude Code shares: run them only when the owner asks,
`LITEAICLI_LIVE=1 uv run pytest -m live -s` (`-s` shows the printed measurements).
"""

from __future__ import annotations

import os

import pytest


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if os.environ.get("LITEAICLI_LIVE") == "1":
        return
    skip = pytest.mark.skip(reason="live: set LITEAICLI_LIVE=1 (spends the owner's subscription)")
    for item in items:
        if item.get_closest_marker("live") is not None:
            item.add_marker(skip)
