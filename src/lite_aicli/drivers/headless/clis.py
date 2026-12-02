"""The headless CLIs by driver name (the config's `driver`, the doctor, the `cli` upstream)."""

from lite_aicli.drivers.headless.codex import CodexCli
from lite_aicli.drivers.headless.driver import HeadlessCli
from lite_aicli.drivers.headless.gemini import GeminiCli

HEADLESS_CLIS: dict[str, type[HeadlessCli]] = {"codex": CodexCli, "gemini": GeminiCli}
