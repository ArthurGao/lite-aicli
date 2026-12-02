"""A fake headless CLI (Codex or Gemini CLI) for the driver tests; never a real CLI.

    python fake_headless.py <codex|gemini> <args...>

FAKE_HEADLESS_PLAN (JSON): {"events": [...], "exit": 0, "sleep": 0, "login": "..."}.
FAKE_HEADLESS_RECORD: a file each run appends one JSON line to: argv, env, stdin, cwd, the files
of the run directory and, for Gemini, the system settings file's content.
"""

import json
import os
import sys
import time
from pathlib import Path


def main() -> int:
    kind, args = sys.argv[1], sys.argv[2:]
    plan = json.loads(os.environ.get("FAKE_HEADLESS_PLAN", "{}"))
    record: dict[str, object] = {"kind": kind, "argv": args, "env": dict(os.environ),
                                 "cwd": os.getcwd(), "pid": os.getpid()}  # fmt: skip
    if kind == "codex" and args[:2] == ["login", "status"]:
        _record(record)
        print(plan.get("login", "Logged in using ChatGPT"))
        return 0
    if plan.get("ignore_stdin"):  # a CLI that never reads its prompt
        _record(record)
        time.sleep(plan.get("sleep", 0))
        return 0
    record["stdin"] = sys.stdin.read()
    run_dir = Path(os.getcwd()).parent
    record["run_files"] = sorted(p.name for p in run_dir.iterdir())
    record["work_files"] = sorted(p.name for p in Path(os.getcwd()).iterdir())
    settings = os.environ.get("GEMINI_CLI_SYSTEM_SETTINGS_PATH")
    if settings:
        record["settings"] = json.loads(Path(settings).read_text(encoding="utf-8"))
    if "--output-schema" in args:
        record["schema"] = json.loads(Path(args[args.index("--output-schema") + 1]).read_text())
    _record(record)
    for event in plan.get("events", []):
        print(json.dumps(event), flush=True)
    if plan.get("sleep"):
        time.sleep(plan["sleep"])
    return int(plan.get("exit", 0))


def _record(record: dict[str, object]) -> None:
    path = os.environ.get("FAKE_HEADLESS_RECORD")
    if path:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    sys.exit(main())
