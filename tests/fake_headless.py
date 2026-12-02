"""A fake headless CLI (Codex, or Antigravity CLI for the `gemini` driver) for the driver tests;
never a real CLI.

    python fake_headless.py <codex|gemini> <args...>

FAKE_HEADLESS_PLAN (JSON): {"events": [...], "exit": 0, "sleep": 0, "login": "..."}.
FAKE_HEADLESS_RECORD: a file each run appends one JSON line to: argv, env, stdin, cwd, the files
of the run directory and, for agy, its `--settings`, the contents of its home and where the home's
Library/Keychains links to.
"""

import json
import os
import sys
import time
from pathlib import Path

# The flags the real CLIs accept (read 2026-12-02). Anything else is refused as the real CLI refuses
# it, so a flag that does not exist cannot pass a test.
AGY_FLAGS = frozenset(  # `agy --help`, Antigravity CLI 1.5.22 (Go flags: one dash or two)
    "--add-dir --agent -c --continue --conversation --dangerously-skip-permissions "
    "--disable-slash-commands --effort -i --input-format --json-schema --log-file --mode --model "
    "--new-project --output-format -p --print --print-timeout --project --prompt "
    "--prompt-interactive -r --remote-agent --remote-control --resume --sandbox --settings".split()
)
CODEX_FLAGS = frozenset(
    "--add-dir --approve-for-me --cd --color --config --dangerously-bypass-approvals-and-sandbox "
    "--dangerously-bypass-hook-trust --disable --enable --ephemeral --help --ignore-rules "
    "--ignore-user-config --image --json --last --local-provider --model --oss "
    "--output-last-message --output-schema --profile --sandbox --skip-git-repo-check "
    "--strict-config --thread-source "
    "--version --worktree -c -C -h -i -m -o -p -s -V".split()
)


def unknown_flags(kind: str, args: list[str]) -> list[str]:
    known = AGY_FLAGS if kind == "gemini" else CODEX_FLAGS
    if kind == "codex" and args[:1] == ["exec"]:
        args = args[1:]
    return [a for a in args if a.startswith("-") and a != "-" and a.split("=")[0] not in known]


def main() -> int:
    kind, args = sys.argv[1], sys.argv[2:]
    if not (kind == "codex" and args[:2] == ["login", "status"]):
        if bad := unknown_flags(kind, args):
            print(f"Unknown arguments: {', '.join(b.lstrip('-') for b in bad)}", file=sys.stderr)
            return 1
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
    if kind == "gemini":
        home = Path(os.environ["HOME"])
        record["home_files"] = sorted(p.name for p in home.iterdir()) if home.is_dir() else None
        link = home / "Library" / "Keychains"
        record["keychains"] = os.readlink(link) if link.is_symlink() else None
        if "--settings" in args:
            record["settings"] = json.loads(args[args.index("--settings") + 1])
    for flag in ("--output-schema", "--json-schema"):  # Codex's, agy's
        if flag in args:
            record["schema"] = json.loads(Path(args[args.index(flag) + 1]).read_text())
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
