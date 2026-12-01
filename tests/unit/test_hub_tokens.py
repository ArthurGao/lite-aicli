"""Pairing tokens (design §6.4): stored as SHA-256 only, shown once, revocable across processes,
and a file the hub cannot trust makes it refuse every token. Also `liteaicli hub token`."""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import secrets
import stat
import threading
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from lite_aicli import cli
from lite_aicli.hub import tokens
from lite_aicli.hub.tokens import (
    FileTokenStore,
    InMemoryTokenStore,
    TokenEntry,
    TokenFileError,
    TokenStore,
)
from lite_aicli.upstreams import layer

pytestmark = pytest.mark.posix  # the hub and connector run on POSIX only (design §15)

T0 = datetime(2026, 11, 30, 9, 0, 0, tzinfo=UTC)
runner = CliRunner()


class Clock:
    def __init__(self) -> None:
        self.now = T0

    def __call__(self) -> datetime:
        return self.now


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return tmp_path / "hub" / "hub-tokens.json"


StoreFactory = Callable[[], TokenStore]


@pytest.fixture(params=["memory", "file"])
def make_store(request: pytest.FixtureRequest, path: Path, clock: Clock) -> StoreFactory:
    if request.param == "memory":
        return lambda: InMemoryTokenStore(clock=clock)
    return lambda: FileTokenStore(path, clock=clock)


def _sha(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


# ---- both stores ------------------------------------------------------------------------------


def test_add_returns_lac_and_32_random_bytes_in_base64url(make_store: StoreFactory) -> None:
    token = make_store().add("default", "laptop")
    assert token.startswith("lac_") and len(token) == 47
    raw = base64.urlsafe_b64decode(token[4:] + "=")
    assert len(raw) == 32
    assert base64.urlsafe_b64encode(raw).rstrip(b"=").decode() == token[4:]


def test_lookup_finds_the_entry_with_account_label_and_id(make_store: StoreFactory) -> None:
    store = make_store()
    token = store.add("default", "laptop")
    assert store.lookup(token) == TokenEntry(_sha(token)[:8], "default", "laptop", T0, None)


def test_two_accounts_each_get_their_own_entry(make_store: StoreFactory) -> None:
    store = make_store()
    a, b = store.add("alice", "a"), store.add("bob", "b")
    found_a, found_b = store.lookup(a), store.lookup(b)
    assert found_a is not None and found_b is not None
    assert (found_a.account, found_b.account) == ("alice", "bob")
    assert sorted(e.account for e in store.entries()) == ["alice", "bob"]


@pytest.mark.parametrize(
    "presented",
    [
        "",
        "lac_",
        "lac_" + "A" * 42,
        "lac_" + "A" * 44,
        "lak_" + "A" * 43,
        "lac_" + "A" * 42 + "=",
        "lac_" + "A" * 42 + "é",
        " lac_" + "A" * 43,
    ],
)
def test_a_token_of_the_wrong_shape_is_refused_before_hashing(
    make_store: StoreFactory, presented: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = make_store()
    store.add("default", "")
    hashed: list[bytes] = []
    real = hashlib.sha256

    def spy(data: bytes) -> Any:
        hashed.append(data)
        return real(data)

    monkeypatch.setattr(hashlib, "sha256", spy)
    assert store.lookup(presented) is None
    assert hashed == []


def test_an_unknown_token_of_the_right_shape_is_none(make_store: StoreFactory) -> None:
    store = make_store()
    store.add("default", "")
    assert store.lookup("lac_" + "A" * 43) is None


def test_revoke_removes_the_token_and_reports_whether_it_existed(make_store: StoreFactory) -> None:
    store = make_store()
    keep, drop = store.add("default", "keep"), store.add("default", "drop")
    entry = store.lookup(drop)
    assert entry is not None
    assert store.revoke(entry.id) is True
    assert store.lookup(drop) is None
    assert store.lookup(keep) is not None
    assert store.revoke(entry.id) is False
    assert [e.label for e in store.entries()] == ["keep"]


@pytest.mark.parametrize("account", ["default", "a", "0", "a-b_c", "a" * 63, "9lives"])
def test_valid_account_names_are_taken(make_store: StoreFactory, account: str) -> None:
    store = make_store()
    entry = store.lookup(store.add(account, ""))
    assert entry is not None and entry.account == account


@pytest.mark.parametrize(
    "account", ["", "A", "-a", "_a", "a" * 64, "a.b", "a b", "ä", "a\n", "a/b"]
)
def test_invalid_account_names_are_refused(make_store: StoreFactory, account: str) -> None:
    store = make_store()
    with pytest.raises(ValueError, match="account"):
        store.add(account, "")
    assert store.entries() == []


@pytest.mark.parametrize("label", ["x" * 65, "a\nb", "a\x1b[31m", "tab\t"])
def test_a_label_that_is_too_long_or_not_printable_is_refused(
    make_store: StoreFactory, label: str
) -> None:
    store = make_store()
    with pytest.raises(ValueError, match="label"):
        store.add("default", label)
    assert store.entries() == []


def test_an_id_collision_draws_a_new_token(
    make_store: StoreFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    draws = iter([b"\x01" * 32, b"\x01" * 32, b"\x02" * 32])
    monkeypatch.setattr(secrets, "token_bytes", lambda n: next(draws))
    store = make_store()
    first, second = store.add("default", "one"), store.add("default", "two")
    assert first != second
    assert second == "lac_" + base64.urlsafe_b64encode(b"\x02" * 32).rstrip(b"=").decode()
    assert len({e.id for e in store.entries()}) == 2


def test_touch_sets_last_seen_and_ignores_an_unknown_id(
    make_store: StoreFactory, clock: Clock
) -> None:
    store = make_store()
    token = store.add("default", "")
    entry = store.lookup(token)
    assert entry is not None
    clock.now = T0 + timedelta(seconds=5)
    store.touch(entry.id)
    store.touch("ffffffff")
    assert store.lookup(token) == TokenEntry(entry.id, "default", "", T0, clock.now)


# ---- the file store ---------------------------------------------------------------------------


def test_the_file_holds_the_hash_and_never_the_token(path: Path, clock: Clock) -> None:
    token = FileTokenStore(path, clock=clock).add("default", "laptop")
    text = path.read_text()
    assert token not in text and token[4:] not in text
    assert json.loads(text) == {
        "version": 1,
        "tokens": [
            {
                "sha256": _sha(token),
                "account": "default",
                "label": "laptop",
                "created": "2026-11-30T09:00:00+00:00",
                "last_seen": None,
            }
        ],
    }


def test_the_file_is_mode_600_and_a_created_directory_700(path: Path, clock: Clock) -> None:
    FileTokenStore(path, clock=clock).add("default", "")
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700


def test_a_missing_file_is_an_empty_store(path: Path) -> None:
    store = FileTokenStore(path)
    assert store.entries() == []
    assert store.lookup("lac_" + "A" * 43) is None
    assert not path.exists()


def test_a_revoke_from_another_instance_is_seen(path: Path, clock: Clock) -> None:
    hub = FileTokenStore(path, clock=clock)
    token = hub.add("default", "")
    entry = hub.lookup(token)
    assert entry is not None
    assert FileTokenStore(path, clock=clock).revoke(entry.id) is True
    assert hub.lookup(token) is None


def test_an_add_from_another_instance_is_seen(path: Path, clock: Clock) -> None:
    hub = FileTokenStore(path, clock=clock)
    assert hub.entries() == []
    token = FileTokenStore(path, clock=clock).add("bob", "")
    found = hub.lookup(token)
    assert found is not None and found.account == "bob"


def test_writers_in_two_instances_keep_each_others_tokens(path: Path, clock: Clock) -> None:
    one, two = FileTokenStore(path, clock=clock), FileTokenStore(path, clock=clock)
    a = one.add("alice", "")
    b = two.add("bob", "")
    c = one.add("carol", "")
    assert all(store.lookup(t) is not None for store in (one, two) for t in (a, b, c))


def test_touch_writes_the_file_at_most_once_a_minute(path: Path, clock: Clock) -> None:
    store = FileTokenStore(path, clock=clock)
    token = store.add("default", "")
    entry = store.lookup(token)
    assert entry is not None

    def on_disk() -> str | None:
        value: str | None = json.loads(path.read_text())["tokens"][0]["last_seen"]
        return value

    clock.now = T0 + timedelta(seconds=1)
    store.touch(entry.id)
    assert on_disk() == "2026-11-30T09:00:01+00:00"
    clock.now = T0 + timedelta(seconds=30)
    store.touch(entry.id)
    assert on_disk() == "2026-11-30T09:00:01+00:00"
    found = store.lookup(token)
    assert found is not None and found.last_seen == clock.now  # in memory, always
    clock.now = T0 + timedelta(seconds=61)
    store.touch(entry.id)
    assert on_disk() == "2026-11-30T09:01:01+00:00"


def test_an_unwritten_last_seen_survives_a_reread(path: Path, clock: Clock) -> None:
    store = FileTokenStore(path, clock=clock)
    token = store.add("default", "")
    entry = store.lookup(token)
    assert entry is not None
    store.touch(entry.id)  # written
    clock.now = T0 + timedelta(seconds=10)
    store.touch(entry.id)  # memory only
    FileTokenStore(path, clock=clock).add("other", "")  # the file changes
    found = store.lookup(token)
    assert found is not None and found.last_seen == T0 + timedelta(seconds=10)


def test_a_touch_on_a_stale_copy_does_not_bring_a_revoked_token_back(
    path: Path, clock: Clock
) -> None:
    hub = FileTokenStore(path, clock=clock)
    token = hub.add("default", "")
    entry = hub.lookup(token)  # the hub's copy now holds the entry
    assert entry is not None
    assert FileTokenStore(path, clock=clock).revoke(entry.id) is True
    clock.now = T0 + timedelta(seconds=61)  # past the write limit, so touch would write
    hub.touch(entry.id)
    assert hub.lookup(token) is None
    assert FileTokenStore(path, clock=clock).lookup(token) is None
    assert json.loads(path.read_text())["tokens"] == []


def _good(token: str = "lac_" + "A" * 43) -> dict[str, object]:
    return {
        "sha256": _sha(token),
        "account": "default",
        "label": "",
        "created": "2026-11-30T09:00:00+00:00",
        "last_seen": None,
    }


CORRUPT: dict[str, bytes] = {
    "not JSON": b"{not json",
    "not UTF-8": b"\xff\xfe",
    "empty": b"",
    "a list": b"[]",
    "no version": json.dumps({"tokens": []}).encode(),
    "another version": json.dumps({"version": 2, "tokens": []}).encode(),
    "tokens not a list": json.dumps({"version": 1, "tokens": {}}).encode(),
    "an extra key": json.dumps({"version": 1, "tokens": [], "x": 1}).encode(),
    "entry not an object": json.dumps({"version": 1, "tokens": ["x"]}).encode(),
    "entry missing a key": json.dumps(
        {"version": 1, "tokens": [{k: v for k, v in _good().items() if k != "label"}]}
    ).encode(),
    "entry with an extra key": json.dumps(
        {"version": 1, "tokens": [{**_good(), "token": "lac_x"}]}
    ).encode(),
    "bad hash": json.dumps({"version": 1, "tokens": [{**_good(), "sha256": "ab"}]}).encode(),
    "upper-case hash": json.dumps(
        {"version": 1, "tokens": [{**_good(), "sha256": _sha("x").upper()}]}
    ).encode(),
    "bad account": json.dumps({"version": 1, "tokens": [{**_good(), "account": "A"}]}).encode(),
    "bad label": json.dumps({"version": 1, "tokens": [{**_good(), "label": "a\nb"}]}).encode(),
    "bad created": json.dumps({"version": 1, "tokens": [{**_good(), "created": "x"}]}).encode(),
    "naive created": json.dumps(
        {"version": 1, "tokens": [{**_good(), "created": "2026-11-30T09:00:00"}]}
    ).encode(),
    "bad last_seen": json.dumps({"version": 1, "tokens": [{**_good(), "last_seen": 5}]}).encode(),
    "duplicate id": json.dumps({"version": 1, "tokens": [_good(), _good()]}).encode(),
}


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.write_bytes(data)
    path.chmod(0o600)


@pytest.mark.parametrize("data", CORRUPT.values(), ids=CORRUPT.keys())
def test_a_corrupt_file_refuses_every_token_with_a_clear_error(path: Path, data: bytes) -> None:
    good = "lac_" + "A" * 43
    _write(path, json.dumps({"version": 1, "tokens": [_good(good)]}).encode())
    store = FileTokenStore(path)
    assert store.lookup(good) is not None
    _write(path, data)
    os.utime(path, ns=(1, 1))  # a different mtime even on a coarse clock
    for call in (lambda: store.lookup(good), store.entries, lambda: store.add("default", "")):
        with pytest.raises(TokenFileError) as info:
            call()
        assert str(path) in str(info.value)
        assert good not in str(info.value)
    assert path.read_bytes() == data  # never overwritten


def test_an_entry_with_the_same_id_but_another_hash_does_not_match(path: Path) -> None:
    good = "lac_" + "A" * 43
    forged = {**_good(good), "sha256": _sha(good)[:8] + "0" * 56}
    _write(path, json.dumps({"version": 1, "tokens": [forged]}).encode())
    store = FileTokenStore(path)
    assert [e.id for e in store.entries()] == [_sha(good)[:8]]
    assert store.lookup(good) is None


def test_a_corrupt_file_is_refused_by_a_fresh_store_too(path: Path) -> None:
    _write(path, b"{not json")
    with pytest.raises(TokenFileError, match="not valid JSON"):
        FileTokenStore(path).lookup("lac_" + "A" * 43)


def test_the_error_never_quotes_the_files_content(path: Path) -> None:
    secret = "lac_" + "S" * 43
    _write(path, json.dumps({"version": 1, "tokens": [{"sha256": secret}]}).encode())
    with pytest.raises(TokenFileError) as info:
        FileTokenStore(path).entries()
    assert secret not in str(info.value)


@pytest.mark.parametrize("mode", [0o640, 0o604, 0o660, 0o610])
def test_a_file_readable_by_others_is_refused(path: Path, mode: int) -> None:
    _write(path, json.dumps({"version": 1, "tokens": []}).encode())
    path.chmod(mode)
    with pytest.raises(TokenFileError) as info:
        FileTokenStore(path).entries()
    assert str(info.value) == f"token file {path}: must have mode 600 (it has {mode:o})"


def _within(seconds: float, call: Callable[[], object]) -> BaseException | None:
    """Runs `call` in a daemon thread; fails the test if it has not returned in time."""
    outcome: list[BaseException | None] = []

    def run() -> None:
        try:
            call()
            outcome.append(None)
        except BaseException as exc:
            outcome.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(seconds)
    if thread.is_alive():
        pytest.fail(f"the store call did not return within {seconds} s", pytrace=False)
    return outcome[0]


def _release(fifo: Path) -> None:
    """Unblocks a reader stuck opening `fifo` (a regression), so no thread outlives the test."""
    try:
        os.close(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK))
    except OSError:
        pass


def test_a_fifo_at_the_path_is_refused_without_blocking(path: Path) -> None:
    path.parent.mkdir(mode=0o700)
    os.mkfifo(path, 0o600)
    try:
        error = _within(2, FileTokenStore(path).entries)
    finally:
        _release(path)
    assert isinstance(error, TokenFileError)
    assert str(error) == f"token file {path}: is not a regular file"


def test_a_fifo_swapped_in_after_the_check_does_not_block_either(
    path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    regular = tmp_path / "regular.json"
    _write(regular, json.dumps({"version": 1, "tokens": []}).encode())
    path.parent.mkdir(mode=0o700)
    os.mkfifo(path, 0o600)
    real_lstat = os.lstat

    def lstat(p: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        # the path looks like a regular file when checked, and is a FIFO when opened
        return real_lstat(regular if Path(p) == path else p, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", lstat)
    try:
        error = _within(2, FileTokenStore(path).entries)
    finally:
        _release(path)
    assert isinstance(error, TokenFileError)
    assert str(error) == f"token file {path}: is not a regular file"


def test_a_symlink_is_refused(path: Path, tmp_path: Path) -> None:
    target = tmp_path / "real.json"
    _write(target, json.dumps({"version": 1, "tokens": []}).encode())
    path.parent.mkdir(mode=0o700)
    path.symlink_to(target)
    with pytest.raises(TokenFileError) as info:
        FileTokenStore(path).entries()
    assert str(info.value) == f"token file {path}: is a symbolic link"


def test_a_file_owned_by_another_user_is_refused(
    path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write(path, json.dumps({"version": 1, "tokens": []}).encode())
    monkeypatch.setattr(os, "getuid", lambda: os.stat(path).st_uid + 1)
    with pytest.raises(TokenFileError) as info:
        FileTokenStore(path).entries()
    assert str(info.value) == f"token file {path}: is not owned by the current user"


# ---- liteaicli hub token ----------------------------------------------------------------------


@pytest.fixture
def cli_clock(monkeypatch: pytest.MonkeyPatch, clock: Clock) -> Clock:
    monkeypatch.setattr(tokens, "_utcnow", clock)
    return clock


def _create(path: Path, *extra: str) -> tuple[str, str]:
    result = runner.invoke(
        cli.app, ["hub", "token", "create", "--account", "alice", "--file", str(path), *extra]
    )
    assert result.exit_code == 0, result.output
    return result.stdout, result.stderr


def test_create_prints_the_token_once_with_a_warning(path: Path, cli_clock: Clock) -> None:
    out, err = _create(path, "--label", "laptop")
    token = out.strip()
    assert out == token + "\n"
    entry = FileTokenStore(path).lookup(token)
    assert entry == TokenEntry(_sha(token)[:8], "alice", "laptop", T0, None)
    assert err == (
        f"liteaicli: created token {entry.id} for account alice; it is shown only now "
        "and cannot be shown again\n"
    )
    assert token not in path.read_text()


def test_list_shows_id_account_label_and_times_and_no_secret(path: Path, cli_clock: Clock) -> None:
    token = _create(path, "--label", "laptop")[0].strip()
    cli_clock.now = T0 + timedelta(minutes=5)
    store = FileTokenStore(path, clock=cli_clock)
    entry = store.lookup(token)
    assert entry is not None
    store.touch(entry.id)
    _create(path)
    second = next(e for e in FileTokenStore(path).entries() if e.id != entry.id)
    result = runner.invoke(cli.app, ["hub", "token", "list", "--file", str(path)])
    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines() == [
        "ID        ACCOUNT  LABEL   CREATED                    LAST SEEN",
        f"{entry.id}  alice    laptop  2026-11-30T09:00:00+00:00  2026-11-30T09:05:00+00:00",
        f"{second.id}  alice            2026-11-30T09:05:00+00:00  never",
    ]
    assert token not in result.output and _sha(token) not in result.output


def test_list_with_no_tokens_says_so(path: Path) -> None:
    result = runner.invoke(cli.app, ["hub", "token", "list", "--file", str(path)])
    assert (result.exit_code, result.stdout) == (0, "no pairing tokens\n")


def test_revoke_removes_one_and_an_unknown_id_exits_1(path: Path, cli_clock: Clock) -> None:
    token = _create(path)[0].strip()
    entry = FileTokenStore(path).lookup(token)
    assert entry is not None
    result = runner.invoke(cli.app, ["hub", "token", "revoke", entry.id, "--file", str(path)])
    assert (result.exit_code, result.stdout) == (0, f"revoked {entry.id}\n")
    assert FileTokenStore(path).lookup(token) is None
    again = runner.invoke(cli.app, ["hub", "token", "revoke", entry.id, "--file", str(path)])
    assert (again.exit_code, again.stderr) == (1, f"liteaicli: no token with id {entry.id}\n")


def test_create_prints_the_id_of_the_token_it_made_without_a_second_lookup(
    path: Path, cli_clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(FileTokenStore, "lookup", lambda self, token: None)
    out, err = _create(path)
    assert err.startswith(f"liteaicli: created token {_sha(out.strip())[:8]} for account alice;")


@pytest.mark.skipif(
    os.name != "nt" and os.geteuid() == 0, reason="root ignores directory permissions"
)
def test_an_os_error_names_the_path(path: Path) -> None:
    path.parent.mkdir(mode=0o700)
    path.parent.chmod(0o500)
    try:
        result = runner.invoke(
            cli.app, ["hub", "token", "create", "--account", "a", "--file", str(path)]
        )
    finally:
        path.parent.chmod(0o700)
    assert (result.exit_code, result.stdout) == (1, "")
    assert result.stderr == f"liteaicli: {path}.lock: Permission denied\n"


def test_create_refuses_a_bad_account_with_exit_2(path: Path) -> None:
    result = runner.invoke(
        cli.app, ["hub", "token", "create", "--account", "Alice", "--file", str(path)]
    )
    assert result.exit_code == 2
    assert result.stdout == ""
    assert result.stderr == ("liteaicli: account must match [a-z0-9][a-z0-9_-]{0,62}\n")
    assert not path.exists()


def test_a_corrupt_file_is_an_error_naming_the_path_with_exit_1(path: Path) -> None:
    _write(path, b"{not json")
    for args in (["list"], ["revoke", "abcdef12"], ["create", "--account", "a"]):
        result = runner.invoke(cli.app, ["hub", "token", *args, "--file", str(path)])
        assert result.exit_code == 1
        assert result.stdout == ""
        assert result.stderr == f"liteaicli: token file {path}: is not valid JSON\n"


def test_the_default_file_is_in_the_state_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_clock: Clock
) -> None:
    state = tmp_path / "state"
    monkeypatch.setattr(layer, "default_state_dir", lambda: state)
    result = runner.invoke(cli.app, ["hub", "token", "create", "--account", "default"])
    assert result.exit_code == 0, result.output
    assert FileTokenStore(state / "hub-tokens.json").lookup(result.stdout.strip()) is not None


def test_concurrent_lookups_from_threads_never_read_the_file_at_the_same_time(
    path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The hub looks tokens up in worker threads: one store's cache and file access are
    serialised, and every thread gets the right entry."""
    writer = FileTokenStore(path)
    alice = writer.add("alice", "laptop")
    bob = writer.add("bob", "desktop")
    store = FileTokenStore(path)
    real_read = FileTokenStore._read
    inside = 0
    most = 0
    guard = threading.Lock()

    def slow_read(self: FileTokenStore) -> Any:
        nonlocal inside, most
        with guard:
            inside += 1
            most = max(most, inside)
        threading.Event().wait(0.02)
        try:
            return real_read(self)
        finally:
            with guard:
                inside -= 1

    monkeypatch.setattr(FileTokenStore, "_read", slow_read)
    start = threading.Barrier(8)
    found: list[tuple[str, str | None]] = []

    def look(token: str) -> None:
        start.wait()
        entry = store.lookup(token)
        with guard:
            found.append((token, None if entry is None else entry.account))

    threads = [threading.Thread(target=look, args=(alice if n % 2 else bob,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5)
    assert most == 1
    assert sorted(found) == sorted([(alice, "alice")] * 4 + [(bob, "bob")] * 4)


# ---- check_and_touch: the connection's re-check -----------------------------------------------


def test_check_and_touch_holds_for_the_tokens_own_entry_and_records_last_seen(
    make_store: StoreFactory, clock: Clock
) -> None:
    store = make_store()
    token = store.add("alice", "laptop")
    entry = store.lookup(token)
    assert entry is not None
    clock.now = T0 + timedelta(seconds=7)
    assert store.check_and_touch(token, entry) is True
    assert store.lookup(token) == TokenEntry(entry.id, "alice", "laptop", T0, clock.now)


def test_check_and_touch_fails_for_a_revoked_unknown_or_other_entry(
    make_store: StoreFactory,
) -> None:
    store = make_store()
    token = store.add("alice", "")
    other = store.add("bob", "")
    entry = store.lookup(token)
    other_entry = store.lookup(other)
    assert entry is not None and other_entry is not None
    assert store.check_and_touch(token, other_entry) is False  # another id and account
    assert store.check_and_touch(token, TokenEntry(entry.id, "bob", "", T0, None)) is False
    assert store.check_and_touch("lac_" + "A" * 43, entry) is False
    assert store.check_and_touch("not a token", entry) is False
    assert store.revoke(entry.id)
    assert store.check_and_touch(token, entry) is False
    assert store.lookup(other) == other_entry  # untouched by the failed checks


def test_check_and_touch_reads_the_file_once_when_last_seen_is_not_due(
    path: Path, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = FileTokenStore(path, clock=clock)
    token = store.add("alice", "")
    entry = store.lookup(token)
    assert entry is not None
    assert store.check_and_touch(token, entry)  # writes last_seen: due the first time
    clock.now = T0 + timedelta(seconds=5)  # within TOUCH_INTERVAL: nothing to write
    calls: list[str] = []
    real_lstat = os.lstat

    def counting(p: Any) -> os.stat_result:
        calls.append(str(p))
        return real_lstat(p)

    monkeypatch.setattr(os, "lstat", counting)
    assert store.check_and_touch(token, entry)
    assert calls == [str(path)]


def test_a_last_seen_that_cannot_be_written_does_not_refuse_the_token(
    path: Path, clock: Clock, caplog: pytest.LogCaptureFixture
) -> None:
    store = FileTokenStore(path, clock=clock)
    token = store.add("alice", "")
    entry = store.lookup(token)
    assert entry is not None
    path.parent.chmod(0o500)  # the rewrite's temporary file cannot be created
    try:
        with caplog.at_level(logging.WARNING, logger="lite_aicli.hub.tokens"):
            assert store.check_and_touch(token, entry) is True
    finally:
        path.parent.chmod(0o700)
    assert [r.getMessage() for r in caplog.records] == [
        "the token store failed to record last seen (PermissionError)"
    ]
    assert token not in caplog.text
