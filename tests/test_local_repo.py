import json
import os
import subprocess
import time
from datetime import datetime, timezone

import pytest

from deluge.local import STATE
from deluge.local.repo import TIMEOUT, Clone
from deluge.local.step import initial_state


def git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                          text=True).stdout.strip()


def _identify(path):
    git(path, "config", "user.name", "t")
    git(path, "config", "user.email", "t@example.invalid")


@pytest.fixture
def repos(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", "/dev/null")
    origin = tmp_path / "origin.git"
    git(tmp_path, "init", "--bare", "-b", "master", str(origin))
    seed = tmp_path / "seed"
    git(tmp_path, "init", "-b", "master", str(seed))
    _identify(seed)
    (seed / "README").write_text("hi\n")
    git(seed, "add", "README")
    git(seed, "commit", "-m", "init")
    git(seed, "push", str(origin), "master")
    out = {"origin": origin, "tmp": tmp_path}
    for name in ("runner", "human"):
        git(tmp_path, "clone", "-b", "master", str(origin), name)
        _identify(tmp_path / name)
        out[name] = tmp_path / name
    out["clone"] = Clone(out["runner"], sleep=lambda s: None)
    return out


def test_push_state_commits_only_the_state_file_with_a_local_prefix(repos):
    runner, clone = repos["runner"], repos["clone"]
    (runner / "stray.txt").write_text("x")
    (runner / "README").write_text("edited\n")
    git(runner, "add", "README")
    state = {**initial_state(), "status": "running"}
    assert clone.push_state(state, "start a") is True
    assert git(runner, "log", "-1", "--format=%s") == "local: start a"
    assert git(runner, "show", "--name-only", "--format=", "HEAD") == str(STATE)
    assert git(repos["origin"], "log", "-1", "--format=%s", "master") == "local: start a"
    assert (runner / STATE).read_text() == json.dumps(state, indent=2) + "\n"
    assert "stray.txt" in git(runner, "status", "--porcelain")
    assert clone.read_state()["status"] == "running"


def test_read_state_fills_missing_keys(repos):
    clone = repos["clone"]
    assert clone.read_state() == initial_state()
    (repos["runner"] / STATE).parent.mkdir(parents=True)
    (repos["runner"] / STATE).write_text(json.dumps({"status": "running"}))
    got = clone.read_state()
    assert got["status"] == "running" and got["skipped"] == []


def test_a_racing_push_is_rebased_and_retried(repos):
    runner, human = repos["runner"], repos["human"]
    calls = []

    def racing(cmd, **kw):
        calls.append(cmd)
        if cmd[:2] == ["git", "commit"] and len(calls) < 50 and not getattr(racing, "done", False):
            racing.done = True
            r = subprocess.run(cmd, **kw)
            (human / "other.txt").write_text("o")
            git(human, "add", "other.txt")
            git(human, "commit", "-m", "human")
            git(human, "push", "origin", "master")
            return r
        return subprocess.run(cmd, **kw)

    clone = Clone(runner, run_cmd=racing, sleep=lambda s: None)
    assert clone.push_state(initial_state(), "m") is True
    git(repos["origin"], "rev-parse", "master")
    log = git(repos["origin"], "log", "--format=%s", "master")
    assert log.splitlines()[:2] == ["local: m", "human"]


def test_a_failed_push_keeps_the_commit_for_later(repos):
    runner, clone, origin = repos["runner"], repos["clone"], repos["origin"]
    gone = repos["tmp"] / "origin-away.git"
    origin.rename(gone)
    assert clone.push_state({**initial_state(), "status": "running"}, "one") is False
    assert git(runner, "log", "-1", "--format=%s") == "local: one"
    gone.rename(origin)
    assert clone.push_state({**initial_state(), "status": "stopped"}, "two") is True
    assert git(origin, "log", "--format=%s", "-2", "master").splitlines() == ["local: two", "local: one"]


def test_unchanged_state_still_pushes_earlier_commits(repos):
    origin, clone = repos["origin"], repos["clone"]
    gone = repos["tmp"] / "away.git"
    origin.rename(gone)
    assert clone.push_state(initial_state(), "one") is False
    gone.rename(origin)
    assert clone.push_state(initial_state(), "same") is True
    assert git(origin, "log", "-1", "--format=%s", "master") == "local: one"


def test_worktree_pins_and_reuses(repos, tmp_path):
    runner, human, clone = repos["runner"], repos["human"], repos["clone"]
    old = clone.head()
    dest = tmp_path / "wt" / "a"
    assert clone.worktree(old, dest) == dest
    (human / "new.txt").write_text("n")
    git(human, "add", "new.txt")
    git(human, "commit", "-m", "more")
    git(human, "push", "origin", "master")
    assert clone.pull() is True
    assert clone.head() != old
    assert git(dest, "rev-parse", "HEAD") == old
    assert clone.worktree(old, dest) == dest
    with pytest.raises(ValueError):
        clone.worktree(clone.head(), dest)


def test_pull_failure_is_false_not_raise(repos):
    origin = repos["origin"]
    origin.rename(repos["tmp"] / "away.git")
    assert repos["clone"].pull() is False


def test_a_stray_edit_is_stashed_and_pull_still_lands(repos):
    runner, human, clone = repos["runner"], repos["human"], repos["clone"]
    (human / "README").write_text("upstream\n")
    git(human, "commit", "-am", "upstream")
    git(human, "push", "origin", "master")
    (runner / "README").write_text("stray\n")
    assert clone.pull() is True
    assert (runner / "README").read_text() == "upstream\n"
    assert git(runner, "diff", "--name-only", "--diff-filter=U") == ""
    assert "deluge-local: stray edits" in git(runner, "stash", "list")


def test_a_conflicting_state_commit_is_replaced_by_the_runners_state(repos):
    runner, human, clone = repos["runner"], repos["human"], repos["clone"]
    (human / STATE).parent.mkdir(parents=True)
    (human / STATE).write_text("human wrote this\n")
    git(human, "add", "-f", str(STATE))
    git(human, "commit", "-m", "human state")
    git(human, "push", "origin", "master")
    state = {**initial_state(), "status": "running"}
    assert clone.push_state(state, "m") is True
    assert git(repos["origin"], "show", f"master:{STATE}") == json.dumps(state, indent=2)
    assert not (runner / ".git" / "rebase-merge").exists()
    assert not (runner / ".git" / "rebase-apply").exists()
    assert git(runner, "status", "--porcelain", "--untracked-files=no") == ""


def test_a_rejected_push_is_retried_after_one_sleep(repos):
    sleeps, seen = [], []

    def flaky(cmd, **kw):
        if cmd[:2] == ["git", "push"]:
            seen.append(cmd)
            if len(seen) == 1:
                return subprocess.CompletedProcess(cmd, 1, "", "rejected")
        return subprocess.run(cmd, **kw)

    clone = Clone(repos["runner"], run_cmd=flaky, sleep=sleeps.append)
    assert clone.push_state(initial_state(), "m") is True
    assert sleeps == [5]


def test_a_write_failure_returns_false(repos, monkeypatch):
    def boom(self, *a, **k):
        raise OSError("disk full")

    monkeypatch.setattr("pathlib.Path.write_text", boom)
    assert repos["clone"].push_state(initial_state(), "m") is False


def test_a_hung_git_is_a_failure_never_a_raise(repos):
    timeouts = []

    def hung(cmd, **kw):
        timeouts.append(kw.get("timeout"))
        if cmd[1] in ("pull", "push"):              # the network calls hang
            raise subprocess.TimeoutExpired(cmd, kw["timeout"])
        return subprocess.run(cmd, **kw)

    clone = Clone(repos["runner"], run_cmd=hung, sleep=lambda s: None)
    assert clone.pull() is False
    assert clone.push_state({**initial_state(), "status": "running"}, "heartbeat") is False
    assert set(timeouts) == {120}
    assert git(repos["runner"], "log", "-1", "--format=%s") == "local: heartbeat"


def _index_lock(clone_path, age_seconds):
    lock = clone_path / ".git" / "index.lock"
    lock.write_text("")
    then = time.time() - age_seconds
    os.utime(lock, (then, then))
    return lock


def test_a_stale_index_lock_is_cleared(repos):
    runner, human, clone = repos["runner"], repos["human"], repos["clone"]
    (human / "queue.txt").write_text("r1\n")                # a run queued from a phone
    git(human, "add", "queue.txt")
    git(human, "commit", "-m", "queue r1")
    git(human, "push", "origin", "master")
    lock = _index_lock(runner, TIMEOUT + 60)                # left by a git killed at TIMEOUT
    assert clone.pull() is True
    assert not lock.exists() and (runner / "queue.txt").exists()
    lock = _index_lock(runner, TIMEOUT + 60)
    assert clone.push_state({**initial_state(), "status": "running"}, "heartbeat") is True
    assert not lock.exists()
    assert git(repos["origin"], "log", "-1", "--format=%s", "master") == "local: heartbeat"


def test_a_fresh_index_lock_is_left_alone(repos):
    lock = _index_lock(repos["runner"], 0)
    repos["clone"].pull()
    assert lock.exists()


T = datetime(2026, 12, 4, 20, 0, tzinfo=timezone.utc)
UNREADABLE = "state file unreadable; started from an empty state"


def test_head_is_origins_master_not_an_unpushed_state_commit(repos):
    runner, human, origin, clone = repos["runner"], repos["human"], repos["origin"], repos["clone"]
    gone = repos["tmp"] / "away.git"
    origin.rename(gone)
    assert clone.push_state({**initial_state(), "status": "running"}, "one") is False
    gone.rename(origin)
    local = git(runner, "rev-parse", "HEAD")            # the runner's unpushed state commit
    pinned = clone.head()
    assert pinned != local and pinned == git(origin, "rev-parse", "master")
    (human / "queue.txt").write_text("r2\n")            # a phone pushes meanwhile: a rebase
    git(human, "add", "queue.txt")
    git(human, "commit", "-m", "queue r2")
    git(human, "push", "origin", "master")
    assert clone.push_state({**initial_state(), "status": "stopped"}, "two") is True
    assert subprocess.run(["git", "merge-base", "--is-ancestor", pinned, "master"],
                          cwd=origin).returncode == 0
    # HEAD's commit was rewritten by the rebase: origin never received it
    assert subprocess.run(["git", "cat-file", "-e", f"{local}^{{commit}}"],
                          cwd=origin, capture_output=True).returncode != 0


def _commit_state_text(path, text):
    (path / STATE).parent.mkdir(parents=True, exist_ok=True)
    (path / STATE).write_text(text)
    git(path, "add", "-f", str(STATE))
    git(path, "commit", "-m", "state")


def test_an_unreadable_state_file_falls_back_to_head(repos):
    runner, clone = repos["runner"], repos["clone"]
    good = {**initial_state(), "status": "stopped", "done": [{"name": "r0"}]}
    assert clone.push_state(good, "one") is True
    (runner / STATE).write_text('{"status": "runn')        # truncated by a power cut
    assert clone.read_state() == good


def test_an_unreadable_state_at_head_falls_back_to_origin(repos):
    runner, clone = repos["runner"], repos["clone"]
    good = {**initial_state(), "status": "stopped", "done": [{"name": "r0"}]}
    assert clone.push_state(good, "one") is True
    _commit_state_text(runner, '{"status": ')                # a typo, committed, not pushed
    assert clone.read_state() == good


def test_a_state_unreadable_everywhere_starts_empty_with_an_alert(repos):
    runner = repos["runner"]
    (runner / STATE).parent.mkdir(parents=True)
    (runner / STATE).write_text("[1, 2")                     # neither HEAD nor origin has one
    clone = Clone(runner, sleep=lambda s: None, now=lambda: T)
    state = clone.read_state()
    assert state["alert"] == {"message": UNREADABLE, "time": T.isoformat(timespec="seconds")}
    assert {**state, "alert": None, "updated": None} == initial_state()

    _commit_state_text(runner, "[1, 2]")                     # JSON, but not an object
    git(runner, "push", "origin", "master")
    assert clone.read_state()["alert"]["message"] == UNREADABLE


KEPT = "state file on master unreadable; kept the runner's last state (the hand edit was not applied)"


def _push_human_state(repos, data: bytes):
    human = repos["human"]
    git(human, "pull", "--quiet", "origin", "master")
    (human / STATE).parent.mkdir(parents=True, exist_ok=True)
    (human / STATE).write_bytes(data)
    git(human, "add", "-f", str(STATE))
    git(human, "commit", "-m", "hand edit")
    git(human, "push", "origin", "master")


@pytest.mark.parametrize("typo", [b'{"done": [,,]}\n', b'{"status": "\xff"}\n'],
                         ids=["json", "not-utf8"])
def test_a_typo_pushed_to_master_keeps_the_state_from_before_the_pull(repos, typo):
    # The runner pulls before it reads, so the typo reaches the working copy,
    # HEAD and origin/master alike: only the pre-pull commit still has the state.
    runner = repos["runner"]
    clone = Clone(runner, sleep=lambda s: None, now=lambda: T)
    good = {**initial_state(), "status": "stopped", "done": [{"name": "r0"}],
            "pending": [{"name": "r1"}]}
    assert clone.push_state(good, "stopped") is True
    _push_human_state(repos, typo)

    assert clone.pull() is True
    assert (runner / STATE).read_bytes() == typo
    state = clone.read_state()
    assert state["alert"] == {"message": KEPT, "time": T.isoformat(timespec="seconds")}
    assert {**state, "alert": None, "updated": None} == {**good, "updated": None}

    assert clone.push_state(state, "runner started") is True     # master is healed
    shown = git(repos["origin"], "show", f"master:{STATE.as_posix()}")
    assert json.loads(shown)["pending"] == [{"name": "r1"}]


def test_a_readable_hand_edit_pushed_to_master_is_taken_without_an_alert(repos):
    clone = repos["clone"]
    assert clone.push_state({**initial_state(), "done": [{"name": "r0"}]}, "one") is True
    edited = {**initial_state(), "done": [{"name": "r0"}, {"name": "r9"}]}
    _push_human_state(repos, json.dumps(edited).encode())
    assert clone.pull() is True
    assert clone.read_state() == edited


def test_a_non_utf8_state_file_is_unreadable_not_a_crash(repos):
    runner, clone = repos["runner"], repos["clone"]
    good = {**initial_state(), "status": "stopped", "done": [{"name": "r0"}]}
    assert clone.push_state(good, "one") is True
    (runner / STATE).write_bytes(b'{"status": "\xff"}')      # working copy
    assert clone.read_state() == good
    _commit_state_text(runner, "x")                          # HEAD: also not UTF-8
    (runner / STATE).write_bytes(b'{"status": "\xfe"}')
    git(runner, "commit", "-qam", "bytes")
    assert clone.read_state() == good                        # origin/master's


def test_a_missing_state_file_is_a_fresh_start_without_an_alert(repos):
    assert repos["clone"].read_state() == initial_state()


def test_the_state_is_written_atomically(repos, monkeypatch):
    runner, clone = repos["runner"], repos["clone"]
    good = {**initial_state(), "status": "stopped"}
    assert clone.push_state(good, "one") is True
    before = (runner / STATE).read_text()

    def boom(src, dst):
        raise OSError("power cut")

    monkeypatch.setattr(os, "replace", boom)
    assert clone.push_state({**good, "status": "running"}, "two") is False
    assert (runner / STATE).read_text() == before
    assert sorted(p.name for p in (runner / STATE).parent.iterdir()) == [STATE.name]
