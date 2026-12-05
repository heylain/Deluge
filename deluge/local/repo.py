"""The runner's own git clone: pull master, pin runs to a commit, push state.

The clone is never the user's working copy. Only STATE is ever committed. No
method raises on a git failure (a failed push must never stop training), except
`worktree`, whose callers need to know the run cannot be pinned. Every git call
has a TIMEOUT; one that runs out counts as a failed call.
"""

import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from . import STATE
from .step import State, initial_state, set_alert

ROUNDS = 5
TIMEOUT = 120           # seconds for any git call: a hung network is a failure
UNREADABLE = "state file unreadable; started from an empty state"
KEPT = ("state file on master unreadable; kept the runner's last state "
        "(the hand edit was not applied)")


class Clone:
    def __init__(self, path: Path, run_cmd=subprocess.run, sleep=time.sleep,
                 now=lambda: datetime.now(timezone.utc)):
        self.path = Path(path)
        self._run = run_cmd
        self._sleep = sleep
        self._now = now
        self._before: Optional[str] = None      # HEAD before the last pull()

    def _git(self, *args: str, cwd=None) -> "subprocess.CompletedProcess":
        cmd = ["git", *args]
        try:
            # surrogateescape: bytes that are not UTF-8 (a hand-edited state in
            # `git show`) must not raise; _parse rejects them
            return self._run(cmd, cwd=cwd or self.path, capture_output=True, text=True,
                             errors="surrogateescape", timeout=TIMEOUT)
        except subprocess.TimeoutExpired:
            # exit 124, as timeout(1): every caller already treats non-zero as failed
            return subprocess.CompletedProcess(cmd, 124, "", f"timed out after {TIMEOUT} s")

    def _stash_strays(self) -> None:
        """Set aside uncommitted edits to tracked files (never popped: recover by hand)."""
        if self._git("status", "--porcelain", "--untracked-files=no").stdout.strip():
            self._git("stash", "push", "-m", "deluge-local: stray edits")

    def _unmerged(self) -> bool:
        return bool(self._git("diff", "--name-only", "--diff-filter=U").stdout.strip())

    def _pull(self) -> str:
        """"ok", "conflict" (cleaned up) or "fail"."""
        self._stash_strays()
        r = self._git("pull", "--rebase", "--quiet", "origin", "master")
        # `rebase --abort` succeeds only when a rebase stopped, i.e. a conflict.
        stopped = r.returncode != 0 and self._git("rebase", "--abort").returncode == 0
        if self._unmerged():
            self._git("reset", "--hard", "HEAD")
            return "conflict"
        if stopped:
            return "conflict"
        return "ok" if r.returncode == 0 else "fail"

    def _clear_stale_lock(self) -> None:
        """A git call killed at TIMEOUT can leave .git/index.lock, and every later
        index-touching call (stash, add, commit, reset, rebase) would fail. Clone
        runs git one call at a time, so a lock older than TIMEOUT is stale."""
        lock = self.path / ".git" / "index.lock"
        try:
            if time.time() - lock.stat().st_mtime > TIMEOUT:
                lock.unlink()
        except OSError:                 # none there, or gone already
            pass

    def pull(self) -> bool:
        self._clear_stale_lock()
        r = self._git("rev-parse", "--verify", "--quiet", "HEAD")
        self._before = r.stdout.strip() if r.returncode == 0 else None
        return self._pull() == "ok"

    def head(self) -> str:
        """origin/master's commit, the one a run is pinned to. Not HEAD: HEAD can be
        the runner's own unpushed state commit, which a rebase or a conflict reset
        replaces, so origin would never have it. The code and the queue are the
        same at both: the runner's commits touch only the state file."""
        return self._git("rev-parse", "origin/master").stdout.strip()

    @staticmethod
    def _parse(text: str) -> Optional[State]:
        try:
            text.encode("utf-8")        # escaped non-UTF-8 bytes raise here
            data = json.loads(text)
        except ValueError:              # UnicodeError and JSONDecodeError alike
            return None
        return {**initial_state(), **data} if isinstance(data, dict) else None

    def _show(self, ref: Optional[str]) -> Optional[State]:
        if ref is None:
            return None
        shown = self._git("show", f"{ref}:{STATE.as_posix()}")
        return self._parse(shown.stdout) if shown.returncode == 0 else None

    def read_state(self) -> State:
        """The working copy's state; a missing file is a fresh start. An unreadable
        one (not JSON, not UTF-8) falls back to HEAD's; then to HEAD's from before
        the last pull(), with an alert: the runner pulls before it reads, so a typo
        pushed to master is in the working copy, HEAD and origin/master alike, and
        only the pre-pull commit still has the runner's state; then to
        origin/master's. Only if all fail, an empty state with an alert, so the
        public `done` history is never replaced in silence."""
        f = self.path / STATE
        try:
            text = f.read_text()
        except FileNotFoundError:
            return initial_state()
        except (OSError, ValueError):   # ValueError: UnicodeDecodeError
            text = ""
        state = self._parse(text)
        if state is None:
            state = self._show("HEAD")
        if state is None:
            state = self._show(self._before)
            if state is not None:
                return set_alert(state, KEPT, self._now())
        if state is None:
            state = self._show("origin/master")
        if state is not None:
            return state
        return set_alert(initial_state(), UNREADABLE, self._now())

    def worktree(self, commit: str, dest: Path) -> Path:
        dest = Path(dest)
        full = self._git("rev-parse", "--verify", f"{commit}^{{commit}}").stdout.strip()
        if dest.exists():
            at = self._git("rev-parse", "HEAD", cwd=dest).stdout.strip()
            if full and at == full:
                return dest
            raise ValueError(f"{dest} exists at {at or 'an unknown commit'}, not {commit}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        r = self._git("worktree", "add", "--detach", str(dest), commit)
        if r.returncode != 0:
            raise RuntimeError(f"git worktree add failed: {r.stderr.strip()}")
        return dest

    def _commit_state(self, text: str, message: str) -> bool:
        f = self.path / STATE
        path = str(STATE)
        tmp = f.with_name(f".{f.name}.tmp")
        try:
            # atomic: a power cut mid-write leaves the old file, never half a new one
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(text)
            with open(tmp, "rb") as handle:
                os.fsync(handle.fileno())
            os.replace(tmp, f)
        except OSError:
            try:
                tmp.unlink()
            except OSError:
                pass
            return False
        # -f: the file is ours even if a .gitignore rule would match it.
        if self._git("add", "-f", "--", path).returncode == 0:
            changed = self._git("diff", "--cached", "--quiet", "HEAD", "--", path)
            if changed.returncode == 1:
                self._git("commit", "--quiet", "-m", f"local: {message}", "--", path)
        return True

    def push_state(self, state: State, message: str) -> bool:
        text = json.dumps(state, indent=2) + "\n"
        self._clear_stale_lock()
        if not self._commit_state(text, message):
            return False
        for attempt in range(1, ROUNDS + 1):
            pulled = self._pull()
            if pulled == "ok" and self._git("push", "--quiet", "origin",
                                            "HEAD:master").returncode == 0:
                return True
            if pulled == "conflict":
                # The runner's state wins; earlier unpushed state commits are
                # superseded snapshots, so drop them and commit the current one.
                self._git("reset", "--hard", "origin/master")
                if not self._commit_state(text, message):
                    return False
            if attempt < ROUNDS:
                self._sleep(5 * attempt)
        return False
