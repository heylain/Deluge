"""The runner's own git clone: pull master, pin runs to a commit, push state.

The clone is never the user's working copy. Only STATE is ever committed. No
method raises on a git failure (a failed push must never stop training), except
`worktree`, whose callers need to know the run cannot be pinned. Every git call
has a TIMEOUT; one that runs out counts as a failed call.
"""

import json
import subprocess
import time
from pathlib import Path

from . import STATE
from .step import State, initial_state

ROUNDS = 5
TIMEOUT = 120           # seconds for any git call: a hung network is a failure


class Clone:
    def __init__(self, path: Path, run_cmd=subprocess.run, sleep=time.sleep):
        self.path = Path(path)
        self._run = run_cmd
        self._sleep = sleep

    def _git(self, *args: str, cwd=None) -> "subprocess.CompletedProcess":
        cmd = ["git", *args]
        try:
            return self._run(cmd, cwd=cwd or self.path, capture_output=True, text=True,
                             timeout=TIMEOUT)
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
        return self._pull() == "ok"

    def head(self) -> str:
        return self._git("rev-parse", "HEAD").stdout.strip()

    def read_state(self) -> State:
        f = self.path / STATE
        try:
            data = json.loads(f.read_text())
        except (OSError, ValueError):
            return initial_state()
        if not isinstance(data, dict):
            return initial_state()
        return {**initial_state(), **data}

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
        try:
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(text)
        except OSError:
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
