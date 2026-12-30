### Task 3: The runner's clone: pull, pin, push state

**Files:**
- Create: `deluge/local/repo.py`
- Test: `tests/test_local_repo.py`

**Interfaces:**
- Produces `class Clone`:
  - `__init__(self, path: Path, run_cmd=subprocess.run)`.
  - `pull(self) -> bool`: `git pull --rebase --quiet origin master`. False on failure, never raises.
  - `head(self) -> str`.
  - `read_state(self) -> State`: the file at `STATE`, or `initial_state()`.
  - `worktree(self, commit: str, dest: Path) -> Path`: `git worktree add --detach dest commit`. If `dest` already exists at that commit, it is reused. If it exists at another commit, `ValueError`.
  - `push_state(self, state: State, message: str) -> bool`. Writes `STATE` (`json.dumps(indent=2)` + newline), commits it alone with `local: {message}`, then up to 5 rounds of `pull --rebase` + `push` with `sleep(5 * attempt)` between. True once pushed. False (no raise) if every round fails; the commit then stays local, and the next `push_state` pushes both.

- [ ] **Step 1: Write the failing tests** against real git in `tmp_path`: a bare `origin`, a "runner" clone, and a second "human" clone. Pass `sleep=lambda s: None` through a constructor parameter.
  - `test_push_state_commits_only_the_state_file_with_a_local_prefix`: an untracked or edited file elsewhere in the clone is not committed.
  - `test_a_racing_push_is_rebased_and_retried`: the human clone pushes between the runner's commit and its push.
  - `test_a_failed_push_keeps_the_commit_for_later`: with `origin` renamed away, the result is False, `git log -1` is the local commit, and after restoring `origin` the next `push_state` lands both.
  - `test_worktree_pins_and_reuses`: the head moves after the worktree is made; the worktree stays at the old commit; a second call returns the same path; a call with another commit raises.
  - `test_pull_failure_is_false_not_raise`.
- [ ] **Step 2: Run them to see them fail.**
- [ ] **Step 3: Implement `Clone`.** The commit author is whatever the clone's git config says. Never `git add -A`.
- [ ] **Step 4: Run them to see them pass.**
- [ ] **Step 5: Commit.** `git commit -m "local: the runner's clone (pull, pinned worktrees, state push with retry)"`

