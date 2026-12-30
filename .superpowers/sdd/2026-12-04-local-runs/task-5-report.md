# Task 5 report: the runner loop

Status: DONE_WITH_CONCERNS. Commit `0f646b2 local: the runner loop` on `local` (base 8b1e866). Not pushed.

## What was implemented

`deluge/local/runner.py` (343 lines):

- The constants `HEARTBEAT`, `PENDING_ALERT`, `MIN_FREE_GB` and `IDLE_POLL`.
- `progress(log_path)`: the last step record's `step` and `tokens_seen`, and the median `tokens_per_second` of the last 20 step records, with Nones skipped. Task 6's `status` can reuse it.
- `Runner` has the brief's constructor, `request_stop()` (only sets a flag) and `run()`.
- One method per step of a pass:
  - `_pass`
  - `_next_entry`: the live run's pinned entry, or a pick, or idle.
  - `_queue`
  - `_resources_ok`: disk, then GPU.
  - `_start`
  - `_preflight`: data, worktree, configs, import, checkpoint.
  - `_fetch`
  - `_session`
  - `_train`: the poll loop, the stop and the heartbeat.
  - `_heartbeat`
  - `_retry_pending`
  - `_upload`
- Helpers: `_alert` (set and push, unless that message is already the current alert), `_push` (never fatal), `_wait` (sliced sleep that ends early on a stop), `_refuse`, and `_public` (strips clone and home paths from error text).

## Files changed

- `deluge/local/runner.py`: new.
- `tests/test_local_runner.py`: new. The fakes `Clock` (with `at()` timers), `FakeClone`, `FakeScratch`, `FakeProcess` and `Script`, plus a `World` harness.
- `deluge/local/step.py`: two pure helpers (R21), below.
- `tests/test_local_step.py`: one test per helper.

## Helpers added to step.py (R21)

- `set_status(state, status, now)`: changes only `status` and `updated`. It raises `ValueError` outside `running|stopped|idle`. It is used for:
  - a stop outside training;
  - entering idle;
  - `running` at each `begin_session`. `begin_session` leaves the status alone, so a run resumed after a stop would otherwise train while the state says `stopped`, which the daily silence check ignores.
- `close_session(state, exit_code, now)`: records only the live session's `end` and `exit_code`. It runs before `refuse` when exit 0 comes without `final_eval.json` (R18), so the failed record's history is complete.

## Tests

- The brief's 15 tests, all present.
- Added:
  - `test_each_overdue_hand_off_alerts_once` (R19's per-name set; the brief's test cannot tell it apart from the same-message dedupe);
  - `test_a_run_that_cannot_train_its_pinned_code_is_refused`, three cases: deluge imported from outside the worktree, the import check failing, and a worktree left at another commit;
  - `test_no_head_commit_pins_nothing_and_tries_again`;
  - `test_data_failing_its_checksums_alerts_once_and_waits` (R10);
  - `test_exit_0_without_final_eval_is_refused` (R18);
  - `test_no_sleep_block_alerts_and_training_goes_on` (R23);
  - `test_a_stop_never_begins_an_upload` (R20);
  - `test_a_broken_queue_alerts_and_idles`;
  - `test_a_trainer_that_cannot_start_counts_as_a_crash`.
- No real sleeping, git, network or GPU. `host.BACKOFF_SECONDS` is monkeypatched to 0 (R7).
- `test_one_run_end_to_end` also checks:
  - the R8 push order, exactly;
  - the trainer's cwd, commit, `--out`, and that the command ends with `--micro-batch 2 --deadline-minutes 0`;
  - that no tmp path appears in any pushed state;
  - that `run_id` has no `/`.

Results:
- `tests/test_local_runner.py` + `tests/test_local_step.py`: 48 passed. The same 48 also pass under Python 3.10, in a throwaway venv with pyyaml and pytest.
- Full suite, `.venv/bin/python -m pytest -q`: **920 passed, 1 skipped**. The baseline was 892 + 1 skipped; this adds 26 runner tests and 2 step tests.

## TDD evidence

RED for the step helpers:
- Command: `.venv/bin/python -m pytest -q tests/test_local_step.py`
- Output: `FAILED ...test_set_status_changes_only_the_status_and_its_time`, `FAILED ...test_close_session_records_only_the_end_and_exit_code` (AttributeError: module has no attribute), `2 failed, 20 passed`.
- Expected: the helpers did not exist yet.

RED for the runner:
- First run: `.venv/bin/python -m pytest -q tests/test_local_runner.py` stopped at collection with `ModuleNotFoundError: No module named 'deluge.local.runner'`.
- A stub `Runner` whose `run()` raises `NotImplementedError` then gave `22 failed in 0.21s`, every test failing on `NotImplementedError`.
- Expected: there was no loop yet.

GREEN:
- `.venv/bin/python -m pytest -q tests/test_local_runner.py` gave `22 passed` (then 26 with the tests added later), and `.venv/bin/python -m pytest -q` gave `920 passed, 1 skipped in 14.76s`.
- Tests added after their code were shown to bite by mutation. Each of these edits made the named test fail:
  - worktree at `clone.head()` instead of the pinned commit: the stop/resume test;
  - `stop_requested=False`: the stop/resume test;
  - no stop check before an upload: `test_a_stop_never_begins_an_upload`;
  - no `_overdue` set: `test_each_overdue_hand_off_alerts_once`;
  - an idle push on every poll: the idle test;
  - no checkpoint check, no config check, no R9 retry at heartbeats, no head guard, import or worktree errors not caught: each its own test.

## Calls made where the brief left room

1. **Disk and GPU are checked between `pick` and `start`** for a new run. The brief puts them in pre-flight, after `start`. The spec says "no new run starts". Checking first also means a wrong `gpu` in a queue entry can be fixed by editing the queue: once pinned, the entry can only be changed in the state file. A live run is still checked before every session, and the pre-flight order is otherwise the brief's.
2. **When the idle push happens.** "Push if changed" could not give R8's idle push, because `after_session` has already set the status to `idle`. The runner pushes `idle` once on entering idle. A flag is reset at each `start` and is false at process start.
3. **Push messages the brief does not name:**
   - `alert` when an alert is raised outside another push (taken name from `pick`, disk, GPU, checksums, overdue hand-off, no sleep block, broken queue);
   - `refused <name>`;
   - `retry <name>` and `failed <name>`, from the outcome names.
4. **A broken queue or chain/Vast state file** gives an alert with the paths stripped (`queue or chain/Vast state unreadable: configs/local/runs.yaml: runs[0] is missing ...`) and then idles. If it raised instead, systemd would restart the runner every `RestartSec=60` with a `runner started` commit each time.
5. **Failures counted or refused rather than raised:**
   - `gpu_name()` raising: the device is `unknown`, which gives the wrong-GPU alert (e.g. no driver at boot).
   - `proc.start()` raising: exit code 1, a crash bounded by `MAX_CRASHES`.
   - An empty `head()`: wait `poll_seconds` and pin nothing.
   - `clone.worktree` raising (ValueError, RuntimeError or OSError): refused as `<name>: cannot check out <c7> into its worktree`.
   - `import_check` raising: refused as `<name>: cannot import deluge at <c7>`.
6. **Config paths must resolve inside the worktree.** An absolute or `../` path in the queue is refused like a missing file.
7. **A hand-off needs all four files present.** If any is missing, it stays pending and alerts after 6 h, rather than uploading an incomplete set.
8. **One data directory, `home/data`, as the decisions say.** The per-process cache is keyed by the last repo fetched, so a run on a different dataset fetches again rather than training on the wrong `train.bin`.
9. **Alerts are deduplicated by message.** `_alert` never re-sets the current message (R10, R22, R23). R19's per-process set is applied on top of that.
10. The low-disk figure is rounded down: 12.7 shows as "12 GB".
11. There is no delay between crash retries.

## Self-review against the anti-goals

- **Code other than the pinned commit.** The worktree always uses `run["commit"]`, and a worktree at another commit is refused. Configs must exist inside the worktree. `deluge` must import from the worktree. The live run uses its pinned entry, not the queue.
- **A stop counted as a crash.** `stop_requested=self._stop` is passed to `after_session`. A stop outside training only changes the status. No upload begins after a stop.
- **A crash retried forever.** `MAX_CRASHES` comes from `after_session`. A trainer that fails to start counts as a crash.
- **Restart from step 0 after progress.** Refused when `run["tokens_seen"] > 0` and there is no checkpoint.
- **Personal data in public state.** Messages use names, repo-relative paths, `commit[:7]`, repo ids and the GPU string. Error texts go through `_public`, and tests assert no tmp path appears. Absolute paths appear only in journal `log()` lines.
- **Silent death.** Every state change is pushed, heartbeats come every 6 h while training, and pushes are best effort.

## Concerns

1. **A crash before the first checkpoint fails the run on the next session.** `after_session` stores the log's `tokens_seen`, which is above 0, so the next pre-flight refuses with "has trained N tokens but no checkpoint". A transient crash in a dev run's first ~41 min therefore costs the run, not one of its three tries. This is the brief's rule as written, and it matches Vast's NO_HANDOFF. Flagging it so it is a conscious choice.
2. **Non-checksum fetch failures retry silently forever (R10, as ruled).** A persistent non-network failure would never alert: a missing token, or a mistyped repo (HF 404). It is caught only if the pushed status is `running` and the daily silence check fires. A resumed run whose last pushed status is `stopped` would wait silently. Suggestion: alert once after fetch failures have persisted for `HEARTBEAT`.
3. **Stop latency during an upload.** A pending retry at a heartbeat (R9) blocks the poll loop while it uploads (~1.3 GB). A SIGTERM in that window reaches the trainer only after the upload. If that takes more than `TimeoutStopSec=300`, systemd SIGKILLs the trainer, losing at most one checkpoint interval. This only happens while a hand-off is pending.
4. **`Clone`'s git calls have no timeout (Task 3).** A `git push` hung on a half-working network would block the loop, and with it stop handling.
5. **For Task 6:** `now` must be timezone-aware UTC (`lambda: datetime.now(timezone.utc)`), because it is subtracted from `fromisoformat` state times. Here and in `note_start`, a naive `now` raises TypeError.
6. **Status while waiting.** A resumed live run waiting in pre-flight (disk, GPU, data) keeps its last status (e.g. `stopped`) until its session begins. Disk, GPU and checksum waits all alert.
7. **Disk is checked only before sessions**, not during a session.
8. **Provenance comes from the one shared data directory** (`home/data/provenance.json`). A pending hand-off from dataset A retried after dataset B was fetched would upload B's provenance. Batch 2 uses one dataset.

---

# Fix round 1 (R25–R28)

Commit `974b185 local: runner recovers from early crashes, slow fetches and hung git` (new commit, 0f646b2 not amended). Not pushed.

## Changes

- **R25 (concern 1): the refusal now keys on checkpoints.**
  - New pure helper `step.note_checkpoint(state, checkpoint, now)` (R21). It records the newest `step-*.pt` file name in `run["checkpoint"]`, or None before the first. **Once a name is recorded it is never cleared.** If the run directory loses its checkpoints in the middle of a session, the next pre-flight still refuses rather than restarting from step 0.
  - The runner calls it after every session, before `after_session`. It also calls it at every heartbeat (my addition), so a power cut mid-session does not lose the fact that a checkpoint exists.
  - Pre-flight now refuses only when `run.get("checkpoint")` names a checkpoint and `runs/<name>/` holds none. Message: `"<name>: saved <file> but its run directory holds no checkpoint"`.
  - A crash before the first checkpoint retries from step 0 under the normal crash rule.
  - `start` is unchanged: it does not add the key. The runner reads it with `.get`.
- **R26 (concern 2): alert on a long fetch failure.**
  - A non-checksum fetch failure that has lasted more than `FETCH_ALERT = 1 h` alerts once per failure streak: `"<repo>: data fetch failing since <iso>: <ExceptionType>"`. The exception's text is never included.
  - The streak resets on a successful fetch or on a checksum `ValueError`.
  - Retries continue every `poll_seconds`.
- **R27 (concern 3): `request_stop()` forwards to the live trainer.**
  - `request_stop()` also calls `stop()` on the live `TrainProcess`.
  - The process is held in `_proc` from just after `start()` until `wait()` returns. To do this, `_train` was split into `_train` (start, then clear `_proc` in a `finally`) and `_watch` (the poll loop).
  - The loop still calls `stop()` when it sees the flag.
- **R28 (concern 4): git timeouts.** `Clone._git` passes `timeout=120` (`repo.TIMEOUT`). `subprocess.TimeoutExpired` becomes a `CompletedProcess` with exit 124, so every caller sees an ordinary failure:
  - `pull()` returns False;
  - a push round fails, and after `ROUNDS` `push_state` returns False;
  - `head()` returns "";
  - `worktree` raises as before.

## Tests

- **R25:**
  - `test_progress_without_a_checkpoint_is_refused` was rewritten: the state names `step-000000040.pt` and `runs/r1/` is absent.
  - New: `test_a_crash_before_the_first_checkpoint_retries_from_step_0`, where a crash at step 10 with no checkpoint is retried, the run then finishes, and no alert is raised.
  - New: `test_three_crashes_before_the_first_checkpoint_still_fail_the_run`.
  - The stop test now also checks `run["checkpoint"] == "step-000000040.pt"`.
  - New: `test_note_checkpoint_names_the_newest_and_is_never_cleared` in `tests/test_local_step.py`.
- **R26:** `test_a_data_fetch_failing_for_over_an_hour_alerts_once`. There are 150 failures, 30 s apart, whose OSError text holds a URL with a fake token. Exactly one alert is raised, at T0+60m30s (the first failure more than 1 h after the first). The 151st fetch trains. The token text appears nowhere in any pushed state.
- **R27:** `test_a_stop_during_a_heartbeat_upload_reaches_the_trainer_at_once`. r1's hand-off is pending and r2 is training. A stop is requested from inside `FakeScratch.upload` during the 7 h heartbeat retry, and the fake trainer has already received `stop()` before the upload returns. The run ends `stopped`, with exit code 2.
- **R28:** `test_a_hung_git_is_a_failure_never_a_raise` in `tests/test_local_repo.py`. A `run_cmd` raises `TimeoutExpired` for pull and push and runs real git otherwise. `pull()` returns False and `push_state()` returns False with no exception. Every call passed `timeout=120`. The state commit stays local.
- Test fakes:
  - `Script` gained `checkpoint` (False means the trainer crashed before its first save).
  - `FakeScratch` gained an `on_upload` hook.

## Commands and output

RED:
- `.venv/bin/python -m pytest -q tests/test_local_repo.py` gave `1 failed, 11 passed` (`KeyError: 'timeout'`: no timeout was passed).
- `.venv/bin/python -m pytest -q tests/test_local_step.py` gave `1 failed, 22 passed` (no `note_checkpoint`).
- `.venv/bin/python -m pytest -q tests/test_local_runner.py` gave `6 failed, 24 passed`:
  - the stop test (no `checkpoint` key);
  - the refusal test (the token rule had not been replaced);
  - both crash-before-checkpoint tests (the token rule refused session 2);
  - the fetch-alert test (no alert);
  - the stop-during-upload test (`seen[0] == 0`).

GREEN:
- The three covering files gave `65 passed`, and `65 passed` again under Python 3.10.
- Full suite, `.venv/bin/python -m pytest -q`: `926 passed, 1 skipped in 15.11s`.

Mutation checks, each restored afterwards:
- dropping the forward in `request_stop` fails the R27 test;
- restoring the token rule fails both crash-before-checkpoint tests;
- disabling the fetch alert fails the R26 test.

## Notes

- `runner.py` is now **378 lines**, past the ~350 guide. The additions are the `_watch` split, the fetch-failure streak and `_newest`. It still reads as one method per step.
- **Remaining risk with R28:** a `git pull --rebase` killed by the timeout during its local rebase phase could leave `.git/index.lock` behind, and every later index-touching call would then fail. Nothing in this commit removes it. In practice the timeout will almost always fall in the network phase (fetch or push), which holds no index lock.
- The journal line for a failed fetch still logs `repr(error)` on every failure. That is private, but it is one line every 30 s while the network is down.

---

# Fix round 2 (review: double SIGTERM; stale git lock)

Commit `e2d258f local: one SIGTERM per trainer; a stale git lock is cleared` (new commit, nothing amended). Not pushed.

## Changes

1. **One SIGTERM per trainer** (`deluge/local/process.py`).
   - `TrainProcess.stop()` now sends SIGTERM at most once per process. The once-check is `threading.Lock().acquire(blocking=False)`, taken by the one SIGTERM and never released.
   - The check is a single C call, so a signal handler (R27's `request_stop`) that runs while the loop is inside `stop()` cannot slip between check and send and deliver a second SIGTERM. A plain boolean flag could.
   - A trainer that has not started or has already exited still gets nothing.
   - The runner is unchanged. Its second `stop()` call, when the loop wakes while the trainer saves, is now harmless.
2. **A stale `index.lock` is cleared** (`deluge/local/repo.py`).
   - The new `Clone._clear_stale_lock()` runs at the start of `pull()` and of `push_state()`. It removes `<clone>/.git/index.lock` if its mtime is more than `TIMEOUT` (120 s) old.
   - A missing or vanished lock is ignored (OSError). A fresh lock is left alone.

## Tests

- **`tests/fixtures/local_fake_trainer.py` models `deluge.train` more faithfully.** After its first SIGTERM it puts back the default SIGTERM action, then touches `DIR/saving` before its 1 s "save". A second SIGTERM during the save now kills it, as it would the real trainer.
- New in `tests/test_local_process.py`: `test_a_second_stop_sends_no_second_sigterm`. It calls `stop()`, waits for `saving`, calls `stop()` again, then checks `wait() == 2` and that `saved` exists.
- **`tests/test_local_runner.py`:**
  - `FakeProcess` follows `TrainProcess.stop()`'s contract. It counts `calls` and delivered `signals` (at most one). After the signal it keeps running for `SAVE = 45 s` of fake time, so the loop really polls it again. `wait()` advances the fake clock to the end of the save, as a blocking wait would.
  - New, parametrized: `test_a_stop_reaches_the_trainer_once_however_it_arrives`.
    - "During training" (request_stop forwards): `signals == 1`, `calls == 2`. The loop's second call happened while the trainer saved and sent nothing.
    - "While the trainer starts" (before `_proc` is set, so only the loop delivers it): `signals == 1`, `calls == 1`.
    - Both end with exit code 2, status `stopped` and `crash_streak` 0.
  - The existing stop assertions now read `signals`.
- New in `tests/test_local_repo.py`:
  - `test_a_stale_index_lock_is_cleared`. A human pushes a commit, so the pull must touch the index. With a lock older than TIMEOUT, `pull()` is True, the lock is gone and the new file has arrived. Then, with another stale lock, `push_state()` is True, the lock is gone, and origin's head is `local: heartbeat`.
  - `test_a_fresh_index_lock_is_left_alone`.

## Commands and output

RED:
- `.venv/bin/python -m pytest -q tests/test_local_process.py` gave `1 failed, 9 passed`, from `assert -15 == 2` on `wait()`. The second SIGTERM killed the fixture trainer mid-save: the reviewer's finding, reproduced.
- `.venv/bin/python -m pytest -q tests/test_local_repo.py` gave `1 failed, 13 passed`, from `assert False is True` on `pull()` with a stale lock.
- The new runner test passed from the start. The fake follows `TrainProcess`'s contract, so the fix lives in `process.py`. The runner test pins the scenario (the loop's second `stop()` while the trainer saves) that the process test makes harmless.

GREEN:
- The four covering files (`test_local_process.py`, `test_local_runner.py`, `test_local_repo.py`, `test_local_step.py`) gave `79 passed`, and `79 passed` again under Python 3.10.
- Full suite, `.venv/bin/python -m pytest -q`: `931 passed, 1 skipped in 15.18s`.

Mutation checks, each restored afterwards:
- without the once-lock, `test_a_second_stop_sends_no_second_sigterm` fails;
- without `_clear_stale_lock()` in `push_state`, `test_a_stale_index_lock_is_cleared` fails.

## Notes

- If the trainer ignores its one SIGTERM, there is no second one. The backstop is systemd's `TimeoutStopSec=300` with `KillMode=mixed`, as the decisions say.
- `_clear_stale_lock` covers only the main clone's `index.lock`. Worktree index locks (`.git/worktrees/<name>/index.lock`) are not cleared, but the runner runs no index-touching git commands in a worktree after creating it.
