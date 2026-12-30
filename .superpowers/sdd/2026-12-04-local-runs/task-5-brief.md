### Task 5: The runner loop

**Files:**
- Create: `deluge/local/runner.py`
- Test: `tests/test_local_runner.py`

**Interfaces:**
- Consumes everything from Tasks 1–4, plus:
  - `deluge.vast.host.upload(scratch, name, files) -> bool` (3 tries);
  - `deluge.vast.host.gpu_matches(name, gpu) -> bool`;
  - `deluge.vast.host.newest_checkpoint(out_dir)`;
  - `deluge.chain.session.tokens_seen(log)`.
- Produces `class Runner`:
  - `__init__(self, home: Path, clone, scratch, *, gpu_name: Callable[[], str], free_gb: Callable[[Path], float], fetch_data: Callable[[str, Path], Path], process: Callable[..., TrainProcess], import_check: Callable[[Path], Path], now: Callable[[], datetime], sleep: Callable[[float], None], poll_seconds: float = 30)`.
  - `request_stop(self) -> None`, safe from a signal handler.
  - `run(self) -> int`: loops until stopped; returns 0.
  - The constants `HEARTBEAT = timedelta(hours=6)`, `PENDING_ALERT = timedelta(hours=6)`, `MIN_FREE_GB = 20` and `IDLE_POLL = timedelta(minutes=30)` live in `runner.py`.

`run()` begins with `note_start` and a push of `runner started`.

**One pass of the loop**, in order:
1. `clone.pull()`; on failure, go on with the local copy.
2. Retry every pending hand-off. On success, `handed_off` and push `handed off <name>`. One pending for over `PENDING_ALERT` alerts once.
3. If there is no live run, `pick`. With none to pick, status `idle`: push if changed, then sleep `IDLE_POLL` in `poll_seconds` slices that end early on a stop. If there is a pick, `start` with `clone.head()` and push `start <name>`.
4. Pre-flight, for the live run, in this order:
   - free disk under `MIN_FREE_GB` → alert, sleep, no start;
   - `gpu_matches(gpu_name(), entry["gpu"])` false → alert, sleep, no start;
   - data present and checked (once per process); a failed fetch (no network yet) sleeps `poll_seconds` and tries again, with no crash and no alert;
   - worktree at the run's pinned commit;
   - model and train config exist in the worktree, else `refuse`;
   - `import_check` path inside the worktree, else `refuse`;
   - `tokens_seen > 0` with no checkpoint in `runs/<name>/`, else `refuse`.
5. `begin_session`; push `session <n> of <name>`; start the process.
6. While it runs, every `poll_seconds`:
   - on a stop request → `stop()`;
   - every `HEARTBEAT` → `touch` with progress from `log.jsonl` (last step record's `step` and `tokens_seen`, median `tokens_per_second` of the last 20 step records) and push `heartbeat`.
7. `after_session`; push `<outcome> <name>`.
   - `handoff`: upload `final_eval.json`, `log.jsonl`, `provenance.json` and the newest `step-*.pt` from `runs/<name>/` with `host.upload`. On success, `handed_off` and push.
   - `stopped`: return.

`run_id` and the done record carry no paths. A push that fails is not fatal: the next push carries the state.

- [ ] **Step 1: Write the failing tests** with fakes (in the test file):
  - `FakeClone`: an in-memory state, a list of `(message, state)` pushes, a settable head, `fail_pushes`.
  - `FakeScratch`: records uploads; `fail_uploads`.
  - `FakeProcess`: on `start`, it writes the scripted `log.jsonl`, `final_eval.json`, `provenance.json` and checkpoint into `runs/<name>/`, then reports a scripted exit code. It honours `stop`.
  - A clock you advance.

  Tests:
  - `test_one_run_end_to_end`. Pushes go in order start, session 1, handoff, handed off. The scratch receives exactly `{"final_eval.json", "log.jsonl", "provenance.json", "step-000000080.pt"}` under the run's name. `done[0]["platform"] == "local"`, with `commit` equal to the head at start.
  - `test_a_stop_during_training_is_resumed_on_the_pinned_commit`. Stop mid-session: `status == "stopped"`. Move the head, run again: session 2 uses the first commit's worktree, and `crash_streak == 0`.
  - `test_a_stop_before_training_is_not_a_crash`: a stop during the data fetch gives no session, no crash and `status == "stopped"`.
  - `test_three_crashes_fail_the_run_and_the_queue_moves_on`.
  - `test_a_failed_upload_stays_pending_and_the_next_run_starts`. After `PENDING_ALERT` there is exactly one alert; once uploads work, `handed_off`.
  - `test_a_missing_config_fails_the_run_without_training`: the process is never started; there is one alert.
  - `test_progress_without_a_checkpoint_is_refused`.
  - `test_low_disk_alerts_and_starts_nothing`.
  - `test_a_wrong_gpu_alerts_and_starts_nothing`.
  - `test_a_live_run_ignores_queue_edits`: the live run's entry is removed from the queue and another put first; the live run still finishes on its pinned entry.
  - `test_a_failed_push_does_not_stop_training`.
  - `test_idle_polls_and_picks_up_a_new_entry`.
  - `test_heartbeat_every_six_hours_while_training`.
  - `test_a_failed_data_fetch_retries`: the first two fetches raise; the runner sleeps between tries, counts no crash and raises no alert, and the third one trains.
  - `test_run_notes_its_start`: `restarts` gains the start time, and the first push is `runner started`.
- [ ] **Step 2: Run them to see them fail.**
- [ ] **Step 3: Implement `Runner`.**
- [ ] **Step 4: Run them, and the full suite.** `.venv/bin/python -m pytest -q` passes.
- [ ] **Step 5: Commit.** `git commit -m "local: the runner loop"`

