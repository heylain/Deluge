# Task 5: controller decisions (binding; they override the plan text where they differ)

## What already exists (read the code; do not change these files except where noted)

- `deluge/local/__init__.py`: `STATE`, `QUEUE`, `CHAIN_STATE`, `VAST_STATE` (repo-relative paths), `DEFAULT_HOME`.
- `deluge/local/queue.py`: `load_queue(path)`, `taken_names(chain_state, vast_state)`.
- `deluge/local/step.py` (pure): `Session(exit_code, tokens_seen, stop_requested, started)`, `initial_state()`, `pick(state, queue, taken, now) -> (state, entry|None)`, `start(state, entry, commit, now)`, `begin_session(state, now)`, `after_session(state, session, now) -> (state, outcome)` with outcome `handoff|retry|stopped|failed`, `refuse(state, why, now)`, `handed_off(state, name, now)`, `set_alert(state, message, now)`, `note_start(state, now)`, `touch(state, now, progress=None)` (progress goes to `run["progress"]`), `done_record(...)`. State keys: `status`, `updated`, `run`, `pending` (done records awaiting upload), `alert` (`None` or `{"message", "time"}`), `restarts`, `skipped`, `done`.
- `deluge/local/repo.py`: `Clone(path, run_cmd, sleep)` with `.path`, `pull() -> bool`, `head() -> str`, `read_state() -> State`, `worktree(commit, dest) -> Path`, `push_state(state, message) -> bool` (never raises; the runner's state always wins, R17).
- `deluge/local/process.py`: `train_command(entry, worktree, data, out_dir)`, `TrainProcess(cmd, cwd, log_path, why, inhibit=True)` with `start()`, `poll()`, `stop()`, `wait() -> int`, `.inhibited`; `import_check(python, worktree) -> Path`.
- `deluge/vast/host.py`: `upload(scratch, name, files) -> bool` (3 tries, sleeps `BACKOFF_SECONDS * attempt` — tests monkeypatch `deluge.vast.host.BACKOFF_SECONDS` to 0, R7), `gpu_matches(name, gpu)`, `newest_checkpoint(out_dir)`, `fetch_data(repo, dest) -> train.bin path` (raises `ValueError` when the files fail their checksums or provenance; other exceptions are network/HF errors).
- `deluge/chain/session.py`: `tokens_seen(log)`.
- The trainer writes `<out>/log.jsonl` with step records `{"event": "step", "step", "tokens_seen", "tokens_per_second", ...}`, `<out>/final_eval.json` at the end, and `step-NNNNNNNNN.pt` checkpoints.

## Layout under `home`

- queue: `clone.path / QUEUE`; taken names: `taken_names(clone.path / CHAIN_STATE, clone.path / VAST_STATE)`.
- data: `home / "data"` (one copy for all runs; the repo is the part of `entry["data"]` before `:`); fetched once per process per repo.
- worktree: `home / "worktrees" / <name>`; out dir: `home / "runs" / <name>`; trainer output log: `home / "runs" / <name> / "train.out"`.
- The runner holds the state in memory, starting from `clone.read_state()` in `run()`; it never re-reads it after a pull (it owns the file).

## Rulings for this task

- R8: push order for one run: `runner started`, `start <name>`, `session 1 of <name>`, `handoff <name>`, `handed off <name>`, then the idle push. Commit messages are `local: ` + these (Clone adds the prefix).
- R9: at each heartbeat while training, also retry pending hand-offs and check the pending alert.
- R10: `ValueError` from `fetch_data` → `set_alert("<repo>: data failed its checksums: <error>")` once (do not re-set while the current alert has that message) and sleep `IDLE_POLL` before trying again; any other exception → sleep `poll_seconds`, try again, no alert, no crash.
- R18: the hand-off uploads `final_eval.json`, `log.jsonl` and the newest `step-*.pt` from `runs/<name>/`, and `provenance.json` from the data dir — the dataset's provenance, as Vast's host does (`deluge/vast/host.py:282`). If `final_eval.json` is missing after exit 0, do not hand off: `refuse` the run with an alert (the exporter needs it).
- R19: overdue pending: a pending record whose `finished` is more than `PENDING_ALERT` ago alerts once per name per runner process (an in-memory set; one more email after a restart is acceptable). Message: `"<name>: hand-off pending since <finished>"`.
- R20: stops. A stop request is a flag set by `request_stop()` (signal-safe: no I/O, no locks). While training, the loop calls `proc.stop()` once when it sees the flag, then waits. Outside training (idle sleep, pre-flight, data fetch, between sessions) the runner stops at the next check. On a stop the runner sets `status` to `stopped`, pushes `stopped <name>` (or `stopped` when idle; best effort), and `run()` returns 0. It never begins an upload after a stop was requested: the hand-off stays pending for the next start. After `after_session` returns `stopped`, the push message is `stopped <name>`.
- R21: you may add small pure helpers to `deluge/local/step.py` if the runner needs a status change it lacks (e.g. `mark_stopped(state, now)` / `mark_idle(state, now)`), each with a test in `tests/test_local_step.py`. Do not change existing step functions' behaviour.
- R22: pre-flight alerts (low disk, wrong GPU) are set only when the current alert's message differs (no re-alert every pass), and the runner sleeps `IDLE_POLL` (in `poll_seconds` slices that end early on a stop) before checking again. Low disk message: `"free disk <n> GB < 20 GB; no run starts"`. Wrong GPU: `"<name>: GPU is <device>, not <entry gpu>"`.
- R23: if `proc.inhibited` is False after `start()`, set an alert once per session: `"<name>: no sleep block (systemd-inhibit failed); the PC may suspend"`. Training continues.
- R24: refusal messages name the run and what is wrong, with no absolute paths (the state is public): e.g. `"<name>: configs/x.yaml not found at <commit7>"`, `"<name>: imports deluge from outside its worktree"`, `"<name>: has trained <tokens> tokens but no checkpoint in its run directory"`.
- Progress for `touch`: from `runs/<name>/log.jsonl`, the last step record's `step` and `tokens_seen`, and the median `tokens_per_second` of the last 20 step records (skip `None`s).
- `Session.tokens_seen` is `tokens_seen(runs/<name>/log.jsonl)` after the trainer exits.
- A failed push is never fatal (push_state returns False); training and the loop go on.
- Note: `TrainProcess.wait()` blocks until the trainer exits. If the trainer ignores SIGTERM, systemd's `TimeoutStopSec=300` and `KillMode=mixed` (Task 9) are the backstop; do not add a SIGKILL escalation in the runner.
- `run()` loops until stopped; with an empty queue it idles (status `idle`, pushed once when it changes) and polls every `IDLE_POLL`, pulling first so a run queued from a phone starts by itself.
