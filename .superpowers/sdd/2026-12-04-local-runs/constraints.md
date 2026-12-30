## Global Constraints

- `--micro-batch 2` and `--deadline-minutes 0` for every local training session.
- The runner's venv: torch `2.14.0+cu130`, triton `3.8.0`, numpy `2.5.4`, pyyaml `6.0.3`, `huggingface_hub==1.33.0` (the versions in `.venv-cuda` today). `deluge` itself is **not** installed into it: the code is imported from the working directory (the clone, or a run's worktree).
- `HF_HUB_DISABLE_XET=1` in the runner's environment (hf_xet hung at 0 B on this machine).
- Paths: `~/.local/share/deluge-local/` holds `clone/`, `venv/`, `data/`, `runs/<name>/`, `worktrees/<name>/`.
- State file `.github/local/state.json`; queue `configs/local/runs.yaml`; commit messages start `local:`.
- **The state file is public.** It holds no hostname, username, home path, token or IP. Only names, commits, ISO UTC times, counts, the GPU model string and messages.
- Crash limit: 3 crashes in a row without progress give up on a run (`MAX_CRASHES = 3`).
- Heartbeat every 6 h. Alert when a hand-off has been pending 6 h, when free disk is under 20 GB, and (watch) when `running` state is over 24 h stale. Poll an empty queue every 30 min.
- Systemd: `TimeoutStopSec=300` on the runner unit; `Restart=on-failure` (runner), `Restart=always` (remote control).
- Scratch bucket `HeyLain/deluge-scratch`, read from `configs/vast/vast.yaml`. Checkpoint repo `HeyLain/deluge-runs`. Dataset `HeyLain/deluge-long4k`.
- Run names are global across `.github/chain/state.json`, `.github/vast/state.json` and `.github/local/state.json`.
- Status values: `running`, `stopped`, `idle`. The spec's `done` and `idle` both mean "nothing left to run", so this plan uses `idle` alone.
- **Never wrap the trainer in `systemd-inhibit`.** On SIGTERM `systemd-inhibit` exits at once while its child is still saving (checked 2026-12-04). The sleep block is a separate holder process: `systemd-inhibit … sleep infinity`, ended after the trainer exits.


## Controller rulings (binding; they override the plan text where they differ)


- Ruling R1: execute Task 7 before Task 6 — Task 6 binds `fetch_data(..., token=...)`, which Task 7 adds — costs nothing if wrong (7 does not depend on 6).
- Ruling R2: `touch(progress)` stores heartbeat progress under `run["progress"]` (`step`, `tokens_seen`, `tokens_per_second`); `run["tokens_seen"]` changes only in `after_session` — keeps the crash rule's "progress since the last session" meaning — if wrong, status shows progress from a different key.
- Ruling R3: `alert` is `null` or `{"message": str, "time": iso}`; `set_alert` writes both; watch's `new_alert` fires when the object is set and differs from the previous one, returning its message — the spec says "a one-line message and its time", and a re-raised identical message must email again — costs a slightly larger state file. (taken-name clause replaced by R15)
- Ruling R4: done records' `gpu` is the entry's `gpu` string (as Vast's) — the runner has already checked the device matches it with `gpu_matches`, and m1 results compare runs by this string — platform.json says "RTX 5070 Ti" rather than torch's full name.
- Ruling R5: `Clone.__init__(self, path, run_cmd=subprocess.run, sleep=time.sleep)` — the plan's tests need it.
- Ruling R6: `TrainProcess.stop()` sends SIGTERM to the trainer's pid only; after the trainer exits, `wait()` sends SIGTERM to whatever is left of its process group (ignoring ProcessLookupError), then ends the holder — the trainer's handler is what saves — a leftover child lives a moment longer.
- Ruling R7: Task 5 tests monkeypatch `deluge.vast.host.BACKOFF_SECONDS` to 0 (or equivalent) — no real sleeps in tests.
- Ruling R8: the push order in `test_one_run_end_to_end` is `runner started`, `start <name>`, `session 1 of <name>`, `handoff <name>`, `handed off <name>` (then an idle push).
- Ruling R9: at each heartbeat while training, the runner also retries pending hand-offs and checks the 6 h pending alert — the spec says so — costs an upload during training (network only).
- Ruling R10: a `ValueError` from `fetch_data` (checksums/provenance mismatch) sets an alert once and keeps retrying at `IDLE_POLL`; any other exception (network) retries at `poll_seconds` silently — the spec lists checksum failure as an alert.
- Ruling R11: `gpu_name` in Task 6 runs `nvidia-smi --query-gpu=name --format=csv,noheader` (first line), not torch — keeps CUDA out of the long-lived runner.
- Ruling R12: `__main__` sets `HF_HUB_DISABLE_XET=1` before anything imports huggingface_hub (imports inside `run`).
- Ruling R13: on push, watch compares the state at `github.event.before` (missing, or all zeros → None) with HEAD; checkout uses `fetch-depth: 0` — a backlog push must not lose an alert — costs a full-history checkout.
- Ruling R14: superseded by R17.

- Code must run on Python 3.10+ (pyproject requires-python >=3.10; workflows use 3.12).
- Tests: `.venv/bin/python -m pytest -q` (and `.venv-cuda/bin/python -m pytest -q` where the task says so). Baseline: .venv 837 passed 1 skipped; .venv-cuda 830 passed 8 skipped.
- Commit messages end with a blank line then the Co-Authored-By trailer your own harness gives you (R16).
- Ruling R15: the state gains `"skipped": []`, the names already alerted as taken; `pick` alerts a taken name only if it is not in `skipped`, then appends it (one alert per name, ever) — replaces R3's taken-name clause.
- Ruling R16: end commits with the Co-Authored-By trailer your own harness gives you.
- Ruling R17 (replaces R14): the runner owns its clone and the state file is a full snapshot, so: no autostash; before a pull, uncommitted changes to tracked files are set aside with `git stash push -m "deluge-local: stray edits"` (never popped); a pull exiting 0 is checked for unmerged files (`git diff --name-only --diff-filter=U`) and treated as a conflict if any; a conflict is aborted; in push_state a conflict then resets to origin/master (`git reset --hard origin/master`), rewrites the state from memory and commits it again, so the runner's state wins; write errors (OSError) return False. The runbook says the runner owns `.github/local/state.json`: a hand edit during a run is overwritten.
- Ruling R25: the "no checkpoint" refusal keys on checkpoints: after each session the live run records `"checkpoint"` (newest step-*.pt name or None); pre-flight refuses only when the state names a checkpoint and the run dir holds none; a crash before the first checkpoint retries from step 0 under the normal crash rule.
- Ruling R26: a non-checksum data fetch failure lasting over 1 h alerts once; retries continue.
- Ruling R27: request_stop() also forwards the stop to the live trainer at once.
- Ruling R28: every git call in Clone has a 120 s timeout; TimeoutExpired is a failure, never raised.
- Task 6 note: `now` is timezone-aware UTC.
- Ruling R29: setup.sh copies the units into ~/.config/systemd/user/ (install -m 644), not symlinks.
- Ruling R30: claude-remote.service sets Environment=PATH with %h/.local/bin first.
- Ruling R31: Task 9 step 4 (remote control without a terminal) was run by the controller, not a subagent; result: the direct form holds (2026-12-04).
