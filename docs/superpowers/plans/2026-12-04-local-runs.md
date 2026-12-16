# Local Runs Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run batch 2 (A1) unattended on the owner's RTX 5070 Ti. A runner service trains the local queue one run at a time and hands each finished run to the existing export workflow through the scratch bucket. Email alerts and a Remote Control session let the owner watch it from their phone.

**Architecture:** A new package, `deluge/local/`, with:

- a queue loader;
- a pure decision module (state + what happened → new state), like `deluge/vast/step.py`;
- adapters for git (the runner's own clone), the training process and the scratch bucket;
- a runner loop;
- a `status` command;
- a watch check for alerts.

`deluge/chain/export.py` learns a third platform, `local`, which it reads from the scratch bucket as it does `vast`. Two systemd user units (the runner, and `claude remote-control`) live in `ops/local/`.

**Tech Stack:** Python 3.14 stdlib, PyYAML, `huggingface_hub` 1.33.0 (`HfApi`, through the existing `deluge.vast.scratch.Scratch`), torch 2.14.0+cu130 in the runner's own venv, git, systemd user units, `systemd-inhibit`, GitHub Actions.

**Spec:** `docs/superpowers/specs/2026-12-04-local-runs-design.md` (approved, e039507). Read it first: this plan argues from it and does not repeat its reasons.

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

## Review Focus

1. **A queue entry committed from a phone session with a wrong config path.** Expect one alert and the run marked failed before any training, not three crashes. *Task 5: `test_a_missing_config_fails_the_run_without_training`.*
2. **`configs/local/runs.yaml` edited while a run is live** (reordered, or the live run's entry deleted). Expect the live run to finish on the entry pinned in state, and queue edits to affect only the next pick. *Task 5: `test_a_live_run_ignores_queue_edits`.*
3. **No network at boot or during a push.** Expect training to go on, and the state to stay committed locally and be pushed later. *Task 3: `test_a_failed_push_keeps_the_commit_for_later`; Task 5: `test_a_failed_push_does_not_stop_training`.*
4. **A stop arriving during a hand-off upload or before training starts.** Expect no crash counted, the hand-off left pending (not lost), and `status: stopped`. *Task 5: `test_a_stop_before_training_is_not_a_crash`.*
5. **The disk filling during a batch** (keep_last 2 × 1.3 GB per run). Expect an alert, and no new run starting under 20 GB. *Task 5: `test_low_disk_alerts_and_starts_nothing`.*

---

### Task 1: The local queue, and names global across all three systems

**Files:**
- Create: `deluge/local/__init__.py`, `deluge/local/queue.py`, `configs/local/runs.yaml`
- Modify: `deluge/vast/tick.py:51-57` (`taken_names`)
- Test: `tests/test_local_queue.py`, `tests/test_vast_tick.py`

**Interfaces:**
- Produces, in `deluge/local/__init__.py`: `STATE = Path(".github/local/state.json")`, `QUEUE = Path("configs/local/runs.yaml")`, `CHAIN_STATE`, `VAST_STATE`, and `DEFAULT_HOME = Path.home() / ".local/share/deluge-local"`.
- Produces, in `deluge/local/queue.py`:
  - `load_queue(path) -> List[Dict[str, Any]]`. `REQUIRED = ("name", "model", "train", "data", "gpu", "micro_batch", "export")`; `DEFAULTS = {"model_impl": "deluge.model:build"}`.
  - `taken_names(chain_state: Path, vast_state: Path) -> Set[str]`: done plus live in either system; a missing file reads as none.
- Produces, in `deluge/vast/tick.py`: `taken_names(chain_state_path, local_state_path=Path(".github/local/state.json")) -> Set[str]`. It now also holds the local done records, the local live run and the local pending names.

- [ ] **Step 1: Write the failing tests** in `tests/test_local_queue.py`:
  - `test_a_valid_entry_is_filled_in`: `model_impl` defaults to `deluge.model:build`.
  - `test_rejects_bad_entries` (parametrized):
    - a missing field;
    - an unknown field (`hours`);
    - a bad name (`Bad_Name`) or a duplicate name;
    - `data: synthetic` (local runs need a held-out set to finish);
    - `data` naming a file other than `train.bin`;
    - an empty `gpu`;
    - `micro_batch: 3` (it must divide 64);
    - `export: "yes"` (not a bool).

    Each raises `ConfigError` naming the entry index.
  - `test_taken_names_reads_done_and_live`: chain `{"run": {"name": "c"}, "done": [{"name": "d"}]}` and vast `{"runs": {"v": {}}, "done": [{"name": "w"}]}` give `{"c", "d", "v", "w"}`. Missing files give `set()`.
  - `test_shipped_files_load`: `load_queue(QUEUE)` parses, and every queued run's model and train config load (`load_model_config`, `TrainConfig`), as `tests/test_vast_queue.py::test_shipped_files_load` does.

  In `tests/test_vast_tick.py`: `test_taken_names_includes_local_runs`. A local state of `{"run": {"name": "l1"}, "pending": [{"name": "l2"}], "done": [{"name": "l3"}]}` puts `l1`, `l2`, `l3` in Vast's taken set. A missing local file changes nothing.
- [ ] **Step 2: Run them to see them fail.** `.venv/bin/python -m pytest tests/test_local_queue.py tests/test_vast_tick.py -q` fails: `deluge.local` does not exist, and `taken_names` takes one argument.
- [ ] **Step 3: Implement `load_queue` and `taken_names`** in `deluge/local/queue.py`.
  - Reuse `NAME_RE`, `MAX_NAME` and `DATA_RE` from `deluge/chain/queue.py`, and `BATCH_SEQUENCES` and `DATA_FILE` from `deluge/vast/queue.py`.
  - Write `configs/local/runs.yaml` with a header comment documenting each field (as `configs/vast/runs.yaml` does) and `runs: []`.
  - Extend Vast's `taken_names`.
- [ ] **Step 4: Run the full suite.** `.venv/bin/python -m pytest -q` passes.
- [ ] **Step 5: Commit.** `git commit -m "local: the queue, and run names global across chain, Vast and local"`

### Task 2: The decisions, as a pure function

**Files:**
- Create: `deluge/local/step.py`
- Test: `tests/test_local_step.py`

**Interfaces:**
- Consumes: `DONE = 0` and `RESUMABLE = 2` from `deluge/chain/step.py`.
- Produces (all pure; nothing reads a clock or a file):
  - `State = Dict[str, Any]` and `MAX_CRASHES = 3`.
  - `initial_state() -> State`, which is `{"status": "idle", "updated": None, "run": None, "pending": [], "alert": None, "restarts": [], "done": []}`.
  - `@dataclass(frozen=True) class Session: exit_code: int; tokens_seen: int; stop_requested: bool; started: datetime`.
  - `pick(state, queue, taken: Set[str], now) -> Tuple[State, Optional[Dict]]`. The first entry whose name is not in `done`, `pending`, the live run or `taken`. An entry skipped only because it is in `taken` raises an alert (`"<name>: name already used by the Kaggle chain or Vast; rename it"`), once per name.
  - `start(state, entry, commit: str, now) -> State`. The live run is `{"name", "run_id": f"{name}@{iso(now)}", "commit", "entry", "sessions": 0, "crash_streak": 0, "tokens_seen": 0, "history": []}`; status `running`.
  - `begin_session(state, now) -> State`. `sessions += 1`; appends `{"session", "start", "end": None, "exit_code": None}` to history.
  - `after_session(state, session: Session, now) -> Tuple[State, str]`, with outcome `"handoff" | "retry" | "stopped" | "failed"`.
  - `refuse(state, why: str, now) -> State`. The live run becomes a failed done record; the alert is `why`.
  - `handed_off(state, name: str, now) -> State`.
  - `set_alert(state, message: str, now) -> State`.
  - `note_start(state, now) -> State`: appends `iso(now)` to `restarts`, keeping those within 6 h; at 3 or more it sets the alert `"runner restarted <n> times in 6 h"` (once per stretch).
  - `touch(state, now, progress: Optional[Dict] = None) -> State`. Refreshes `updated`; `progress` (`step`, `tokens_seen`, `tokens_per_second`) is merged into the live run.
  - `done_record(run, now, failed: bool) -> Dict` has keys `name`, `run_id`, `commit`, `sessions`, `finished`, `export`, `platform: "local"`, `gpu` (the entry's `gpu`), `history`. A failed record has `export: False` and `failed: True`.
  - Every function returns a new state (`copy.deepcopy`) and sets `updated` to `iso(now)`.

- [ ] **Step 1: Write the failing tests**, one per rule:
  - `test_pick_skips_done_pending_live_and_taken`.
  - `test_a_taken_name_alerts_once`: the second `pick` leaves `alert` unchanged.
  - `test_start_pins_the_commit_and_entry`.
  - `test_exit_0_moves_the_run_to_pending`: `run is None`; `pending[0]` is a done record with `platform == "local"`, `export is True`, `"failed" not in it`; outcome `"handoff"`.
  - `test_a_stop_is_never_a_crash` (parametrized over exit codes 2, -15, 1, with `stop_requested=True`): outcome `"stopped"`, `crash_streak` unchanged, `status == "stopped"`, run still live.
  - `test_exit_0_with_a_stop_still_hands_off`.
  - `test_three_crashes_without_progress_fail_the_run`. Three sessions with exit 1 and `tokens_seen` 0: the first two give `"retry"`, the third `"failed"`; `done[-1]["failed"] is True`, `done[-1]["export"] is False`, `alert` names the run and the last exit code.
  - `test_progress_resets_the_crash_count`. Crashes at tokens 0, 0, then 5M, then 5M, 5M: the streak goes 1, 2, 1, 2, 3, so only the fifth fails.
  - `test_exit_2_without_a_stop_is_a_crash`.
  - `test_handed_off_moves_pending_to_done`.
  - `test_refuse_records_a_failed_run_and_alerts`.
  - `test_every_change_refreshes_updated`.
  - `test_three_runner_starts_in_six_hours_alert_once`: starts at 0, 1, 2 h alert on the third; a fourth at 2.5 h leaves the alert as it is; starts 7 h apart never alert.
  - `test_state_is_json_and_public`. `json.dumps` round-trips. No string value in a full lifecycle's state contains `/home/`, `Path.home().name` or `socket.gethostname()`.
- [ ] **Step 2: Run them to see them fail.** `.venv/bin/python -m pytest tests/test_local_step.py -q`
- [ ] **Step 3: Implement `deluge/local/step.py`** to the interfaces above. The crash rule: progress means `session.tokens_seen > run["tokens_seen"]`; with progress the streak becomes 1, otherwise it goes up by 1. At `MAX_CRASHES` the run fails.
- [ ] **Step 4: Run the tests to see them pass.**
- [ ] **Step 5: Commit.** `git commit -m "local: the runner's decisions, pure"`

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

### Task 4: The training process, with a separate sleep block

**Files:**
- Create: `deluge/local/process.py`
- Test: `tests/test_local_process.py`, plus a fixture script `tests/fixtures/local_fake_trainer.py`

**Interfaces:**
- Produces `train_command(entry: Dict, worktree: Path, data: Path, out_dir: Path) -> List[str]`. It is `deluge.chain.session.train_command({**entry, "accelerator": "gpu"}, data, out_dir, 1, worktree)` followed by `["--micro-batch", str(entry["micro_batch"]), "--deadline-minutes", "0"]`.
- Produces `class TrainProcess`:
  - `__init__(self, cmd: List[str], cwd: Path, log_path: Path, why: str, inhibit: bool = True)`.
  - `start(self) -> None`: the holder (`systemd-inhibit --what=sleep:idle --who=deluge-local --why=<why> --mode=block sleep infinity`, its own session) if `inhibit`, then the trainer (`start_new_session=True`, stdout and stderr appended to `log_path`; the runner passes `runs/<name>/train.out`).
  - `poll(self) -> Optional[int]`.
  - `stop(self) -> None`: SIGTERM to the trainer's process group; idempotent.
  - `wait(self) -> int`: waits for the trainer, then ends the holder.
- Produces `import_check(python: str, worktree: Path) -> Path`: runs `python -c "import deluge; print(deluge.__file__)"` with `cwd=worktree` and returns that path.

- [ ] **Step 1: Write the failing tests.** The fixture script sleeps until SIGTERM, then "saves" (sleeps 1 s, touches `saved`) and exits 2. With argument `crash` it exits 1 at once.
  - `test_stop_waits_for_the_trainer_to_save`: after `stop()`, `wait()` returns 2 and `saved` exists before `wait` returns.
  - `test_the_sleep_block_lasts_exactly_as_long_as_the_trainer`. While running, `systemd-inhibit --list` shows `deluge-local`; after `wait()` it does not. Skip if `shutil.which("systemd-inhibit")` is None.
  - `test_a_crash_returns_its_code`.
  - `test_train_command_pins_micro_batch_and_no_deadline`: the command ends with `--micro-batch 2 --deadline-minutes 0`; `--model` and `--train` are under the worktree.
  - `test_import_check_reports_the_worktrees_package`: a tmp dir holding a `deluge/__init__.py` gives a path inside it.
- [ ] **Step 2: Run them to see them fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run them to see them pass.**
- [ ] **Step 5: Commit.** `git commit -m "local: the training process, its sleep block held apart from it"`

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

### Task 6: `python -m deluge.local run | status`

**Files:**
- Create: `deluge/local/__main__.py`, `deluge/local/status.py`
- Test: `tests/test_local_status.py`, `tests/test_local_cli.py`

**Interfaces:**
- Produces `render(state: State, queue: List[Dict], log: Optional[Path], now: datetime) -> str`. Its lines:
  - status, and `updated` as an age;
  - the live run: name, session, step / total steps (from its train config), tokens seen, median tok/s, ETA;
  - the queue left, in order;
  - pending hand-offs;
  - the alert;
  - the last three done records, each with failed or exported.
- Produces `main(argv=None) -> int`, with subcommands `run [--home DIR]` and `status [--home DIR]`.
  - `run` builds the real dependencies:
    - `Clone(home/"clone")`;
    - `Scratch(<scratch_bucket from configs/vast/vast.yaml>, HfApi())`, whose token comes from the HF login file;
    - torch's device name;
    - `shutil.disk_usage`;
    - `host.fetch_data` with the login token (see Task 7's one-line change);
    - `TrainProcess`;
    - `import_check` with `sys.executable`.

    It sets `os.environ["HF_HUB_DISABLE_XET"] = "1"`, installs SIGTERM and SIGINT handlers that call `request_stop`, and runs.
  - `status` reads `home/clone`'s state and queue, and the live run's `home/runs/<name>/log.jsonl`. It works from any working directory and never writes.

- [ ] **Step 1: Write the failing tests.**
  - `test_render_shows_live_progress_and_eta`: fixture state plus a `log.jsonl` at step 100 of 381; tok/s 40,000; the ETA is ~(381−100) × 262,144 / 40,000 s.
  - `test_render_idle_with_an_alert_and_done_records`.
  - `test_status_never_writes`: the directory's file mtimes are unchanged.
  - `test_run_stops_cleanly_on_sigterm`: `main(["run", ...])` with patched dependencies, then SIGTERM from a thread, exits 0 with `request_stop` honoured.
- [ ] **Step 2: Run them to see them fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run them to see them pass.**
- [ ] **Step 5: Commit.** `git commit -m "local: run and status commands"`

### Task 7: Export learns local records; the exporter runs on a local state push

**Files:**
- Modify: `deluge/chain/export.py` (`is_vast` users, `read_done` call in `main`, `source_for`, `platform_info`, `export_checkpoint`'s source, `run_step`'s `pinned_entry`, `sweep_scratch`, `main`'s arguments)
- Modify: `deluge/vast/host.py` (`hf_download` and `fetch_data` gain `token: Optional[str] = None`; `None` keeps today's `os.environ["HF_DATA_TOKEN"]`)
- Modify: `.github/workflows/export.yml` (a `push` trigger)
- Test: `tests/test_chain_export.py`, `tests/test_chain_workflow.py`, `tests/test_vast_host.py`

**Interfaces:**
- Produces:
  - `from_scratch(record) -> bool`, true when `record.get("platform") in ("vast", "local")`. It replaces `is_vast` wherever the meaning is "files come from the scratch bucket": `due`, `source_for`, `sweep_scratch`, and the `make_scratch` gate in `main`.
  - `is_vast` stays for Vast-only fields.
  - `LOCAL_STATE = Path(".github/local/state.json")` and `LOCAL_QUEUE = Path("configs/local/runs.yaml")`.
  - `main` gains `--local-state` and `--local-queue`.
- `export.yml` gains:

  ```yaml
  push:
    branches: [master]
    paths: [".github/local/state.json"]
  ```

- [ ] **Step 1: Write the failing tests.**
  - `test_local_record_results_come_from_scratch`.
  - `test_local_record_checkpoint_waits_for_its_results_marker`.
  - `test_local_export_json_names_the_local_source`: `"source": "local"`.
  - `test_local_platform_json_has_gpu_and_history`.
  - `test_local_run_json_takes_the_local_queue_at_the_pinned_commit`.
  - `test_the_sweep_deletes_a_local_folder_once_exported`.
  - `test_a_failed_local_record_is_not_exported`.
  - `test_main_reads_all_three_state_files`.
  - In `tests/test_chain_workflow.py`, `test_export_runs_hourly_and_by_hand_only` becomes `test_export_runs_hourly_by_hand_and_on_a_local_state_push`: the triggers are exactly schedule, workflow_dispatch, and push on master with that one path. There is still no `pull_request`.
  - In `tests/test_vast_host.py`: `test_fetch_data_takes_an_explicit_token`, and the existing env-token test unchanged.
- [ ] **Step 2: Run them to see them fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run both suites.** `.venv/bin/python -m pytest -q` and `.venv-cuda/bin/python -m pytest -q` pass.
- [ ] **Step 5: Commit.** `git commit -m "export: local runs come from the scratch bucket; a local state push triggers it"`

### Task 8: Alerts: `local-watch.yml`

**Files:**
- Create: `deluge/local/watch.py`, `.github/workflows/local-watch.yml`
- Test: `tests/test_local_watch.py`

**Interfaces:**
- Produces:
  - `new_alert(previous: Optional[State], current: State) -> Optional[str]`: `current["alert"]` when it is set and differs from `previous`'s.
  - `silent(state: State, now: datetime, limit: timedelta = timedelta(hours=24)) -> bool`: `status == "running"` and `now - updated > limit`.
  - `main(argv) -> int`, `--event push|schedule`. `push` compares `git show HEAD~1:.github/local/state.json` (absent → None) with the file. It prints the message as `::error::` and exits 1 on an alert or on silence, else 0.
- The workflow:
  - `on`: push (branches `[master]`, paths `[".github/local/state.json"]`), `schedule: - cron: "41 21 * * *"` (daily; 08:11 Adelaide in summer), and `workflow_dispatch`.
  - `permissions: contents: read`; no secrets.
  - Steps: checkout with `fetch-depth: 2`; setup-python 3.12; `pip install -e .`; `python -m deluge.local.watch --event ${{ github.event_name == 'schedule' && 'schedule' || 'push' }}`.

- [ ] **Step 1: Write the failing tests.**
  - `test_a_new_alert_fires_once`: same alert twice → None; changed → the message; cleared → None.
  - `test_silence_only_while_running`: `stopped` or `idle` 3 days old → False; `running` 25 h old → True; 23 h → False.
  - `test_workflow_triggers_and_permissions`: exactly the three triggers, read-only, no `secrets.` anywhere.
  - `test_the_first_push_has_no_previous_state`.
- [ ] **Step 2: Run them to see them fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run them to see them pass.**
- [ ] **Step 5: Commit.** `git commit -m "local: alert emails (local-watch.yml)"`

### Task 9: The services, setup, and the runbook

**Files:**
- Create:
  - `ops/local/deluge-local.service`;
  - `ops/local/claude-remote.service`;
  - `ops/local/setup.sh`;
  - `docs/local.md`.
- Test: `tests/test_local_ops.py`

**Decisions:**
- `deluge-local.service`:
  - `[Unit] After=network-online.target`;
  - `[Service] WorkingDirectory=%h/.local/share/deluge-local/clone`;
  - `ExecStart=%h/.local/share/deluge-local/venv/bin/python -m deluge.local run`;
  - `Environment=HF_HUB_DISABLE_XET=1`;
  - `Restart=on-failure`, `RestartSec=60`, `TimeoutStopSec=300`, `KillMode=mixed` (SIGTERM to the runner only, which stops the trainer itself; SIGKILL to the rest at the timeout);
  - `[Install] WantedBy=default.target`.
- `claude-remote.service`:
  - `WorkingDirectory=%h/dev/Deluge`;
  - `ExecStart=<path of claude> remote-control --name deluge --spawn same-dir --permission-mode default`;
  - `Restart=always`, `RestartSec=30`;
  - `WantedBy=default.target`.
- `setup.sh`, idempotent:
  1. Clone `origin` into `~/.local/share/deluge-local/clone` (with the same `credential.helper store`).
  2. Create `venv/` with `uv venv --python 3.14`.
  3. Install the Global Constraints versions, torch from `https://download.pytorch.org/whl/cu130`, and **not** the repo.
  4. Symlink both units into `~/.config/systemd/user/`.
  5. `systemctl --user daemon-reload`.

  It enables nothing. Enabling is the user's step, in the runbook.
- `docs/local.md` is the runbook, in `docs/` beside `vast.md` and `kaggle.md`, in place of the spec's `ops/local/README.md`. It covers:
  - what it is, and what it costs (power at 33.88c/kWh);
  - setup;
  - nights (`systemctl --user start deluge-local`);
  - away (`enable --now`, and the BIOS "Restore on AC power loss" check);
  - status (`python -m deluge.local status`, from `~/dev/Deluge` with `.venv/bin/python`);
  - adding a run from the phone (edit `configs/local/runs.yaml`, push);
  - what each email means;
  - stopping;
  - cleaning `runs/` afterwards.

- [ ] **Step 1: Write the failing tests** in `tests/test_local_ops.py`: the runner unit has `TimeoutStopSec=300`, `Restart=on-failure`, `KillMode=mixed`, and an `ExecStart` that runs `-m deluge.local run` from the venv. The remote unit runs `remote-control` with `--permission-mode default`, never `bypassPermissions`. `setup.sh` passes `bash -n` and contains no `systemctl --user enable`.
- [ ] **Step 2: Run them to see them fail.**
- [ ] **Step 3: Write the files.**
- [ ] **Step 4: Check that remote control runs without a terminal.** `systemd-run --user --unit=claude-rc-check <claude> remote-control --name deluge-check --spawn same-dir --permission-mode default`, wait 30 s, then:
  - `systemctl --user is-active claude-rc-check` prints `active`;
  - `journalctl --user -u claude-rc-check -n 20` shows no TTY error;
  - the session `deluge-check` appears in the Claude app (ask the user).

  Then `systemctl --user stop claude-rc-check`. If it needs a TTY, change the unit to `Type=forking` with `ExecStart=/usr/bin/tmux new-session -d -s claude-rc '<claude> remote-control …'` and `ExecStop=/usr/bin/tmux kill-session -t claude-rc`, update the test, and record which form held in `docs/local.md`.
- [ ] **Step 5: Run the suite; commit.** `git commit -m "local: systemd units, setup and the runbook"`

### Task 10: Local rehearsal (needs the user's yes: it pushes to master and uses the GPU)

- [x] **Step 1: Install.** Run `bash ops/local/setup.sh`. Then `systemctl --user enable --now claude-remote` (the user's step, with their yes), and confirm the session shows in the app.
- [x] **Step 2: Queue.** Append `rehearse-local` to `configs/local/runs.yaml`: `model: configs/ablations/A0_scan_only.yaml`, `train: configs/train/rehearse.yaml` (80 steps, checkpoint every 20), `data: HeyLain/deluge-long4k:train.bin`, `gpu: RTX 5070 Ti`, `micro_batch: 2`, `export: true`. Commit and push.
- [x] **Step 3: Start, and stop mid-run.** `systemctl --user start deluge-local`. When `status` shows step ≥ 25, `systemctl --user stop deluge-local`. Expect `status: stopped`, `crash_streak` 0, `runs/rehearse-local/` holding `step-000000020.pt`, and a pushed `local: stopped rehearse-local`.
- [x] **Step 4: Resume to the end.** Start it again. Expect session 2 to start from step 20 on the same commit and finish. Within minutes of the `handed off` push, the export workflow runs on the push.
- [x] **Step 5: Check, all must hold.**
  - The state's `done` has `rehearse-local`: platform `local`, `sessions` 2, history exit codes `[2, 0]`, no `failed`.
  - `docs/results/runs/rehearse-local/` has `final_eval.json`, `evals.csv` (steps 40, 80), `train.csv`, `platform.json` (gpu, history) and `export.json` (`"source": "local"`).
  - The Hub's `get_paths_info` matches `export.json`'s size and sha256.
  - After the next export run, the scratch bucket has no `rehearse-local/`.
  - `scripts/m1_verdict.py --dry-run rehearse-local` prints the run.
  - `full_loss` is within 0.02 of `rehearse-m1-5070ti`'s 6.4493 (same GPU model, seed and data; a resume in between). Record the difference.
  - `systemd-inhibit --list` showed `deluge-local` while training and not after.
  - The state's text has no home path, username or hostname.
- [x] **Step 6: Check the alert path.** With the runner stopped, commit a copy of the state with `alert` set to `"test alert"` on master and push (the user's yes). Expect `local-watch` to fail and GitHub's email to arrive. Revert that commit, push, and expect `local-watch` to pass.
- [x] **Step 7: Record.** A "Rehearsal" section in `docs/local.md` with the numbers. Commit and push.

### Task 11: Batch 2 (needs the user's yes to queue)

- [x] **Step 1: Queue** the eight runs in the spec's order ("The queue" table), every one `data: HeyLain/deluge-long4k:train.bin`, `gpu: RTX 5070 Ti`, `micro_batch: 2`, `export: true`. Check that the suite still passes (`test_shipped_files_load`). Commit and push.
- [x] **Step 2: Nights.** The user starts it at bedtime (`systemctl --user start deluge-local`). After the first night, check that `m1-a1s-conv` exported.
- [-] **Step 3: Before leaving.** (Not needed: batch 2 finished on manual starts, 2026-12-09 to 2026-12-16; `deluge-local` stays disabled.) `systemctl --user enable --now deluge-local claude-remote`. The user checks the BIOS power-restore setting. Then `status` shows `running`.
- [x] **Step 4: When all eight have exported**, follow the M1 plan step 6 (`python scripts/m1_verdict.py a1`, plus the early read). That analysis is outside this plan.
