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

