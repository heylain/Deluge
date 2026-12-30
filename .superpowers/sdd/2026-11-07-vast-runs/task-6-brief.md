### Task 6: The watcher's decision (pure)

**Files:**
- Create: `deluge/vast/step.py`
- Test: `tests/test_vast_step.py`, one test per row below.

**Interfaces:**
- Consumes: `DONE, RESUMABLE, NO_GPU, NO_HANDOFF`, `MAX_CRASHES` from
  `deluge.chain.step`; `Instance` (Task 3).
- Produces:
  - `initial_state() -> dict`:
    `{"status": "active", "runs": {}, "done": []}`
  - Per live run: `{name, run_id, commit, entry, session, first,
    instance_id, machine_id, dph, launched_at, limit_hours, last_tokens,
    crash_streak, wrong_gpu, offline_since, exclude_machines, history}`.
    `history` lists every session's
    `{session, instance_id, machine_id, dph, image, launched_at}`; the tick
    appends one per launch.
  - `@dataclass Launch(name: str)`, `@dataclass Destroy(instance_id: int, why: str)`,
    `@dataclass Fail(reason: str)`.
  - `decide(state, queue, instances: List[Instance], sessions: Dict[str, Optional[dict]], taken_names: Set[str], balance: float, now, command, commit, config) -> Tuple[dict, List[action]]`.
    `taken_names` is every name done or live in the Kaggle chain state.
    `balance` is Task 3's `credit`.
  - `affordable(state, new: List[Tuple[float, float]], balance: float) -> bool`.
    `new` holds `(limit_hours, dph)` pairs, and the result is true iff
    Σ live `limit_hours × dph` + Σ new ≤ `balance`.
  - Done records have the shape `{name, run_id, commit, sessions, finished,
    export, platform: "vast", instance_id, machine_id, dph, gpu, image,
    history}`, plus `skipped` when skipped.
    - `instance_id`, `machine_id` and `dph` are the last session's.
    - `history` keeps every session's, since a relaunch changes hosts.

Rows. Each instance is matched to its live run by `instance_id`.
- Statuses are Task 3's normalised ones, and an instance absent from the list
  is gone.
- A finished or crashed bootstrap can still read `running` (Task 0, V11). So a
  session's end is learned from a fresh `session.json`, never from the status
  alone (row 17).
- An instance gets at most one `Destroy` per tick, even when rows overlap (13
  and 17, say).

| # | Seen | Then |
|---|---|---|
| 1 | idle queue entries not done/live/taken | `Launch` for each; the run becomes live with `session=1, first=True` |
| 2 | a queue name in `taken_names` | not launched; a `Fail` names it (once) |
| 3 | instance `loading`/`running`/`unknown`, within `limit_hours + slack`, no fresh `session.json` | nothing |
| 4 | instance `loading`/`running`/`unknown` past `limit_hours + slack` | `Destroy`; counts as a crash, then row 9's rules |
| 5 | instance `stopped` | `Destroy` it. If `balance < low_balance`: also `Destroy` every other live instance, `status=halted`, `Fail("stopped — balance $<balance>")`. Otherwise relaunch the run excluding the machine (`session+1`, `first=False` if `last_tokens>0`), which is not a crash, and `Fail` names it once so the user hears |
| 6 | instance `offline` (a raw `offline` or `unknown`: a lost heartbeat), first seen | set `offline_since` |
| 7 | `offline` > `offline_hours` | `Destroy`; relaunch (`session+1`, `first=False` if `last_tokens>0`), add the machine to `exclude_machines`; not a crash |
| 8 | instance absent or `exited`, fresh `session.json` with `exit_code == DONE` | run moves to `done` |
| 9 | absent/exited, fresh session.json `RESUMABLE` with progress | relaunch; `crash_streak=0` |
| 10 | absent/exited, `NO_GPU` | relaunch excluding the machine; `wrong_gpu+=1`; at `max_wrong_gpu`, halt the run with `Fail` |
| 11 | absent/exited, `NO_HANDOFF`, other non-zero code, or no fresh session.json | crash: `crash_streak+=1`; relaunch; at `MAX_CRASHES` the run is halted with `Fail` (other runs continue) |
| 12 | an instance with the config label prefix whose id no live run holds | `Destroy("unknown instance")` |
| 13 | `exited` instance still present | also `Destroy` (exited instances keep disk) before deciding by session.json |
| 14 | `command == "halt"` | `Destroy` every labelled instance; `status=halted` |
| 15 | `command == "resume"` | `status=active`; halted runs get `crash_streak=0, wrong_gpu=0` and relaunch |
| 16 | `status == halted`, `command == "tick"` | nothing except rows 12, 13 and 17 (still destroy leftovers) |
| 17 | instance present and not `stopped`, with a fresh `session.json` | `Destroy` it (its self-destroy failed or is still landing), then rows 8–11 by the `session.json` |

"Fresh" means `run_id` and `session` match, as `deluge.chain.step._fresh`
checks. `run_id` (`<name>@<first launch time>`) is fixed at the first launch,
and a relaunch only increments `session`. `Launch` actions carry the run name
only; the tick reads the run's live record for the spec, whose `data_repo` is
the `<owner>/<repo>` part of the entry's `data`.

- [ ] **Step 1: Failing tests.** One per row, named
  `test_row_<n>_<what>`. They include:
  - `test_unknown_labelled_instance_is_destroyed` (row 12)
  - `test_stopped_instance_is_destroyed_and_halts` (row 5, with `balance`
    0.0)
  - `test_stopped_instance_with_credit_relaunches_elsewhere` (row 5, with
    `balance` 10.0: one `Destroy`, a relaunch excluding the machine,
    `crash_streak` unchanged)
  - `test_row_17_running_instance_with_done_session_is_destroyed_and_done`:
    a `running` instance whose fresh `session.json` says `DONE` gives a
    `Destroy`, and the run moves to `done`. It doesn't wait for row 4 and
    isn't counted as a crash.
  - `test_done_record_keeps_every_sessions_history`
  - `test_stale_session_json_is_ignored` (row 11, with a session.json from
    `session-1`)
  - `test_affordable_counts_live_worst_case`: live (7.8 h, $0.35) plus new
    (9.8 h, $0.40) against a balance of $6.6 is False, and $6.65 is True.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement** `decide`. It is pure: no clock, no I/O, and it
  deep-copies its input as `deluge.chain.step.step` does.
- [ ] **Step 4: Run them.** Expected: PASS.
- [ ] **Step 5: Commit.** `vast: the watcher's decision, one test per row`

---

