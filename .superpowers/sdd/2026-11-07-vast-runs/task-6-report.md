# Task 6 report: the watcher's decision (pure)

Commit: `9f00ecf vast: the watcher's decision, one test per row` (BASE 40be847).

## What I implemented

`deluge/vast/step.py`:
- `initial_state()`, exactly `{"status": "active", "runs": {}, "done": []}`.
- `Launch(name)`, `Destroy(instance_id, why)` (frozen dataclasses, like the chain's).
- `Fail` is `deluge.chain.step.Fail`, imported and re-exported. It has the same
  shape as the brief's, and the project keeps a single Fail type.
- `DONE, RESUMABLE, NO_GPU, NO_HANDOFF, MAX_CRASHES` are imported from
  `deluge.chain.step`. `deluge/chain/step.py` is untouched.
- `affordable(state, new, balance)`: Σ `limit_hours × dph` over runs that hold an
  instance (`instance_id` set), plus Σ new, ≤ balance. The total is rounded to 9
  decimal places so float noise can't flip an exact fit.
- `decide(state, queue, instances, sessions, taken_names, balance, now, command,
  commit, config)`: pure, deep-copies its input, and takes no clock. A private
  `_Decision` class holds one call's working state, its actions and the set of
  instances already destroyed. That set is the guard for one Destroy per
  instance per call.
- Each live run is in one of three conditions:
  - **holding** an instance (`instance_id` set). Only these are observed.
  - **waiting** (`instance_id` None, not halted). A relaunch is decided as
    `session+1`, `first = not last_tokens > 0`, and the instance fields cleared.
    Every active tick emits `Launch` for each waiting run until the tick records
    an instance. If the tick can't launch (no offer, not affordable), the next
    tick asks again without bumping `session` a second time.
  - **halted** (Ruling 17). Neither observed nor launched until `resume`.

### Processing order

1. Row 15 (`resume`): `status=active`; each halted run is reset (`halted=False`,
   `crash_streak=0`, `wrong_gpu=0`) and relaunched.
2. Row 12: any listed instance whose id no live run held at the start gets
   `Destroy(id, "unknown instance")`.
3. A sweep is set by row 14 (`halt`), or by row 5 out of credit (a held
   instance is `stopped`, `balance < low_balance`, status active). The sweep
   sets `status=halted`. Out of credit, it also adds one
   `Fail("stopped — balance $X.XX: …")`.
4. Each holding run is observed. On an active tick, that covers rows 3–11, 13
   and 17. On a halted tick, it covers rows 13 and 17 only (row 16), and the
   sweep also ends the rest.
5. If active: rows 1–2 (new queue entries), then `Launch` for every waiting run.

## Decisions the brief and rulings didn't settle

1. **Row 2's "once".** I took it to mean once ever: otherwise every 30-min tick
   fails the workflow and emails the user. A refused name goes into a top-level
   `refused` list. The list is added lazily, only on the first refusal, so
   `initial_state()` stays as the brief gives it and a tick with nothing to
   refuse changes nothing (`test_no_refusal_leaves_the_state_alone`). Cost if
   wrong: a top-level key beyond the brief's shape.
2. **The crash streak follows the chain.** A fresh session.json that made
   progress resets `crash_streak` to 0 whatever its exit code, then a failure
   code counts 1. This matches the global constraint "MAX_CRASHES = 2 in a row
   without progress (same as the chain)" and `deluge/chain/step.py._running`. A
   literal reading of row 11 alone would halt a run whose crash came after
   hours of progress (`test_a_crash_after_progress_starts_a_new_streak`).
   `RESUMABLE` without progress is a crash, as in the chain.
3. **A stopped instance with a fresh session.json (row 5 meets row 17).** Row 5
   still applies: destroy, exclude the machine, Fail; out of credit, halt.
   The run is then settled by its session.json, so a finished run goes to
   `done` instead of being relaunched. Without a fresh session.json it is
   relaunched (not a crash), as row 5 says.
4. **How the sweep (halt command, or row 5 out of credit) treats each holding
   run:**
   - fresh session.json: row 17, then settle;
   - `exited`: row 13, destroy only; the outcome is decided by session.json on
     resume, since row 16 defers rows 8–11;
   - absent: nothing; decided on resume;
   - anything else: destroy, and the run waits for an instance with
     `session+1`. The halt ended the session, so it is not a crash and no
     machine is excluded.
5. **Row 16 and `stopped`.** A held `stopped` instance seen while already
   halted is destroyed and its run waits for an instance (not a crash). Row 16
   lists only rows 12, 13 and 17, but its stated purpose is "still destroy
   leftovers", and a stopped instance bills disk and never destroys itself.
   This is nearly unreachable (it needs a failed destroy on a deferred exited
   instance followed by a Vast stop), but it costs only a few lines.
6. **Offline clock.** `offline_since` returns to None when the instance is next
   seen `loading`/`running`/`unknown`, so a second outage is timed from its own
   start.
7. **Thresholds.** Every "past/over" comparison is strict:
   - row 4: `now − launched_at > limit_hours + slack`;
   - row 7: `now − offline_since > offline_hours`;
   - row 5: `balance < low_balance`.

   `max_wrong_gpu` and `MAX_CRASHES` use `>=`, as the chain does. With
   `max_wrong_gpu: 3`, the run halts at the 3rd wrong GPU (2 wrong-GPU
   relaunches), which is within "at most 3".
8. **Excluded machine.** It is the run's recorded `machine_id` (the tick sets it
   from the offer), not session.json's `vast.machine_id`. The two should be
   equal.
9. **Done record.**
   - `instance_id`, `machine_id` and `dph` come from the live record (the last
     session's).
   - `image` is `history[-1]["image"]` and `gpu` is `entry["gpu"]`.
   - `export` is `bool(entry["export"])`.
   - There is no `skipped` path: the vast commands are `tick`, `resume` and
     `halt`, with no skip.
10. **Commit and command.** `decide` raises `ValueError` for an unknown command,
    and for a new run when there is no commit (as the chain's `_start` does).

## Tests and results

`tests/test_vast_step.py`: 58 tests, counting each parametrized case.
- Every row has at least one `test_row_<n>_…` test.
- The brief's named tests are all present:
  - `test_unknown_labelled_instance_is_destroyed`
  - `test_stopped_instance_is_destroyed_and_halts` (balance 0.0)
  - `test_stopped_instance_with_credit_relaunches_elsewhere` (balance 10.0)
  - `test_row_17_running_instance_with_done_session_is_destroyed_and_done`
  - `test_done_record_keeps_every_sessions_history`
  - `test_stale_session_json_is_ignored`
  - `test_affordable_counts_live_worst_case` (6.6 is False, 6.65 is True)
- Extra tests cover:
  - overlapping rows getting one Destroy;
  - a waiting run asked for again;
  - no input mutation;
  - the offline clock reset;
  - a halted run's still-fresh session.json not being re-read;
  - resume settling a session that ended while halted;
  - affordable ignoring waiting and halted runs.

Full suite, last lines:
```
........................................................................ [ 88%]
........................................................................ [ 98%]
..............                                                           [100%]
733 passed, 1 skipped in 9.66s
```
(675 before, plus 58 new.)

## TDD evidence

- **RED 1:**
  - Command: `.venv/bin/python -m pytest tests/test_vast_step.py -q`
  - Output: `E   ModuleNotFoundError: No module named 'deluge.vast.step'`, then
    `1 error in 0.09s`.
  - Why expected: the module didn't exist yet.
- **RED 2 (behaviour):**
  - Setup: an interface stub (dataclasses and `initial_state`, with
    `affordable`/`decide` raising `NotImplementedError`).
  - Command: the same.
  - Output: `56 failed in 0.52s`.
  - Why expected: every test calls `decide` or `affordable`.
- **GREEN:**
  - Command: the same.
  - Output: `56 passed in 0.03s`. It reached `58 passed in 0.07s` after two
    tests were added in self-review.
- **Mutation check** (a scratch script; each mutant was run against the
  focused file, then the source was restored and diffed clean). All 15
  mutants were killed:
  - strict → non-strict comparisons in rows 4, 5 and 7, and `>=` → `>` for
    max_wrong_gpu;
  - dropping `max()` (Ruling 14);
  - dropping the progress reset of the streak;
  - `first` always True;
  - no offline-clock reset;
  - row 5 ignoring session.json;
  - row 16 not destroying a stopped instance (this mutant survived at first;
    I added `test_row_16_stopped_instance_seen_while_halted_is_still_destroyed`);
  - no row 12;
  - an unrounded or strict `affordable`;
  - row 2 failing every tick;
  - resume not resetting streaks;
  - row 17 not destroying.

## Files changed

- `deluge/vast/step.py` (new)
- `tests/test_vast_step.py` (new)

## Self-review findings

- Every row has its test and its behaviour, and the brief's named tests assert
  what the brief says.
- One Destroy per instance per call: the structure never issues two, and the
  `destroyed` set guards anyway (for example, two runs holding one id in a
  corrupt state).
- A halted state still destroys leftovers. Rows 12, 13 and 17 are all in
  `test_row_16_halted_tick_only_destroys_leftovers`.
- Rulings:
  - 14: `max`, tested in row 10;
  - 15: row 4 is a crash, halting at MAX_CRASHES;
  - 16: progress is measured against the old `last_tokens`;
  - 17: the `halted` field; a halted run is never relaunched on tick; resume
    clears it.
- No clock, no I/O. The input is deep-copied (tested).
- Pristine test output: no warnings.
- After `decide` on an active tick, every run with `instance_id` set holds a
  live, undestroyed instance: each Destroy path also releases or finishes its
  run. So `affordable` on the post-decide state counts exactly what still
  bills. The one exception is the deferred `exited` case, which happens only
  while halted, when nothing launches.

## Concerns

- Decisions 1 (the lazy `refused` key) and 3–5 (the stopped and sweep cases)
  go beyond the brief's literal table. They are listed above for the
  controller to confirm or overrule.
- For Task 7:
  - A run's `entry` is frozen at its first launch, so editing the queue entry
    (for example its `gpu` after a max_wrong_gpu halt) doesn't reach a live
    run. Only an edit to `state.json` would.
  - There is no launch grace period like the chain's `GRACE`. If a freshly
    created instance were ever missing from `show instances`, row 11 would
    count a crash and relaunch, and row 12 would then destroy the first
    instance. Task 0 saw instances listed at once (status null, then
    `loading`), so this is noted, not handled.

## Fix round 1 (Ruling 18)

Commit: `a9c71c1 vast: a session.json naming another instance is not fresh`.

**What changed.** `_fresh` in `deluge/vast/step.py` still checks that `run_id`
and `session` match. Now, when the session.json carries a `vast.instance_id`
that is not None, that id must also equal the run's `instance_id`.
- A run whose `instance_id` is None therefore rejects any file that names an
  instance.
- A file with no `vast` block, or no `instance_id` in it (or `None`), keeps the
  run_id+session rule.
- The docstring says why: a lost launch commit, or a `create` that errored after
  Vast made the instance, reuses the session number.

No other behaviour changed. `report()` in the tests already names the run's
own instance, so every earlier test passes unchanged. The only edit to existing
test code is the import line, which gains `_fresh`.

**New tests** in `tests/test_vast_step.py`:
- `test_orphan_session_json_with_other_instance_id_is_ignored` is the
  reviewer's scenario:
  - Setup: run `a0`, session 2, instance 202 `running`, `crash_streak` 1. Its
    session.json has the same run_id and session, `NO_GPU`, and names instance
    201.
  - Result: no actions, and the state is unchanged. So there is no Destroy of
    202, no exclude, and no change to `wrong_gpu` or the crash count.
- `test_session_json_naming_an_instance_is_not_fresh_for_a_run_without_one`:
  the None case. A waiting run is never observed by `decide`, so this test
  calls `_fresh` directly.
- `test_session_json_without_an_instance_id_keeps_the_run_and_session_rule`:
  `vast.instance_id` None, `vast` without `instance_id`, no `vast` block, and a
  file naming the run's own instance are each still fresh. It passed before the
  fix too; it guards against over-rejecting.

**RED**
- Command: `.venv/bin/python -m pytest tests/test_vast_step.py -q`, run with the
  new tests and before the fix.
- Output:
```
E         Left contains 2 more items, first extra item: Destroy(instance_id=202, why='session 2 ended')
FAILED tests/test_vast_step.py::test_orphan_session_json_with_other_instance_id_is_ignored
FAILED tests/test_vast_step.py::test_session_json_naming_an_instance_is_not_fresh_for_a_run_without_one
2 failed, 59 passed in 0.08s
```
- The first failure reproduces the reviewer's `Destroy(202, 'session 2 ended')`.

**GREEN**
- Command: `.venv/bin/python -m pytest tests/test_vast_step.py -q`
```
.............................................................            [100%]
61 passed in 0.03s
```
- Full suite: `.venv/bin/python -m pytest -q`
```
.................                                                        [100%]
736 passed, 1 skipped in 9.61s
```
