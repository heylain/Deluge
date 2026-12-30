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

