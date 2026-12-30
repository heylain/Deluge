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

