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

