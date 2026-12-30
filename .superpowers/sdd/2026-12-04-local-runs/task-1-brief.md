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

