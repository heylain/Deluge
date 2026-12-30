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

