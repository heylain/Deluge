### Task 8: Export from either platform; the data mirror

**Files:**
- Modify: `deluge/chain/export.py` (`due`, `export_results`,
  `export_checkpoint`, `run_step`, `main`)
- Modify: `.github/workflows/export.yml`, which adds `HF_TOKEN` to the
  results step and installs nothing new.
- Create: `scripts/mirror_data.py`, `.github/workflows/mirror-data.yml`
  (dispatch only)
- Test: `tests/test_chain_export.py` (extend), `tests/test_mirror_data.py`

**Interfaces:**
- Consumes: `Scratch` (Task 4); vast done records (Task 6).
- Produces:
  - `export.main` reads `done` from both `.github/chain/state.json` and
    `.github/vast/state.json`.
  - `source_for(record, kaggle, scratch) -> Callable[[Path, str], None]`.
    A record with `platform == "vast"` fetches from `Scratch.fetch(name, …)`,
    and any other record fetches from `kaggle.fetch_output(slug, …)`.
  - The results step also writes `platform.json`. It is written before the
    `final_eval.json` marker, and holds:
    - the `env` of every `start` event in `log.jsonl`, as a list with one per
      session;
    - for vast records, also `gpu`, `image` and the done record's `history`.
  - For vast records, `export.json` carries `"source": "vast:<instance_id>"`
    instead of `source_kernel`. Kaggle records keep `source_kernel`.
  - After a vast checkpoint export succeeds, `Scratch.delete_run(name)`.
  - `scripts/mirror_data.py --kaggle heylaine/deluge-long4k --hf HeyLain/deluge-long4k --scratch HeyLain/deluge-scratch`
    does the following:
    - downloads the dataset with the kaggle CLI;
    - checks `train.bin` = 2 × `tokens.train` and `heldout.bin` = 2 ×
      `tokens.heldout` bytes against `provenance.json`;
    - writes `checksums.json` (`{file: {size, sha256}}`);
    - creates the data repo private (`repo_type="dataset"`, `exist_ok`);
    - creates the scratch bucket with
      `create_bucket(private=True, exist_ok=True)`, since a bucket is public
      unless `private=True` is passed;
    - uploads the four files;
    - verifies each LFS sha256 from `get_paths_info` against the local one.

    It exits 1 on any mismatch.

- [ ] **Step 1: Failing tests (export).**
  - `test_vast_record_results_come_from_scratch`
  - `test_vast_record_export_json_names_vast_source`
  - `test_kaggle_records_unchanged`: the existing tests pass untouched, and
    `source_kernel` is still written.
  - `test_platform_json_written_before_marker`
  - `test_platform_json_has_every_sessions_env`: a two-session log gives
    two `env` entries.
  - `test_scratch_deleted_only_after_checkpoint_export_succeeds`
  - `test_due_reads_both_state_files`
- [ ] **Step 2: Failing tests (mirror).** Use a fake kaggle runner and a fake
  `HfApi`:
  - `test_size_mismatch_against_provenance_exits_1`
  - `test_sha_mismatch_after_upload_exits_1`
  - `test_checksums_json_lists_every_file`
  - `test_scratch_bucket_created_private`
- [ ] **Step 3: Run them.** Expected: FAIL.
- [ ] **Step 4: Implement.**
- [ ] **Step 5: Run the full suite.** Expected: everything passes.
- [ ] **Step 6: Commit.** Two commits:
  - `export: second source, the Vast scratch bucket; platform.json`
  - `data: mirror deluge-long4k to a private HF dataset, verified`

---

