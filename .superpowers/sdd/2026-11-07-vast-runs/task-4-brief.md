### Task 4: The HF scratch store

**Files:**
- Create: `deluge/vast/scratch.py`
- Test: `tests/test_vast_scratch.py` (a fake `HfApi` with the three bucket
  methods; no network)

The scratch store is an HF Storage Bucket (Task 0, V7).
- A bucket isn't versioned: an overwrite or a delete frees storage at once, so
  there is nothing to purge.
- It has no commits; each call below is a single request.

**Interfaces:**
- Produces `class Scratch(bucket: str, api)`. `api` is an `HfApi`-like object
  with `huggingface_hub==1.33.0`'s `batch_bucket_files`, `list_bucket_tree` and
  `download_bucket_files`. Its methods:
  - `upload(name: str, files: List[Path]) -> None`:
    - one `batch_bucket_files(bucket, add=[(path, f"{name}/{path.name}"), …])`;
    - then, if a `step-*.pt` was among the files, a second call that deletes
      that run's other `step-*.pt` files. It runs only after the add has
      returned, so a failure in between leaves two checkpoints, never none.
  - `session(name: str) -> Optional[dict]`: `<name>/session.json`, or None if
    it's absent or unparsable.
  - `fetch(name: str, dest: Path, pattern: str) -> List[Path]`: downloads the
    files under `<name>/` whose relative path `re.search`es `pattern`, the
    same semantics as `KaggleCLI.fetch_output`.
  - `newest_checkpoint(name: str) -> Optional[str]`: the highest
    `step-NNNNNNNNN.pt` under `<name>/`.
  - `delete_run(name: str) -> None`: deletes every file under `<name>/`.
- The bucket is created by Task 8's workflow, not here, with
  `create_bucket(private=True, exist_ok=True)`. A bucket is public unless
  `private=True` is passed.

- [ ] **Step 1: Failing tests.**
  - `test_upload_then_deletes_superseded_checkpoint`:
    - upload step-20, then step-40;
    - the fake bucket ends up holding only step-40 of the two;
    - the delete call came after the second add and names only
      `<name>/step-000000020.pt`.
  - `test_failed_add_deletes_nothing`: when the add raises, no delete is
    called and the error propagates (the host retries).
  - `test_upload_never_touches_other_runs`
  - `test_session_none_when_missing_or_corrupt`
  - `test_fetch_matches_like_kaggle_output`
  - `test_newest_checkpoint_orders_by_step`
  - `test_delete_run_removes_only_that_folder`: `a/` is emptied, and `ab/`
    keeps its files.
- [ ] **Step 2: Run them.** `.venv/bin/python -m pytest tests/test_vast_scratch.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement** with these calls:
  - `list_bucket_tree(bucket, prefix=f"{name}/", recursive=True)`. Entries
    carry `path`. Also keep only paths that start with `name + "/"`.
  - `download_bucket_files(bucket, files=[(path, local), …], raise_on_missing_files=True)`.
  - `batch_bucket_files(bucket, add=…)` and `batch_bucket_files(bucket, delete=…)`.
- [ ] **Step 4: Run them.** Expected: PASS.
- [ ] **Step 5: Commit.** `vast: HF scratch store on a Storage Bucket`

---

