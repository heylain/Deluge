### Task 2: The Vast queue and config

**Files:**
- Create: `deluge/vast/__init__.py`, `deluge/vast/queue.py`
- Create: `configs/vast/runs.yaml` (header comment, `runs: []`),
  `configs/vast/vast.yaml`
- Test: `tests/test_vast_queue.py`

**Interfaces:**
- Consumes: `deluge.chain.queue` `NAME_RE`, `MAX_NAME`, `DATA_RE`, `ConfigError`.
- Produces:
  - `load_queue(path) -> List[dict]`. Entries have the fields `name`,
    `model`, `train`, `data`, `gpu`, `num_gpus`, `micro_batch`, `hours` and
    `export`, plus `model_impl`, which defaults to `deluge.model:build`.
  - `load_config(path) -> dict`, with the keys `image`, `vast_cli`,
    `min_cuda`, `disk_gb`, `max_dph`, `min_reliability`, `cpu_arch`,
    `max_inet_cost`, `exclude_geolocations`, `min_duration_days`,
    `low_balance`, `offline_hours`, `slack_minutes`, `upload_minutes`,
    `scratch_bucket`, `label` and `max_wrong_gpu`.

`vast.yaml` values (from Task 0's doc where it says so):
- **The image and CLI:**
  - `image: pytorch/pytorch@sha256:9c99fafa01edfaa3d16da8c209b38b5970bb6fd6e72725ef60efc901489f70c6`, always by digest, never a tag;
  - `vast_cli: "1.12.0"` and `min_cuda: 13.0`.
- **Offers** (Task 0, V9):
  - `disk_gb: 40`, which is also the search's `--storage`;
  - `max_dph: 0.60` and `min_reliability: 0.98`;
  - `cpu_arch: amd64`, since the image is amd64-only;
  - `max_inet_cost: 0.01`, in $/GB, applied each way;
  - `exclude_geolocations: [CN]`, since huggingface.co is unreachable from
    mainland China;
  - `min_duration_days: 1`.
- **The watcher:**
  - `low_balance: 1.0` (US$, Task 6 row 5);
  - `offline_hours: 2`, `slack_minutes: 30`, `upload_minutes: 30`,
    `max_wrong_gpu: 3`.
- **Names:** `scratch_bucket: HeyLain/deluge-scratch` and `label: deluge`.
  Instances are labelled `deluge-<name>`. Manual ones use the `spike-` prefix,
  so the watcher never matches them.

- [ ] **Step 1: Failing tests.**
  - `test_valid_entry_gets_defaults`
  - `test_rejects_unknown_field`
  - `test_rejects_bad_name` (reuses chain rules)
  - `test_rejects_duplicate_name`
  - `test_hours_must_be_positive_number`
  - `test_num_gpus_must_be_1_in_phase_1`
  - `test_micro_batch_must_divide_64` (with `global_batch_tokens / seq_len` =
    64 sequences: 2 is ok, 3 is refused)
  - `test_gpu_must_be_nonempty_string`
  - `test_config_requires_every_key`
  - `test_image_must_be_pinned_by_digest`:
    `pytorch/pytorch:2.14.0-cuda13.0-cudnn9-runtime` is refused.
  - `test_shipped_files_load`: `configs/vast/runs.yaml` and `vast.yaml` both
    load.
  - `test_shipped_config_matches_task0`:
    - `image` ends with `@sha256:9c99fafa01edfaa3d16da8c209b38b5970bb6fd6e72725ef60efc901489f70c6`;
    - `vast_cli == "1.12.0"` and `min_cuda == 13.0`;
    - `cpu_arch == "amd64"` and `exclude_geolocations == ["CN"]`.
- [ ] **Step 2: Run them.** `.venv/bin/python -m pytest tests/test_vast_queue.py -q`. Expected: FAIL (no module).
- [ ] **Step 3: Implement.** Mirror `deluge/chain/queue.py`'s style and
  error messages. Only `synthetic` or `<owner>/<repo>:<file>` (an HF dataset
  repo) is allowed for `data`. The `runs.yaml` header documents each field, as
  the chain's does.
- [ ] **Step 4: Run them.** Expected: PASS.
- [ ] **Step 5: Commit.** `vast: queue and config files, checked`

---

