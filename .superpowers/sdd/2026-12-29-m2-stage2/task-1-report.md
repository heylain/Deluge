# Task 1 Report: `CfCV3Mixer` & `CfCDeltaMixer` configs and `S2_*.yaml` ablations

## What Was Implemented

- Verified branch `m2-s2` was already checked out cleanly (`git status -sb` -> `## m2-s2`).
- Added `_check_v3_common`, `CfCV3Mixer`, and `CfCDeltaMixer` dataclasses to `deluge/config.py`:
  - `CfCV3Mixer`: validates common v0.3 invariants plus even `channels_per_decay_head >= 2`; exposes `channels_per_decay_head`, `state_width`, `uses_delta`, and `params(d_model)`.
  - `CfCDeltaMixer`: validates common v0.3 invariants plus even `d_state >= 2`; exposes `channels_per_decay_head`, `conv_width`, `state_width`, `uses_delta`, and `params(d_model)`.
  - Registered `"cfc_v3"` and `"cfc_delta"` in `MIXER_TYPES` and `MixerConfig`.
  - Added a `ModelConfig.__post_init__` guard rejecting non-empty `summary_sources` for `CfCV3Mixer` and `CfCDeltaMixer`.
- Created one-diff ablation configs extending `A2_global_layer.yaml`:
  - `configs/ablations/S2_cfc_v3.yaml` (110,183,748 params)
  - `configs/ablations/S2_cfc_delta.yaml` (109,783,716 params)
- Added config invariant and parameter-count tests in `tests/test_config_invariants.py`.
- Committed on `m2-s2`: `0c1d8ec m2: cfc_v3 and cfc_delta config schema and S2 ablation configs`.

## What Was Tested & Results

- Focused config tests: `.venv/bin/python -m pytest -q tests/test_config_invariants.py` -> `92 passed in 0.50s`
- Full CPU suite: `.venv/bin/python -m pytest -q` (run outside sandbox after sandboxed run hit 3 pre-existing `systemd-inhibit`/PID-reaping sandbox failures in `tests/test_local_process.py` and `tests/test_local_upload.py`) -> `1181 passed, 3 skipped in 27.23s`
- Full CUDA suite: `.venv-cuda/bin/python -m pytest -q` (run outside sandbox for the same reason) -> `1176 passed, 8 skipped in 28.92s`

## TDD Evidence

- **RED:**
  - Command: `.venv/bin/python -m pytest -q tests/test_config_invariants.py`
  - Output: `ImportError: cannot import name 'CfCDeltaMixer' from 'deluge.config' (/home/LAIN/dev/Deluge/deluge/config.py)` (1 error during collection, exit code 2).
  - Why expected: The test file imported `CfCDeltaMixer` and `CfCV3Mixer` before they were implemented in `deluge/config.py`.
- **GREEN:**
  - Command: `.venv/bin/python -m pytest -q tests/test_config_invariants.py`
  - Output: `92 passed in 0.50s` (exit code 0), followed by full CPU (`1181 passed, 3 skipped in 27.23s`) and CUDA (`1176 passed, 8 skipped in 28.92s`) test suites passing.

## Files Changed

- `deluge/config.py` (modified)
- `configs/ablations/S2_cfc_v3.yaml` (created)
- `configs/ablations/S2_cfc_delta.yaml` (created)
- `tests/test_config_invariants.py` (modified)

## Self-Review Findings

- Initial `edit_file` batch on `deluge/config.py` matched `+ d # pre-norm` in multiple mixer classes; caught immediately via `git diff deluge/config.py`, reverted cleanly, and re-applied using a unique multi-line target before running tests.
- Confirmed `CfCMixer`, `configs/ablations/A0_scan_only.yaml`, `configs/ablations/A2_global_layer.yaml`, and `deluge/eval/m2.py` are untouched (`git show --stat`).

## Issues / Concerns

- In the default sandbox, 3 unrelated tests (`tests/test_local_process.py::test_the_sleep_block_lasts_exactly_as_long_as_the_trainer`, `tests/test_local_process.py::test_kill_ends_the_trainer_and_its_whole_group`, and `tests/test_local_upload.py::test_a_hung_upload_is_cut_off_at_the_limit_with_its_whole_group`) fail due to missing `systemd-inhibit`/D-Bus and sandbox PID-namespace reaping; all 23 tests in those two files and both full CPU/CUDA suites pass cleanly when run outside the sandbox (`BypassSandbox: true`).
