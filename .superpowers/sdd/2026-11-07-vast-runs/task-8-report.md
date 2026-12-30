# Task 8 report

## Implemented
- export.py: `read_done` (merges chain + vast state; missing file tolerated), `due` (side only for non-vast; vast checkpoint waits for results marker), `source_for`, `start_envs`/`platform_info`, `export_results(..., scratch=None)` writing platform.json before the marker, `export_checkpoint(..., scratch=None)` (vast: `source: vast:<id>`, `delete_run` after marker, marker unlinked if delete fails so it retries), `pinned_entry(path=)` reading configs/vast/runs.yaml for vast, `make_scratch` (lazy HfApi), main flags --vast-state/--vast-queue/--vast-config; scratch built only if a vast record is due.
- scripts/mirror_data.py + .github/workflows/mirror-data.yml (dispatch only). Verification per Ruling 27 (RepoFile.lfs.sha256, else blob_id vs git blob sha1; checked in huggingface_hub 1.33.0).
- export.yml: HF_TOKEN added to results step.

platform.json keys: `env` (list, one per start event, null if event lacks env); vast adds `gpu`, `image`, `history`.

## TDD
RED: `pytest tests/test_chain_export.py` -> ImportError cannot import name 'read_done'; `tests/test_mirror_data.py` -> collection error (no module mirror_data). Expected: nothing implemented.
GREEN: full suite `795 passed, 1 skipped`, no warnings.

## Concerns
- tests/test_chain_workflow.py::test_only_the_checkpoint_step_sees_the_hf_token asserted HF_TOKEN absent from the results step, contradicting the brief's workflow change. I renamed/updated that one test (test_the_export_steps_see_the_hf_token). Controller may veto.
- test_chain_export.py: existing tests untouched; only the import line extended.
- platform.json is written with write_text into the run dir (not shutil.move) because an existing test pins the exact set of moved files.
- mirror: checksums.json itself verified via blob_id/LFS but is not listed in itself.
- The mirror's kaggle download assumes flat files after --unzip.

## Fix round 1
Finding: scratch was deleted in the run that exported, before export.json was committed. Ruling 30 applied.

Changes
- deluge/chain/export.py: removed the delete and marker-unlink from `export_checkpoint`; added `sweep_scratch` (called first in `run_step` for the checkpoint step only): lists the bucket once, deletes the folder of each vast record whose `export.json` is in the checkout and which scratch still holds. Failures go to stderr; exit 1 only for overdue records. `main` now builds the Scratch when any vast done record exists, and a `make_scratch` failure (e.g. no HF_TOKEN) is printed and leaves scratch None, so Kaggle records still export. Docstrings updated.
- deluge/vast/scratch.py: `Scratch.run_names()` (one list call, top-level folder names). `delete_run` unchanged.
- Tests: tests/test_chain_export.py (replaced the two delete tests; added export-does-not-delete, test_scratch_deleted_only_after_checkpoint_export_succeeds, sweep-only-held, never-swept for no-export.json/Kaggle, results step no sweep, sweep failure vs Kaggle + overdue, failed delete, no-scratch, main without HF_TOKEN, main builds scratch for sweep); tests/test_vast_scratch.py (`run_names`).

RED: pytest tests/test_chain_export.py tests/test_vast_scratch.py -> 9 failed, 43 passed (old export still deleted; no run_names/sweep).
GREEN: `.venv/bin/python -m pytest -q tests/test_chain_export.py tests/test_vast_scratch.py tests/test_chain_workflow.py` -> `69 passed`; full `.venv/bin/python -m pytest -q` -> `804 passed, 1 skipped`.

Concerns: with no HF_TOKEN and an exported vast record, a Kaggle-only step still exits 0 until the vast record is overdue, then 1 each hour (intended per ruling).
