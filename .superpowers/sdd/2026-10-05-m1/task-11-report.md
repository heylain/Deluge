# Task 11 Implementation Report

## Overview

Successfully implemented Task 11: Long-document data prep. The implementation adds numpy-only data-prep decisions to `deluge/data/prep.py`, transforms `scripts/prepare_data.py` into three subcommands (measure, long, stream), and creates `scripts/kaggle_prep.py` to render the Kaggle CPU kernel.

## What Was Implemented

### Files Created
1. `deluge/data/prep.py` (129 lines)
   - Core data prep logic with no network dependencies
   - Functions: `text_digest()`, `is_heldout()`, `cut_pieces()`, `yield_estimate()`, `calibrate_ratio()`, `prepare_long()`
   - Constants: `PIECE_LEN = 4097`, `HELDOUT_PERCENT = 1`, `SPLIT_RULE`
   - Handles: document qualification, piece cutting, blake2b text hash split, heldout.bin digest order, provenance recording

2. `scripts/kaggle_prep.py` (75 lines)
   - Renders the Kaggle CPU kernel (deluge-prep-long4k)
   - Kernel is private, CPU-only, with internet enabled
   - Clones repo at pinned commit and runs `prepare_data.py long`
   - Output becomes the private dataset for M1 arms

3. `tests/test_prep.py` (120 lines)
   - 12 tests for the prep module
   - Tests: piece structure, blake2b hashing, heldout split percentage, piece cutting, duplicate handling, digest ordering, stream reading, prefiltering, early stopping, yield estimation, calibration

4. `tests/test_prep_scripts.py` (46 lines)
   - 4 tests for command-line interface
   - Tests: three modes existence, mode argument validation, kernel metadata and rendering

### Files Modified
- `scripts/prepare_data.py` (197 added, 35 removed lines)
  - Refactored from single mode to three subcommands: measure, long, stream
  - `measure`: reads token_count column, calibrates GPT-2 ratio on sample, reports yield estimate
  - `long`: writes train.bin, heldout.bin, and provenance.json with 99/1 split
  - `stream`: original streaming mode (backward compatible)
  - Added parquet and tokenizer helper functions (source, parquet_batches, tokenizer)

## TDD Evidence

### RED (Step 2)
Command: `.venv/bin/python -m pytest tests/test_prep.py tests/test_prep_scripts.py -q`

Output:
```
==================================== ERRORS ====================================
_____________________ ERROR collecting tests/test_prep.py ______________________
ImportError while importing test module '/home/LAIN/dev/Deluge/tests/test_prep.py'.
...
E   ModuleNotFoundError: No module named 'deluge.data.prep'
_________________ ERROR collecting tests/test_prep_scripts.py __________________
...
E   ModuleNotFoundError: No module named 'kaggle_prep'
```

Expected: Collection errors due to missing modules.

### GREEN (Step 4)
Command: `.venv/bin/python -m pytest tests/test_prep.py tests/test_prep_scripts.py -q`

Output:
```
................                                                         [100%]
16 passed in 0.12s
```

All 16 targeted tests pass.

### Full Suite Count
Command: `.venv/bin/python -m pytest -q`

Output:
```
452 passed, 1 skipped in 6.97s
```

Expected: 452 passed, 1 skipped (brief initially said 449, but 3 tests added by controller in earlier reviews).

## Self-Review

✓ Applied all blocks from task-11-brief.md step by step:
  - Step 1: Create test files (2 files, 166 lines)
  - Step 3: Create prep module, modify prepare_data.py, create kaggle_prep.py
  
✓ Tests applied correctly via block.py helper (no hand-merging)

✓ All 16 targeted tests pass cleanly

✓ Full suite reaches expected count: 452 passed, 1 skipped

✓ Test output is pristine (no warnings or stray output)

✓ Commit message matches brief exactly (with correct trailers)

✓ Staged exactly the 5 files the brief specifies:
  - deluge/data/prep.py
  - scripts/prepare_data.py
  - scripts/kaggle_prep.py
  - tests/test_prep.py
  - tests/test_prep_scripts.py

✓ No interface drift: all imports work, dependencies respected

## Files Changed

- `deluge/data/prep.py` (new, 129 lines)
- `scripts/prepare_data.py` (modified, +197/-35 lines)
- `scripts/kaggle_prep.py` (new, 75 lines)
- `tests/test_prep.py` (new, 120 lines)
- `tests/test_prep_scripts.py` (new, 46 lines)

## Commit

- SHA: 7d8215011453bc94b73168f0ef35b5a1e31f5244
- Subject: "data: long-document prep in 4,097-token pieces, split by a text hash"
- Trailers: Claude Opus 5.5, session link as specified

## No Concerns

All aspects of the task completed as specified. Ready for review.
