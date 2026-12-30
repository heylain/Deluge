# Task 7: RoPE and Attention — Report

## Summary

Task 7 implements RoPE (Rotary Position Embeddings) with theta = 1M and the attention mixer with GQA, position-free sink K/V pairs, and an explicit window mask. The implementation matches a brute-force float64 reference that shares no code with it (design D3). SDPA is pinned to the memory-efficient backend on CUDA.

## Implementation

**Step 1: Test creation** — Created `tests/test_attention.py` with 10 test cases:
- `test_matches_the_brute_force_reference`: Parametrized test (4 window sizes: 8, 16, 24, 32) checking attention output matches complex-form RoPE reference
- `test_rope_matches_the_complex_form`: Verifies RoPE angles match complex-number form
- `test_rope_scores_depend_only_on_the_offset`: Verifies RoPE is position-relative
- `test_the_mask_shows_the_sinks_always_and_the_window_band`: Verifies attention mask structure
- `test_attention_refuses_a_carried_state`: Verifies M1 design (no state carry)

**Step 2: Red — Collection failure**
```
$ .venv/bin/python -m pytest tests/test_attention.py -q
ModuleNotFoundError: No module named 'deluge.model.mixers.attention'
```
Expected and correct.

**Step 3: Implementation**
- Created `deluge/model/rope.py`: RoPE angles in float64, applied in fp32, returned in original dtype
- Created `deluge/model/mixers/attention.py`: Attention module with GQA, sink K/V, explicit mask, SDPA pinned to memory-efficient backend
- Modified `deluge/model/mixers/__init__.py`: Added `Attention` export and `make_mixer` factory function

**Step 4: Green — Full pass**
```
$ .venv/bin/python -m pytest tests/test_attention.py -q
10 passed in 0.74s
```

Full suite:
```
$ .venv/bin/python -m pytest -q
390 passed, 1 skipped in 1.80s
```

This matches the expected count. (The brief says 388 but the system note explains Task 6's review added 2 tests, so 390 is correct.)

## Commit

- **SHA:** `a9f8945`
- **Subject:** `model: attention with sinks and an explicit window mask, and RoPE`
- **Files changed:** 4 (3 new, 1 modified)
  - `deluge/model/rope.py` — 31 lines
  - `deluge/model/mixers/attention.py` — 99 lines
  - `deluge/model/mixers/__init__.py` — +21/-1
  - `tests/test_attention.py` — 107 lines
- **Total insertions:** 257

## Self-review

✓ Applied exact diffs via block.py helper (no hand-edits)
✓ Test step failed with expected collection error
✓ Implementation step passed with 10 passed tests
✓ Full suite: 390 passed, 1 skipped (matches expected)
✓ All 4 files staged and committed exactly as named in brief
✓ Commit message matches brief verbatim with correct trailers
✓ No warnings or errors in test output
✓ Torch boundary respected: torch only in `deluge/model/`
✓ RoPE uses float64 angles to avoid fp16 precision loss at t=4095
✓ SDPA backend pin is global (not context manager) to work with DataParallel
✓ Sink K/V are position-free (no RoPE) per spec 5
✓ Attention refuses carried state per M1 design (raises ValueError mentioning M4)

## Concerns

None. All tests pass, counts match, implementation aligns with design D3.
