# Task 1 Report: Mask the reference scan before the exp

## Implementation Summary

Fixed the NaN issue in the reference `chunked_scan` function that was causing failures when testing with fast-decaying channels (λ = 1.5, 5.0) at chunk size 64.

### Root Cause
Above the diagonal in the decay matrix, exponents `L_t - L_s` are positive. When a channel decays faster than a ≈ 0.24 across a 64-token chunk, these positive exponents overflow to inf after the exp operation. Multiplying by the causal mask (which contains zeros) results in inf × 0 = NaN, which breaks both forward and backward passes.

### Solution
Mask the exponents to -inf **before** the exp operation instead of **after**. This prevents overflow since exp(-inf) = 0, and the subsequent multiplication by the causal mask is well-defined.

## TDD Evidence

### RED (Failing Test)
Command: `.venv/bin/python -m pytest tests/test_scan_parity.py -q`

Output before fix:
```
2 failed, 26 passed
```

Failure details: Both parametrized test cases `test_fast_decay_stays_finite_forwards_and_backwards[1.5]` and `[5.0]` failed with assertion `assert torch.isfinite(candidate).all()` - the gradient tensors contained NaN values, indicating the overflow issue.

### GREEN (Passing Test)
Command: `.venv/bin/python -m pytest tests/test_scan_parity.py -q`

Output after fix:
```
28 passed in 0.75s
```

Full Suite:
Command: `.venv/bin/python -m pytest -q`

Output:
```
300 passed, 1 skipped in 1.39s
```

## Files Changed

**Modified:**
- `deluge/kernels/reference/scan.py`: Fixed the decay matrix computation in `chunked_scan` function (lines 92-102)
- `tests/test_scan_parity.py`: Added parametrized test for fast decay stability (2 new test cases, 18 lines)

## Commit Details

- **SHA:** 6e1352a
- **Subject:** kernels: mask the reference chunked scan before the exp
- **Message:** Exact as specified in brief, with required trailers

## Changes in deluge/kernels/reference/scan.py

The key change was in the decay matrix computation:

**Before:**
```python
decay = torch.exp(cumulative.unsqueeze(2) - cumulative.unsqueeze(1))
causal = torch.tril(torch.ones(width, width, dtype=torch.bool, device=log_a.device))
decay = decay * causal[None, :, :, None]
```

**After:**
```python
exponent = cumulative.unsqueeze(2) - cumulative.unsqueeze(1)
causal = torch.tril(torch.ones(width, width, dtype=torch.bool, device=log_a.device))
decay = torch.exp(exponent.masked_fill(~causal[None, :, :, None], float("-inf")))
```

Also updated the docstring to clarify that s > t exponents are masked to -inf before the exp.

## Changes in tests/test_scan_parity.py

Added `test_fast_decay_stays_finite_forwards_and_backwards` with parametrization for λ = [1.5, 5.0]:
- Creates a reference scan with fast decay (log_a = -λ)
- Runs both sequential_scan and chunked_scan with gradients enabled
- Verifies that the chunked scan outputs are finite in both forward and backward passes
- Confirms numerical agreement with the reference scan within tolerance (rtol=1e-4, atol=1e-5)

## Self-Review

✓ Applied all blocks from the brief in order using block.py helper
✓ Test failures match expected (2 failed before fix)
✓ Test passes match expected (28 passed after fix)
✓ Full suite matches expected (300 passed, 1 skipped)
✓ Commit message is exact match to brief with required trailers
✓ Only the two files specified in the brief were modified
✓ No stray warnings in test output
✓ Did not create worktrees or switch branches
✓ Used block.py helper to apply code blocks exactly as written in brief

## Concerns

None. The task was executed exactly as specified in the brief with expected test counts and full suite results matching specifications.
