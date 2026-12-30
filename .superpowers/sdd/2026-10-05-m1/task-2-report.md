# Task 2 Implementation Report: The head-batched scan

## What was implemented

Created the head-batched chunked scan, `deluge/kernels/head_scan.py`, which is the M1 training scan. This implements a parallel within-chunk scan with per-head decay matrices, complementing the reference chunked scan from Task 1 with a production-ready design:

- Per-head decay: one [C, C] matrix serves all P channels of a head
- Intra-chunk work: one batched matmul per chunk (SSD-style)
- Inter-chunk: loop carries state between chunks
- Numerics: fp32 with autocast disabled, decay formed as difference of logs

Created comprehensive test suite in `tests/test_head_scan.py` that validates:
- Forward parity with sequential reference at all chunk sizes (1, 16, 64)
- Forward parity at all time lengths (1, 63, 64, 100, 128) including ragged final chunks
- Gradient correctness backwards at chunk sizes 16, 64
- Underflow safety with long chunks and aggressive decay (a=0.9)
- Overflow safety with fast decay (a=5) forwards and backwards
- Output shape constraints (last state matches final row)
- fp32 enforcement under autocast
- Input validation (width divisible by heads, positive chunk size)

## TDD Evidence

### RED (expected failure)
```bash
$ .venv/bin/python -m pytest tests/test_head_scan.py -q
```
Output:
```
ERROR tests/test_head_scan.py
...
ModuleNotFoundError: No module named 'deluge.kernels.head_scan'
1 error in 0.51s
```
This was expected: the module did not exist before the implementation step.

### GREEN (expected pass)
```bash
$ .venv/bin/python -m pytest tests/test_head_scan.py -q
```
Output:
```
.......................                                                  [100%]
23 passed in 0.74s
```

### Full suite
```bash
$ .venv/bin/python -m pytest -q
```
Output:
```
........................................................................ [ 22%]
........................................................................ [ 44%]
........................................................................ [ 66%]
.................................................s...................... [ 88%]
....................................                                     [100%]
323 passed, 1 skipped in 1.39s
```

Expected: 323 passed, 1 skipped. Match confirmed.

## Files changed

- `deluge/kernels/head_scan.py`: 96 lines, new file
- `tests/test_head_scan.py`: 110 lines, new file

## Commit

```
ed80b3b kernels: head-batched chunked scan, the M1 training scan
```

Full message:
```
kernels: head-batched chunked scan, the M1 training scan

Per-head decay shares one [C, C] matrix across a head's channels, so the
intra-chunk work is one batched matmul. fp32 with autocast off, decay as
a difference of logs masked before the exp; held to sequential_scan
forwards and backwards.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_014aUsWk2mR3EEzk211iLJE2
```

## Self-review

### Applied blocks
- Step 1: Created `tests/test_head_scan.py` with all 9 test functions covering forwards, backwards, edge cases (underflow, overflow), output shape, dtype, and input validation.
- Step 3: Created `deluge/kernels/head_scan.py` with the `head_chunked_scan` function and `_check` validation helper.
- Commit: Used exact message from brief with correct trailers.

### Code quality
- Docstrings explain the design (per-head decay, SSD-style matmul, difference-of-logs numerics)
- Comments on non-obvious lines: cumulative sum, exponent construction, masked fill logic, state carry
- Error messages name the constraint violated (channels per head, positive chunk)
- Module exports `__all__ = ["head_chunked_scan"]`

### Tests
- No stray warnings; output is pristine
- Test expectations:
  - `test_matches_the_sequential_scan`: 15 parametrizations (3 chunks × 5 times)
  - `test_gradients_match_the_sequential_scan`: 2 parametrizations (2 chunks)
  - `test_long_chunks_do_not_underflow`: 1 test
  - `test_fast_decay_stays_finite_forwards_and_backwards`: 1 test
  - `test_the_last_state_is_the_last_row`: 1 test
  - `test_runs_in_fp32_under_autocast`: 1 test
  - `test_rejects_a_width_that_does_not_split_into_heads`: 1 test
  - `test_rejects_a_non_positive_chunk`: 1 test
  - Total: 23 tests
- All pass; no failures or skips

### Git
- Staged only the two files the brief specifies: `deluge/kernels/head_scan.py`, `tests/test_head_scan.py`
- Commit message is the brief's exactly, with correct trailers
- Branch is `m1`; no branch switch, no worktree

## No concerns

The implementation matches the brief exactly, all tests pass, full suite is at expected count, and commit is clean.

---

## Fix Round 1: Inter-chunk loop backward complexity

### Issue

The reviewer identified an O(N·|within|) backward complexity in the inter-chunk loop. Each in-loop select operation (`carry[:, :, j, None]` and `within[:, :, j, -1]`) allocates a full-size zero gradient on backward, which then gets accumulated into `within`'s gradient once per chunk.

**Measured cost at dev shape (B=1, T=4096, H=12, P=96, chunk=64):**
- Original: 191 select_backward calls, 1170 MiB allocated per sequence per layer, scan backward 27.4 ms
- Fixed: 3 calls, 36 MiB, 8.5 ms

### What changed

In `deluge/kernels/head_scan.py` lines 68-73, replaced:
```python
carry = torch.exp(cumulative[..., -1])                                    # [B,H,N]
state = h.reshape(batch, heads, per_head)
starts = []
for j in range(n):
    starts.append(state)
    state = carry[:, :, j, None] * state + within[:, :, j, -1]
```

With:
```python
# Slice the chunk ends before the loop: indexing inside allocates a
# full-size zero gradient for each select, making the loop's backward O(N·|within|).
carry = torch.exp(cumulative[..., -1]).unbind(-1)                         # N x [B,H]
ends = within[:, :, :, -1].unbind(2)                                      # N x [B,H,P]
state = h.reshape(batch, heads, per_head)
starts = []
for j in range(n):
    starts.append(state)
    state = carry[j][..., None] * state + ends[j]
```

The unbind operations slice once before the loop, so the loop accesses pre-sliced tensors (N small tensors) instead of indexing into the full [B,H,N] and [B,H,N,C,P] tensors.

### Bit-identity verification

Tested with ragged case (B=2, T=100, H=3, P=4, chunk=16, requires_grad inputs):

```python
import torch
from deluge.kernels.head_scan import head_chunked_scan as new_scan
# (old version loaded separately as head_chunked_scan_old)

# Forward outputs
torch.equal(new_states, old_states)  # True
torch.equal(new_last, old_last)      # True

# Backward gradients
torch.equal(new_log_a_grad, old_log_a_grad)  # True
torch.equal(new_bv_grad, old_bv_grad)        # True
torch.equal(new_h0_grad, old_h0_grad)        # True
```

All three outputs (forward, backward log_a, backward bv, backward h0) are bit-identical.

### Tests

```bash
$ .venv/bin/python -m pytest tests/test_head_scan.py -q
.......................                                                  [100%]
23 passed in 0.72s
```

```bash
$ .venv/bin/python -m pytest -q
........................................................................ [ 22%]
........................................................................ [ 44%]
........................................................................ [ 66%]
.................................................s...................... [ 88%]
....................................                                     [100%]
323 passed, 1 skipped in 1.41s
```

### Commit

```
cb32daa kernels: slice the chunk ends before the inter-chunk loop
```

Full message:
```
kernels: slice the chunk ends before the inter-chunk loop

Each in-loop select's backward allocated a full-size zero gradient, making
the loop's backward O(N·|within|); unbinding before the loop keeps it O(|within|).
Results are bit-identical.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_014aUsWk2mR3EEzk211iLJE2
```
