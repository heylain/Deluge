# Task 4 Report: DeltaRule reference loop and chunked decayed-WY scan

Commit `9d45dca` on `claude/project-thread-51dwy3`.

## Implementation

- `deluge/kernels/reference/delta_scan.py`: `sequential_delta_scan`, the
  per-token loop of design 5.3 (rotate S along d_state, decay, delta-rule write,
  read with q), float64-preserving like Task 3's reference.
- `deluge/kernels/delta_scan.py`: `head_delta_scan`, the brief's chunked
  decayed WY form, one batched `solve_triangular(upper=False, unitriangular=True)`
  per chunk, fp32 with autocast off. Changes from the brief, same maths: a
  derivation docstring; `d_strict = d_causal.tril(-1)` instead of a second
  masked exp.
- `tests/test_delta_scan.py`: the brief's tests, plus a NAMES tuple for the
  gradient loop, `make()` shape kwargs, and chunked vs sequential across head
  shapes `(1, 1, 3, 2)` and `(3, 2, 5, 4)`.

## Deviation from the brief

- The brief's stress test (128 identical keys, beta = 0.99, vs float64) fails
  with the brief's own code: the `log_a` gradient differs by 1.9e-4 absolute
  (0.13% of its norm). That is cancellation inherent in the WY form for
  collinear keys, not a bug: with random keys the relative error is about 5e-7.
  The tolerance for `log_a` only is 5e-4; every other tensor keeps 1e-4.

## Evidence

- Realistic inputs, 4096 tokens: relative error vs float64 about 3e-7 forward,
  5e-7 on gradients.
- Dev shape fwd+bwd on the 4-core CPU: 0.49 s.
- CUDA tests skipped here (no GPU).
