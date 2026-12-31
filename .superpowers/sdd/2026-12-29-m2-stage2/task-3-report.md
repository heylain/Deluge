# Task 3 Report: 2D damped-oscillator reference and chunked co-rotating scan

Reviewed and finished in the cloud session (Claude Opus 5.5, xhigh) on
`claude/project-thread-51dwy3`, which starts from `m2-s2` at `b14957b`.

## Review of 839ba52 against task-3-brief.md

The algorithm matched the brief and the design (chunk-local co-rotating frame,
real fp32, autocast off, decays as differences of logs masked to -inf before
exp, chunk ends sliced before the loop). No numerical defect found. Fixed in
`d4c0334` (algorithm unchanged):

- Docstrings of `deluge/kernels/oscillator_scan.py` and its reference twin: the
  algorithm, every shape, and that `log_a <= 0` is the caller's contract and is
  not checked. Restored the comments on padding, the -inf mask and the slicing.
- `sequential_oscillator_scan` now stays in float64 when given float64 inputs, so
  it can serve as the ground truth (it silently dropped to fp32 before).
- New tests: per-pair norm preservation of `rotate_2d`; one angle row broadcast
  over matrix rows (the shape Task 4 uses); chunked vs sequential across head
  shapes `(1, 1, 2)` and `(3, 4, 8)`; chunked fp32 vs a float64 ground truth over
  T = 1000 (inputs drawn in fp32, then cast, so both see the same numbers).

## Evidence

- `tests/test_oscillator_scan.py`: all pass on CPU (torch 2.14.0+cu130 from PyPI).
- Error vs float64 at T = 4096, dev shape: about 2e-6 absolute.
- Dev shape fwd+bwd on the 4-core CPU: 0.28 s (no GPU timing here).

## Open for the owner's machine

- CUDA runs of the tests (skipped here, no GPU).

## Possible follow-up (speed, same maths)

- The combine step rotates two full [B, H, N, C, P] tensors (`within` and the
  expanded `carried`). `states = rot(decay @ x_rot + exp(L_t) * start, Phi_t)`
  rotates once and needs no expanded copy of `start`; the loop's chunk ends
  would then be rotated on their own (small). Not applied: the kernel is
  reviewed and measured as it stands, and M3 replaces it with Triton.
