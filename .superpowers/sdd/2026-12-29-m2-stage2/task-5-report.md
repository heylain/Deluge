# Task 5 Report: CfCV3 and CfCDelta mixers

Commit `57c9b80` on `claude/project-thread-51dwy3`.

## Implementation

- `deluge/model/mixers/cfc_v3.py`: `ContinuousGatesBase` (W_v, W_f, W_beta,
  W_omega, W_g, W_out, per-head `norm_h`, `theta` buffer; `decay`, `write_gate`,
  `velocity`, `gates`, `readout`) and `CfCV3`. Delta scales lambda and gamma
  only when `delta_aware`; beta is per token and is not scaled. beta is
  broadcast over its head's channels instead of `repeat_interleave`, so autograd
  keeps a [B, T, H] tensor rather than [B, T, d_inner].
- `deluge/model/mixers/cfc_delta.py`: `CfCDelta`, one fused depthwise conv over
  [v, q, k], `.float()` before the split, L2-normalised q and k (eps 1e-6),
  learned `S0` [H, P, d_state].
- Wiring: `make_mixer` dispatch; `Block` state_rms over every element
  (`flatten(1)`, identical for 2-D state); `S0` in `NO_DECAY_SUFFIXES`;
  `MixerState` docstring for the 4-D state and the fused conv buffer.
- Tests: hand-computed equations, ADR-0001 (gates read x_t alone),
  delta-awareness, step-0 init (W_g/b_g, h0/S0, conv_buf0, identity conv, norm
  ones, theta, beta_0 = sqrt(1 - a_0^2), gamma_0 = 0), split-sequence
  continuation, Delta = 1 is the default for cfc/cfc_v3/cfc_delta, S2 arms in
  the model param-count and fp16 tests, checkpoint round trip.

## Evidence

- Full CPU suite green apart from the two environment failures listed in the
  Task 8 report.
- A0 CPU digest (`tests/test_a0_identity.py`'s `a0_cpu_digest`) is byte-identical
  between `master` (`c4d831e`) and this branch. The test's stored fixture does
  not match on this CPU on `master` either (CPU BLAS), so the stored-fixture
  check stays for the owner's machine.
- CPU autocast bf16/fp16 tiny-model steps for both mixers: finite gradients, no
  dtype errors. The CUDA fp16 GradScaler tests were skipped here (no GPU).
