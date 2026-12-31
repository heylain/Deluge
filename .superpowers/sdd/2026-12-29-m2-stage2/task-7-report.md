# Task 7 Report: overwrite, clamped-window and gate telemetry probes

Commit `6772f1e` on `claude/project-thread-51dwy3`.

## Implementation

- `deluge/eval/probes.py`: `clamped_attention_windows` (global layers held to
  the window inside the block, restored on exit and on error);
  `overwrite_trial` and `overwrite_gains` (updated, stale, difference; the
  no-keys control is the haystack then the query, and exists only where the
  keyed trial fits); `GATE_KEYS` and `gate_telemetry`.
- `gate_telemetry` differs from the brief: it takes `batch` and pools exact
  statistics over every token (p95 by `np.quantile` over all tokens, not a
  weighted mean of per-batch p95s), and adds `corr_beta_a_head`, the per-head
  correlation averaged over heads. At init beta = sqrt(1 - a^2) head by head,
  so the pooled correlation reads about -0.98 from the head grid alone; the
  per-head one measures the decoupling itself.
- `scripts/m2_s2_analysis.py`: trajectory, decays, context (full and clamped),
  passkey, overwrite (full and clamped), gates, with stage 1's `--run` /
  `--extra` handling and house-style docstring. Changes from the brief: each
  model loads once per mode (the brief loaded it twice for full and clamped);
  every config is checked before any download; `nullcontext()` in place of
  `contextmanager(lambda: (yield))()`; `sys.exit` instead of `assert` for the
  query template; arm means in the gates table.
- Overwrite keys: the two keys of a trial differ in every digit (the brief only
  required them not to be identical). A shared digit would score for the stale
  value even under perfect erasure.
- `tests/test_probes.py`: the brief's tests plus the no-keys control layout and
  batch-invariance of the gate telemetry. `tests/test_m2_s2_analysis.py` as
  given.

## Evidence

- `tests/test_probes.py` + `tests/test_m2_s2_analysis.py`: 16 passed.
- `trajectory` and `decays` on the real tree print G x3 from the reused stage 1
  runs and name the missing V and M runs.
- CPU smoke of context, passkey, overwrite and gates with tiny G/V/M models and
  a character tokenizer: all four run end to end; clamped rows differ from full
  rows for the global layer only.
- The GPU modes against real checkpoints wait for the rehearsals (Task 9).

## Noted, not done (design-level, for review)

- The overwrite and passkey probes score five teacher-forced digits. Once the
  first stale digit is forced, a model holding both writes can complete the
  stale value, so `gain_stale` on digits 2-5 mixes recall with completion. A
  first-digit-only column would separate them.
