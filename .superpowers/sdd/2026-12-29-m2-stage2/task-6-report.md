# Task 6 Report: stage 2 verdict rule and results markers

Commit `8f466e6` on `claude/project-thread-51dwy3`.

## Implementation

- `deluge/eval/m2_s2.py`: S2_GLOB / S2_VEC / S2_MAT, ROLES on
  (mixer, total_tokens, seed, summary_sources, global_layers), `s2_verdict`
  and `render_s2` as the brief gives them, with fuller docstrings.
- `scripts/m2_verdict.py`: a `Verdict` NamedTuple and a `VERDICTS` table for
  `a2` and `s2`; `DESIGN` kept at module level (Ruling 2); `DESIGN_S2`;
  `platform_check(..., base_label="A0")`, so `a2` output is character-identical
  and `s2` reports against G.
- `docs/results/m2.md`: the Stage 2 section with the
  `<!-- m2_verdict:s2 -->Not run yet.<!-- /m2_verdict:s2 -->` block.
- `docs/project-structure.md`: the new mixers, kernels (both `kernels/` and
  `kernels/reference/`), `m2_s2.py`, `m2_s2_analysis.py`, norm/init notes.
- `tests/test_m2_s2_verdict.py`: the brief's tests plus three seeds per arm,
  monotonicity in d_V, the no-verdict render, the real G exports read as G,
  platform refusal and `--accept-platform`, and wrong-arm refusal. The m2.py
  freeze test checks that `9323b7f` exists and fails with a clear message in a
  shallow clone instead of a git error.

## Evidence

- `tests/test_m2_s2_verdict.py` + `tests/test_m2_verdict.py`: 90 passed.
- `scripts/m2_verdict.py s2` on the real tree refuses cleanly, naming the V and
  M runs not exported yet.
- `git diff 9323b7f -- deluge/eval/m2.py`: empty.
