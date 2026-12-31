# SDD ledger — plan: docs/superpowers/plans/2026-12-29-m2-stage2.md

- Spec: `docs/superpowers/specs/2026-12-29-m2-stage2-design.md` (reachable, approved 2026-12-29)
- Branch: `m2-s2` (in main checkout `/home/LAIN/dev/Deluge`, per Global Constraints)
- Merge base (`master`): `c4d831e5420984970cb94bea4cfd607f3b73e292`

## Pre-Flight Conflict Scan

### Cross-Task Shared Files & Interfaces

| Task Pair | Producer -> Consumer / Shared Surface | Finding |
|---|---|---|
| Task 1 -> Task 5 | `CfCV3Mixer`, `CfCDeltaMixer`, `MIXER_TYPES` (`deluge/config.py`), `configs/ablations/S2_cfc_{v3,delta}.yaml` -> `CfCV3`, `CfCDelta`, `make_mixer`, `tests/test_model.py` (`ARMS` meta-device param count check) | Clean: field names (`d_inner`, `n_decay_heads`, `d_state`, `conv_kernel`, `delta_aware`, `a_min`, `a_max`, `period_max`), properties (`uses_delta`, `conv_width`, `state_width`, `channels_per_decay_head`), and `params(d_model)` formulas match module parameters + `Block.norm1` (`110,183,748` and `109,783,716`). |
| Task 1 -> Task 7 | `MIXER_TYPES` (`"cfc_v3"`, `"cfc_delta"`), `S2_cfc_v3.yaml` -> `scripts/m2_s2_analysis.py` (`run_config`) & `tests/test_m2_s2_analysis.py` | Clean: `MIXER_TYPES` keys match `ROLES` and `run_config` identity check. |
| Task 2 -> Task 5 | `HeadRMSNorm` (`deluge/model/norm.py`), `write_bias` & `oscillator_frequencies` (`deluge/model/init.py`) -> `ContinuousGatesBase` (`deluge/model/mixers/cfc_v3.py`) and `tests/test_mixers.py` | Clean: signatures, `meta`-device tensor construction, and 1-D `HeadRMSNorm.weight` (undecayed by `ndim < 2`) agree across both tasks. |
| Task 3 -> Task 4 | `rotate_2d` (`deluge/kernels/reference/oscillator_scan.py`) -> `sequential_delta_scan` & `head_delta_scan` | Clean: `rotate_2d` broadcasts `[..., M]` angles against `x.reshape(*x.shape[:-1], M, 2)`, handling both `[B, H, N, C, dk]` with `[B, H, N, C, M]` and `[B, H, P, dk]` with `[B, H, 1, M]`. |
| Task 3 -> Task 5 | `head_oscillator_scan` (`deluge/kernels/oscillator_scan.py`) & `rotate_2d` -> `CfCV3.forward` & `tests/test_mixers.py` (`cfc_v3_by_hand`) | Clean: `(log_a [B,T,H], omega [B,T,H,P/2], bv [B,T,H*P], h0 [B,H*P], SCAN_CHUNK) -> (states [B,T,H*P], h_last [B,H*P])`. |
| Task 4 -> Task 5 | `head_delta_scan` (`deluge/kernels/delta_scan.py`) -> `CfCDelta.forward` | Clean: `(log_a, beta, omega, q, k, v, s0, SCAN_CHUNK) -> (outs [B,T,H*P], s_last [B,H,P,d_state])`. |
| Task 5 -> Task 7 | `CfCV3` / `CfCDelta` (`decay`, `write_gate`, `velocity`, `W_omega.bias`) & `build` -> `gate_telemetry` (`deluge/eval/probes.py`) & `tests/test_probes.py` | Clean: `gate_telemetry` hooks modules with `hasattr(m, "decay")` and checks `hasattr(module, "write_gate")`, returning `None` on v0.2 `CfC` and floats on v0.3 mixers. |
| Task 6 -> Task 7 | `S2_GLOB`, `S2_VEC`, `S2_MAT` (`deluge/eval/m2_s2.py`) & `docs/project-structure.md` -> `scripts/m2_s2_analysis.py` | Clean: `docs/project-structure.md` in Task 6 lists `m2_s2_analysis.py` one commit before Task 7 creates it (no test checks `docs/project-structure.md`); imports in Task 7 match `m2_s2.py` exports. |
| Tasks 6, 9, 10 | `docs/results/m2.md` & `configs/local/runs.yaml` | Clean: Task 6 adds the Stage 2 section and `<!-- m2_verdict:s2 -->` placeholder before merge; Tasks 9–10 are owner-gated operational steps post-merge. |

### Per-Task Internal Consistency

| Task | Self-Consistency Check (Tests vs Code vs Touched Files) |
|---|---|
| Task 1 | Step 1 creates `m2-s2`, already created in SDD Setup (see Ruling 1). Tests in `tests/test_config_invariants.py` match `ConfigError` substrings (`n_decay_heads`, `d_inner`, `even`, `conv_kernel`, `period_max`, `d_state`, `summary_sources`) and exact totals `110,183,748` / `109,783,716`. |
| Task 2 | `tests/test_norm_and_init.py` tests `HeadRMSNorm` independence, `H=1, T=1` rank preservation, `ValueError("last dimension")`, `fp16` overflow safety, `write_bias` Griffin parity, and `oscillator_frequencies` geometric ratios + `n_pairs=1`. Matches implementation verbatim. |
| Task 3 | `tests/test_oscillator_scan.py` tests `rotate_2d`, fwd/bwd parity across ragged lengths and chunks, `log_a = -5` + Nyquist overflow guard, `bf16` autocast `fp32` promotion, and shape/chunk `ValueError`s. Matches `oscillator_scan.py` + reference twin. |
| Task 4 | `tests/test_delta_scan.py` tests fwd/bwd parity, `log_a = -5` fast decay, 128-token `beta = 0.99` repeated collinear keys against `float64` reference, `bf16` autocast `fp32` promotion, and `chunk`/`s0` `ValueError`s. Matches `delta_scan.py` + reference twin. |
| Task 5 | `cfc_v3.py`, `cfc_delta.py`, `mixers/__init__.py`, `block.py` (`flatten(1)`), `model.py` (`"S0"` in `NO_DECAY_SUFFIXES`) agree with `tests/test_mixers.py`, `tests/test_model.py`, and `tests/test_checkpoint.py`, leaving `CfC` and `test_a0_identity.py` untouched. |
| Task 6 | `deluge/eval/m2_s2.py`, `scripts/m2_verdict.py` (`base_label="A0"` default, `"G"` for `s2`), `docs/results/m2.md`, `docs/project-structure.md`, and `tests/test_m2_s2_verdict.py` agree and preserve `tests/test_m2_verdict.py` (`a2` idempotence) and `git diff 9323b7f -- deluge/eval/m2.py` empty. See Ruling 2 on `DESIGN` constant and `kernels/reference/` listing. |
| Task 7 | `deluge/eval/probes.py`, `scripts/m2_s2_analysis.py`, `tests/test_probes.py`, and `tests/test_m2_s2_analysis.py` agree. See Ruling 3 on top-of-file imports. |
| Tasks 8–10 | Task 8 Steps 1–2 run branch checks and whole-branch code review; Task 8 Step 3 (merge & push) and Tasks 9–10 (queue rehearsals/batch, run `deluge-local`, HF upload) are owner-gated external actions (Ruling 4). |

### Pre-Flight Rulings

- Ruling: Branch `m2-s2` was created during SDD Setup (`c4d831e`), so Task 1's implementer must verify `git status -sb` shows `m2-s2` rather than re-running `git checkout -b m2-s2` — SDD Setup requires leaving `master` before dispatching subagents, and re-running `git checkout -b m2-s2` would exit 128 — zero cost if wrong (identical branch tip).
- Ruling: In Task 6, keep `DESIGN = "M2 stage 1 design 6.2, and 5.4 for A0"` defined at module level in `scripts/m2_verdict.py` (referenced by `DESIGNS["a2"]`) and list `oscillator_scan.py` / `delta_scan.py` under both `kernels/` and `kernels/reference/` in `docs/project-structure.md` — preserves backwards-compatible module attributes in `m2_verdict` and satisfies spec §10 ("list the new mixer files, reference/chunked scans") — negligible cost if wrong (one constant + two doc tree lines).
- Ruling: In Task 7, place new standard-library/typing imports (`from contextlib import contextmanager`, `Any, Optional`) at the top of `deluge/eval/probes.py` (and probe imports at the top of `tests/test_probes.py`) rather than mid-file at the append site — avoids PEP 8 `E402` mid-file imports while preserving identical runtime semantics — zero cost if wrong.
- Ruling: Execute Tasks 1–7 and Task 8 Steps 1–2 (final whole-branch review + any single fix wave) autonomously without pausing, then stop at Task 8 Step 3 before merging to `master`, pushing, editing `configs/local/runs.yaml` for live runs, or starting `deluge-local` — mandated by both Plan Global Constraints ("Nothing is merged to `master`, pushed, queued in `configs/local/runs.yaml`, or started on `deluge-local` without the owner's explicit yes") and SDD's four stop conditions — zero cost (prevents unauthorized push/100 GPU-h run).

## Progress
- Task 1: minor (deferred): `tests/test_config_invariants.py:575-584` does not directly assert `uses_delta` on `CfCV3Mixer`/`CfCDeltaMixer` (covered downstream in Task 5 `test_delta_aware_false_pins_delta_to_one`).
- Task 1: minor (deferred): `tests/test_config_invariants.py:599-616` omits extra boundary permutations (`period_max == 2.0`, `channels_per_decay_head == 1`, `a_min`/`a_max` range already covered on shared helpers).
- Task 1: complete (commits c4d831e..0c1d8ec, review clean)
- Task 2: implemented (`0c1d8ec..a08aa46`), diff verified (`review-0c1d8ec..a08aa46.diff`); formal SDD task review deferred to post-Opus check at owner's request so workspace stays idle while owner runs Tasks 3–7 in an external Opus 5.5 session (`opus-handoff.md`).
- Ruling: Owner chose option A (2026-12-30 08:09): session switched to Claude Opus 5.5; all remaining implementers and reviewers dispatch with `Model: "inherit"` (fresh context per subagent, brief-file only) — owner request for code stability — cost if wrong: higher token spend per task. `opus-handoff.md` is unused and stays only as a reference.
- Task 2: minor (deferred): `oscillator_frequencies` does not validate `period_max` (init.py) — already enforced at config level by `_check_v3_common` (`2.0 <= period_max < inf`, Task 1).
- Task 2: minor (deferred, plan-mandated): the "strictly decreasing" test comment has no `ratios < 1` assertion; the `write_bias` test partly reuses the implementation's expression.
- Task 2: minor (deferred): the `init.py` / `norm.py` module docstrings do not list `b_beta`, `theta_m`, `HeadRMSNorm`.
- Task 2: complete (commits 0c1d8ec..a08aa46, review clean)
- Cloud session (2026-12-30/31, Claude Opus 5.5 xhigh, branch `claude/project-thread-51dwy3` from `m2-s2` at `b14957b`): re-checked Tasks 1-2. Task 1 clean (params re-derived by hand). Task 2: the three deferred minors above fixed in `55742f5`.
- Task 3: reviewed and finished (`d4c0334`): docstrings, float64-preserving reference, head-shape and float64 ground-truth tests. See `task-3-report.md`.
- Task 4: complete (`9d45dca`). Deviation: stress-test `log_a` grad tolerance 5e-4 (WY cancellation on collinear keys). See `task-4-report.md`.
- Task 5: complete (`57c9b80`). A0 CPU digest identical to `master`; CUDA fp16 tests open for the owner. See `task-5-report.md`.
- Task 6: complete (`8f466e6`). See `task-6-report.md`.
- Task 7: complete (`6772f1e`). gate_telemetry pools exact stats and adds per-head corr; overwrite keys differ in every digit. See `task-7-report.md`.
- Task 8 steps 1-2: CPU checks green apart from two container-only failures; whole-branch review found nothing Critical/Important. See `task-8-report.md`.
- Open for the owner: `.venv-cuda` suite, A0 identity (CPU and CUDA) against the stored fixtures, fp16 GradScaler tests; then Task 8 step 3 (merge) with this handoff material dropped.
