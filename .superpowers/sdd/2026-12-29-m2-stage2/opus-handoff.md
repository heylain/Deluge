# Opus 5.5 Implementer Handoff — Deluge M2 Stage 2 (Tasks 3–7)

You are the dedicated **Opus 5.5 Implementer** for **Deluge M2 Stage 2 (v0.3 Recurrent Core)** in `/home/LAIN/dev/Deluge`. An external controller session prepared the approved spec, implementation plan, branch `m2-s2`, and Tasks 1–2, and will perform independent spec-compliance and code-quality review once you finish Tasks 3–7.

## 1. Current Checkout & State

- **Directory:** `/home/LAIN/dev/Deluge` (work directly on branch `m2-s2` in this checkout — do **not** create a git worktree because `.venv` and `.venv-cuda` editable installs point at `/home/LAIN/dev/Deluge`).
- **Branch:** `m2-s2` (branched from `master` at `c4d831e5420984970cb94bea4cfd607f3b73e292`).
- **Already completed & committed on `m2-s2` (do not redo):**
  - **Task 1 (`0c1d8ec`):** `CfCV3Mixer` & `CfCDeltaMixer` config schema in `deluge/config.py`, `configs/ablations/S2_cfc_v3.yaml` (`110,183,748` params), `configs/ablations/S2_cfc_delta.yaml` (`109,783,716` params), and `tests/test_config_invariants.py`.
  - **Task 2 (`a08aa46`):** `HeadRMSNorm` in `deluge/model/norm.py`, `write_bias` and `oscillator_frequencies` in `deluge/model/init.py`, and `tests/test_norm_and_init.py`.

Verify with `git log --oneline -n 4` and `git status -sb` before starting Task 3.

## 2. Authoritative References

- **Binding Design Spec:** `/home/LAIN/dev/Deluge/docs/superpowers/specs/2026-12-29-m2-stage2-design.md`
- **Full Plan:** `/home/LAIN/dev/Deluge/docs/superpowers/plans/2026-12-29-m2-stage2.md`
- **Extracted Per-Task Briefs (read each task's brief verbatim before implementing that task):**
  - Task 3: `/home/LAIN/dev/Deluge/.superpowers/sdd/2026-12-29-m2-stage2/task-3-brief.md`
  - Task 4: `/home/LAIN/dev/Deluge/.superpowers/sdd/2026-12-29-m2-stage2/task-4-brief.md`
  - Task 5: `/home/LAIN/dev/Deluge/.superpowers/sdd/2026-12-29-m2-stage2/task-5-brief.md`
  - Task 6: `/home/LAIN/dev/Deluge/.superpowers/sdd/2026-12-29-m2-stage2/task-6-brief.md`
  - Task 7: `/home/LAIN/dev/Deluge/.superpowers/sdd/2026-12-29-m2-stage2/task-7-brief.md`

## 3. Global Constraints & Pre-Flight Rulings

1. **Frozen / Untouched Artifacts:**
   - `git diff 9323b7f -- deluge/eval/m2.py` MUST remain completely empty at every commit.
   - Do **not** modify `deluge/model/mixers/cfc.py`, `deluge/kernels/head_scan.py`, `configs/ablations/A0_scan_only.yaml`, or `configs/ablations/A2_global_layer.yaml`.
   - `tests/test_a0_identity.py` must pass bit-for-bit on both `.venv` (CPU) and `.venv-cuda` (CUDA).
2. **Numerics:** Pure PyTorch only (no Triton, no `torch.compile`, no `complex64`, no FlexAttention). Scans, L2 key/query normalisation (`eps=1e-6`), `solve_triangular`, and `HeadRMSNorm` run in `fp32` (`torch.autocast(..., enabled=False)` inside the chunked scans); linear projections run under training autocast.
3. **Pre-Flight Ruling for Task 6 (`scripts/m2_verdict.py` & `docs/project-structure.md`):**
   - Keep `DESIGN = "M2 stage 1 design 6.2, and 5.4 for A0"` defined at module level in `scripts/m2_verdict.py` (referenced by `DESIGNS["a2"]`) so module-level compatibility is preserved, and ensure `scripts/m2_verdict.py a2` stays character-for-character identical (`tests/test_m2_verdict.py`).
   - In `docs/project-structure.md`, list `oscillator_scan.py` and `delta_scan.py` under both `kernels/` and `kernels/reference/`, along with `cfc_v3.py` & `cfc_delta.py` under `mixers/`, `m2_s2.py` under `eval/`, and `m2_s2_analysis.py` under `scripts/`.
4. **Pre-Flight Ruling for Task 7 (`deluge/eval/probes.py` & `tests/test_probes.py`):**
   - Place standard-library/typing imports (`from contextlib import contextmanager`, `Any, Optional`) at the top of `deluge/eval/probes.py` (and the new `deluge.eval.probes` imports at the top of `tests/test_probes.py`) rather than mid-file at the append site.

## 4. Execution Procedure (Tasks 3 -> 4 -> 5 -> 6 -> 7)

Execute **Tasks 3, 4, 5, 6, and 7** sequentially without stopping between tasks:

1. Read `task-<N>-brief.md` first.
2. **TDD RED:** Write the task's tests first and run focused pytest (`.venv/bin/python -m pytest -q <test_file>`) to verify the expected failure before writing implementation code.
3. **Implement:** Write the exact modules/changes specified in `task-<N>-brief.md`.
4. **TDD GREEN:** Run focused pytest in both `.venv/bin/python -m pytest -q <test_files> tests/test_a0_identity.py` and `.venv-cuda/bin/python -m pytest -q <test_files> tests/test_a0_identity.py`.
   - *Sandbox note:* Standard sandbox allows full workspace + CUDA GPU access, so focused pytest runs fast in sandbox (`BypassSandbox: false`). Three unrelated runner process tests (`tests/test_local_process.py` and `tests/test_local_upload.py`) invoke `systemd-inhibit` and require `BypassSandbox: true` when running the full unfiltered `.venv/bin/python -m pytest -q` and `.venv-cuda/bin/python -m pytest -q` suites. Run the full unfiltered CPU and CUDA suites at least once after Task 5 and after Task 7 (or at every task if fast).
5. **Commit (1 commit per task on `m2-s2`):**
   - Run `git add <files>` and `git commit -m "<subject from brief>"` as **separate** commands (do not chain with `&&`, so prefix-matching works cleanly if `BypassSandbox: true` is needed for `.git/index.lock`).
6. **Report file:** After each task commit, write `/home/LAIN/dev/Deluge/.superpowers/sdd/2026-12-29-m2-stage2/task-<N>-report.md` recording:
   - Commit SHA + subject
   - Files changed
   - RED and GREEN test commands + outputs
   - Self-review notes / any concerns

## 5. Hard Stop Boundary (Stop After Task 7!)

- **STOP as soon as Task 7 is committed, tested on both `.venv` and `.venv-cuda`, smoked on `trajectory` and `decays`, and `task-7-report.md` is written.**
- Do **NOT** merge `m2-s2` into `master`.
- Do **NOT** run `git push`.
- Do **NOT** modify `configs/local/runs.yaml` or start `deluge-local`.
- Do **NOT** delete `/home/LAIN/dev/Deluge/.superpowers/sdd/2026-12-29-m2-stage2/`.
