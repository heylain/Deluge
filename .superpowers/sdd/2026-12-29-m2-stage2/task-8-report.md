# Task 8 Report: steps 1-2 (branch checks and whole-branch review)

On `claude/project-thread-51dwy3` at `6772f1e`. Steps 3 (merge) and later are
the owner's.

## Step 1: checks (CPU only; no GPU in the cloud container)

- `.venv/bin/python -m pytest -q`: 1269 passed, 15 skipped, 2 failed,
  1 deselected. The two failures are the container, not the branch:
  `test_local_cli.py::test_build_runner_hands_off_through_a_child_upload`
  (no `huggingface_hub` installed) and
  `test_local_process.py::test_the_sleep_block_lasts_exactly_as_long_as_the_trainer`
  (no systemd-inhibit / D-Bus).
- `tests/test_a0_identity.py::test_a0_computes_exactly_what_it_did_in_m1` was
  deselected: its stored CPU fixture fails here on `master` too (one gradient
  digest differs; the loss matches), so it is machine-bound. Instead the A0 CPU
  digest was computed on `master` (`c4d831e`) and on this branch: identical.
- `git diff 9323b7f -- deluge/eval/m2.py`: empty.
- `git diff master -- deluge/model/mixers/cfc.py deluge/kernels/head_scan.py
  configs/ablations/A0_scan_only.yaml configs/ablations/A2_global_layer.yaml`:
  empty.
- `git diff --check` clean; pyflakes clean on every changed Python file outside
  `.superpowers/`.
- Not run here: `.venv-cuda` suite, A0 identity on CPU and CUDA against the
  stored fixtures, the fp16 GradScaler tests.

## Step 2: whole-branch review (master..HEAD against the design and plan)

Done inline rather than with a subagent. Checked across tasks: config fields,
params and the mixer modules agree; `final_eval.json` records `cfc_v3` /
`cfc_delta` through `MIXER_TYPES`, which `m2_s2.ROLES` and `run_config` expect;
`MixerState` operations (snapshot, index_select, detach, to) are shape-agnostic,
so the 4-D matrix state needs no change there; `summary_input_dim` never sees
the matrix `state_width` because v0.3 mixers refuse summary sources; every new
parameter is in the right weight-decay group (`HeadRMSNorm.weight` 1-D, `S0`
by suffix, `theta` a buffer); split-sequence continuation is tested for both
new mixers. No Critical or Important issues, so no fix wave.

Minor, left for the owner:

- `docs/results/m2.md`'s H1 still reads "M2 stage 1: chunk summaries (A2)"
  above the new Stage 2 section.
- The design-level notes in the Task 3, 4 and 7 reports.
