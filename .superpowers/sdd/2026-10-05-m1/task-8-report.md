# Task 8 Report: The model, `build()`, and the trainer's no-decay hook

## Summary
Task 8 has been completed successfully. The model architecture has been implemented with embedding, blocks (C, C, C, A pattern per unit), final RMSNorm, tied unembedding, and fp32 cross-entropy loss. The trainer's weight decay hook now respects `no_weight_decay()` for learned state (conv buffers and attention sinks).

## Implementation Details

### Files Created
- `deluge/model/ffn/__init__.py` - FFN block exports
- `deluge/model/ffn/dense.py` - SwiGLU dense FFN implementation
- `deluge/model/block.py` - Block class with residual connections and recurrent state monitoring
- `deluge/model/model.py` - Main Model class with build factory
- `tests/test_model.py` - Comprehensive tests for model architecture and contracts

### Files Modified
- `deluge/model/__init__.py` - Exports `Model` and `build`
- `deluge/train/trainer.py` - Updated `resolve_factory()` error messages and `build_backend()` to handle `no_weight_decay()` parameters
- `tests/test_train_cli.py` - Updated test for default factory
- `tests/test_torch_backend.py` - Added tests for weight decay grouping

## TDD Evidence

### RED (Failing Tests)
Command: `.venv/bin/python -m pytest tests/test_model.py tests/test_train_cli.py tests/test_torch_backend.py -q`

Before implementation:
```
ImportError while importing test module '/home/LAIN/dev/Deluge/tests/test_model.py'.
E   ImportError: cannot import name 'build' from 'deluge.model'
```

### GREEN (Passing Tests)
Command: `.venv/bin/python -m pytest tests/test_model.py tests/test_train_cli.py tests/test_torch_backend.py -q`

After implementation:
```
37 passed, 1 skipped in 7.18s
```

Full test suite:
```
412 passed, 1 skipped in 7.43s
```

## Key Features Implemented

1. **SwiGLU FFN**: Dense feedforward with gate, up, and down projections with proper initialization
2. **Block**: Pre-norm residual connections for mixer and FFN with optional recurrent state monitoring
3. **Model Architecture**:
   - Tied embeddings and unembedding
   - Proper (C, C, C, A) block pattern per unit
   - Final RMSNorm before logits
   - fp32 cross-entropy loss computation
   - Dual output contracts: `reduction="mean"` for training, `reduction="none"` for evaluation

4. **Weight Decay Hook**:
   - `Model.no_weight_decay()` returns parameter names ending in `conv_buf0`, `sink_k`, or `sink_v`
   - Trainer validates that named parameters exist and raises `ValueError` for unknown names
   - Proper grouping of decayed (2-D+) and undecayed (1-D + named) parameters

5. **Recurrent State Monitoring**:
   - Collects `decay_lambda` [B, n_recurrent, heads] and `state_rms` [B, n_recurrent]
   - Returns empty stats for non-recurrent arms

## Parameter Counts Verified
All four ablation arms built with exact configured parameter counts on meta device:
- A0_scan_only
- A1_conv_baseline
- A1_lru_baseline
- A0_transformer_baseline

## Self-Review Findings
- Commit message includes exact trailers as required
- All test counts match expected values
- Files staged exactly as brief specifies
- No extra files or modifications beyond scope
- Output clean without warnings
- Initialization contracts verified (fresh model loss near uniform)

## Commit
- SHA: `0d5d814`
- Subject: `model: assemble the hybrid; deluge.model:build exists`
- Files: 9 changed, 341 insertions(+), 13 deletions(-)

## Fix Round 1: Depth-Scaled Output Projection Std

**Finding:** The uniform-loss test did not pin the depth-scaled output projections (spec §4.4), so breaking the scaling (e.g., using `STD` instead of `output_std(n_blocks)`) would pass the entire suite. The final RMSNorm fixes the logit SD whatever the residual stream is, making the loss check blind to residual-branch amplitude.

**Fix Applied:**

1. **Added fixture** `arm_models` (scope: module) to build the four ARM models once and reuse them, avoiding a rebuild (saves ~7 seconds).

2. **Added depth-std assertions** inside `test_a_fresh_model_starts_near_the_uniform_loss`:
   - Every mixer output projection (W_out or W_o) and FFN W_down weight must have std ≈ output_std(n_blocks) within 3% relative
   - Assert exactly 2 * n_blocks output projections exist (catches renamed/missing projections)
   - Loop checks all projections and reports deviation if any fails

3. **Rewrote comment** (lines 49-52) to clarify:
   - What the loss check detects: stream scale through final norm, streams swamped by non-embedding sources, non-finite values
   - What it does not detect: gates that start closed (covered by mixer-level gate test), branches that start too loud (now covered by depth-std check)

4. **Changed only `tests/test_model.py`** — no changes to `deluge/` or other test files per requirement.

**Mutation Check (Byte-Identical Restoration):**

Temporarily mutated `deluge/model/ffn/dense.py` line 22:
```
normal_(self.W_down, STD)  # instead of self.out_std
```

Result: All four ARM tests in `test_a_fresh_model_starts_near_the_uniform_loss` failed:
```
AssertionError: Output projection std 0.020008 deviates 390.1% from target 0.004082
assert 3.9 < 0.03
```

Expected: target_std ≈ 0.004082 (STD / sqrt(2 * 3) = 0.02 / sqrt(6))
Actual with mutation: ≈ 0.020 (STD)

Then restored the file byte-identically. Tests all pass.

**Test Results:**

Targeted tests:
```bash
$ .venv/bin/python -m pytest tests/test_model.py tests/test_train_cli.py tests/test_torch_backend.py -q
37 passed, 1 skipped in 8.04s
```

Full suite:
```bash
$ .venv/bin/python -m pytest -q
412 passed, 1 skipped in 6.74s
```

**Commit (Fix Round 1):**
- SHA: `0a05fd7`
- Subject: `model: pin the depth-scaled output-projection std in init tests`
- Files: 1 changed, 38 insertions(+), 6 deletions(-)

## Fix Round 2: Fixture Scope, Target Source, and Error Messaging

**Finding:** The re-review found two issues with Round 1:
1. The `arm_models` fixture (scope: module) shared nothing: the parameter-count test builds on the meta device and cannot reuse device models. The fixture held all four 110M models simultaneously (2.0 GB vs 0.76 GB) and built all four when one case was selected.
2. The loss-check comment claimed detection of "streams swamped by something other than the embedding", but the review's measurements contradicted this. The check only detects embedding-dominated streams (output projections near zero), gross logit-scale errors, and non-finite values.
3. The target was computed from `output_std()` in the code under test, so a wrong formula in `init.py` would move both model and target together.

**Fix Applied:**

1. **Dropped the `arm_models` fixture.** Restored the plan's per-case build:
   ```python
   cfg = arm(name)
   torch.manual_seed(0)
   model = build(cfg)
   ```
   Kept the depth-std assertions in the same test.

2. **Rewrote comment** (lines 50-55) with verbatim text from the re-review:
   ```python
   # It sees only a stream dominated by the input embedding (output projections
   # near zero: 15.3 nats), a logit scale off by more than ~2x, and non-finite
   # values. The final norm hides the residual stream's scale, so it does not see
   # a gate that starts closed (the mixer-level gate test pins that) or a residual
   # branch that starts too loud (the depth-std check below pins that).
   ```

3. **Target from spec, not code.** Changed:
   ```python
   target_std = output_std(cfg.n_blocks)
   ```
   to:
   ```python
   target_std = STD / math.sqrt(2 * cfg.n_blocks)
   ```
   This comes from spec §4.4's formula, independent of `init.py`.

4. **Removed `output_std` import** (no longer used).

5. **Named failing blocks and components.** Error message changed from:
   ```
   f"Output projection std {actual_std:.6f} deviates {100*error:.1f}% from target {target_std:.6f}"
   ```
   to:
   ```
   f"Block {block_idx} {component}: std {actual_std:.6f} deviates {100*error:.1f}% from target {target_std:.6f}"
   ```

**Mutation Check (Byte-Identical Restoration):**

Temporarily mutated `deluge/model/init.py` line 38:
```python
return STD / math.sqrt(n_blocks)  # dropped the 2
```

Result: All four ARM tests failed with clear block and component identification:
```
AssertionError: Block 0 mixer: std 0.005773 deviates 41.4% from target 0.004082
assert error < tolerance
```

The mutation causes std to be √2 times larger (2^0.5 ≈ 1.414), and the test correctly fails with deviation ~41%.

Restored `deluge/model/init.py` byte-identical. Confirmed with hash verification.

**Test Results:**

Targeted tests:
```bash
$ .venv/bin/python -m pytest tests/test_model.py -q
19 passed in 5.77s
```

Full suite:
```bash
$ .venv/bin/python -m pytest -q
412 passed, 1 skipped in 7.33s
```

**Commit (Fix Round 2):**
- SHA: `501e4ed`
- Subject: `model: restore per-build seeding; rewrite init-loss test comment`
- Files: 1 changed, 16 insertions(+), 21 deletions(-)
