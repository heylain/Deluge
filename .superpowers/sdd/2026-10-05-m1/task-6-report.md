# Task 6 Report: Init and the CfC, LRU and gated-conv mixers

## Summary

Implemented Task 6 of the M1 plan: the model initialisation helpers (`deluge/model/init.py`) and the three non-attention token mixers (CfC, LRU, gated conv) that form the A0/A1 model arms. Each mixer is tested against a token-by-token reference implementation and verified to maintain exact state continuity across split sequences.

## TDD Evidence

### RED (Failing tests before implementation)
```
Command: .venv/bin/python -m pytest tests/test_mixers.py -q

Output:
==================================== ERRORS ====================================
____________________ ERROR collecting tests/test_mixers.py _____________________
ImportError while importing test module '/home/LAIN/dev/Deluge/tests/test_mixers.py'.
Hint: make sure your test modules/packages have valid Python names.
Traceback:
/usr/lib/python3.14/importlib/__init__.py:88: in import_module
    return _bootstrap._gcd_import(name[level=0], level=0)
tests/test_mixers.py:15: in <module>
    from deluge.model.init import GATE_BIAS, decay_rates
E   ModuleNotFoundError: No module named 'deluge.model.init'
=========================== short test summary info ============================
ERROR tests/test_mixers.py
!!!!!!!!!!!!!!!!!!!! Interrupted: 1 error during collection !!!!!!!!!!!!!!!!!!!!
1 error in 0.53s
```

**Why expected**: The test imports the mixer classes and init helpers that do not yet exist.

### GREEN (Passing tests after implementation)
```
Command: .venv/bin/python -m pytest tests/test_mixers.py -q

Output:
..........................                                               [100%]
26 passed in 0.79s
```

### Full suite count
```
Command: .venv/bin/python -m pytest -q

Output:
........................................................................ [ 18%]
........................................................................ [ 37%]
........................................................................ [ 56%]
........................................................................ [ 75%]
......................s................................................. [ 94%]
...................                                                      [100%]
378 passed, 1 skipped in 1.62s
```

Expected count: 378 passed, 1 skipped ✓

## Files Changed

### Created
1. `deluge/model/init.py` (68 lines) - initialisation helpers
   - Constants: `STD = 0.02`, `GATE_BIAS = 1.278`
   - Functions: `output_std(n_blocks)`, `decay_rates(a_min, a_max, n_heads)`, `decay_bias(...)`, `normal_(linear, std)`, `identity_conv_(weight)`

2. `deluge/model/mixers/base.py` (40 lines) - mixer interface
   - `causal_depthwise_conv()` - depthwise causal convolution with buffer management
   - `no_gap()` - helper for MixerState.gap

3. `deluge/model/mixers/cfc.py` (88 lines) - CfC mixer
   - CfC class with v, lambda, scan and gated readout
   - `gated_scan_readout()` - shared readout used by both CfC and LRU
   - `SCAN_CHUNK = 64` constant

4. `deluge/model/mixers/lru.py` (55 lines) - LRU baseline mixer
   - LRU class: CfC without conv and without delta support

5. `deluge/model/mixers/gated_conv.py` (46 lines) - gated conv baseline mixer
   - GatedConv class: double-gated short conv, no recurrent state

6. `tests/test_mixers.py` (174 lines) - comprehensive test suite
   - State continuity tests (split sequence, learned h0, delta=1)
   - Equation verification tests against hand-written token-by-token versions
   - Init verification tests (decay grid, gate init, conv identity init)

### Modified
- `deluge/model/mixers/__init__.py` - added exports for CfC, LRU, GatedConv

## Commit

**SHA**: `ee6e2b9`  
**Subject**: `model: CfC, LRU and gated-conv mixers, with the M1 init`

```
model: CfC, LRU and gated-conv mixers, with the M1 init

Each mixer is held to a token-by-token version of its equations and
continues a split sequence exactly. The init is design 4.4: the
geometric lambda grid, W_f = W_g = 0 with b_g = 1.278, identity convs on
the current-token tap, zero h0 and buffers.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_014aUsWk2mR3EEzk211iLJE2
```

## Self-Review

### Code Quality
- All code blocks applied cleanly from the brief with no hand-merging required
- Parameter initialisation follows design 4.4 exactly
- Comments explain non-obvious logic (e.g., centre tap read causally, b_g at step 0)
- Module docstrings explain the why and reference the spec

### Test Coverage
- 26 new tests, all passing
- Tests verify:
  - State continuity across sequence splits at various positions (1, 37, 64, 99 tokens)
  - Learned initial state (h0 and conv buffers broadcast over batch)
  - Delta=1 is the default
  - LRU and gated conv reject delta as specified
  - Decay grid is geometric (memory 999...9 tokens)
  - Gate initialisation to SiLU(1.278) = 0.9995
  - Conv identity initialisation (1 on last tap, 0 elsewhere)
  - Conv buffer carries last k-1 inputs

### Interfaces
- All imports resolved from existing code:
  - `head_chunked_scan` from Task 2 kernels
  - `CfCMixer`, `LRUMixer`, `GatedConvMixer` from config (Task 3)
  - `input_scale`, `RMSNorm`, `MixerState` from existing modules
- All exports added to `__init__.py`

### Output Pristine
- No warnings or errors in test output
- Commit message formatted correctly with attribution lines

## No Concerns

All requirements met. The implementation matches the brief exactly, all tests pass with expected counts, and the code follows project style and constraints.

---

## Fix round 1

Finding: the CfC and the LRU duplicated their six shared parameters, their init and `decay` (task-6-findings-r1.md, with the controller's ruling). Fixed in **44fb953** `model: the CfC and the LRU share one definition of decay, gate and readout` (FIX_BASE ee6e2b9, tree clean when I started; baseline re-run first: 26 passed, 378 passed / 1 skipped).

### What changed

- `deluge/model/mixers/cfc.py`: new `GatedScanBase(nn.Module)`, beside `gated_scan_readout`. It owns `W_v`, `W_f` (bias is b_f), `W_g` (bias is b_g), `W_out`, `h0`, `norm_h`, their M1 init (`reset_parameters`), `decay`, `n_decay_heads`, `cfg` and `out_std`. Its docstring says why it exists (the A1 contrast: CfC minus LRU is the conv's worth only if both arms start from the same decay, gate and readout). The linears are built in the old order (W_v, W_f, W_g, W_out), with a comment saying the order is what a seed reproduces. `CfC(GatedScanBase)` adds `conv` and `conv_buf0` and their init (its `reset_parameters` calls `super()` first); its `forward` is unchanged. Module docstring: one paragraph pointing at the shared pieces.
- `deluge/model/mixers/lru.py`: `LRU(GatedScanBase)` keeps `LRU(d_model, cfg: LRUMixer, out_std=STD)` (the constructor calls `super().__init__` then `self.reset_parameters()`) and its `forward` (unchanged, `ValueError` on a delta included). Its copies are gone, and so are the imports only they needed (`torch`, `nn`, `GATE_BIAS`, `decay_bias`, `normal_`, `RMSNorm`); the docstring says where its parameters come from.
- `tests/test_mixers.py`: `test_both_arms_start_with_w_f_w_g_and_h0_at_zero[cfc]` and `[lru]` (W_f.weight, W_g.weight and h0 are exactly zero on both arms; failure message names the arm and tensor).
- Untouched, as ruled: `mixers/__init__.py`, `base.py`, `gated_conv.py`, `init.py` (`git diff ee6e2b9 HEAD` on them is empty). `gated_scan_readout` stays a module-level function with its signature, since the brief's Produces list names it; `SCAN_CHUNK` is still defined once and passed as the chunk. Neither class subclasses the other. Task 7's `__init__.py` diff still applies (`git apply --check` of the brief's block: clean).
- Choices: the base is `GatedScanBase`, not `*Mixer` (those names are the config dataclasses). It has no `out_std` default of its own (the public classes keep theirs). Subclass constructors end with `self.reset_parameters()` because the base cannot call CfC's override before `conv` exists; Attention, SwiGLU and GatedConv already end that way.
- One visible difference, same keys and values: `CfC().state_dict()` key order goes from `conv, h0, conv_buf0, W_v...` to `h0, conv, conv_buf0, W_v...` (own parameters come first, in registration order, and the base now registers `h0`). `load_state_dict` is by key and `no_weight_decay()` matches by suffix. What does read parameter order is `trainer.py:105-106` (the optimizer's two groups come from `model.parameters()`, so its per-index state follows the order) and `clip_grad_norm_` (`:153`, which sums the per-tensor norms in that order, so rounding only). Both are consistent within one code version, and no checkpoint exists from before this change (the Model is Task 8).

### Behaviour-equality check

Script: `/tmp/claude-1000/-home-LAIN-dev-Deluge/04d24ee4-d7cc-4c33-bfa9-24b712e42790/scratchpad/m1_task6_fix1_equality.py` (scratch, not in the repo; CPU, one thread, torch 2.14.0+cpu). Same file before and after.

Compared, for a CfC and an LRU, at the tests' tiny shape (d 16, d_inner 24, 3 heads) and dev's shape (d 768, d_inner 1152, 12 heads), each as built, built with `out_std = 0.02/sqrt(48)`, and with every parameter moved off its init (the perturbation is keyed by parameter name, so registration order cannot change it): the state_dict (every key, `torch.equal`, dtype, shape); the global RNG state right after construction (the same draws); the forward on a fixed 150-token input (crosses the 64-token chunk twice): `y`, `h`, `conv_buf`, `gap`; the gradient of a loss on `y` and `h` for every parameter; `decay(x)`; a split run (tokens [:70], then [70:] from the carried state, both outputs and both states); the CfC with a non-uniform Delta; the LRU's `ValueError` text; a CPU bf16 autocast forward; class, `n_decay_heads`, `out_std`, `cfg` identity, `hasattr` of `decay`/`conv`/`conv_buf0`, `isinstance(cfc, LRU)` and `isinstance(lru, CfC)`, parameter names, shapes, dtypes, `requires_grad`, buffers and counts; and the parameter table and count of each module built on the meta device (Task 8's count test builds there).

Before the edit (HEAD ee6e2b9, clean tree):

    $ .venv/bin/python m1_task6_fix1_equality.py save before.pt
    saved 16 cases, 432 tensors, to .../scratchpad/before.pt

Control, same unchanged code, new process: `TOTAL: 16 cases, 1118 values compared, 0 differences` (the script is deterministic).

After the edit (the committed tree; the output was identical before the commit):

    $ .venv/bin/python m1_task6_fix1_equality.py compare before.pt
    OK   cfc/dev/init            90 values (42 tensors) compared; state_dict key ORDER differs (same keys)
    OK   cfc/dev/init_out_std    90 values (42 tensors) compared; state_dict key ORDER differs (same keys)
    OK   cfc/dev/meta            38 values (0 tensors) compared
    OK   cfc/dev/perturbed       90 values (42 tensors) compared; state_dict key ORDER differs (same keys)
    OK   cfc/tiny/init           90 values (42 tensors) compared; state_dict key ORDER differs (same keys)
    OK   cfc/tiny/init_out_std   90 values (42 tensors) compared; state_dict key ORDER differs (same keys)
    OK   cfc/tiny/meta           38 values (0 tensors) compared
    OK   cfc/tiny/perturbed      90 values (42 tensors) compared; state_dict key ORDER differs (same keys)
    OK   lru/dev/init            74 values (30 tensors) compared; state_dict key order identical
    OK   lru/dev/init_out_std    74 values (30 tensors) compared; state_dict key order identical
    OK   lru/dev/meta            29 values (0 tensors) compared
    OK   lru/dev/perturbed       74 values (30 tensors) compared; state_dict key order identical
    OK   lru/tiny/init           74 values (30 tensors) compared; state_dict key order identical
    OK   lru/tiny/init_out_std   74 values (30 tensors) compared; state_dict key order identical
    OK   lru/tiny/meta           29 values (0 tensors) compared
    OK   lru/tiny/perturbed      74 values (30 tensors) compared; state_dict key order identical
    TOTAL: 16 cases, 1118 values compared, 0 differences

The baseline is not vacuous (outputs and gradients are nonzero, including W_f.weight and h0; nothing is NaN, which the script asserts), and the script is not blind: under mutation M1 below it reports 102 differences, all in the six LRU cases, none in the CfC cases.

### Mutation check of the new test

Each mutation was applied to the refactored code, the tests run, and the file restored from a scratchpad copy taken first (my change was uncommitted, so no `git checkout`). Because the shared definition makes a one-arm drift awkward, M1, M2 and M5 add a temporary `reset_parameters` override to one class; M3 and M4 edit the shared base.

| # | Change | New test | The 26 tests that existed |
|---|---|---|---|
| M1 | LRU only: `self.h0.data.fill_(0.5)` after `super().reset_parameters()` | `[lru]` fails: `AssertionError: lru.h0 is not zero`; `[cfc]` passes | all 26 pass (the gap) |
| M2 | LRU only: `self.W_f.weight.data.fill_(0.01)` | `[lru]` fails: `AssertionError: lru.W_f.weight is not zero` | all 26 pass (the gap) |
| M3 | base: `self.W_g.weight.zero_()` becomes `.fill_(0.01)` | both fail: `cfc.W_g.weight is not zero`, `lru.W_g.weight is not zero` | the two `test_the_gate_starts_at_silu_of_its_bias` fail too |
| M4 | base: `self.h0.zero_()` becomes `.fill_(0.5)` | both fail: `cfc.h0 is not zero`, `lru.h0 is not zero` | all 26 pass (the gap) |
| M5 | CfC only: `self.h0.data.fill_(0.5)` in `CfC.reset_parameters` | `[cfc]` fails: `AssertionError: cfc.h0 is not zero`; `[lru]` passes | all 26 pass (the gap) |

M1's failing output (`.venv/bin/python -m pytest tests/test_mixers.py -q -k zero`, trimmed):

    .F                                                                       [100%]
    ____________ test_both_arms_start_with_w_f_w_g_and_h0_at_zero[lru] _____________
    >           assert torch.equal(tensor, torch.zeros_like(tensor)), f"{kind}.{name} is not zero"
    E           AssertionError: lru.h0 is not zero
    tests/test_mixers.py:167: AssertionError
    FAILED tests/test_mixers.py::test_both_arms_start_with_w_f_w_g_and_h0_at_zero[lru]
    1 failed, 1 passed, 26 deselected in 0.52s

Whole file under M1: `1 failed, 27 passed`. Under M2, M4, M5 with the new test deselected: `26 passed, 2 deselected`.

Restore: after each mutation the file was copied back from the scratchpad copy and `cmp` reported it byte-identical; after all five, sha256 of `cfc.py`, `lru.py` and `tests/test_mixers.py` equal the hashes taken before the first mutation (`sha-before-mutation.txt` and `sha-after-restore.txt` in the scratchpad: `diff` empty), and `grep -rn MUTATION deluge tests` finds nothing.

### Covering tests and the full suite (committed tree)

    $ .venv/bin/python -m pytest tests/test_mixers.py -q
    ............................                                             [100%]
    28 passed in 0.75s

    $ .venv/bin/python -m pytest -q
    ........................................................................ [ 18%]
    ........................................................................ [ 37%]
    ........................................................................ [ 56%]
    ........................................................................ [ 75%]
    ........................s............................................... [ 94%]
    .....................                                                    [100%]
    380 passed, 1 skipped in 1.54s

The full suite is **380 passed, 1 skipped**: 378 plus the two instances (cfc, lru) of the one new test. Output is pristine (no warnings). Later tasks' Expected counts are each 2 higher than their briefs say.

### Commit

`44fb953` `model: the CfC and the LRU share one definition of decay, gate and readout`. Staged by path: `deluge/model/mixers/cfc.py`, `deluge/model/mixers/lru.py`, `tests/test_mixers.py` (3 files, +58 -40). The two trailer lines are byte-identical to implementer-common.md (checked with `diff`).

### Self-review

Read `git show HEAD`: only the three files, nothing the Minor findings cover (defaults, ValueError texts, Delta, grid tolerance, conv-buffer and std pins, the 0.07 comment and base.py's k = 1 slice are as they were). No unused imports (an AST check; the venv has no linter), ASCII only, longest added line 90 characters. No concerns.
