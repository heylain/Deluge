# Task 3 Report: Config: `b_g`, the final norm, the attention mixer, the M1 arms

## What was implemented

Completed all three changes reaching the instantiated model per design §4.5 and §8.1:

1. **Gate bias (`b_g`)**: Added to CfCMixer and LRUMixer parameter counts (design D7). Each recurrent mixer now costs `d_inner + di` for W_g and b_g combined, starting the gate near 1.

2. **Final RMSNorm**: Added to ParamCount as `final_norm: int`, costing `d_model` parameters for the final layer norm before unembedding. Both `total` and `active_total` properties now include this term.

3. **Attention mixer**: Implemented AttentionMixer dataclass with no fields, `state_width == 0`, `uses_delta is False`, and registered in MIXER_TYPES. Created `ModelConfig._mixer_layer_params()` helper that costs AttentionMixer as an attention layer (via `_attention_layer_params()`).

4. **M1 arms re-based**: A1 arms (A1_conv_baseline, A1_lru_baseline) now extend A0_scan_only instead of dev.yaml. Created A0_transformer_baseline.yaml as A0's matched transformer with:
   - mixer.type: attention (all 12 layers full attention)
   - window: 4096 (full causal attention)
   - d_ff: 2408 (matching knob to equalize parameters with A0)

5. **Config validation**: Added ConfigError for AttentionMixer with non-empty summary_sources (no W_sk/W_sv projections in C-slot attention).

## TDD Evidence

### RED (Step 2)
Command: `.venv/bin/python -m pytest tests/test_config_invariants.py -q`

Output:
```
ERROR collecting tests/test_config_invariants.py
ImportError while importing test module...
ImportError: cannot import name 'AttentionMixer' from 'deluge.config'
```

Expected: Import error for AttentionMixer (not yet defined). ✓

### GREEN (Step 4)
Command: `.venv/bin/python -m pytest tests/test_config_invariants.py -q`

Output:
```
...................................................................      [100%]
67 passed in 0.08s
```

Command: `.venv/bin/python -m pytest -q`

Output:
```
334 passed, 1 skipped in 1.55s
```

Expected: 67 passed for config_invariants, 334 passed overall. ✓

### Parameter table verification
Command:
```
.venv/bin/python -c "
from deluge.config import load_model_config as load
for n in ('A0_scan_only', 'A1_conv_baseline', 'A1_lru_baseline', 'A0_transformer_baseline'):
    print(n, load(f'configs/ablations/{n}.yaml').params().total)"
```

Output:
```
A0_scan_only 110017644
A1_conv_baseline 110091336
A1_lru_baseline 109945068
A0_transformer_baseline 110070528
```

All match design §4.5 table exactly. ✓

## Files changed

1. `deluge/config.py` — 67 lines (added AttentionMixer, final_norm, _mixer_layer_params, validation, b_g in recurrent mixers)
2. `configs/ablations/A0_scan_only.yaml` — 14 lines (updated comments)
3. `configs/ablations/A0_transformer_baseline.yaml` — 23 lines (new file)
4. `configs/ablations/A1_conv_baseline.yaml` — 31 lines (rebased to A0, d_inner 872)
5. `configs/ablations/A1_lru_baseline.yaml` — 13 lines (rebased to A0)
6. `tests/test_config_invariants.py` — 94 lines (added 7 new tests, replaced 2)

## Commit

Commit SHA: `77a5dce` (full: `77a5dce73c02e23e9b363d11be127a8144b43d28`)

Message: `config: gate bias, final norm, attention mixer; M1 arms matched to A0`

With required trailers:
```
Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_014aUsWk2mR3EEzk211iLJE2
```

## Self-review findings

✓ All code blocks applied cleanly via block.py helper
✓ Tests fail before implementation (ImportError for AttentionMixer)
✓ Tests pass after implementation (67 config tests, 334 full suite)
✓ Parameter counts match design table exactly (0 drift)
✓ Commit message matches brief exactly with both trailer lines
✓ Only specified files staged and committed (no extraneous changes)
✓ No test output warnings or issues
✓ Branch remains on `m1`, no worktree created
✓ All global constraints observed (no torch boundary violations, no hyperparameters in Python beyond existing constants)

## Notes

- A0_transformer_baseline.yaml is A0's matched transformer per M1 design D3, with full causal attention (window: 4096) in all 12 layers and d_ff: 2408 to match A0's 110.02M parameters
- All M1 arms are now within 0.07% of A0 (previously A1 arms were compared to dev.yaml which is 113.0M)
- AttentionMixer has no mixer-specific parameters; costing is handled by ModelConfig._mixer_layer_params() and _mtp_params()
- The gate bias b_g (1 parameter per channel) stabilizes both CfC and LRU initalization (design D7)
- Final norm parameter count is d_model (768), included in both total and active_total per spec

No concerns or blockers.
