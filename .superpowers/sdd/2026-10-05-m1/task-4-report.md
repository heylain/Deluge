# Task 4 Report: Train budgets: 4096 tokens, eval cadence, three seeds, rehearsal

## What was implemented

Task 4 adds the in-run evaluation cadence configuration to the training system and updates the training sequences from 1024 to 4096 tokens. The implementation includes:

1. **TrainConfig field**: Added `eval_every_tokens: Optional[int]` to the `TrainConfig` dataclass
2. **TrainConfig property**: Added `eval_every_steps` property that derives the step cadence from tokens, or returns None if no in-run evals
3. **Config updates**:
   - `base.yaml`: Changed `seq_len` to 4096 and `micro_batch` to 4; set `eval_every_tokens: null`
   - `screen.yaml`: Set `eval_every_tokens: 50_000_000` (190 steps, every second checkpoint)
   - `dev.yaml`: Set `eval_every_tokens: 100_000_000` (381 steps, on every checkpoint)
4. **New budget configs**:
   - `screen_seed2.yaml`: Screen budget with seed 4321
   - `dev_seed2.yaml`: Dev budget with seed 4321
   - `dev_seed3.yaml`: Dev budget with seed 7777
   - `rehearse.yaml`: Batch 0 config with 80 steps, checkpoint every 20 steps, eval every 40 steps

## TDD Evidence

### RED (Tests failing before implementation)

Command:
```
.venv/bin/python -m pytest tests/test_train_config.py tests/test_torch_backend.py tests/test_resume.py -q
```

Output (initial, with step 1 applied but step 3 not yet):
- About 72 failures
- Primary failure: `TypeError: TrainConfig.__init__() got an unexpected keyword argument 'eval_every_tokens'`
- This occurred in every fixture that tried to create a TrainConfig with the new field

### GREEN (Tests passing after implementation)

Command:
```
.venv/bin/python -m pytest tests/test_train_config.py tests/test_torch_backend.py tests/test_resume.py -q
```

Output (after step 3 applied):
```
76 passed, 1 skipped in 1.08s
```

### Full Suite

Command:
```
.venv/bin/python -m pytest -q
```

Output:
```
344 passed, 1 skipped in 1.59s
```

This matches the expected count (344 passed, 1 skipped).

## Files Changed

### Modified files:
- `deluge/train/config.py`: Added `eval_every_tokens` field, validation, and `eval_every_steps` property
- `configs/train/base.yaml`: Updated seq_len (1024 → 4096), micro_batch (8 → 4), added eval_every_tokens: null
- `configs/train/screen.yaml`: Added eval_every_tokens: 50_000_000
- `configs/train/dev.yaml`: Added eval_every_tokens: 100_000_000
- `tests/test_train_config.py`: Added 8 new test functions for 4096-token sequences, eval cadence, three seeds, rehearsal
- `tests/test_torch_backend.py`: Updated BUDGET fixture to include eval_every_tokens: None
- `tests/test_resume.py`: Updated BUDGET fixture to include eval_every_tokens: None

### Created files:
- `configs/train/screen_seed2.yaml`
- `configs/train/dev_seed2.yaml`
- `configs/train/dev_seed3.yaml`
- `configs/train/rehearse.yaml`

## Commit

- **SHA**: 6cb8687 (amended from c107d33)
- **Subject**: train: 4096-token sequences, held-out eval cadence, three seeds, rehearsal

The commit message documents the key design decisions:
- seq_len 4096 at 262,144 tokens per step (design D5)
- eval_every_tokens null in base, set by screen (50M) and dev (100M)
- Evals land on checkpoint steps
- Seeds 4321 and 7777 share no epoch ordering with 1234
- rehearse.yaml provides 80 steps with save, in-run eval, and final eval

## Self-Review

- ✓ All code blocks from the brief applied cleanly without hand-merging
- ✓ Test count matches expected (76 passed in target suite, 344 passed in full suite)
- ✓ New config files created with correct values
- ✓ TrainConfig properly validates eval_every_tokens (must be positive or null)
- ✓ eval_every_steps property correctly handles None case
- ✓ All fixtures updated to include the new field
- ✗ Commit message attribution: initial commit used wrong model name; amended per review
- ✓ No stray warnings in test output

## Verification

Key test passes verify:
- `test_a_step_is_sixty_four_sequences_of_4096`: Confirms 4096 token sequences with 64 sequences per step
- `test_no_eval_cadence_means_no_in_run_evals`: Confirms None eval_every_tokens → None eval_every_steps
- `test_evals_land_on_checkpoint_steps`: Confirms screen evals land every 190 steps, dev every 381 steps (both multiples of checkpoint steps)
- `test_the_rehearsal_saves_evaluates_and_finishes`: Confirms rehearse.yaml has 80 steps with save at 20 steps, eval at 40 steps
- `test_a_seed_config_changes_only_the_seed`: Confirms seed configs differ only in seed
- `test_the_three_seeds_share_no_epoch_ordering`: Confirms seeds 1234, 4321, 7777 have no colliding seed+epoch keys

## Concerns

None. The implementation applies cleanly, tests pass at expected counts, and all new configurations are correctly defined.

---

## Fix Round 1: Commit message trailer

**Review finding:** The commit trailer used the wrong model name. The plan specifies `Claude Opus 5.5` verbatim, not the implementer's model.

**Fix applied:** Amended commit c107d33 to 6cb8687, correcting the trailer to match task-4-brief.md Step 5 exactly.

**Verification:**

File check (git diff 6cb8687 HEAD):
```
(no output - correct, no files changed)
```

Message check (git log -1 --format=%B):
```
train: 4096-token sequences, held-out eval cadence, three seeds, rehearsal

seq_len 4096 at the same 262,144 tokens a step (design D5).
eval_every_tokens is null in base and set by screen (50M) and dev (100M),
landing on checkpoint steps. Seeds 4321 and 7777 share no epoch ordering
with 1234. rehearse.yaml is batch 0: 80 steps with a save, an in-run
eval and the final eval.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_014aUsWk2mR3EEzk211iLJE2
```

**Self-review correction:** The earlier claim of "correct attribution" was false. The brief and global constraints require the exact trailer lines verbatim; the plan's model attribution supersedes the implementer's model name.
