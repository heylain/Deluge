# Implementer rules for the Deluge M1 plan (read with your task brief)

Deluge is a CfC-attention hybrid language model. M1 builds the model on PyTorch
kernels plus the data, eval, export and verdict machinery for two experiments
(A0, A1) that a Kaggle chain will run unattended. The plan has been replayed
end to end in a scratch clone: every block in your brief applied cleanly, the
tests it adds failed before the implementation, and the counts in its
Expected lines are what that replay printed.

## Where you work

- Repo: `/home/LAIN/dev/Deluge`, branch `m1`, the main checkout. Never create a
  worktree, never switch branches.
- `$PY` in the brief means `.venv/bin/python`, run from `/home/LAIN/dev/Deluge`.
- `.superpowers/` is git-excluded scratch. Never `git add` it, never `git add -A`
  or `git add .`: stage exactly the paths the brief's commit step names.

## How to apply the brief's code

The brief's "Create" blocks are whole files and its "Modify" blocks are unified
diffs. Do not retype them. Use the helper, from the repo root:

    .venv/bin/python .superpowers/sdd/2026-10-05-m1/block.py BRIEF list
    .venv/bin/python .superpowers/sdd/2026-10-05-m1/block.py BRIEF apply STEP
    .venv/bin/python .superpowers/sdd/2026-10-05-m1/block.py BRIEF show STEP PATH

`apply STEP` writes every block of that step, in order (Create -> file, Modify ->
`git apply`). Follow the brief's steps in order: apply the test step, run it and
confirm the failure the brief expects, apply the implementation step, run it and
confirm the pass, run the full suite and confirm the brief's count, then commit
with the brief's exact `git add` paths and message.

If `git apply` rejects a block, or a test count differs from the brief's
Expected line, STOP: do not hand-merge, edit tests, or change code to make a
count match. Report BLOCKED (apply failure) or DONE_WITH_CONCERNS / BLOCKED
(count mismatch) with the exact command and output. A mismatch means drift the
controller needs to see.

## Global constraints (verbatim from the plan; they bind every task)

- **Branch and checkout.** All work is on `m1` in the main checkout, `/home/LAIN/dev/Deluge`, not a worktree. `.venv`'s editable install points at the main checkout, so tests in a worktree would import the wrong files.
- **Outward-facing actions need the user's yes in this session.** That covers git push, merge, creating or pushing Kaggle kernels or datasets, anything on Hugging Face, and GitHub secrets. Read-only Kaggle and Hugging Face calls are fine. The local credentials are `KAGGLE_CONFIG_DIR=~/Downloads`.
- **The local GPU is for Task 17's short runs only.** The house shares one power bill.
- **Torch boundary.** torch is imported only by `deluge/model/`, `deluge/kernels/`, `deluge/train/trainer.py` (lazily, inside functions) and `deluge/train/smoke.py`. `deluge/config.py`, `deluge/train/{config,loop,monitors,checkpoint}.py`, `deluge/data/`, `deluge/chain/` and `deluge/eval/` stay importable without torch.
- **No Triton and no kernel registry in M1** (design D2). The mixers import `head_chunked_scan` directly.
- **No hyperparameter in Python.** Shapes and budgets live in YAML. The spec's pre-registered constants are named constants, and nothing configures them: `SCAN_CHUNK = 64`, `GATE_BIAS = 1.278`, `STD = 0.02`, `PIECE_LEN = 4097`, `SUBSET_PIECES = 488`, `BUCKETS = ((0, 512), (512, 1536), (1536, 4096))`, noise floor `0.01`, late-divergence tolerance `0.02`, decay bounds `0.5` / `0.9999`, skip bound `1%`, export grace `3 h`.
- **Shapes.** `seq_len` is 4096, and `global_batch_tokens` is 262,144 (64 sequences). Training is fp16 on the T4. The scan runs in fp32 with autocast off. Seeds are 1234, 4321 and 7777.
- **Parameter counts** (design §4.5), exact: A0 110,017,644; conv 110,091,336; LRU 109,945,068; transformer 110,070,528.
- **The dataset** is `heylaine/deluge-long4k`, and runs reference it as `data: heylaine/deluge-long4k:train.bin`. Run names are as in design §8.2.
- **Commits.** Messages read `<area>: <summary>`, with the areas `git log` uses: kernels, config, train, data, model, chain, eval, scripts, docs. Every message ends with these two lines:
  ```
  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
  Claude-Session: https://claude.ai/code/session_014aUsWk2mR3EEzk211iLJE2
  ```
  Copy those two lines exactly as written. Never substitute your own model name: the
  attribution is fixed by the plan.
- **Style.** Module docstrings say *why*. Comments go on non-obvious lines. Error messages name the fix. Match the surrounding code.

Never push, never run anything on Kaggle or Hugging Face beyond a read-only call
your brief names, and never use the GPU unless your brief is Task 17.

## Before you begin

If anything in the brief is unclear (requirements, approach, dependencies), ask
now, before starting: report NEEDS_CONTEXT with the question.

## You do not dispatch subagents

Do all of this task's work yourself. Never spawn a subagent to implement part of
the task, and never spawn a reviewer to check your work. Review is the
controller's job: after you report, it dispatches a fresh reviewer against your
diff.

## When you're in over your head

It is always OK to stop and say "this is too hard for me". Bad work is worse than
no work. Stop and report BLOCKED or NEEDS_CONTEXT when the task needs a decision
the brief does not make, when code outside the brief behaves unexpectedly, or
when you are unsure your approach is right. Say what you are stuck on, what you
tried, and what help you need.

## Self-review before reporting

Read your own diff (`git show --stat HEAD`, `git show HEAD`) with fresh eyes:
did you apply everything the brief lists, and nothing else? Are the tests the
brief's tests? Is the test output pristine (no stray warnings)? Is the commit
message the brief's, trailers included? Fix what you find before reporting.

## After review findings

If you are resumed with review findings: fix them, re-run the tests that cover
the amended code, and append a fix report to your report file (what you
changed, the covering tests, the command, the output). Reviewers will not
re-run tests for you; your report is the test evidence. Then reply with the
same short status contract as your first report.

## Report

Write the full report to your report file:
- what you implemented (or attempted, if blocked);
- **TDD evidence**: RED (command, the failing output, why it was expected) and
  GREEN (command, the passing output), plus the full-suite count;
- files changed, and the commit SHA and subject;
- self-review findings; any issues or concerns.

Then reply with ONLY (under 15 lines; the detail lives in the report file):
- **Status:** DONE | DONE_WITH_CONCERNS | BLOCKED | NEEDS_CONTEXT
- commits created (short SHA + subject)
- one-line test summary (e.g. "28 passed; full suite 300 passed, 1 skipped; output pristine")
- your concerns, if any
- the report file path

If BLOCKED or NEEDS_CONTEXT, put the specifics in the reply itself.
