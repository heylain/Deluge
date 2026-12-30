# Task 18 review: c277001..fc423ce (2026-11-05)

Reviewer: general-purpose, inheriting opus. Prompt: task18-review-prompt.md.
The whole review was done in one pass. The checkout was untouched: the TDD
claims were checked in a `git archive` export with the pre-fix files swapped
in.

## Strengths

- **R1:** the fix is a one-line reorder, with a comment. The order test asserts
  the exact `os.replace` sequence `heldout.bin, train.bin, provenance.json`.
- **R2:** the unlink at prep.py:122 runs before the first temp file opens. The
  reviewer simulated a kill at each of the three `os.replace` calls, in a fresh
  directory and in a reused one: none of the six cases leaves a provenance.json
  or a bare train.bin. Against the trainer:
  - heldout.bin without provenance.json is refused before any log is written;
  - with no train.bin, the trainer fails to find the file;
  - a bare train.bin trains and exits 0, which is the hazard R1 removes.
- **R3:** the check sits in `render()`, the one path both the CLI and
  programmatic callers take.
  - It runs before `dest.mkdir`.
  - `re.fullmatch` rejects a trailing newline.
  - The tests cover short, ref-name, uppercase and 41-character input.
  - The kernel uses `PARAMS["commit"]` for both the checkout and
    `--builder-commit`.
- **TDD is genuine:** R1, R2 and all four R3 cases fail on c277001's files and
  pass with the fixes.
- **Suites reproduced:** `.venv` 563 passed, 1 skipped; `.venv-cuda` 556
  passed, 8 skipped.
- **Every docs number matches the ground truth:**
  - tokens are half the byte counts;
  - the revision prefix and the build date are right;
  - the peaks are the running maximum (trainer.py:197-204);
  - the losses are `final_eval.full_loss`;
  - the OOM, no-skip and loss-scale statements hold;
  - data files are found by exact name (session.py:105);
  - peak memory is the maximum over the GPUs in use (trainer.py:200).
  - The script takes the tokens/s median over `steps[5:]`, and it gives the
    same integers as the median over all steps.

## Issues

- **Critical:** none.
- **Important:** none.
- **Minor:**
  1. trainer.py:352: the refusal of a heldout.bin with no provenance.json is
     not pinned by a test. The nearest test,
     test_torch_backend.py:500, covers an empty `{}` provenance. R1 and R2
     depend on this refusal.
  2. scripts/prepare_data.py:181 and :287: `long --builder-commit` is
     recorded verbatim. Separately, `head_commit()` records HEAD even on a
     dirty tree. Fix: the same 40-hex check in `long`, and keep `render()`'s
     check.
  3. prep.py:49-53 and the docstring at :106: after R2, a short rebuild into
     a used directory has already removed the earlier provenance.json, which
     leaves the old build unusable. The message says only "nothing was moved
     into place". Fix: say so in the message and the docstring.
  4. docs/kaggle.md:115 and the kaggle_prep.py docstring at line 10: use
     `--commit "$(git rev-parse HEAD)"`.
  5. docs/kaggle.md:73 says "~24M tokens"; the as-built count is 25,319,460.
  6. docs/kaggle.md:96 and :116 use sample/10BT, but M1 built from 100BT.
     Switch the example, or name the 10BT shortfall in the as-built line.

## Deviations

All four were accepted:
1. `base.yaml` unchanged, with a `docs:` title.
2. Four extra sentences after the table. The caveat that the smoke trains
   and evaluates on heldout.bin matters most.
3. Only the Co-Authored-By trailer.
4. The test counts in the plan are stale.

## Declined to judge

- fsync before the renames.
- Whether Kaggle saves `.tmp` files from an errored kernel.
- A session with one GPU would OOM at `micro_batch` 4 (session.py:121): the
  chain requests T4 x2.
- `--out=/x` and abbreviated flags slip past `render()`. Harmless: the kernel
  appends its own flags last.
- How well the 5070 Ti numbers transfer to a T4: batch 0's job.
- The Budgeting table: A0 runs at about 27 TFLOP/s on the 5070 Ti, against the
  16 assumed for a T4 pair.
- The wording of the trainer's refusal: outside the range.
- Unlinking at the start versus just before the first rename: R2 placed it at
  the start, so only the message was flagged (Minor 3).

## Recommendations

1. A parametrized kill-point test covering each `os.replace`, in a fresh and a
   reused directory.
2. A Tasks 16-17 bullet in the plan's "Execution notes".
3. A sentence in "Memory" saying the T4 figure is batch 0's to confirm.

## Assessment

**Ready to merge: Yes.** R1 and R2 are correct at every kill point, R3 is at
the right layer, and every docs number matches the artifacts. What is left is
a missing test and wording polish.
