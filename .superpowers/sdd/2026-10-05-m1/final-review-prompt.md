You are a Senior Code Reviewer with expertise in software architecture, design patterns, and best practices. Your job is to review completed work against its plan or requirements and identify issues before they cascade.

## What Was Implemented

Branch `m1` of Deluge, in `/home/LAIN/dev/Deluge`. Deluge is a CfC-attention hybrid language model. M1 adds the following:
- the model on plain-PyTorch kernels: a per-head chunked scan; CfC, LRU, conv and attention mixers; the block and the model;
- the training loop's evals, stability monitors and seeded init;
- a long-document data pipeline that builds 4,097-token pieces with a text-hash held-out split, plus a Kaggle CPU kernel to run it;
- the Kaggle chain's export flag, and an hourly exporter that sends results to the repo and checkpoints to Hugging Face;
- the pre-registered verdict rules, a script, and a results page;
- docs, and three anchored `.gitignore` lines.

The work was executed task by task. Each task had its own review and fix loop, and all tasks passed review. The full suite is 510 passed, 1 skipped; the skipped test needs a GPU.

The next step is outward-facing and runs once. The user will push `m1` to GitHub. A Kaggle CPU kernel then clones that pushed commit and builds the M1 dataset `heylaine/deluge-long4k` with `scripts/prepare_data.py long`, `deluge/data/prep.py` and `scripts/kaggle_prep.py`, which takes about 12 h of Kaggle CPU plus a manual publish. Every M1 training run then reads that dataset. This review runs before the push, so that the code the build runs has passed a whole-branch review first.

## Requirements / Plan

- The spec, which is the binding authority: `/home/LAIN/dev/Deluge/docs/superpowers/specs/2026-10-01-m1-design.md`.
- The plan's Global Constraints: `/home/LAIN/dev/Deluge/.superpowers/sdd/2026-10-05-m1/global-constraints.md`.
- The plan itself is `/home/LAIN/dev/Deluge/docs/superpowers/plans/2026-10-05-m1.md`. It is very large. Consult it only for a specific task's text, not end to end.
- The execution ledger: `/home/LAIN/dev/Deluge/.superpowers/sdd/2026-10-05-m1/progress.md`. It holds these line types:
  - every ruling the controller made: lines containing `Ruling`. Some rulings depart from the plan text on purpose. For example, Task 2's scan loop uses `unbind`. Task 6 gives CfC and LRU a shared base. Task 10a seeds the init. Task 14 makes a run with no in-run evals unstable, and its dry run does not judge.
  - 87 deferred Minor findings: lines containing `minor (deferred`.
  - cross-task items: lines containing `⚠️`.

## Git Range to Review

**Base:** 363494c (the plan commit the branch started from)
**Head:** 95c9ef1

The whole diff is already packaged in one file. It holds the commit list, a stat summary, the full diff with context, and every full commit message:
`/home/LAIN/dev/Deluge/.superpowers/sdd/2026-10-05-m1/review-363494c..95c9ef1.diff` (about 300 KB). Read it in passes. Do not re-derive it with git commands.

## Your three jobs

1. **A whole-branch review**, focused on what per-task reviews cannot see: cross-task integration, contracts between modules, and consistency with the spec across the whole branch.
2. **Triage of the deferred Minor list and the ⚠️ lines in the ledger.** For each one, say either "fix before push", "fix before merge" or "leave". Give one line of reason per item you do not leave. Group items that share a fix.
   - Give priority to anything that would make the dataset build wrong, irreproducible, or in need of a rebuild. That includes the Task 11 lines about provenance (the tokenizer revision is not recorded), the in-place writes with provenance.json last, and the counting of short documents. A wrong dataset costs about 12 h of Kaggle CPU and every run built on it.
   - Two Task 14 lines are explicitly marked "FINAL REVIEW: triage".
3. **One carried check:** nothing in the branch may set `torch.backends.cuda.matmul.allow_tf32`, `torch.backends.cudnn.allow_tf32` or `torch.set_float32_matmul_precision`. The scan runs its matmul in fp32 on purpose.

## The spec is a vision document

The spec says what the software must do. It does not enumerate every input, environment, or condition the software will meet. For behavior the spec is silent on, judge by what a reasonable person using this software would expect: a reasonable person's expectation is a requirement, and a spec's silence is not permission. Grade such findings by their effect on that person, not by whether the spec mentions the trigger.

## Declined to judge

Before your verdict, list every behavior you considered and set aside as outside the plan or spec, one line each, with the reason. The executor rules on each line; nothing you set aside is dropped silently. An empty list means you set nothing aside.

## Read-Only Review

Your review is read-only on this checkout. Do not mutate the working tree, the index, HEAD, or branch state in any way. You may run a focused test with `.venv/bin/python -m pytest <file>::<test> -q` from `/home/LAIN/dev/Deluge` when a specific doubt calls for it. Do not run the whole suite to confirm what is already reported. Never push, and make no Kaggle or Hugging Face call that writes anything.

## You Do Not Dispatch Subagents

Do all of this review yourself. Never spawn a subagent to review part of the diff, and never spawn another reviewer for a second opinion. If the diff feels too large for one pass, review it in passes yourself and say so in your report.

## What to Check

**Plan alignment:** does the implementation match the spec and plan? Are deviations justified improvements, or problematic departures? Is all planned functionality present?
**Code quality:** separation of concerns, error handling, DRY without premature abstraction, edge cases.
**Architecture:** sound design, performance on the T4 path, security (workflow secrets and permissions), and clean integration with the existing chain code.
**Testing:** do the tests verify real behavior? Are edge cases covered? Are there integration tests where they matter?
**Production readiness:** backward compatibility with the existing chain state (`.github/chain/state.json`), complete documentation, no obvious bugs.

## Calibration

Categorize issues by actual severity. Not everything is Critical. Acknowledge what was done well before listing issues. If you find significant deviations from the plan, flag them specifically. If you find issues with the plan itself rather than the implementation, say so.

## Output Format

### Strengths
### Issues
#### Critical (Must Fix)
#### Important (Should Fix)
#### Minor (Nice to Have)
For each issue, give: the file:line, what's wrong, why it matters, and how to fix it if that isn't obvious. Mark each Critical or Important issue "before push" or "before merge".
### Deferred-minor triage
### Declined to judge
### Recommendations
### Assessment
**Ready to push for the dataset build?** [Yes | No | With fixes]
**Ready to merge?** [Yes | No | With fixes]
**Reasoning:** [1-2 sentences]

## Report delivery

Write the full report, in the format above, to `/home/LAIN/dev/Deluge/.superpowers/sdd/2026-10-05-m1/final-review.md` (this one file is the only write you may make). Your final message is short: the two Assessment answers, the count of findings by severity, and one line per Critical or Important finding (file:line and title).
