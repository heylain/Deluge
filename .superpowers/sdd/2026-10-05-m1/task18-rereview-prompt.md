You are a Senior Code Reviewer. This is a scoped re-review: check that the fixes
for an earlier review's findings are correct, and that they add no new problem.

Repository: /home/LAIN/dev/Deluge (branch `m1`). Python: `.venv/bin/python`
(CPU torch) and `.venv-cuda/bin/python` (CUDA torch).

## The earlier review

It covered c277001..fc423ce. Its report is
.superpowers/sdd/2026-10-05-m1/task18-review.md; read it first. It found no
Critical or Important issues and six Minors, and made three recommendations.

## The fixes to check

**Range:** fc423ce..8399476 (five commits)

```bash
git log --oneline fc423ce..8399476
git diff fc423ce..8399476
```

The executor ruled on each finding as follows. For each one, say ADDRESSED or
NOT ADDRESSED, and whether the ruling is sound.

- **M1:** the trainer's refusal of a held-out set with no provenance is now
  pinned. Commit 3d1c87b adds
  `test_a_heldout_set_with_no_provenance_is_refused` to
  tests/test_torch_backend.py.
- **M2:** `long --builder-commit` takes only a 40-hex sha, through an argparse
  `type` (96d12a6). Its test stubs `source()`, so that a regression fails
  without touching the network.
  - Declined: recording a dirty tree in `head_commit()`. The kernel route
    always clones a pinned sha into a fresh, clean checkout. A dirty-tree
    policy would make `test_long_defaults_the_builder_commit_to_this_checkouts_head`
    depend on the state of the working tree, and it would add a provenance
    field for a route M1 does not use.
- **M3:** fixed at the cause rather than in the message (dbe8a3e). R2's unlink
  of the earlier provenance.json moved from the start of `prepare_long` to just
  before the renames.
  - So a rebuild that stops early leaves the earlier build whole. Stopping
    early means a dropped stream, a ShortBuild, or a kill mid-loop.
  - "Nothing was moved into place" is then fully true. The message adds that
    an earlier build is as it was.
  - The earlier review had set this aside as R2's placement. Judge whether
    moving the unlink keeps R2's guarantee: a rebuild killed between its
    renames must never look complete.
  - The R2 test `test_a_rebuild_into_a_used_directory_drops_the_old_provenance_first`
    is replaced by `test_a_rebuild_that_stops_early_leaves_the_earlier_build_as_it_was`,
    parametrized over a dropped stream and a short build.
- **M4:** the docs show `--commit "$(git rev-parse HEAD)"`, in docs/kaggle.md
  and in the scripts/kaggle_prep.py docstring. The docstring adds that HEAD must
  be pushed first (e0908fe).
- **M5:** the held-out size is ~25M (e0908fe).
- **M6:** partly pushed back. The measure example stays on 10BT, because M1
  measured 10BT and step 1 says when to switch. The build examples move to
  100BT: in docs/kaggle.md, and in the kaggle_prep.py and prepare_data.py
  docstrings. The as-built line names the 10BT shortfall.
- **Recommendation 1:** the kill-point test is
  `test_a_build_killed_at_any_rename_never_looks_complete`, parametrized over
  kill_at 1, 2, 3 and fresh/used.
  - The executor mutation-checked it. Renaming train.bin first fails [2-fresh].
    Dropping the unlink fails [2-used] and [3-used].
  - Judge whether its invariant is the right one, and whether its `builds`
    comparison is sound.
- **Recommendation 2:** a Tasks 16-18 bullet in the plan's "Execution notes"
  (8399476).
- **Recommendation 3:** the Memory section says the T4 figure is batch 0's to
  confirm (e0908fe).

The suites at 8399476:
- `.venv`: 575 passed, 1 skipped.
- `.venv-cuda`: 568 passed, 8 skipped. Both are 576 tests.

## Also check

- Any new issue the fixes introduce, in code, tests or docs.
- That each commit holds only its own concern. 96d12a6 must not carry the
  docstring's 100BT change, which belongs to e0908fe.
- That the Execution notes bullet is accurate against the commits it cites.

## Rules

- Read-only on this checkout. Do not mutate the working tree, the index, HEAD
  or branch state. Use `git show`, `git diff` and `git log`.
- For a mutation experiment, export a tree into a temporary directory with
  `git archive` and work there. Remove it when done.
- You may run the test suites.
- Nothing that touches the network, Kaggle or the GPU beyond the suites.
- Do the whole review yourself. Never spawn a subagent.
- Categorize by actual severity, with file:line references. Say what is wrong,
  why it matters and how to fix it.

## Output

### Findings
One line per item above: ADDRESSED / NOT ADDRESSED, with the evidence.

### New issues
Critical / Important / Minor; "None" when there are none.

### Declined to judge
One line each, with the reason.

### Assessment
**Ready to merge?** Yes | No | With fixes, with 1-2 sentences of reasoning.

Return the full report as your final message.
