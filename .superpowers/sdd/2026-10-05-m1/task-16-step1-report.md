# Task 16 Step 1: Keep local artefacts out of git

## Implementation

Appended three anchored lines to `.gitignore`:
```
/.venv-*/
/data/
/runs/
```

These lines are anchored at the repository root with leading slashes to prevent unintended matching. For example, an unanchored `runs/` would also match `docs/results/runs/`, which the exporter commits to.

## TDD Evidence

### Baseline (before edit)
```bash
$ .venv/bin/python -m pytest tests/test_chain_workflow.py -q
```
Output:
```
...............                                                          [100%]
15 passed in 0.03s
```

### After edit
```bash
$ .venv/bin/python -m pytest tests/test_chain_workflow.py -q
```
Output:
```
...............                                                          [100%]
15 passed in 0.03s
```

The test `test_nothing_the_repo_commits_is_gitignored` validates the anchoring is correct.

### Full suite
```bash
$ .venv/bin/python -m pytest -q
```
Output:
```
........................................................................ [ 14%]
........................................................................ [ 28%]
........................................................................ [ 42%]
........................................................................ [ 56%]
........................................................................ [ 70%]
.......................................................................s [ 84%]
........................................................................ [ 98%]
.......                                                                  [100%]
510 passed, 1 skipped in 8.14s
```

## Git status after edit
```bash
$ git status --short
```
Output:
```
M .gitignore
```

Only `.gitignore` was modified, as required.

## Commit

Staged and committed with the exact message and trailers from the brief:
```bash
git add .gitignore
git commit -F - <<'EOF'
data: keep local datasets, runs and the CUDA venv out of git

Anchored at the repo root: an unanchored runs/ would also hide
docs/results/runs/, where the exporter commits.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_014aUsWk2mR3EEzk211iLJE2
EOF
```

**Commit SHA:** `95c9ef1` (full: `95c9ef182e9c07c3760e43641ab757d271b558f6`)
**Subject:** `data: keep local datasets, runs and the CUDA venv out of git`

## Files changed

- `.gitignore`: 3 lines added (anchored entries for `.venv-*`, `data/`, and `runs/`)

## Self-review

- The three lines were appended exactly as specified in the brief, with leading slashes
- `.gitignore` was the only file modified
- All required tests pass (15 from test_chain_workflow.py, 510 passed full suite)
- Commit message and trailers are exactly as specified
- The file ends with a newline
- No other changes were made

No concerns. Implementation complete and verified.
