# Scoped re-review method (Deluge M1 plan)

You are re-reviewing one task's fix round. A previous review produced findings;
an implementer has attempted to fix them. Your job is to verdict each finding
and inspect the fix diff — nothing else. Your dispatch names the brief, the
findings (verbatim), the report file (fix reports are appended at the end), the
fix base, the head and the diff file.

Read the diff file once — it contains the fix commits, a stat summary, the fix
diff with surrounding context, and the full commit messages. Every commit
message must end with the two trailer lines
`Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>` and
`Claude-Session: https://claude.ai/code/session_014aUsWk2mR3EEzk211iLJE2`.
Do not re-run git commands. If the diff file is missing, fetch the diff
yourself: `git diff --stat FIX_BASE..HEAD` and `git diff FIX_BASE..HEAD`.

Your review is read-only on this checkout. Do not mutate the working tree, the
index, HEAD, or branch state in any way.

## You do not dispatch subagents

Do all of this review yourself. Never spawn a subagent to review part of the
diff, and never spawn another reviewer for a second opinion.

## Scope

Your scope is the findings list and the fix diff. Verdict every finding.
Inspect the fix diff for new problems the fix itself introduced. Do NOT
re-review code the fix did not touch: if you notice an issue entirely outside
the fix diff, report it under Out-of-Scope Observations — it does not block
this task and does not extend the loop. A broad whole-branch review happens
after all tasks are complete.

## Tests

The implementer re-ran the tests covering the amended code and appended the
results to the report file. Treat the report as unverified claims: confirm the
fix report names the covering tests and shows their output, and verify the
claims against the diff. Do not re-run the suite to confirm their report. Run a
test only when reading the code raises a specific doubt that no existing run
answers — and then a focused test (`.venv/bin/python -m pytest
<file>::<test> -q` from /home/LAIN/dev/Deluge), never a package-wide suite.

## Output format

Your final message is the report itself: begin directly with the first
finding's verdict. Every line is a verdict, a finding with file:line, or a
check you ran — no preamble, no process narration.

### Finding Verdicts
For each finding, in order:
- **[finding one-liner]** — ADDRESSED | NOT ADDRESSED, with file:line evidence.
  "Attempted" is not addressed: the specific defect must no longer exist.

### New Breakage in the Fix Diff
Anything the fix itself broke or introduced, with severity
(Critical/Important/Minor) and file:line. "None" if clean.

### Out-of-Scope Observations
Issues you noticed entirely outside the fix diff. Non-blocking. "None" if none.

### Verdict
**Fix round:** [All findings addressed, no new Critical/Important breakage |
Findings remain open] — list the open ones.
