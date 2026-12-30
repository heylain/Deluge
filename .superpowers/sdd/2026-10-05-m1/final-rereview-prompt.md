# Scoped re-review: the M1 final fix wave (95c9ef1..c277001)

Read `/home/LAIN/dev/Deluge/.superpowers/sdd/2026-10-05-m1/rereviewer-common.md`
first: it is your method, scope rules and output format. Working directory:
`/home/LAIN/dev/Deluge`, branch `m1`.

## The task

The final whole-branch review of `m1` produced findings; one implementer fixed
all of them in one wave. The brief that implementer worked from is the list of
findings under verification, with the controller's rulings (R-a … R-g), which
govern where they differ from the review:

    /home/LAIN/dev/Deluge/.superpowers/sdd/2026-10-05-m1/final-fix-brief.md

The full text of each original finding (file:line, why, suggested fix) is in

    /home/LAIN/dev/Deluge/.superpowers/sdd/2026-10-05-m1/final-review.md

The binding spec is `docs/superpowers/specs/2026-10-01-m1-design.md`; read only
the sections a finding names.

## The findings under verification

Verdict each of these, in this order, as the brief defines them:
A1 (provenance pins and exact counts), A2 (complete or absent; short build
exits non-zero), A3 (short-document test), A4 (measure's token_count pass
over-read), A5 (one TRAIN/HELDOUT definition), B1 (identity in final_eval.json
and role checks, incl. V2 duplicate --run), B2 (best finite in-run eval),
B3 (data fingerprint in the resume check; vocab check), B4 (E1 results step
writes nothing on failure, E2 traceback, E3 export flag test, M1 run.json at
the pinned commit), B5 (trainer -> exporter -> verdict CPU test),
B6 (T1 attention reference, T2 piece_batches shift), B7 (V3 LRU caveat,
D1 runs.yaml pointer, D2 plan execution notes, kaggle.md "Data" flags).

## The fix

Report (unverified claims; check them against the diff):
`/home/LAIN/dev/Deluge/.superpowers/sdd/2026-10-05-m1/final-fix-report.md`

**Fix base:** 95c9ef1  **Head:** c277001  (17 commits)
**Diff file:** `/home/LAIN/dev/Deluge/.superpowers/sdd/2026-10-05-m1/review-95c9ef1..c277001.diff`

The implementer raised four concerns in its reply; judge each as part of the
fix diff:
1. A4's measured-cost wording landed as a separate docs commit (339b0a7), not
   inside Bundle A's commit cf59435.
2. The pinned kernel packages (huggingface_hub==1.33.0, pyarrow==25.0.1,
   tokenizers==0.23.2) were not checked against Kaggle's Python offline.
3. B3: when a resume is refused for changed data, the trainer has already
   overwritten the run directory's provenance.json.
4. B5's integration test uses lr 1e-4 because a 4-step run on random tokens at
   lr 1e-2 fails the 0.02 late-divergence tolerance.

## Focus

This code runs once on Kaggle to build the dataset every M1 run reads
(Bundle A), and the binding verdict reads what Bundle B writes. Give Bundle A
the closest reading: the temp-name / rename / provenance-last order, what a
kill at each point leaves at the final names, the exact document counts at a
mid-batch stop, that every recorded sha is a 40-hex sha, and that the rendered
kernel's command line (scripts/kaggle_prep.py) passes everything `long` now
requires. Check that the torch boundary in implementer-common.md's Global
Constraints still holds.

Read-only: write nothing in the checkout. You may run a focused test or a
scratch script from your own temp directory. No network calls.

Write the full report to
`/home/LAIN/dev/Deluge/.superpowers/sdd/2026-10-05-m1/final-rereview.md` (the
only file you write) and reply with only: the Verdict line, the count of
ADDRESSED / NOT ADDRESSED, and one line per open finding or new
Critical/Important breakage (file:line and title).
