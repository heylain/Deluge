# Final fix wave — M1 branch (363494c..95c9ef1)

You are the one fix implementer for the final whole-branch review of branch `m1`.
Every finding below is accepted; the controller's rulings (R-…) settle the open
design choices. The full text of each finding — file:line, what is wrong, why,
and a suggested fix — is in the review report:

    /home/LAIN/dev/Deluge/.superpowers/sdd/2026-10-05-m1/final-review.md

Read that report first, then this brief. Where this brief and the report differ,
this brief governs. The binding spec is
`docs/superpowers/specs/2026-10-01-m1-design.md`; read the sections an item names.

Read `.superpowers/sdd/2026-10-05-m1/implementer-common.md` for the repo rules,
the Global Constraints (commit format and the two trailers, torch boundary,
"no hyperparameter in Python", style) and the report contract. Two differences
from that file: there are no plan blocks to apply (`block.py` is not used —
you write the code), and there are no pre-replayed Expected counts — you report
the counts you get. TDD still applies: for each behaviour change, write the
test, run it, see it fail for the expected reason, then implement.

No network: never call Hugging Face or Kaggle (not even read-only). Use fakes,
as the existing tests do. The controller runs the networked check after you.

Never push. Never `git add -A` / `git add .`. Stage exact paths.

## Bundle A — before push (the dataset build runs this code once)

Land Bundle A first, as ONE commit, area `data:`, with its tests, before any
Bundle B work. Then run `tests/test_prep.py tests/test_prep_scripts.py` and the
full suite.

**A1 = review I1 + ledger P1, P3 (provenance pins and exact counts).**
`scripts/prepare_data.py`, `deluge/data/prep.py`, `scripts/kaggle_prep.py`.
- R-b: `measure` and `long` both take `--tokenizer-revision` (default: the
  current sha, `HfApi().model_info(name).sha`), load with
  `Tokenizer.from_pretrained(name, revision=sha)`, and record the sha.
  `--revision` is always resolved to a 40-hex sha
  (`HfApi().dataset_info(dataset, revision=revision).sha`), so `--revision main`
  records a sha, not "main". `measure`'s JSON prints both shas
  (`revision`, `tokenizer_revision`) so `long` can be pinned to what `measure`
  calibrated with.
- Record `tokenizers.__version__` and `train_tokens_target` in provenance.
- R-c: `long` takes `--builder-commit` (default: `git rev-parse HEAD` of the
  repo holding the script, or null when that fails). `kaggle_prep.py` passes the
  commit it pins (`PARAMS["commit"]`). Recorded as `builder_commit`.
- R-d: pin the kernel's pip install to `huggingface_hub==1.33.0 pyarrow==25.0.1
  tokenizers==0.23.2` (the `.venv` versions `measure` calibrates with). One named
  constant, with a comment saying why.
- Count `documents.read` and `documents.prefiltered` per document actually
  examined (stop mid-batch means the rest of that batch is not counted), and
  record the short documents dropped explicitly (e.g. `documents.short`).
  Test the review's scratch case: three 10-document batches with the target
  reached mid-batch 2 must not report unexamined documents as short.

**A2 = review I2 + ledger P2 (complete or absent).** `deluge/data/prep.py`,
`scripts/prepare_data.py`.
- Write train and held-out outputs under temp names in the output directory,
  `os.replace` them into place only after the loop completes, and write
  `provenance.json` last, atomically.
- R-a: a short build (source exhausted before `--train-tokens`) renames
  nothing into place: it leaves the temp files, writes no `provenance.json`,
  and `long` exits non-zero with a message giving the target, the tokens
  reached, and the fix (a larger `--files` sample). "Complete or absent" — a
  dataset can only be made from a complete build.
- Tests for both: a build that raises mid-loop leaves no file at the final
  names; a short build exits non-zero and leaves no file at the final names.

**A3 = ledger P4 (line 222).** `tests/test_prep.py` short-document test: also
assert `tokens.train + tokens.heldout == 10 * SMALL` (or the fixture's real
equivalent) and both files' byte sizes, so "never written as a short piece" is
pinned, not only counted.

**A4 = controller finding (measure over-read).** `scripts/prepare_data.py`
`measure`: the token_count-only pass opens each shard with fsspec's default
5 MiB `ReadAheadCache`. fineweb-edu's 10BT sample has 9,673 row groups of 1,000
rows (~2.8 MB apart; token_count totals 40.7 MiB), so every row group pulls a
5 MiB block and the pass downloads the whole 26.6 GB sample — measured
625 MiB in 12 min at ~550 KiB/s on the home link (~14 h). Fix: open the shards
for the projected pass with `cache_type="none"` and read the shards
concurrently (a thread pool over shards; order of the concatenated counts does
not matter to `yield_estimate`, but keep it sorted for determinism). The
calibration pass (text, sequential, one shard) and `long` keep the default
cache: they read whole files. Test with a fake filesystem that records the
`open` kwargs. Correct every claim that the pass reads "tens of MB" in
"minutes" (script docstring, `docs/kaggle.md`, design is not yours to edit) to
what it is: about 50 MiB in about 10,000 small range requests; the controller
will send you the measured wall time by message — if none has arrived when you
reach the docs, write the size and request count without a time.

**A5 = ledger C1 (lines 200, 225 — HELDOUT half).** One definition of the
`train.bin` / `heldout.bin` names beside `PROVENANCE` in
`deluge/data/stream.py`, exported, imported by `deluge/train/trainer.py` and
`deluge/data/prep.py`. Values unchanged. (The REPO duplicate stays.)

## Bundle B — before merge

Commit by area (`train:`, `eval:`, `chain:`, `model:`, `data:`, `docs:`), one
logical change per commit.

**B1 = review I3 + V2 + ⚠️ line 271 (a result knows what produced it).**
`deluge/train/trainer.py` (final eval), `deluge/eval/m1.py`,
`scripts/m1_verdict.py`.
- The trainer adds to `final_eval.json`: `seed`, `total_tokens`, `seq_len`, the
  mixer type (the model config's mixer kind), and a dataset identity from the
  run's provenance (`dataset`, `revision`, `tokens.train`; null without one).
- `m1.py` gets a role → expected (mixer, total_tokens, seed) table written from
  spec §8.1/§8.2 (the pre-registration; literals, beside the run-name tuples at
  `m1.py:31-34`). The binding verdict refuses, naming the run and the field: a
  run whose identity does not match its role; two seed roles resolving to the
  same seed; binding runs with differing dataset identities; repeated resolved
  run names in `--run` substitutions (V2).
- R-f: a `final_eval.json` without the identity fields is refused with a
  message naming the cause (no M1 result exists yet, so there is nothing to
  stay compatible with). `--dry-run` still parses one run under any name,
  prints the identity fields, and judges nothing (spec §8.4).

**B2 = ledger V1 (line 266).** `deluge/eval/m1.py:60`: the best in-run subset
loss is the min over finite in-run values. If none is finite, criterion 2
fails with that as the named cause. Report the non-finite in-run count in the
table. No fifth criterion. Tests: both orders `[nan, 3.5, 3.4]` and
`[3.5, 3.4, nan]` give the same verdict.

**B3 = review M2 (data identity in the resume check).**
`deluge/train/trainer.py`, `deluge/train/loop.py` as needed.
- A data fingerprint (dataset, revision, piece_len, tokens.train from
  provenance; the file size when there is no provenance) goes into the
  checkpoint meta and is compared on resume beside the train/model
  fingerprints. R-e: a checkpoint without it resumes as before (no check);
  with it, a mismatch refuses with a message naming the fix.
- At startup, refuse a provenance `vocab_size` larger than the model's.
- Keep the torch boundary (`loop.py` stays torch-free).

**B4 = ledger E1 (line 251), E2 (252), E3 (237); review M1.**
`deluge/chain/export.py`, tests.
- E1: the results step writes nothing on failure — build every row first,
  write into a temp dir, move the files into place with the marker last.
- E2: a non-`ExportError` failure prints its traceback.
- E3: a test that a run started from a queue entry with `export: true` carries
  `export` in the start snapshot (see ledger line 237).
- M1: `run.json` takes the queue entry as it read at the run's pinned commit
  (`kaggle.git_show(record["commit"], "configs/chain/runs.yaml")`, see
  `deluge/chain/kaggle.py:45`), falling back to today's read only when the
  record has no commit; test both.

**B5 = review M3.** One CPU integration test: `write_run_inputs` then the
trainer's `main` on a tiny model with piece data and a `heldout.bin`, the run
directory served through a FakeKaggle to `export_results`, then `load_run` and
`stability` — expect `[]` and a non-empty decay max. Use the existing test
helpers; keep it under a few seconds.

**B6 = ledger T1 (line 158), T2 (line 128).**
- T1: `tests/test_attention.py` brute-force reference takes window, n_sink and
  head counts from the test's own values, not the module under test.
- T2: a `piece_batches` test pins targets == inputs shifted by one and the
  width.

**B7 = ledger V3 (270), D1 (236, 284), D2 (98).**
- V3: `docs/results/m1.md`'s parameter-matching caveat says the LRU is 0.066%
  smaller and that this one mismatch tilts toward CfC.
- D1: `configs/chain/runs.yaml:17` points at "Results and checkpoints".
- D2, R-g: append an "Execution notes" section at the end of
  `docs/superpowers/plans/2026-10-05-m1.md` listing each ruled deviation from
  the plan text with its commit: Task 2's unbind loop (cb32daa), Task 6's
  GatedScanBase (44fb953), Task 8's std pin (0a05fd7, 501e4ed), Task 10a's seeded
  init (6b04c38), Task 14's no-in-run-evals rule and judging-free dry run
  (aae4211), and this wave's changes to Task 16's commands (`--tokenizer-revision`,
  `--builder-commit`, the non-zero short build). Do not rewrite the task blocks.
- Also update `docs/kaggle.md` "Data" for the new `long` flags, so Task 16's
  commands there are complete.

## What not to change

Everything the review's "Leave" list and "Declined to judge" list name. If a
fix seems to need a change outside this list, report DONE_WITH_CONCERNS and
say what and why rather than widening the scope.

## Report

Report file: `/home/LAIN/dev/Deluge/.superpowers/sdd/2026-10-05-m1/final-fix-report.md`.
For each item (A1…B7): what changed, the test(s) that cover it, the RED and
GREEN evidence (command and real output), and the commit. Then the full-suite
count. Reply with the short contract from implementer-common.md.
