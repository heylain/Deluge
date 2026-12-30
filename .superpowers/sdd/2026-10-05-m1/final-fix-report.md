# Final fix wave: report

Branch `m1`, base 95c9ef1, HEAD c277001. 17 commits, none pushed. No network
calls and no subagents. Every test that touches the Hub uses fakes.

Baseline before any change: `.venv/bin/python -m pytest -q` gave `510 passed, 1 skipped`.
Final: **`558 passed, 1 skipped`** (the skip is the GPU-gated test it was before).
Pytest printed no warnings.

## Commits

| # | SHA | Subject | Items |
|---|---|---|---|
| 1 | cf59435 | data: pin what the dataset depends on, count exactly, complete or absent | **Bundle A**: A1–A5 |
| 2 | eb849f0 | train: final_eval.json records what produced the run | B1 (trainer) |
| 3 | 5fbecb7 | eval: check every run against its pre-registered role before judging | B1 (verdict), V2 |
| 4 | 82f3af0 | eval: the best in-run eval is the best finite one | B2 |
| 5 | 340d30b | train: the data is part of the resume check | B3 |
| 6 | 3fe48b4 | chain: a failed results step writes nothing | B4 E1 |
| 7 | 5af937b | chain: an exporter failure that is not an ExportError prints its traceback | B4 E2 |
| 8 | 7865a2c | chain: pin that a queued export flag reaches the done record | B4 E3 |
| 9 | 96ed1fa | chain: run.json takes the queue entry at the run's pinned commit | B4 M1 |
| 10 | 339b0a7 | data: the measure pass's cost as measured | A4 follow-up (coordinator's measurement) |
| 11 | c251886 | train: one CPU run from the trainer through the exporter into the verdict | B5 |
| 12 | 32aafe8 | model: the attention reference takes its shapes from the test, not the module | B6 T1 |
| 13 | 062a4d7 | data: pin piece_batches' targets as the inputs shifted by one | B6 T2 |
| 14 | e514550 | docs: the LRU's one mismatch tilts toward CfC | B7 V3 |
| 15 | 91e3b0b | docs: runs.yaml points at "Results and checkpoints" | B7 D1 |
| 16 | 5dfb634 | docs: the dataset build's new flags in kaggle.md | B7 (kaggle.md "Data") |
| 17 | c277001 | docs: execution notes for the M1 plan | B7 D2 |

Bundle A landed as one commit (cf59435) before any Bundle B work. After that
commit, `tests/test_prep.py tests/test_prep_scripts.py` gave `32 passed` and the
full suite gave `526 passed, 1 skipped`. Commit 10 came later because the
coordinator's measured wall time for A4 arrived during Bundle B. It changes
two docstring and doc lines and no code. A fixup squash into cf59435 is
possible if one Bundle A commit is wanted; nothing is pushed.

Every commit ends with the plan's two trailers (checked by script: 2 of 2 on
all 17).

---

## Bundle A (cf59435)

Files: `deluge/data/{__init__,prep,stream}.py`, `deluge/train/trainer.py`,
`scripts/{prepare_data,kaggle_prep}.py`, `docs/kaggle.md`,
`tests/test_prep{,_scripts}.py`.

### A1: provenance pins and exact counts

**Pins.**
- `source()` always resolves the dataset revision with `HfApi().dataset_info(dataset, revision=revision).sha`, so `--revision main` records a sha.
- `tokenizer(name, revision)` resolves `HfApi().model_info(name, revision=revision).sha` (None means the current one). It loads with `Tokenizer.from_pretrained(name, revision=sha)` and returns a record: `tokenizer`, `tokenizer_revision`, `tokenizers_version` (`tokenizers.__version__`) and `vocab_size`.
- `measure` and `long` both take `--tokenizer-revision`. `measure`'s JSON prints `revision` and the tokenizer record, which includes `tokenizer_revision`.
- `long` takes `--builder-commit`. The default is `head_commit()`: `git -C <script's repo> rev-parse HEAD`, or None when that fails. The value is recorded as `builder_commit`.
- `prepare_long` records `train_tokens_target`.

**The kernel.**
- `kaggle_prep.PIP_PINS = ("huggingface_hub==1.33.0", "pyarrow==25.0.1", "tokenizers==0.23.2")` is one named constant, with a comment saying why.
- The pins travel in `PARAMS["pip"]`.
- The kernel runs `long ... --builder-commit PARAMS["commit"] --out /kaggle/working`.
- `render()` refuses a `--builder-commit` in the passed-through args, the same way it refuses `--out`. That guard is one line more than the brief asks for.

**Counts.**
- `documents.read` and `documents.prefiltered` now count per examined document. There is still one tokenizer call per batch, and its results are consumed per document.
- `documents.short` is counted explicitly.
- The invariants are documented: read >= prefiltered = qualifying + short, and qualifying = train + heldout.

**Tests.**
- `test_prep.py::test_only_the_documents_examined_are_counted` is the review's scratch case: three 10-document batches, with the target reached on the 12th document.
- `test_prep_scripts.py`:
  - `test_any_dataset_revision_is_resolved_to_a_sha`
  - `test_the_tokenizer_is_loaded_at_a_resolved_sha`
  - `test_measure_prints_both_shas`
  - `test_long_pins_what_the_data_depends_on`
  - `test_long_defaults_the_builder_commit_to_this_checkouts_head`
  - `test_the_builder_commit_is_null_outside_a_checkout`
  - `test_the_prep_kernel_owns_the_builder_commit`
  - `test_the_prep_kernel_pins_its_installs_and_records_its_commit`, which execs the rendered kernel with `subprocess.run` recorded.
- The fake is a `Hub` class standing in for `HfApi`, `HfFileSystem` and `Tokenizer`. It serves real parquet files written by pyarrow to tmp_path and records every call and every `open`.

### A2: complete or absent (R-a)

- `prepare_long` writes `.train.bin.tmp` and `.heldout.bin.tmp`.
- After the loop, if `written < train_tokens`, it raises `ShortBuild(target, reached, out)`. Nothing is renamed, the temp files stay, and no `provenance.json` is written.
- Otherwise it `os.replace`s both token files into place. Then it writes `provenance.json` to `.provenance.json.tmp` and `os.replace`s that last.
- `long` turns `ShortBuild` into `SystemExit(message)`, which exits with status 1, so the kernel's `check=True` fails. The message gives the target and the tokens reached, says nothing was moved into place, and names the fix: a larger `--files` sample, for example `'sample/100BT/*.parquet'`.

**Tests.**
- `test_a_build_that_dies_mid_loop_leaves_nothing_at_the_final_names`
- `test_a_short_build_moves_nothing_into_place`, which also checks that only the two `.tmp` files remain.
- `test_a_complete_build_leaves_only_the_final_names`
- `test_provenance_is_moved_into_place_last`
- `test_a_short_long_build_exits_non_zero_with_the_fix`, through `prepare_data.main`.

**Fixture change, needed because a short build now raises.**
- The `run` helper's default target is now the fixture's whole train-token count, and it asserts `read == len(texts)`, so "every document examined" is checked rather than assumed.
- `test_the_prefilter_keeps_short_documents_from_the_tokenizer` passes its exact target (5 × 3 × SMALL).

### A3: the short-document test

`test_documents_under_one_piece_are_counted_and_dropped` now also asserts:
- `short == 10`;
- `tokens.train + tokens.heldout == 10 * SMALL`;
- each file's on-disk byte size equals 2 × its token count.

### A4: measure over-read

- `token_counts(fs, paths)` opens each shard with `cache_type="none"`.
- It reads the shards in a `ThreadPoolExecutor` with `min(MEASURE_THREADS = 16, len(paths))` workers, and `pool.map` keeps the counts in sorted path order.
- `parquet_batches(..., **open_options)` passes the options through to `fs.open`.
- The calibration pass and `long` still open with the default cache.

**Tests.**
- `test_measure_reads_token_counts_without_read_ahead`: every shard is opened once with `{"cache_type": "none"}`, only shard 0 is opened with `{}`, and there are no other opens.
- `test_token_counts_come_back_in_path_order`.

**Docs.**
- The script docstring and the `docs/kaggle.md` "Measure" step no longer imply "tens of MB". Commit 1 said about 50 MiB in about 10,000 range requests, with no time, as the brief said to do when no time had arrived.
- After the coordinator's measurement, commit 10 (339b0a7) changed both to "about 80 MiB in about 10,000 range requests, roughly 40 min on a slow link".
- The design spec is not edited. The plan's Task 16 Step 3 claim is corrected in the Execution notes (B7), not in the task block.
- The `kaggle.md` measure install line is pinned to the same three versions, and the script docstring points at `PIP_PINS`, so `measure` calibrates with what `long` builds with. This is a small extension of R-d.

### A5: one TRAIN/HELDOUT definition

- `TRAIN, HELDOUT = "train.bin", "heldout.bin"` now sits beside `PROVENANCE` in `deluge/data/stream.py` and is exported from `deluge.data`.
- `prep.py` and `trainer.py` import it, and the trainer's duplicate is removed.
- The values are unchanged, and `kaggle_prep.REPO` is not touched.
- This is a refactor with no behaviour change. Existing tests that use the literal names cover it: test_prep, and test_torch_backend's pickup of `heldout.bin`.

### Bundle A, RED

`.venv/bin/python -m pytest tests/test_prep_scripts.py -q` gave `11 failed, 4 passed`. The expected causes, in order:

- `tokenizer() takes 1 positional argument but 2 were given`
- `SystemExit: no files match 'sample/*.parquet' in fake/ds@main`: "main" was not resolved to a sha.
- `assert [] == ['datasets/fa...le/b.parquet']`: no open used `cache_type`.
- `module 'prepare_data' has no attribute 'token_counts'`
- `KeyError: 'builder_commit'`
- `module 'prepare_data' has no attribute 'head_commit'`
- `unrecognized arguments: --tokenizer-revision main` (exit 2)
- `Failed: DID NOT RAISE SystemExit`: the short build exited 0.
- `--builder-commit` guard: `DID NOT RAISE ValueError`.
- pins: `assert ['huggingface... 'tokenizers'] == ['huggingface...zers==0.23.2']`.

`tests/test_prep.py` first failed at collection (`cannot import name 'ShortBuild'`). With a temporary bare `ShortBuild` stub added and then removed, it gave `6 failed, 11 passed`:
- `KeyError: 'short'`;
- the scratch case `{'prefiltered': 20} != {'prefiltered': 12}` and `{'read': 20} != {'read': 12}`, which reproduces the review's 8 phantom shorts;
- `KeyError: 'train_tokens_target'`;
- `module 'deluge.data.prep' has no attribute 'os'`;
- mid-loop death left `('train.bin',)`;
- `DID NOT RAISE ShortBuild`.

### Bundle A, GREEN

- `pytest tests/test_prep.py tests/test_prep_scripts.py -q`: `32 passed`.
- Full suite: `526 passed, 1 skipped`.
- `prepare_data.py long --help` lists `--tokenizer-revision` and `--builder-commit`.
- A rendered kernel parses and shows `*PARAMS["pip"]` and `"--builder-commit", PARAMS["commit"]`.

---

## Bundle B

### B1: a result knows what produced it (eb849f0, 5fbecb7)

**Trainer.**
- `run_identity(cfg, model_cfg, provenance)` returns `seed`, `total_tokens`, `seq_len`, `mixer` and `data`.
  - `mixer` is the config's `mixer.type`, looked up in `MIXER_TYPES`.
  - `data` is `{dataset, revision, train_tokens}` from provenance, or null without one.
- `final_eval(evaluate, skips, identity)` puts these fields in `final_eval.json`.

**m1.py.**
- `ROLES` maps each role to (mixer, total_tokens, seed), as literals beside the run-name tuples, from §8.1 and §8.2.
- New constants: `ROLE_FIELDS`, `SEED_ROLES` (the A0 CfC pair, the A1 CfC triple and the A1 conv triple) and `IDENTITY`.
- `Run` gains the identity fields.
- `load_run` raises `ValueError` when any identity field is missing (R-f). The message says the result cannot be checked against its role and to rerun it on the current code under a new name.
- Three pure checks:
  - `role_problems`: each field that differs from the role, naming the role, the run, the field, the found value and the expected value; plus seed roles of one arm reading the same seed.
  - `repeated_runs` (V2).
  - `data_problems`.

**m1_verdict.py.**
- `--run` is resolved over all 11 roles, and repeated resolved names are refused with `parser.error` (V2).
- `a0` checks the three A0 runs' roles and that they share one dataset.
- `a1` checks the roles of the A0 runs, the exported early runs and the six binding runs, and that the six binding runs share one dataset.
- Any problem refuses with every problem listed and a closing line naming the fix: rerun with the role's configs under a new name and read it with `--run`. Nothing is judged or written.
- `--dry-run` still loads one run under any name and prints it, now with its identity fields, and judges nothing.

**Tests.**
- `test_torch_backend.py`: `test_final_eval_records_what_produced_the_run` and `test_the_run_identity_names_the_mixer_type_and_no_data_without_provenance`.
- `test_m1_verdict.py`:
  - `test_the_role_table_is_the_queue_the_design_pre_registered`: each role against its §8.2 model and train YAML.
  - `test_a_run_queued_with_another_roles_seed_is_refused`: the review's s2-on-dev.yaml slip.
  - `test_a_run_of_another_arm_or_budget_is_refused[mixer|total_tokens]`
  - `test_the_a0_gate_checks_its_runs_too`: the page stays untouched.
  - `test_two_seed_roles_on_one_seed_are_refused_by_name`
  - `test_binding_runs_on_different_data_are_refused`
  - `test_data_problems_is_empty_for_one_dataset`
  - `test_one_run_read_for_two_roles_is_refused[2 cases]`
  - `test_repeated_runs_names_the_run_and_its_roles`
  - `test_a_result_that_does_not_say_what_produced_it_is_refused`
  - The dry-run test now also asserts that the identity fields are printed.
- The `export()` helper writes identity fields for the run's role, or for the role given with `role=`.

**RED.**
- Trainer: `KeyError: 'seed'` and `cannot import name 'run_identity'`.
- Verdict: collection failed first (`cannot import name 'ROLES'`). With a temporary stub (the ROLES table plus checks returning []), it gave `11 failed, 29 passed`:
  - `DID NOT RAISE SystemExit` ×8, including V2's `--run m1-a1d-cfc-s2=m1-a1d-cfc-s1`, which today's code accepts;
  - `Run.__init__() got an unexpected keyword argument 'seed'`;
  - `DID NOT RAISE ValueError`;
  - `not enough values to unpack`;
  - the dry run printed no identity.

**GREEN.**
- `test_torch_backend.py`: 21 passed, 1 skipped (at that point).
- `test_m1_verdict.py`: 40 passed.
- Full suite: 528 and then 540 passed, 1 skipped.

### B2: deterministic best in-run (82f3af0)

- `load_run` takes `min` over finite in-run losses, and `in_run_nonfinite` counts the rest.
- When no in-run loss is finite, `stability` fails criterion 2 with "no finite in-run eval (N non-finite): late divergence cannot be judged".
- A run with no in-run evals at all keeps its existing message.
- The runs table gains a "non-finite in-run" column.
- There is no fifth criterion.

**Tests.**
- `test_a_non_finite_in_run_eval_is_judged_the_same_wherever_it_falls[(nan,3.5,3.4)|(3.5,3.4,nan)]`: both give best 3.4, count 1, and stable.
- `test_no_finite_in_run_eval_is_unstable_and_says_so`
- `test_the_table_reports_the_non_finite_in_run_count`

**RED:** `4 failed`: `assert (nan == 3.4)` for the NaN-first order, `no attribute 'in_run_nonfinite'`, `assert (nan is None)`, and no column.
**GREEN:** 44 passed; suite 544 passed, 1 skipped.

### B3: data identity in the resume check (340d30b)

- `trainer.data_fingerprint(data, provenance)` is a JSON string of (dataset, revision, piece_len, train_tokens) from provenance, or `{"bytes": size}` without provenance. It goes into the checkpoint meta as `data_fingerprint`.
- `loop.py`'s `resume()` compares the keys in a new `FINGERPRINTS` dict, which maps each key to why a mismatch cannot be continued.
  - A checkpoint without the key resumes unchecked (R-e), through the existing both-present rule.
  - A data mismatch says the data changed under the run and to attach the data the run started on, or start a new output directory.
- At startup, before the stream or the model is built, the trainer refuses a provenance `vocab_size` larger than the model's, naming both values and the fix.
- `loop.py` stays torch-free.

**Tests.**
- `test_resume.py`: `test_resuming_on_different_data_is_refused` and `test_a_checkpoint_from_before_the_data_fingerprint_resumes_unchecked`.
- `test_torch_backend.py`:
  - `test_a_resume_onto_other_data_is_refused`: a real `main`, then the revision changes.
  - `test_the_data_fingerprint_is_the_provenance_or_the_file_size`
  - `test_data_tokenized_past_the_models_vocab_is_refused`: no log is written.

**RED:** `4 failed`: `DID NOT RAISE ResumeMismatch` ×2, `cannot import name 'data_fingerprint'`, and `DID NOT RAISE ValueError`.
**GREEN:** 44 passed, 1 skipped across the two files; suite 549 passed, 1 skipped.

### B4: exporter (3fe48b4, 5af937b, 7865a2c, 96ed1fa)

**E1.**
- `export_results` builds the train and eval rows first and writes all three files into a separate temp dir outside the repo.
- Only then does it create `docs/results/runs/<name>/` and move the files in, `final_eval.json` last.
- Tests: `test_a_results_step_that_fails_on_a_row_writes_nothing` (an eval record with no `subset_loss`) and `test_the_results_marker_is_moved_into_place_last`.
- RED: the run dir existed after the failure, and the move order was empty (IndexError).
- GREEN: 16 passed; suite 551 passed, 1 skipped.

**E2.**
- `run_step` calls `traceback.print_exc()` for any failure that is not an `ExportError`.
- Tests: `test_a_bug_in_the_exporter_prints_its_traceback` and `test_an_export_error_is_reported_without_a_traceback`.
- RED: stderr was only `[export] m1-a0-cfc-s1: results failed: KeyError('subset_loss')`.
- GREEN: 18 passed; suite 553 passed, 1 skipped.

**E3.**
- Test only: `test_chain_step.py::test_a_run_queued_with_export_carries_it_from_the_start_to_its_done_record` starts from `{**RUN, "export": True}` and finishes the run.
- The behaviour already exists, so RED is shown by mutation. I temporarily narrowed `step.py:175`'s start snapshot to a whitelist of the RUN keys, and the test failed with `KeyError: 'export'`. Then I restored the file.
- GREEN: suite 554 passed, 1 skipped.

**M1.**
- `queue_entry(text, name)` now takes YAML text.
- New `pinned_entry(record, queue, show=git_show)` reads `configs/chain/runs.yaml` at `record["commit"]` through `kaggle.git_show`, and today's file only when the record has no commit.
- `run_step` takes `show=` so tests can inject it.
- The `kaggle.md` "Results and checkpoints" line about `run.json` now says the queue entry is as of the pinned commit.
- Tests: `test_run_json_takes_the_queue_entry_at_the_runs_pinned_commit` (it asserts `show` was called with `("abc123", "configs/chain/runs.yaml")`) and `test_a_record_with_no_commit_falls_back_to_todays_queue`. The existing queue_entry test now passes text.
- RED: `'str' object has no attribute 'read_text'` and `run_step() got an unexpected keyword argument 'show'` ×2.
- GREEN: 20 passed; suite 556 passed, 1 skipped.

### B5: one CPU integration test (c251886)

- `test_torch_backend.py::test_a_trained_run_exports_into_a_verdict_the_rules_can_judge`:
  - runs `write_run_inputs` and then `main` on TINY_MODEL, with piece data and a `heldout.bin`;
  - serves `final_eval.json`, `log.jsonl` and `provenance.json` through the exporter tests' `FakeKaggle` (imported inside the test) to `export_results`;
  - reads the result with `load_run` and checks `stability == []`, non-empty `decay_max` and `decay_min`, a non-None best in-run, `steps == 4`, and `mixer == "cfc"`.
- The run takes about 1.1 s.
- **The first run found the tiny run unstable by the rules, not a pipeline bug.** At `lr` 1e-2 the subset loss rose from 4.8541 at step 2 to 4.9052 at step 4. The tokens are random, so there is nothing to learn and the loss only drifts. A probe found drifts of +0.0034 at `lr` 1e-3, +0.0003 at 3e-4 and +0.00004 at 1e-4, so the test uses `{"lr": 1e-4}`, with a comment explaining why.
- Mutation check: renaming `"decay"` to `"decays"` in the trainer's `final_eval` fails the test with `decay_max == []`. That is the review's silent-drop case. The file was then restored.
- GREEN: suite 557 passed, 1 skipped.

### B6: tests (32aafe8, 062a4d7)

**T1.**
- `brute_force(module, x, window)` now takes the head counts, `head_dim` and `n_sink` from `TINY` and the window from the test's parameter. Only the learned weights and sinks come from the module.
- Mutation RED: with `Attention` storing `cfg.window // 2`, the old reference test gave `4 passed`, and the new one gives `4 failed`. Storing `n_sink = 1` also gives `4 failed`.
- GREEN: `test_attention.py` 10 passed.

**T2.**
- `test_data.py::test_piece_batches_targets_are_the_inputs_shifted_by_one` checks each batch's shape `(rows, PIECE - 1)` and that `inputs == piece[:, :-1]` and `targets == piece[:, 1:]` against the file's own pieces.
- Mutation RED: with `piece_batches` yielding `(window, window)`, the two existing piece_batches tests pass and the new one fails.
- GREEN: 32 passed; suite 558 passed, 1 skipped.

### B7: docs (e514550, 91e3b0b, 5dfb634, c277001)

- **V3:** the `m1.md` parameter-matching caveat now says the conv and transformer mismatches work against CfC, and the LRU is 0.066% smaller, so its one mismatch tilts the CfC-against-LRU read slightly toward CfC. 72,576 / 110,017,644 = 0.066%.
- **D1:** `runs.yaml`'s export comment cites `docs/kaggle.md, "Results and checkpoints"`.
- **kaggle.md "Data":**
  - measure prints `revision` and `tokenizer_revision`;
  - the build command gains `--tokenizer-revision <tokenizer_revision measure printed>`;
  - the kernel adds `--out` and `--builder-commit` itself;
  - a "complete or absent" paragraph: `.tmp` names, provenance last, a short build errors the kernel;
  - the provenance row lists the new pins.
- **D2 (R-g):** the "Execution notes" section is appended to the end of `docs/superpowers/plans/2026-10-05-m1.md`. It covers Task 2 cb32daa, Task 6 44fb953, Task 8 0a05fd7 and 501e4ed, Task 10a 6b04c38, Task 14 aae4211, and Task 16's commands (cf59435, 339b0a7) for Steps 2, 3, 6 and 8:
  - the pinned install;
  - `--tokenizer-revision` and the printed sha;
  - the measured cost;
  - `--builder-commit` passed by the kernel;
  - the new provenance fields to check;
  - the non-zero short build.

  One closing sentence notes that the wave's other commits after 95c9ef1 also change code shown in the blocks of Tasks 9–14. No task block was rewritten.

Docs need no RED. After these commits the suite gave 558 passed, 1 skipped.

---

## Self-review

- **Diff read in full** (`git diff 95c9ef1..HEAD`): 23 files, +1196/−139. Nothing outside the brief's files, except the small doc lines named above.
- **Torch boundary:** importing `deluge.data`, `deluge.data.prep`, `deluge.eval.m1` or `deluge.chain.export` does not load torch. `deluge.train.loop` loads it only through `checkpoint.py`'s optional `try: import torch`, which is unchanged since 95c9ef1.
- **Not changed:** nothing on the review's Leave or Declined lists (fsync, missing-heldout silence, the SDPA pin, DataParallel, the 12 h deadline and so on).
- **Small additions beyond the letter of the brief, each in scope:**
  - `kaggle_prep.render` refuses `--builder-commit` in the passed-through args;
  - the `kaggle.md` measure install is pinned;
  - the verdict's refusal names the fix;
  - the `kaggle.md` `run.json` line;
  - the Execution notes' closing sentence.
- **Interpretations the brief left open:**
  - Every run a verdict reads is role-checked, including A0's runs under `a1` and the exported early runs.
  - The dataset check covers the runs each verdict judges: 3 for `a0`, 6 for `a1`. The early runs, which bind nothing, are not data-checked.
  - The V2 check runs over all 11 roles for both verdicts.
  - `--tokenizer-revision` given as a branch is resolved to a sha, just like `--revision`.

## Concerns

1. **Not verified (no network):** whether the three pins install on Kaggle's Python. pip may also print dependency-resolver warnings against Kaggle's preinstalled packages. Those do not fail the kernel, but a missing wheel would fail it at Step 6.
2. **B3:** the trainer copies `provenance.json` into the run directory before `resume()` refuses a data mismatch, so a refused session still overwrites the run directory's copy. On Kaggle that is the new session's output, so nothing earlier is lost. Locally it overwrites in place. I left it because it is outside the brief.
3. **B3:** the fingerprint uses the brief's fields. A rebuild that changed only the tokenizer revision and happened to land on the same `tokens.train` would not be caught. That is unlikely, because the stop falls on a document boundary.
4. **A4:** the pass is latency-bound (about 3 s per request; 37 min). Shards are concurrent, but row groups within a shard are read one after another. Reading row groups concurrently would cut the time further, but that is out of scope.
5. **A4:** the measured-cost wording landed as a separate commit (339b0a7), not inside the Bundle A commit. See the note at the top.
