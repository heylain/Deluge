# Scoped re-review: M1 final fix wave (95c9ef1..c277001)

### Finding Verdicts

- **A1: provenance pins and exact counts.** ADDRESSED.
  - `scripts/prepare_data.py:76`: `source()` always resolves `--revision` with `HfApi().dataset_info(dataset, revision=revision).sha`, so `main` becomes a sha (`tests/test_prep_scripts.py:108`).
  - `scripts/prepare_data.py:113-129`: `tokenizer()` resolves `model_info(name, revision=revision).sha` and loads with `Tokenizer.from_pretrained(name, revision=sha)`. It records `tokenizer`, `tokenizer_revision`, `tokenizers_version` and `vocab_size`.
  - `measure` and `long` both take `--tokenizer-revision` (`:272`). `measure`'s JSON spreads that record beside `revision` (`tests/test_prep_scripts.py:129`).
  - `builder_commit` is `args.builder_commit or head_commit()` (`:181`, `:132-138`).
  - `deluge/data/prep.py:163` records `train_tokens_target`.
  - `scripts/kaggle_prep.py:31` has the one-constant `PIP_PINS` with its comment. It is used at `:43`, and `:45` passes `--builder-commit PARAMS["commit"]`.
  - Counting: `deluge/data/prep.py:125-152` counts `read`, `prefiltered`, `short` and the rest per examined document, and breaks after the document that reaches the target. The review's scratch case is pinned at `tests/test_prep.py:113`.
  - I checked the offline signatures in `.venv`: `dataset_info` and `model_info` take `revision=`, and `Tokenizer.from_pretrained` has `(identifier, revision="main", token=None)`. The versions are 1.33.0, 25.0.1 and 0.23.2, the same as `PIP_PINS`.
- **A2: complete or absent; a short build exits non-zero.** ADDRESSED.
  - `deluge/data/prep.py:124`, `:154`: the token files are written as `.train.bin.tmp` and `.heldout.bin.tmp`.
  - `:158-159`: `ShortBuild` is raised before any rename, so nothing is renamed and no provenance is written.
  - `:160-161`: `os.replace` of the token files. `:168-169`: provenance goes to a temp name and is replaced last.
  - `scripts/prepare_data.py:182-185`: `long` turns `ShortBuild` into `SystemExit(str)` (status 1). The message gives the target, the tokens reached and the fix (`--files`, the 100BT sample).
  - Tests: `tests/test_prep.py:163`, `:175`, `:146`, `:151`; `tests/test_prep_scripts.py:193`.
  - Scratch check: a kill before each `os.replace` (see the kill table under New Breakage). With a fresh output directory, nothing lands at a final name until the token renames. The one quiet window is noted under New Breakage.
- **A3: short-document test.** ADDRESSED. `tests/test_prep.py:98-111` now asserts `short == 10`, `tokens.train + tokens.heldout == 10 * SMALL`, and each file's byte size as 2 × its token count.
- **A4: measure's token_count pass over-read.** ADDRESSED.
  - `scripts/prepare_data.py:96-110`: `token_counts` opens each shard with `cache_type="none"` (a valid fsspec cache key; `AbstractBufferedFile` defaults to `readahead`). A pool of `min(16, len(paths))` threads reads the shards, and `pool.map` keeps sorted path order.
  - The calibration pass and `long` keep the default open (`tests/test_prep_scripts.py:140`, `:155`).
  - Docs: "about 80 MiB in about 10,000 range requests, roughly 40 min" matches the ledger's measured 79.4 MiB, 9,701 requests and 37 min (`progress.md:307`).
- **A5: one TRAIN/HELDOUT definition.** ADDRESSED.
  - `deluge/data/stream.py:36` defines it, it is exported from `deluge/data/__init__.py`, and `deluge/data/prep.py:32` and `deluge/train/trainer.py:65` import it.
  - `grep '"heldout.bin"\|"train.bin"' deluge scripts` finds no other definition. `kaggle_prep.REPO` is untouched.
- **B1: identity in final_eval.json, role checks, V2 duplicate `--run`.** ADDRESSED.
  - Trainer: `deluge/train/trainer.py:264-276` (`run_identity`: seed, total_tokens, seq_len, mixer kind from `MIXER_TYPES`, and `data` from provenance or null) and `:293-298`.
  - Roles: `deluge/eval/m1.py:46-58` has `ROLES` as literals, which match spec §8.2's queue and seeds 1234/4321/7777 (checked against the YAMLs at `tests/test_m1_verdict.py:294`).
  - Checks: `:113-134` refuses a field mismatch and same-seed roles within an arm, `:147-155` checks for a shared dataset, and `scripts/m1_verdict.py:85-87` refuses repeated resolved names over all 11 roles (V2).
  - R-f: `:88-94` refuses a result with no identity fields, with a message naming the cause.
  - The dry run prints the identity and judges nothing.
  - Tests: `tests/test_m1_verdict.py:303`, `:332`, `:340`, `:358`, `:374`; `tests/test_torch_backend.py:445`.
- **B2: best finite in-run eval.** ADDRESSED.
  - `deluge/eval/m1.py:101`: the best is `min` over finite values only.
  - `:164`: with no finite in-run eval, criterion 2 fails and names that as the cause.
  - `:247`: the table has a non-finite count column. There is no fifth criterion.
  - Both orders give 3.4 and stable (`tests/test_m1_verdict.py:389`).
- **B3: data fingerprint in the resume check; vocab check.** ADDRESSED.
  - `deluge/train/trainer.py:278-290`: the fingerprint is (dataset, revision, piece_len, train_tokens), or `{"bytes": size}` without provenance. It goes into the meta at `:371`.
  - `deluge/train/loop.py:49-55`, `:132`: `FINGERPRINTS` is compared only when both the run and the checkpoint have the key (R-e). A mismatch names the fix.
  - `trainer.py:331-337`: a provenance `vocab_size` above the model's is refused before the stream is built.
  - `loop.py` still imports no torch (scratch check below).
  - Tests: `tests/test_resume.py:252`, `:268`; `tests/test_torch_backend.py:468`, `:493`.
- **B4: E1, E2, E3 and M1 (exporter).** ADDRESSED.
  - E1: `deluge/chain/export.py:140-151` builds every row and writes all files into a temp stage before `out` exists, then moves them in with `final_eval.json` last (`tests/test_chain_export.py:139`, `:150`).
  - E2: `:243-246` prints the traceback for any error that is not an `ExportError` (`:216`).
  - E3: `tests/test_chain_step.py:322` starts from `{**RUN, "export": True}` and finishes the run.
  - M1: `export.py:217-224` reads `kaggle.git_show(record["commit"], "configs/chain/runs.yaml")`, and today's file only when there is no commit. The done record carries `commit` (`deluge/chain/step.py:110`). Tests: `tests/test_chain_export.py:280`, `:289`.
- **B5: trainer -> exporter -> verdict CPU test.** ADDRESSED.
  - `tests/test_torch_backend.py:517` runs `write_run_inputs`, then `main`, then `FakeKaggle` into `export_results`, then `load_run`.
  - It asserts `stability == []`, non-empty `decay_max` and `decay_min`, `steps == 4` and `mixer == "cfc"`.
- **B6: T1 attention reference, T2 piece_batches shift.** ADDRESSED.
  - T1: `tests/test_attention.py:41-47` takes the head counts, `head_dim` and `n_sink` from `TINY` and the window from the parametrised value. Only the weights and sinks come from the module.
  - T2: `tests/test_data.py:163` pins `inputs == piece[:, :-1]`, `targets == piece[:, 1:]` and the shape `(rows, PIECE - 1)`.
- **B7: V3, D1, D2 and kaggle.md "Data".** ADDRESSED.
  - V3: `docs/results/m1.md:40-43` says the LRU is 0.066% smaller and that its one mismatch tilts toward CfC.
  - D1: `configs/chain/runs.yaml:17-18` points at "Results and checkpoints".
  - D2: `docs/superpowers/plans/2026-10-05-m1.md:7170` adds the Execution notes, with no task block rewritten. Every cited sha exists with the matching subject: cb32daa, 44fb953, 0a05fd7, 501e4ed, 6b04c38, aae4211, cf59435 and 339b0a7.
  - kaggle.md: `docs/kaggle.md:118` adds `--tokenizer-revision`, and `:123` the complete-or-absent paragraph. It also says the kernel adds `--out` and `--builder-commit` itself.

**The implementer's concerns, judged:**
1. **339b0a7 is separate from cf59435.** Acceptable.
   - It touches only `docs/kaggle.md` and three docstring lines of `scripts/prepare_data.py`, so no executable line changes.
   - The brief anticipated the time arriving later. Every line of Bundle A's code is in cf59435.
   - A squash is optional.
2. **The pins are unchecked against Kaggle's Python.** Not verifiable offline, and non-blocking.
   - A missing wheel fails the pip step, which runs with `check=True` before any download or write. The kernel then errors at Task 16 Step 6, with nothing in `/kaggle/working`.
   - Ruling 13 already accepted this risk.
3. **B3 overwrites the run directory's provenance.json before refusing.** Minor and non-blocking.
   - `trainer.py:343` copies the file before `loop.run()`'s resume check (`loop.py:132`).
   - On Kaggle, `out` is the refused session's own fresh output: `session.carry_forward` copies only the log and the checkpoint (`deluge/chain/session.py:83-91`), and the next session's trainer copies the attached provenance again.
   - Locally, the run directory's copy describes the wrong data until the next start.
   - M2's defect, a run silently continuing on new data, no longer exists.
4. **B5 uses lr 1e-4.** Acceptable.
   - The test pins key wiring, not training dynamics.
   - The lr is a fixture value in the test's train YAML, not a hyperparameter in Python.
   - The `decay_max` assertion does not depend on lr, and the report's decay→decays mutation fails the test.

**Checks run** (scratch directory only, `.venv/bin/python -I`, no network; nothing written to the checkout):
- **Torch boundary.** With `sys.modules["torch"] = None`, all of these import: `deluge.config`, `deluge.data`, `deluge.data.prep`, `deluge.data.stream`, `deluge.train.{config,loop,monitors,checkpoint,trainer}`, `deluge.chain.{export,kaggle,step}`, `deluge.eval.m1`, and `scripts/{prepare_data,kaggle_prep,m1_verdict}`. The Global Constraint holds.
- **Rendered kernel.** I rendered it with `docs/kaggle.md`'s step-2 arguments and exec'd it with `subprocess.run` recorded.
  - All four commands run with `check=True`, and pip gets the three pins.
  - The `long` argv ends `--builder-commit <commit> --out /kaggle/working`.
  - Fed to `prepare_data.main` with `long` stubbed, it parses every required and new flag, and `--train-tokens 2_400_000_000` becomes `2400000000`.
- **Exact counts.** 400 documents mix lengths that are pre-filtered out, short, one piece and two pieces, plus a held-out one. I ran batch sizes 7, 10 and 33 against targets 50, 333 and 900, and compared with a per-document brute force.
  - All 9 cases match, and the counts do not depend on batch size even when the stop falls mid-batch.
  - The invariants read >= prefiltered = qualifying + short and qualifying = train + heldout hold.
- **Kill points.** One case for each `os.replace` (see the table under New Breakage, item 1).
- **40-hex shas.**
  - `revision` and `tokenizer_revision` always come from the Hub API's `.sha`.
  - `builder_commit` is a 40-hex sha only on the `git rev-parse HEAD` default path (see New Breakage, item 3).
- **Commit trailers.** All 17 commits end with both trailer lines (`git log --format=%B`, read-only; the review package has no commit messages).

### New Breakage in the Fix Diff

1. **Minor: the token files are renamed train first, which leaves one quiet partial state.** `deluge/data/prep.py:160`.
   - What a kill before each rename leaves at the final names (scratch check):

     | Kill before | Left behind |
     |---|---|
     | rename 1 | only the two `.tmp` files |
     | rename 2 | `train.bin` and `.heldout.bin.tmp` |
     | rename 3 | `train.bin`, `heldout.bin` and `.provenance.json.tmp` |

   - The third state is loud: the trainer refuses a `heldout.bin` with no `provenance.json` (`trainer.py`'s piece_len check).
   - The second state, a bare `train.bin`, is the I2 shape: a dataset made from it trains in contiguous mode with no evals. The window is microseconds wide, and batch 0's `final_eval.json` check would catch it.
   - Fix: rename `(HELDOUT, TRAIN)`. Every intermediate state is then loud: with no `train.bin`, `resolve_data` fails.
2. **Minor: a reused output directory keeps a stale provenance.json.** `deluge/data/prep.py:119-124`.
   - `prepare_long` does not remove an earlier build's `provenance.json` before it starts.
   - Scratch check: a complete build into a directory, then a second build killed between the renames, leaves the new `train.bin` (360 tokens) beside the old `provenance.json` (`tokens.train` 180). That set looks complete.
   - Only a local rebuild into a used directory is exposed. Kaggle's `/kaggle/working` starts empty.
   - Fix: unlink `out/provenance.json` before writing anything.
3. **Minor: `builder_commit` is not guaranteed to be a 40-hex sha.**
   - `scripts/kaggle_prep.py:69-70` and `:56`: `--commit` is not validated, and the kernel records it verbatim as `builder_commit` (`:45`). Scratch check: `render(..., "abc1234", ...)` succeeds.
   - The same goes for a hand-passed `long --builder-commit`. On a local dirty tree, `head_commit()` records HEAD for code it did not run.
   - The Execution notes' manual check ("builder_commit is the rendered --commit") would not catch a short sha.
   - R-c is met to the letter, and the documented command says `<sha>`.
   - Fix: `re.fullmatch(r"[0-9a-f]{40}", commit)` in `render()`, or have the kernel pass `git -C SRC rev-parse HEAD`.

No Critical or Important breakage.

### Out-of-Scope Observations

- `measure-10BT.json`'s `yield.tokens` of 2,355,516,889 is under `docs/kaggle.md`'s ~2.43B line, so Task 16's build has to use `sample/100BT`. With A2, a 10BT build now fails loudly after reading the whole sample, instead of publishing a short `train.bin`.

### Verdict

**Fix round:** All findings addressed, no new Critical/Important breakage. 14 ADDRESSED, 0 NOT ADDRESSED. Three Minor items (above) are worth a one-line fix each before the push.
