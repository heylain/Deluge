# M1 final whole-branch review: 363494c..95c9ef1

Reviewer: final review, re-dispatched 2026-10-07 (read-only). I read the package diff in passes: configs and chain, then data and eval, then kernels and model, then trainer and loop, then docs, then tests. I also checked against files at HEAD that the diff only touches or relies on: `deluge/chain/session.py`, `kaggle.py`, `step.py`, `orchestrate.py`, `chain.yml`, `state.json`, `checkpoint.py`, `norm.py`, `reference/scan.py` and `pyproject.toml`. One scratch script ran from the scratchpad and wrote nothing to the checkout. It confirmed the short-document over-count and the NaN behaviour of `min`.

**Carried check (Task 2):** it passes. Nothing on the branch sets `torch.backends.cuda.matmul.allow_tf32`, `torch.backends.cudnn.allow_tf32` or `torch.set_float32_matmul_precision`. `git grep -E "allow_tf32|matmul_precision|fp32_precision|allow_fp16_reduced|allow_bf16_reduced" 95c9ef1` finds nothing in any tracked file.

---

### Strengths

- **The scan is right, and it is tested where it breaks.** Both `head_chunked_scan` and the reference `chunked_scan` set the positive exponents to −inf before the exp (`head_scan.py:65`, `reference/scan.py`). They run in fp32 with autocast off on the tensor's own device type. They form decay as a difference of logs and pad ragged tails with `log_a = 0, bv = 0`. The tests compare against `sequential_scan` forwards and backwards over chunks {1, 16, 64}, ragged lengths, and λ = 5. The `unbind` ruling (Task 2) removes an O(N·|within|) backward cost and leaves the results bit-identical.
- **Parameter accounting is tied to instantiated modules.** All four arms are checked to the exact design §4.5 totals, on `meta`, against `cfg.params()`. The "differs from A0 only in X" invariants use `dataclasses.replace(...) == a0`, which is the strongest form of that claim.
- **The module contracts survive DataParallel.** The evaluator passes `"none"` positionally because DataParallel scatters keyword arguments badly. This is a real pitfall, and it is caught and pinned by `test_the_evaluator_passes_nothing_by_keyword`. Stats carry a leading batch dimension, and an empty stats dict gathers cleanly. `no_weight_decay()` names are validated against the model's real parameters.
- **The loop and completion semantics are sound.** `loop.py` stays torch-free. The eval runs before a save due at the same step. The final eval runs after the stopping-point save, and `final_eval.json` is the completion marker. A resume at `total_steps` runs only the eval. The skip count is checkpointed state. `session.carry_forward` copies the prior log and checkpoint but not `final_eval.json`, and a duplicate session at `total_steps` correctly re-runs only the final eval.
- **The data path is clean.** The decision logic lives in `deluge/data/prep.py` and is testable without a network. The blake2b text-hash split sends duplicates to the same side, `heldout.bin` is in digest order, and `sorted(..., key=item[0])` never compares arrays. Piece mode in `TokenStream`, with its `piece_len == seq_len + 1` guard, matches what prep writes.
- **The export is idempotent and safe by construction.** Each step is keyed on its own marker. `HF_TOKEN` is scoped to the checkpoint step only, there is no `pull_request` trigger, and the workflow runs on master only. The 3 h grace is measured from `finished`, which is tz-aware in `state.json`. The anchored `.gitignore` has a test. Legacy done records are skipped through `.get`, so `.github/chain/state.json` needs no migration.
- **The verdict code is pure and pre-registered.** It judges stability before computing noise, uses EPS on the A0/A1 boundaries, tests each §7.3 criterion and the outcome ordering, and puts reruns on the record through `--run`.
- **The rulings improve on the plan without contradicting the spec.** These are `GatedScanBase` (Task 6: the A1 "conv's worth" contrast cannot be an init difference), the seeded init (Task 10a: makes design §8.1's "another seed changes the init" true), a run with no in-run evals counting as unstable (Task 14: §7.3 requires all four criteria), and a dry run that does not judge (§8.4).

---

### Issues

#### Critical (Must Fix)

None.

#### Important (Should Fix)

**I1. The provenance does not pin what the data depends on, and it miscounts short documents (before push).**
`scripts/prepare_data.py:57`, `:76-81`, `:124-127`; `deluge/data/prep.py:93-99`, `:122-128`; `scripts/kaggle_prep.py:38-39`.
- **Tokenizer revision.** `Tokenizer.from_pretrained(name)` loads the tokenizer at `revision='main'`, and the provenance records only the name. Mistral's tokenizer files can change upstream. The `tokenizers` version is not recorded either, and the kernel's `pip install … tokenizers` is unpinned. Pip keeps Kaggle's preinstalled version, which may differ from the 0.23.2 that `measure` calibrates the pre-filter with.
- **Dataset revision.** It is resolved to a sha only when `--revision` is omitted. Passing `--revision main` records the string `"main"`.
- **Builder and target.** Neither the commit that built the data nor the `--train-tokens` target is recorded.
- **Short-document count.** `documents.read` and `documents.prefiltered` count the whole last batch before the stop check, so `prefiltered − qualifying`, the only record of short documents dropped, also counts documents that were never examined. Scratch check: three 10-document batches with the target reached mid-batch 2 give `prefiltered 20, qualifying 12`. That reports 8 short documents that do not exist. In the real build the error is up to about the pre-filtered share of 1,000 rows.
- **Why it matters.** The dataset is built once and every M1 run reads it. The script's own docstring says provenance "is what makes a run reproducible six months later", and an unpinned tokenizer defeats that. Fixing provenance later means publishing a new dataset version, which the chain attaches by slug to runs mid-flight (see M2).
- **Fix.**
  - Resolve the dataset sha with `HfApi().dataset_info(dataset, revision=revision).sha`.
  - Resolve the tokenizer sha with `HfApi().model_info(name).sha`, then load with `Tokenizer.from_pretrained(name, revision=sha)`.
  - Record both shas, plus `tokenizers.__version__`, the builder commit (pass `PARAMS["commit"]` through as a `--builder-commit` argument, or `git rev-parse HEAD` in `SRC`) and `train_tokens_target`.
  - Count `read` and `prefiltered` per examined document, and record `short` explicitly.
  - Pin the kernel's pip line to the versions in `.venv` that `measure` runs with (huggingface_hub 1.33.0, pyarrow 25.0.1, tokenizers 0.23.2).

**I2. A build that dies or comes up short leaves files that look like the dataset (before push).**
`deluge/data/prep.py:91-128`; `scripts/prepare_data.py:124-129`.
- **Killed build.** `train.bin` is written in place, `heldout.bin` is held in memory until the loop ends, and `provenance.json` is written last. A build stopped mid-loop leaves a bare `train.bin` with no held-out set and no provenance. Causes include Kaggle's 12 h stop (Task 16 Step 7 already worries about this), an unrecovered HTTP error on the HfFileSystem stream, or an OOM. If Kaggle keeps that output, a dataset made from it trains in contiguous mode, runs no eval, and exits 0. The exporter then waits 3 h before it alerts.
- **Short build.** If the source runs out of long documents before `--train-tokens`, `long` writes a short `train.bin`, prints it, and exits 0. Dev runs need 551,744 pieces, and a short file silently wraps an epoch.
- **Why it matters.** Today Task 16's manual checks of the provenance are the only guard, and the cost of a miss is a published dataset that every run reads.
- **Fix.**
  - Write `.train.bin.tmp` and `.heldout.bin.tmp`, and `os.replace` them only after the loop completes, with `provenance.json` written last and atomically. Whatever a killed kernel leaves is then plainly partial, and `resolve_data` fails loudly on it.
  - Exit non-zero, with the target and the actual count in the provenance, when `tokens.train < train_tokens`. The kernel already runs `check=True`, so the version then shows as errored.
  - Add tests for both behaviours.

**I3. Nothing ties an exported result to the configuration that produced it, so the binding verdict cannot detect a mis-queued run (before merge).**
`deluge/train/trainer.py:263-271` (`final_eval`); `deluge/eval/m1.py:50-63` (`load_run`); `scripts/m1_verdict.py:61-84`.
- **What is missing.** `final_eval.json` records losses, buckets, decay and skips. It does not record the seed, the budget, the mixer or the dataset, and `log.jsonl`'s `start` event does not record them either. `m1_verdict.py` trusts the run name alone. The ledger's ⚠️ line 271 leaves "runs.yaml names must equal the tuples in m1.py" as a manual step.
- **How it goes wrong.** Eleven runs.yaml entries are written by hand. Suppose `m1-a1d-cfc-s2` is queued with `train: configs/train/dev.yaml` instead of `dev_seed2.yaml`, a likely copy-paste slip. Its seed, data order and init then equal s1's, the sample SD `s` collapses, the noise floor binds, and the GO bar drops to 0.0115. The project's pivot decision would rest on two copies of one run. The same blind spot covers a budget mix-up (screen against dev), the wrong arm, or a run trained on a different dataset version.
- **Why before merge.** `final_eval.json` is written by the code each run pins, so new fields must exist before batch 0 or 1 starts.
- **Fix.**
  - Have the trainer add `seed`, `total_tokens`, `seq_len`, the mixer type (or `repr(model_cfg)`'s hash) and a dataset identity (from provenance: dataset, revision, `tokens.train`) to `final_eval.json`.
  - Give `m1.py` a role → (mixer, budget, seed) expectations table. It refuses a run that does not match its role, refuses two seed roles that resolve to the same seed, and requires every binding run to share one dataset identity.
  - This also closes the Task 14 duplicate-`--run` item and ⚠️ line 271.

#### Minor (Nice to Have)

**M1. `run.json` records the queue entry as it reads at export time, not as it was when the run started.** `deluge/chain/export.py:203-208`, `:221`.
- `configs/chain/runs.yaml` itself tells the user that "editing it afterwards only matters for runs not yet started". Yet the exporter reads the edited entry at export time and uploads it to HF as what ran.
- Fix: read the entry at the run's pinned commit with `kaggle.git_show(record["commit"], "configs/chain/runs.yaml")`. The export workflow already checks out the full history (`fetch-depth: 0`).

**M2. The dataset's identity is not part of the resume check.** `deluge/train/trainer.py:298-304`, `:329`; `deluge/train/loop.py:118`.
- The chain attaches `heylaine/deluge-long4k` by slug (`kaggle.py:88`). If a new version is published while a run is mid-flight, the next session trains on it. The `TokenStream` permutation changes with the piece count, and the run directory's `provenance.json` is silently overwritten with the new one.
- Fix: add a data fingerprint to the checkpoint meta and compare it in `resume()` beside `train_fingerprint` and `model_fingerprint`. The fingerprint can be (dataset, revision, piece_len, `tokens.train`) from provenance, or the file size when there is none. A `vocab_size ≤ model vocab_size` check at startup costs one more line.

**M3. No test runs a real trainer output through the exporter into the verdict.**
- `test_m1_verdict.export()` writes `final_eval.json` by hand, and `test_chain_export` uses synthetic kernel files. The key names that cross three modules from three tasks are held together only by reviewers' hand checks: `full_loss`, `subset_loss`, `step`, `skipped_steps`, `decay.min` and `decay.max`, and eval `subset_loss`.
- `m1.py:57` reads `final.get("decay") or {}`, so a renamed key would silently drop §7.3 criterion 3 for the CfC runs.
- Fix: one CPU test. Run `write_run_inputs` and then `main`, serve the run directory through a FakeKaggle to `export_results`, and finish with `load_run` and `stability` (expect `[]` and a non-empty `decay_max`).

---

### Deferred-minor triage

All 87 `minor (deferred` lines and every ⚠️ line are covered below. Line numbers are those of `progress.md`.

**Fix before push.** All of these are in the prep path the kernel runs; land them as one commit with tests.

| Group | Ledger lines | Reason |
|---|---|---|
| **P1, provenance pins** (I1) | 226 | The dataset is built once. An unrecorded tokenizer revision makes it irreproducible, and any later correction means re-versioning a dataset that running jobs attach. |
| **P2, atomic outputs and a loud short build** (I2) | 227, 131 (fixed at the source; trainer side leave) | A killed or short build otherwise leaves a `train.bin` a dataset can be made from. |
| **P3, exact counts** (I1) | 224 | Provenance is written once, and it currently reports unexamined documents as dropped for being short (reproduced). |
| **P4, the short-document test** | 222 | It pins the selection rule that P3 changes: assert `tokens.train + tokens.heldout == 10·SMALL` and both byte sizes. |

**Fix before merge.**

| Group | Ledger lines | Reason |
|---|---|---|
| **V1, deterministic best in-run** | 266 (FINAL REVIEW) | `min([nan, 3.5, 3.4])` is nan while `min([3.5, 3.4, nan])` is 3.4 (reproduced), so a pre-registered rule gives two answers for one run. Fix it before any result exists. Take the best over finite in-run values; if none are finite, the run is unstable with that named as the cause; report the non-finite count in the table. Do not add a fifth criterion. |
| **V2, duplicate `--run` substitutions** | 267 (FINAL REVIEW) | One run counted twice shrinks `s` and lowers the GO bar. Refuse when resolved names repeat; I3 extends this to duplicate seeds. |
| **V3, the LRU caveat** | 270 | `m1.md`'s caveat says the mismatches all work against CfC, but the LRU is 0.066% smaller. That one mismatch tilts toward CfC, and the page is the pre-registered writeup. |
| **C1, one HELDOUT/TRAIN constant** | 200, 225 (HELDOUT half; the REPO half is leave) | Drift silently turns every run's evals off. Both values are `"heldout.bin"` today, so the build is unaffected. |
| **E1, a failed results step writes nothing** | 251 | The CSVs are written before `eval_row` can raise, and the `always()` commit then publishes half a result. That contradicts §9. Build the rows first, write into a temp dir, and move the files in with the marker last. |
| **E2, traceback for non-ExportError** | 252 | A programming error in an unattended exporter otherwise surfaces 3 h late with only a `repr`. |
| **E3, `export` survives the start snapshot** | 237 | If the flag is dropped, `due()` skips the run with no alert at all, and the verdict just never gets its inputs. |
| **T1, the attention reference uses its own values** | 158 | Design D3 rests on this test, which today takes the window, sinks and heads from the module under test. |
| **T2, the `piece_batches` shift** | 128 | It feeds the binding metric, and nothing pins `targets == inputs` shifted by one. |
| **D1, the doc pointer in runs.yaml** | 236, 284 | `runs.yaml:17` points at "Results", but the heading is "Results and checkpoints", in the file the user edits to queue runs. |
| **D2, note the ruled deviations in the plan** | 98 | The committed plan shows code the repo does not have: Task 2's loop body, and also Tasks 6, 10a and 14. |

**Leave.** These need no reason, but three of them sit close to the build or were marked for triage, so here is one line each:
- **187** (`write_json_atomic` has no fsync; Task 9 marked it "Final review: triage"): the rename already covers a process kill, and a host crash on Kaggle discards the output, so fsync buys nothing where verdict runs live.
- **201** (a missing `heldout.bin` is silent): batch 0's pass list requires `final_eval.json`, which catches this before batch 1, and I2 makes the dataset complete or absent.
- **157** (the SDPA pin is process-wide): it is latent while each process uses one device. If Task 17 runs the suite in the CUDA venv, run the GPU-gated test after the CPU attention tests or on its own.

The rest of the leave list: 81, 82, 83, 84, 90, 91, 92, 93, 94, 97, 105, 106, 115, 116, 117, 118, 119, 120, 121, 129, 130, 132, 141, 142, 143, 144, 145, 146, 147, 159, 160, 161, 168, 169, 170, 178, 179, 180, 188, 189, 190, 191, 199, 202, 203, 204, 205, 206, 207, 213, 214, 215, 223, 228, 238, 253, 254, 255, 256, 257, 268, 269, 275, 276, 285, 286, and the REPO half of 225. Counts: 69 leave and 18 fix (5 before push, 13 before merge), which accounts for all 87.

**⚠️ lines.**

| Line | Decision | Note |
|---|---|---|
| 80 | Leave (closed) | `head_scan.py:65` masks before the exp. |
| 95 | Leave (closed) | `SCAN_CHUNK` is defined once (`cfc.py:34`) and passed once (`:44`). The TF32 check passes (see the top of this report). |
| 103, 104, 139, 155, 165, 186, 235, 283 | Leave (closed) | Verified at HEAD. |
| 113 | Leave (closed) | Except the `config.py:139` pointer, which is line 189 and stays leave. |
| 114 | Leave (closed) | Closed in Task 15. |
| 156 | Before merge (Task 17 verifies) | The CUDA attention path: one `[model]` pin line, and no "No available kernel" on sm120. sm75 is batch 0's by design (D10). |
| 166 | Leave | Batch 0 (D10) exists to run DataParallel's gather. |
| 198 | Before merge (Task 17 verifies) | The step records must carry `loss_scale`, `skipped_steps`, `peak_alloc_gib` and `peak_reserved_gib`, which the exporter's `TRAIN_COLUMNS` reads. |
| 221 | (1) closed; (2) see Recommendation 2; (3) leave | (2): the network half of prep has never run. (3) is Task 16 Step 7's procedure. |
| 243 | Leave | |
| 250 | (1) leave; (2) the user's, before batch 0; (3) closed | (1) is batch 0's. (2) is setting `hf_repo` and the `HF_TOKEN` secret (§12.1). (3) is closed except `runs.yaml:17`, which is D1. |
| 271 | Fix before merge (through I3) | The verdict should verify each run's role rather than rely on names matching. |

---

### Declined to judge

1. **DataParallel instead of DDP.** It replicates about 440 MB of parameters on every micro-batch. That is a choice of the pre-M1 harness, and spec §8.2's throughput guess already prices it.
2. **HF rate limits and transient HTTP errors over a multi-hour HfFileSystem stream.** The spec is silent and I have not verified the limits. With I2 in place the failure is loud, and Task 16 Steps 6 and 8 will show it.
3. **No resume or deadline inside `prepare_long` for Kaggle's 12 h stop.** Task 16 Step 7 handles it by measuring first and then deciding: two kernels or a local build.
4. **Gate statistics are not monitored**, although §8.3's A0 diagnosis names them. §7.2's monitor list does not include them, and the HF checkpoints allow an offline diagnosis.
5. **The W_f projection runs in fp16 under autocast.** That quantises the slowest head's λ by about 0.4% at b_f ≈ −6.9. Spec §4.2 lets the projections run under autocast.
6. **`input_scale`'s infinite sqrt gradient at exactly λ = 0.** This is pre-M1 code, and the case is unreachable for finite W_f outputs.
7. **The pre-filter loses long documents whose GPT-2 → Mistral ratio is above the 0.999 quantile.** This is the spec's recorded selection rule.
8. **The exporter downloads both kept checkpoints (about 2.6 GB) to upload one.** Spec §9 states this.
9. **A checkpoint-export backlog longer than the 60-min job would never commit its markers**, because markers commit only at the end of the step. Runs finish at least 6 h apart, and the spec fixes 60 min.
10. **`create_repo(private=True, exist_ok=True)` does not make an existing public repo private.** That is the user's setup.
11. **The commit trailers name the plan's session (Ruling 6).** This is process, not code.
12. **The P100 refusal reasons** (`MIN_CAPABILITY`, line 285's wording). This is pre-M1 chain code, and the conclusion stands.
13. **Whether SDPA's memory-efficient kernel is available with a bool mask on sm75 and sm120.** This is carried to Task 17 and batch 0 by design.

---

### Recommendations

1. **Land the before-push bundle first** (I1, I2, and P1–P4) as one `data:` commit with tests. Re-run `tests/test_prep.py` and `tests/test_prep_scripts.py`.
2. **Before the push, run the network half of prep locally once.** The ledger records Task 16 Step 2 as done, but not Steps 3 and 4. So `source()`, `parquet_batches()`, `tokenizer()` and `long()` have never executed. Run `measure` (Step 3, read-only), then a tiny `long` with `--train-tokens 1_000_000 --out <scratchpad>`. It reads part of one shard and takes minutes of CPU. It catches an API or path mistake before a Kaggle cycle, and it shows the new provenance fields filled in.
3. **Then land the before-merge bundle:** I3, V1–V3, C1, E1–E3, T1–T2 and D1–D2, plus M1–M3 if you want them. I3, V1 and V2 belong together, since they all guard the binding verdict's inputs.
4. **At Task 17**, confirm the two ⚠️ verifications (156, 198). Keep `micro_batch` even: a micro-batch of 1 on two T4s silently uses one GPU.
5. **When writing `runs.yaml` for batches 1 and 2**, the role table from I3 doubles as the checklist for each entry's model, train and seed.

---

### Assessment

**Ready to push for the dataset build?** With fixes

**Ready to merge?** With fixes

**Reasoning:** The build code produces correct data, but its provenance pins neither the tokenizer nor the code that built it and miscounts short documents, and a killed or short build leaves files that look like the dataset. These are small changes to three prep files, and they matter because the dataset is built once. For the merge, the binding verdict needs the config-identity check (I3) and the deterministic rule fixes (V1, V2), and Task 17's local smoke is still pending.
