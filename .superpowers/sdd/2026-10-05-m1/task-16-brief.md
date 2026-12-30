### Task 16: Measure the yield, build the dataset on Kaggle, publish it

Design §6.1, §12.2 and §13 ("data yield is measured first"). Each step marked **(user)** waits for the user's yes or the user's hands.

Set up once per shell, for this task and Task 17:
```bash
S=<your scratchpad directory, or the output of mktemp -d>
python -m venv "$S/venv" && "$S/venv/bin/pip" install -q "kaggle==2.2.4"
K="$S/venv/bin/kaggle"
export KAGGLE_CONFIG_DIR=~/Downloads
```

**Files:**
- Modify: `.gitignore`
- Modify (only if something differs from what Task 15 wrote): `docs/kaggle.md` ("Data")

**Interfaces:**
- Consumes: `scripts/prepare_data.py measure|long` and `scripts/kaggle_prep.py` (Task 11).
- Produces: the private Kaggle dataset `heylaine/deluge-long4k`, holding `train.bin` (≥ 2.4B tokens), `heldout.bin` (~24M tokens) and `provenance.json` (`piece_len` 4097). Every M1 run and Task 17 read it.

- [ ] **Step 1: Keep the local artefacts out of git**

From here on, data, runs and a CUDA venv land in the checkout. Step 9's fallback downloads ~4.9 GB into `data/long4k`, and Task 17 adds `.venv-cuda`, `data/smoke` and `runs/`. Append to `.gitignore`, anchored at the repo root:
```
/.venv-*/
/data/
/runs/
```
The leading slashes matter. An unanchored `runs/` also matches `docs/results/runs/`, so every export commit would come out empty. An unanchored `data/` would hide new files in `deluge/data/`.

Run: `$PY -m pytest tests/test_chain_workflow.py -q`
Expected: `15 passed`. `test_nothing_the_repo_commits_is_gitignored` checks the anchoring.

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

- [ ] **Step 2: Install the prep dependencies into `.venv`**

Run: `$PY -m pip install -q huggingface_hub pyarrow tokenizers`
Expected: no error. `$PY -c "import huggingface_hub, pyarrow, tokenizers"` prints nothing.

- [ ] **Step 3: Measure the 10BT sample**

```bash
$PY scripts/prepare_data.py measure --dataset HuggingFaceFW/fineweb-edu \
    --files 'sample/10BT/*.parquet' --tokenizer mistralai/Mistral-7B-v0.1 | tee "$S/measure-10BT.json"
```

Expected: JSON with a `revision` (a 40-hex sha) and `shards` = 14 (the 10BT sample is 14 parquet files, 28.5 GB). It should show `documents` at about 9.7M, `gpt2_tokens` at about 10B, and `calibration.ratio` at about 1.1–1.25. `calibration.prefilter` is a multiple of 100 below 4097, and `yield.tokens` is the estimate. This reads tens of MB plus a few thousand documents, and takes minutes.

If it prints `no files match`, list the layout with `$PY -c "from huggingface_hub import HfFileSystem as F; print(F().ls('datasets/HuggingFaceFW/fineweb-edu/sample', detail=False))"` and fix `--files`. If that changes the glob, fix it in `docs/kaggle.md` too.

- [ ] **Step 4: Choose the sample**

Train needs ≥ 2.4B tokens, and the 1% held out comes on top, so the bar is `yield.tokens` ≥ 2.43e9.
- At or above the bar, use `--files 'sample/10BT/*.parquet'`.
- Below it, use `--files 'sample/100BT/*.parquet'`. Use the same revision, ratio and pre-filter: the samples share a distribution, and `long` stops once train.bin is full, so the larger sample costs only download time.

Tell the user the numbers and the choice.

- [ ] **Step 5 (user): Push `m1` to GitHub**

The prep kernel clones a pinned commit from `https://github.com/heylain/Deluge`, so that commit has to be there. Only the chain reads `master`, so pushing `m1` changes nothing that runs. Ask the user, and on a yes run `git push origin m1`.

- [ ] **Step 6 (user): Check the route with a 20M-token run**

The fill-ins in this step and Step 8 come from earlier steps. `<files>` is the glob Step 4 chose. `<revision>` and `<prefilter>` are `revision` and `calibration.prefilter` from Step 3's JSON.

Render the kernel:
```bash
$PY scripts/kaggle_prep.py --owner heylaine --commit "$(git rev-parse HEAD)" --dir "$S/prep-kernel" -- \
    --dataset HuggingFaceFW/fineweb-edu --files '<files>' --revision <revision> \
    --tokenizer mistralai/Mistral-7B-v0.1 --prefilter <prefilter> --train-tokens 20_000_000
```
Ask the user before pushing: it creates the private kernel `heylaine/deluge-prep-long4k`. On a yes, run `$K kernels push -p "$S/prep-kernel"`. Then poll `$K kernels status heylaine/deluge-prep-long4k` about every 5 minutes until it reports `complete`. Use the Monitor tool with an until-loop, not a sleep. If it reports `error`, fetch the log (`$K kernels output heylaine/deluge-prep-long4k -p "$S/prep-out"`, then read `deluge-prep-long4k.log`), fix, and re-push.

Then fetch the provenance and check it:
```bash
$K kernels output heylaine/deluge-prep-long4k -p "$S/prep-out" --file-pattern '(^|/)provenance\.json$'
cat "$S"/prep-out/provenance.json
```
Expected:
- `piece_len` 4097;
- `tokens.train` ≥ 20,000,000;
- `tokens.heldout` > 0;
- `bytes.train.bin` = 2 × `tokens.train`;
- `documents.qualifying` ≤ `documents.prefiltered` ≤ `documents.read`.

Now the route. Ask the user to open the kernel on kaggle.com, go to its Output, and create a new private dataset from it, named something throwaway like `deluge-long4k-test`. Ask them to confirm that the dataset lists `train.bin`, `heldout.bin` and `provenance.json` at its top level, then delete it. If Kaggle offers no such route, Step 9 uses the fallback instead.

- [ ] **Step 7: Note the elapsed time**

The 20M run's log shows when each shard started. Scale its elapsed time to 2.4B tokens (×120). If the estimate is over ~10 h, tell the user before Step 8: Kaggle stops a session at 12 h. The options are to run two kernels over disjoint `--files` and concatenate, which needs a small change to `prepare_long`, or to build locally with the fallback.

- [ ] **Step 8 (user): The full run**

Re-render with `--train-tokens 2_400_000_000`, everything else unchanged. Ask the user, then push. This makes a new version of the same kernel. Poll every 30–60 minutes until it is complete. Then fetch and check `provenance.json` again:
- `tokens.train` ≥ 2,400,000,000;
- `tokens.heldout` between 0.8% and 1.2% of `tokens.train`;
- `piece_len` 4097;
- the byte counts twice the token counts.

If `tokens.train` is short of 2.4B, the sample ran out of long documents before train.bin filled (`yield.tokens` is an estimate). Re-render with `--files 'sample/100BT/*.parquet'`, ask the user, and push again. The dev runs need at least 551,744 pieces (2.2605B tokens) to finish inside one epoch.

- [ ] **Step 9 (user): Publish `heylaine/deluge-long4k`**

Ask the user to create the private dataset `deluge-long4k` from the kernel's output, by the route checked in Step 6.

Fallback, only if that route does not exist: download the output and upload it as a dataset. This is ~4.9 GB each way over the home connection, so say so first.
```bash
mkdir -p data/long4k
$K kernels output heylaine/deluge-prep-long4k -p data/long4k --file-pattern '^(train|heldout)\.bin$|^provenance\.json$'
printf '{"title": "deluge-long4k", "id": "heylaine/deluge-long4k", "licenses": [{"name": "other"}]}\n' > data/long4k/dataset-metadata.json
$K datasets create -p data/long4k
```
(`kaggle datasets create` makes a private dataset unless it is given `--public`.)

Confirm: `$K datasets files heylaine/deluge-long4k` lists `train.bin` (~4.9 GB), `heldout.bin` (~48 MB) and `provenance.json`.

- [ ] **Step 10: Record the build**

If the route, the glob or the commands differ from `docs/kaggle.md` "Data", fix that section. In either case, add one line at the end of the section with what was built, in this form:
`The M1 dataset: <files>, revision <first 12 of the sha>, <tokens.train> train / <tokens.heldout> held-out tokens, built <date>.`
Then commit:
```bash
git add docs/kaggle.md
git commit -F - <<'EOF'
docs: the M1 dataset as built

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_014aUsWk2mR3EEzk211iLJE2
EOF
```

---

