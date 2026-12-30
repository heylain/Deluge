## Global Constraints

- **Results contract unchanged:** `docs/results/runs/<name>/{final_eval.json,
  evals.csv,train.csv,export.json}`. The final checkpoint goes to
  `HeyLain/deluge-runs/<name>/`, and `scripts/m1_verdict.py` reads only these.
- **The Kaggle chain's behaviour is unchanged.** `deluge/chain/{step,
  orchestrate,kaggle,session}.py` decisions, `chain.yml` and
  `.github/chain/state.json`'s shape all stay as they are. The only addition
  Kaggle runs see is extra logged fields (Task 1).
- **Every instance exit path ends in destroy, never stop.** Vast bills disk on
  stopped instances, and a zero balance stops instances rather than destroying
  them. Vast restarts a container after it exits (Task 0, V11); a restarted
  container does no work and destroys itself.
- **No Kaggle key and no Vast account key on any instance.** Instances get
  `HF_HOST_TOKEN` (write the scratch bucket `HeyLain/deluge-scratch`, read
  `HeyLain/deluge-long4k`) and Vast's own injected `CONTAINER_API_KEY` /
  `CONTAINER_ID`. Task 0's V8 showed a fine-grained token can be scoped to one
  bucket.
- **On-demand instances only, one GPU per run in phase 1, fp16.**
  `global_batch_tokens` stays 262,144. `micro_batch` comes from the queue
  entry (2 on a 5070 Ti) via `deluge.train --micro-batch`.
- **Run names are global:** a name in either state file's `done`, or live in
  either system, is never launched again.
- **Worst-case spend guard:** launch only if Σ over live and new runs of
  `limit_hours × dph` ≤ the Vast balance, where `limit_hours` = 2 × the
  entry's `hours`.
- **Time limits:** the trainer gets `deadline_minutes` = limit − 20 min; the
  bootstrap's `timeout` hard-kills at the limit.
- **Watcher thresholds:** an instance offline for > 2 h is destroyed and
  relaunched. Running past its limit + 30 min, it is destroyed and counts as
  a crash. `MAX_CRASHES` = 2 in a row without progress (same as the chain).
  Wrong-or-no GPU relaunches excluding that machine, at most 3 times per run.
- **Uploads:** a checkpoint goes to scratch at most every 30 min, and the
  run's previous one is deleted once the new one has landed. The scratch is an
  HF Storage Bucket (Task 0, V7), so a delete frees storage at once. Per
  finished run, HF keeps only the final checkpoint (in `deluge-runs`); export
  deletes the run's scratch folder.
- **Every run records its environment:**
  - torch, CUDA and cuDNN versions;
  - GPU names, count and driver;
  - `micro_batch` and `data_parallel`;
  - on Vast also, per session: instance id, machine id, $/h and image.
- **The hardware rule (spec "The hardware check"):** Δ_hw = |full_loss
  (rehearse-m1-5070ti) − 6.455224567232022|. Batch 2 gains a cfc-s1 rerun iff
  batch 2's GPU model ≠ batch 1's and Δ_hw > 0.25 × noise₀. noise₀ always
  comes from batch 1's `m1-a0-cfc-s1`/`-s2`.
- **Commits** end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
  Work happens on branch `vast`, merged `--no-ff` into master after Task 11.

