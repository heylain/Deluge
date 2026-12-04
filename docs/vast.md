# Running on Vast.ai

Runs on rented GPUs, one instance per run, alongside the Kaggle chain
(`docs/kaggle.md`). A scheduled GitHub Action, `.github/workflows/vast.yml`,
works through `configs/vast/runs.yaml`: it rents the cheapest allowed offer
for each queued run, watches it, and destroys the instance when the session
ends. No machine of yours is involved. What Vast, the image and the Hub
actually do was measured in `docs/vast-spike.md`; this page is the operating
manual.

Credit is the limit, but not a hard floor. The account is credit-only with
no card behind it, yet the balance can go negative: at zero Vast stops
instances rather than destroying them, and a stopped instance keeps billing
disk (the spec's anti-goals). The spend guard below bounds the worst case, and
the watcher destroys a stopped instance on its next tick.

## One-time setup

Do this after the `vast` branch is merged to `master`. The workflow runs
only from `master` (a tick dispatched from another branch does nothing), and
`gh workflow run` cannot dispatch a workflow that is not on the default branch.

1. **Vast account and credit.** Add credit in the Vast console. Do not set up
   auto top-up: the guard below reads the balance, and an empty balance is the
   backstop (not a hard floor: see above).
2. **A restricted API key.** In the Vast console, create a key with only these
   categories: `instance_read`, `instance_write`, `user_read`, `misc` (search
   is `misc`; create and destroy are `instance_write`; listing is
   `instance_read`; the balance is `user_read`). The CLI route is
   `vastai create api-key --permission_file`, see "Restricted keys" in
   `docs/vast-spike.md`. Then:
   ```bash
   gh secret set VAST_API_KEY
   ```
3. **Mirror the data.** Instances fetch data from the Hub, not Kaggle. Dispatch
   once (it needs `KAGGLE_USERNAME`, `KAGGLE_KEY` and `HF_TOKEN`, already set
   for the chain and export):
   ```bash
   gh workflow run mirror-data.yml
   gh run watch
   ```
   It copies `heylaine/deluge-long4k` to the private dataset
   `HeyLain/deluge-long4k`, checks sizes and checksums, and creates the
   private scratch bucket `HeyLain/deluge-scratch`. Dispatch only; the three
   inputs (`kaggle`, `hf`, `scratch`) have those defaults. Do it before step 4:
   the Hub's token page can only pick the dataset once it exists.
4. **The instances' two tokens, `HF_HOST_TOKEN` and `HF_DATA_TOKEN`.** These
   are the only Hugging Face secrets an instance receives, so scope each
   narrowly. The Hub's token form applies one set of repository permissions to
   every repo selected, so one token cannot both write the bucket and only
   read the dataset: a host that could write the dataset repo could replace
   the training data together with its `checksums.json`. Make two
   **fine-grained** tokens on the Hub's token page, each with nothing
   account-wide:
   - `HF_HOST_TOKEN`: repository permissions on `HeyLain/deluge-scratch` (the
     bucket) only, read and write. The instance gets it as `HF_TOKEN`, and
     uploads checkpoints with it;
   - `HF_DATA_TOKEN`: repository permissions on `HeyLain/deluge-long4k` (the
     dataset) only, "Read contents of selected repos" and nothing else. The
     instance downloads the dataset with it, and never falls back to
     `HF_TOKEN`.

   Check each token before trusting it: `whoami`'s scoped list must hold
   exactly its one repo with the permissions above (plus the `user` entry with
   no permissions, which the Hub always lists) and empty global permissions.
   Print only the scopes, never the token. Then, for each:
   ```bash
   gh secret set HF_HOST_TOKEN
   gh secret set HF_DATA_TOKEN
   ```
   (`gh secret set` asks for the value on the terminal, so it is never on a
   command line.)
5. **Already in place** from the Kaggle side: `HF_TOKEN` (the watcher and the
   exporter read the scratch bucket with it) and the export setup in
   `docs/kaggle.md` ("Results and checkpoints").

## Queueing a batch

Append entries to `configs/vast/runs.yaml` and push to `master`. The next tick
(within 30 min; or dispatch one, below) pins each new run to the commit it
sees and starts it. Code pushed later affects only later runs. The file's
header documents every field:

```yaml
runs:
  - name: m1-a0-cfc-s1          # [a-z0-9-]; becomes the instance label deluge-<name>
    model: configs/ablations/A0_scan_only.yaml
    train: configs/train/dev.yaml
    data: HeyLain/deluge-long4k:train.bin    # or `synthetic`
    gpu: RTX 5070 Ti            # Vast's gpu_name; the run is pinned to this model
    num_gpus: 1                 # must be 1
    micro_batch: 2              # must divide 64; 2 on a 5070 Ti
    hours: 16                   # expected length; the limit is 2 x this
    export: true
```

(`model_impl` is optional and defaults to `deluge.model:build`.) A bad entry
is refused with a failed run and a message, and runs already in flight carry
on.

**Pick `hours` from a measured tokens/s,** not a guess:
`hours = total_tokens / tokens_per_second / 3600`, rounded up. A session is
destroyed at `limit_hours = 2 x hours` (plus 30 min slack for a session that
never reports), and the trainer stops 20 min before that to checkpoint, so a
too-small `hours` costs a relaunch from the checkpoint, not the run. A
too-large one raises the guard's worst case below.

**The spend guard.** Before renting anything, the watcher requires

```
sum over live and new runs of  limit_hours x dph   <=   Vast balance (credit)
```

where `limit_hours` is 2 x the entry's `hours` and `dph` is the chosen offer's
`dph_total` (GPU plus disk; bandwidth is billed on top and capped by the offer
filters, so it is not in the sum). All or none: if the batch does not fit,
nothing launches and the workflow fails ("balance $X, but $Y needed ... Top
up; the next tick tries again"). Example, with the cheapest 5070 Ti offer
seen, $0.1711/h (`docs/vast-spike.md`, Part B): three runs of `hours: 16` is
3 x 32 x 0.1711 = $16.43, so the credit must be at least that, even though
the runs are expected to cost half. The real `dph` is whatever offer is
cheapest when it launches, up to `max_dph` in `configs/vast/vast.yaml`
($0.60); a run waits if nothing is under that, and the workflow fails once if
it has waited 6 h.

**Names are global, but only the Vast side enforces it.** The watcher refuses
a queue name that is done or live in the Kaggle chain. The Kaggle chain does
not read `.github/vast/state.json`, so **never queue on Kaggle a name the
vast queue has run or holds.** A name already done never runs again; rename to
rerun. A refused name is reported once, then stays quiet.

## Watching

- **State:** `.github/vast/state.json`; its `git log` is the watcher's
  history (commits read `vast: launched <run> (session N)`, `done`,
  `destroyed`, `now halted`). The bot commits to `master`, so
  `git pull --rebase` before you push.
- **Tick now** instead of waiting for the half-hourly schedule (minutes 7 and
  37):
  ```bash
  gh workflow run vast.yml -f command=tick
  gh run watch
  ```
- **Results** arrive in `docs/results/runs/<name>/` (as on Kaggle, plus a
  `platform.json` with the GPU, image and instance history) from the hourly
  `export.yml`, which reads Vast runs from the scratch bucket. Hurry it with
  `gh workflow run export.yml`. Export deletes a run's scratch folder only
  on the hourly run **after** its `export.json` is committed, about an hour
  after the export itself, not in the run that exports it.
- **A run with `export: false` keeps its scratch folder:** export never
  touches it, so delete the folder `<name>/` of the scratch bucket
  `HeyLain/deluge-scratch` by hand when you are done with it, on the bucket's
  page on the Hub, or in Python with this repo's
  `Scratch("HeyLain/deluge-scratch", HfApi()).delete_run("<name>")`
  (`deluge/vast/scratch.py`; `HfApi()` reads `HF_TOKEN`).
- **When it emails you.** A failed `vast` run means something needs you:
  - *Run halted* (two failed sessions in a row without progress, or no GPU
    of the right model on three machines in a row): look at the run's
    `log.jsonl` in the scratch bucket. A run is pinned to the commit it
    started at, so a resume reruns the same code: it helps only when the
    cause was outside the code (the market, a bad host, credit), with
    `gh workflow run vast.yml -f command=resume`. A fix in the code needs
    the run renamed and queued again, so that it starts at a commit with the
    fix.
  - *Stopped with a low balance* (below `low_balance`, $1.00): Vast stopped
    an instance, so every instance is destroyed and the queue is halted. Top
    up, then `-f command=resume`.
  - *Balance too low for the batch*: top up; the next tick retries.
  - *No offer for 6 h*: a run found no allowed offer for 6 h. The message
    says whether Vast lists no offers of that GPU at all (a typo in `gpu`?)
    or how many are over `max_dph` or on machines the run excludes. Said once
    per wait; the run keeps waiting.
  - *Destroy not confirmed*: an instance is still listed; the next tick
    tries again. If it persists, see the last resort below.
  - *Reads failing for 6 ticks* (about 3 h): Vast or the Hub is down; it
    recovers on its own.
  - *Queue did not load*, or *name taken in the Kaggle chain*: fix the entry.
- Every instance destroys itself on every exit path of its own bootstrap, and
  the watcher destroys any instance it does not hold in its state, so an
  instance outliving its run is a bug to report, not a state to expect.

## Stopping everything

```bash
gh workflow run vast.yml -f command=halt
```

This destroys every instance labelled `deluge-` and sets the status to
halted, so scheduled ticks launch nothing. A halted run keeps its checkpoint
in scratch; `-f command=resume` carries on from it (a run refuses to start
from step 0 once a checkpoint of it has reached scratch).

**Check the halt actually ran.** Runs of the workflow wait for each other
(concurrency group `vast`), and GitHub keeps only the newest pending one: a
scheduled tick queued while your halt waits cancels the halt. So after
dispatching, check with `gh run list --workflow vast.yml` that the halt ran
rather than showing as cancelled, and dispatch it again if it was cancelled.

**Check the run went green.** If Vast or the scratch bucket could not be read
when the halt ran, it exits 1 (a red run) with `halt not done: ... dispatch it
again`. It records the halted status, so nothing new launches, and each later
tick that can read destroys what the halt could not; dispatching the halt
again does it sooner. A `resume` on a failed read also exits 1 and changes
nothing.

**Last resort,** if the workflow cannot do it:
```bash
vastai destroy instance <id> -y
```
Without `-y` it prints `Aborted.`, exits 0 and destroys nothing (V3 in
`docs/vast-spike.md`). Or use the Vast console. Confirm with
`vastai show instances`; a destroyed instance is simply absent from the list.
The CLI reads `VAST_API_KEY` from the environment.

## What a run costs

| | tokens/s | $/h | source |
|---|---|---|---|
| 5070 Ti, `A0_scan_only` | 40,768 | | `docs/kaggle.md`, "Memory" (local smoke, 2026-11-05, fp16, `seq_len` 4096) |
| 5070 Ti, `A1_conv_baseline` | 51,199 | | same |
| 5070 Ti, `A1_lru_baseline` | 43,038 | | same |
| 5070 Ti, `A0_transformer_baseline` | 31,680 | | same |
| Kaggle 2xT4, `A0_scan_only` | ~9.5k | free tier | batch 0, `docs/results/runs/rehearse-m1/train.csv` (median of 80 steps; 6.4k to 10.6k, warm-up included) |
| Vast RTX 5070 Ti, rented | | 0.171 to 0.30 | `docs/vast-spike.md`, market snapshot 2026-12-01: 17 of 23 verified single-GPU offers; the rest 0.41 to 1.49; includes 40 GB disk; bandwidth on top at $2.6 to 80/TB |
| Vast RTX 5070 Ti, rented, `A0_scan_only` | 21,916 | 0.171 | `rehearse-m1-5070ti`, `docs/results/runs/rehearse-m1-5070ti/train.csv` (median of 80 steps; 21.7k to 21.9k after step 10), machine 30010, 2026-12-03 |
| Vast RTX 5070 Ti, rented, `A0_scan_only` | 21,840 | 0.171 | `m1-a0-cfc-s1`, median of 1,907 steps after step 20, machine 28852 (Xeon E5-2630 v3), 2026-12-04 |
| Vast RTX 5070 Ti, rented, `A0_scan_only` | 22,225 | 0.171 | `m1-a0-cfc-s2`, same, machine 28075 (Xeon E5-2687W v4); 20.4k to 24.2k (p10 to p90) |
| Vast RTX 5070 Ti, rented, `A0_transformer_baseline` | 16,476 | 0.171 | `m1-a0-xfmr`, same, machine 27960 (Xeon E5-2620 v3) |

**A rented 5070 Ti ran `A0_scan_only` at 54% of the owner's card** (21,916
against 40,768 tok/s), at the same peak memory (11.78 GiB reserved). That is one
host. Its CPU is a Xeon E5-1650 v3 (Haswell, 2014, 3 effective cores) and its
GPU is capped at 250 W. The owner's machine has an i7-14700KF and a 300 W cap.
The first guess was that the scan's inter-chunk loop
(`deluge/kernels/head_scan.py`) is kernel-launch bound, so a step's time
follows the host CPU's single-thread speed. Batch 1 does not support it: the
transformer, which has no scan, also ran at 52% of the owner's card (16,476
against 31,680), and three hosts with Xeons from 3.2 to 3.8 GHz gave the scan
the same rate (21.8k to 22.2k, 54% each). The cause is not known. Plan on
~53% of the local rate for every arm, and re-measure from the first rented
run.

What batch 1 cost (`show invoices-v1 --charges`): **$4.03** for three runs,
each finished in one session. `m1-a0-cfc-s1` and `-s2` were $1.214 each (6.62 h
of GPU at $0.160/h = $1.06, disk $0.074, bandwidth $0.08: 5.0 GB down, 15.3 GB
up) and `m1-a0-xfmr` was $1.605 (8.79 h of GPU = $1.406, disk $0.10,
bandwidth $0.10: 5.1 GB down, 20.3 GB up). Credit went from $17.85 to $13.82.

What the rehearsal cost: $0.109 for 0.51 h of GPU (`show invoices-v1
--charges`). That is GPU $0.082 at $0.160/h, disk $0.006, and bandwidth $0.021
(4.8 GB down, 0.4 GB up). As arithmetic at the rented rate, a 500M-token
screening arm is 5e8 / 21,916 / 3600 = 6.3 h of training, about $1.08 at
$0.171/h. The 2.26B-token dev budget (`configs/train/dev.yaml`) is 28.6 h,
about $4.90 at $0.171/h and $8.59 at $0.30/h. On 2xT4 at ~9.5k it would be
about 66 h. Those figures leave out bandwidth. A long run moves about 20 GB,
which costs up to ~$1.40 on the priciest hosts in the market snapshot
(`docs/vast-spike.md`) and less under `max_inet_cost` ($0.01/GB each way).
They also leave out evals: after the last step, the eval and the final eval took 6.4 min.
`log.jsonl` and `train.csv` record `tokens_per_second` every step: re-derive
this table from the rented run before sizing a batch.

## The hardware rule

Batch 1 runs on rented RTX 5070 Tis and batch 2 may run on a Kaggle T4, so the
early A1 read can compare runs from different hardware. The rule is in the M1
design's amendment of 2026-11-07
(`docs/superpowers/specs/2026-10-01-m1-design.md`, the Early A1 read):
`rehearse-m1-5070ti` against batch 0's loss gives
`Δ_hw = |full_loss(rehearse-m1-5070ti) - 6.455224567232022|`, and batch 2
gains a `cfc-s1` rerun iff its GPU model differs from batch 1's and
`Δ_hw > 0.25 x noise₀`. So pin `gpu:` per batch and do not mix models inside
one. See also `docs/superpowers/specs/2026-11-07-vast-runs-design.md`.
