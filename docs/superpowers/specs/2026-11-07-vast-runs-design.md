# Runs on rented Vast.ai GPUs

Status: approved by the user 2026-11-07, after brainstorming the same day.

## Why

Batch 0 (`rehearse-m1`) measured Kaggle's two T4s at ~9.5k tokens/s, about half
the speed the M1 spec guessed (§8.2). At that rate batch 1 (A0) takes ~55 h of
Kaggle GPU quota, which is two weeks at 30 h/week, and batch 2 takes roughly
fourteen weeks. On the user's own RTX 5070 Ti, Task 17's smoke measured the
same models at 40.8k tokens/s (CfC) and 31.7k tokens/s (transformer). A rented
5070 Ti on Vast.ai costs about US$0.27–0.41/h on demand. Batch 1 would then
take ~12.7 GPU-hours, about US$3.50–5.50, and running one run per GPU in
parallel would finish it in about 5 hours.

The user can afford that now. They want a second way to run a batch: rented
Vast GPUs when there's money, the Kaggle chain when there isn't.

## What the user decided

- **The GPU model is fixed per batch. The platform can change.** Every run in
  a batch uses one GPU model. A run, or the rest of a batch, may move between
  platforms partway through, but only to the same GPU model. A run started on
  Kaggle T4s can move to rented T4s on Vast, never to a 5070 Ti. This isn't a
  blanket rule either way: each move is checked for whether it would matter
  (see "Moving a run between platforms"), and if it would, the move doesn't
  happen. The Kaggle chain stays as it is and stays the fallback.
- **Batch 1 (A0) runs on three rented RTX 5070 Tis in parallel**, one run each:
  `m1-a0-cfc-s1`, `m1-a0-cfc-s2` and `m1-a0-xfmr`.
- **Walk away.** The user starts a batch and leaves. Nothing needs them until
  the results are in, and nothing can keep billing unnoticed.
- **Credentials on rented hosts are acceptable.** A Hugging Face token scoped
  to this project's repos may sit on a rented machine for the length of a run.
  The user has nothing else of value on HF and no billing details there.
- **Rerun across hardware only if it matters.** This is settled by the
  pre-registered rule in "The hardware check" below.

## Goals

1. Run a queued batch on Vast with the same results contract as Kaggle:
   `docs/results/runs/<name>/` (`final_eval.json`, `evals.csv`, `train.csv`,
   `export.json`), the final checkpoint in `HeyLain/deluge-runs`, and
   `scripts/m1_verdict.py` unchanged.
2. Runs in a batch go in parallel, one instance per run.
3. Unattended end to end, including the start (see "Starting a batch").
4. **No silent spend.** Every exit path destroys the instance. A watcher
   destroys anything left over, and a launch is refused if the batch cannot be
   paid for.
5. Resume after a lost host from the last uploaded checkpoint, the way the
   Kaggle chain resumes across sessions.
6. Every run records where it ran: platform, GPU model and count, driver,
   CUDA and torch versions, image digest, `micro_batch`, and the host and
   instance ids.

## Non-goals

- Picking a platform automatically, or moving a run automatically. The user
  picks the platform and approves each move.
- Moving a run to a different GPU model, ever.
- Multi-GPU instances or DDP. One GPU per run.
- Interruptible (spot) instances. On-demand only for now: a pause mid-run
  costs more in babysitting than spot saves at these prices. Revisit if
  batch 2 goes to Vast.
- Other providers (RunPod, Lambda and so on).
- Changing the Kaggle chain's behaviour. It must keep working exactly as now.

## Anti-goals: failures even if it "works"

- An instance still billing after its run finished, crashed or hung. That
  includes a *stopped* instance: Vast keeps billing disk on stopped instances,
  and a zero balance stops them rather than destroying them, so the balance
  can go negative.
- Two runs that are meant to be compared ending up on different software
  stacks: a different image, torch or CUDA version.
- HF storage creeping up from mid-run checkpoints: git LFS history counts
  against the 100 GB.
- A Kaggle API key or the Vast **account** key on a rented host.
- A rerun that quietly starts from step 0 when it should have resumed. The
  Kaggle chain refuses this (`session.py`, the handoff check), and Vast must
  too.

## Constraints

- **Money.** ~A$20/week ceiling, ~A$200/month for paid finals (memory). The
  user tops up Vast credit by hand. Cost is GPU-hours × $/h plus disk and
  bandwidth.
- **Vast facts** (from the docs, 2026-11-07):
  - A container gets `CONTAINER_ID` and `CONTAINER_API_KEY`. That key can only
    start, stop or destroy its own instance, so `vastai destroy instance
    $CONTAINER_ID` works from inside.
  - Stopped instances bill disk. A zero balance stops instances and doesn't
    destroy them.
  - Instances in the *offline* state (host gone) bill nothing.
  - Offers are searched with filters (`gpu_name`, `num_gpus`, `reliability`,
    `verified`) and sorted by price. Each offer id can create one instance.
- **Data.** `heylaine/deluge-long4k` lives on Kaggle as a private dataset:
  `train.bin` 4,800,004,230 B, `heldout.bin` 50,638,920 B, plus
  `provenance.json`. Rented hosts must not hold a Kaggle key (anti-goal).
- **Memory.** A 5070 Ti fits `micro_batch` 2 and not 4 (Task 17: every arm
  runs out of memory at 4). `micro_batch` is outside the config fingerprint,
  so a 2 with 32 accumulation steps is the same optimisation as Kaggle's 4
  split over two T4s. It keeps `global_batch_tokens` at 262,144.
- **Numerics.** fp16 everywhere, as on Kaggle, even though the 5070 Ti could
  do bf16. The attention backend pin (`deluge/model/mixers/attention.py`) must
  log once per run as on Kaggle.
- **The repo is public**, so a host clones the pinned commit with no
  credentials.
- **GitHub's cron is unreliable.** The `*/30` chain tick was seen to skip for
  70+ minutes on 2026-11-06. Anything the watcher does may be hours late, so
  hosts must look after themselves, and a late watcher may only cost time.

## How it works

### Starting a batch

The user appends the batch's runs to a Vast queue, committed in the repo (my
call: mirror `configs/chain/runs.yaml`, same entry fields, plus the platform's
choice of GPU), and pushes. The watcher's next tick launches every pending run
at once. A `workflow_dispatch` runs a tick immediately for an impatient
start. Starting is "push the queue", exactly as with Kaggle.

Run names stay global identities: a name done on either platform is never run
again under that name.

### Launching (watcher)

For each pending run:

1. Search on-demand offers: exact GPU model, one GPU, verified, reliability
   ≥ a configured floor, a driver new enough for the pinned image, and enough
   disk for the dataset plus two checkpoints. Sort by total $/h and take the
   cheapest that fits under a configured `max_dph`.
2. **Cost guard, before renting anything:** estimated cost of everything about
   to launch (expected hours from the measured tok/s, × $/h, × a safety
   factor) plus what is already running must fit in the current Vast balance.
   Otherwise launch nothing and fail the workflow, which emails the user.
3. Create the instance from the pinned image (by digest), passing the run
   spec, the HF token and nothing else secret. Record the instance id, offer,
   $/h and launch time in the Vast state file.

### On the instance (one run per instance)

The `session.py` shape, adapted:

1. Check the GPU is the one asked for. If not, upload a `session.json` saying
   so and destroy itself.
2. Clone the pinned commit and install it.
3. Download the dataset from a private HF mirror (see "Data") and check sizes
   and hashes against `provenance.json`.
4. If the HF scratch area holds a checkpoint for this run, resume from it. If
   the state says the run was already started and no checkpoint is there,
   refuse to start from step 0 (the Kaggle handoff rule).
5. Train with `micro_batch` set for the GPU and `deadline_minutes` set from the
   instance's time limit.
6. While training, upload the newest checkpoint and `log.jsonl` to the
   scratch area every ~30 min or so (builder's choice). Overwrite in place,
   keeping storage bounded (see "Checkpoints and storage").
7. At the end, whatever happened: upload `session.json` (exit code,
   tokens_seen, hardware record), `log.jsonl`, `final_eval.json` if any, and
   the newest checkpoint. Retry uploads a few times, then **destroy the
   instance whatever the upload result was**.
8. A hard wall-clock limit around everything, about 2× expected, set at
   launch. When it passes, a hung run gets killed, uploads what it can, and
   destroys the instance.

### Watching (watcher, each tick)

Per live Vast run, from the Vast account API plus the run's HF scratch area:

| Seen | Do |
|---|---|
| running, within its limit | nothing |
| running past limit + slack | destroy; treat as a crash |
| stopped (e.g. zero balance) | destroy; halt the Vast queue; email |
| offline for longer than N h | destroy; relaunch elsewhere (resume) |
| gone, `session.json` says done | record done (same `done` record shape, plus platform) |
| gone, says resumable / crashed | relaunch from scratch checkpoint, up to the chain's crash limit (`MAX_CRASHES` = 2 in a row with no progress) |
| gone, no `session.json` | treat as a crash |

Any instance carrying this project's label that the state doesn't know about
gets destroyed. That catches a launch whose state commit was lost.

### Export

The results contract is unchanged. Export learns a second source: for a
Vast-done run it reads `final_eval.json`, `log.jsonl` and the checkpoint from
the HF scratch area instead of the Kaggle kernel output. It writes the same
files and moves the final checkpoint to `<name>/` in `HeyLain/deluge-runs`.
`export.json` names the source, `vast:<instance id>` in place of
`source_kernel`. Then it deletes that run's scratch area.

### Data

One-time, before batch 1: mirror `deluge-long4k` (`train.bin`, `heldout.bin`,
`provenance.json`) into a private HF dataset repo, and verify it
byte-for-byte against the Kaggle copy. That's 4.85 GB of the 100 GB quota.
Hosts read it with the same scoped token.

### Checkpoints and storage

A checkpoint is ~1.32 GB. Mid-run uploads must not grow HF storage with
every upload: overwriting a file in a git-backed repo keeps the old LFS
objects. The builder picks the mechanism, for example a separate scratch repo
deleted after each run, or squashing history. The bound: per finished run, HF
holds its final checkpoint and nothing else.

### Credentials

- **On rented hosts:** one fine-grained HF token that can write to the scratch
  area and `deluge-runs` and read the data mirror. Nothing else. Vast's own
  per-instance key is injected by Vast.
- **In GitHub secrets only:** the Vast account key (`VAST_API_KEY`), the
  existing `HF_TOKEN`, and the Kaggle secrets.

## The hardware check (pre-registered, 2026-11-07)

Fixed before any batch-1 result exists.

1. Before batch 1, run `rehearse-m1-5070ti` on one rented 5070 Ti: the same
   model, train config, seed and data as batch 0's `rehearse-m1` (Kaggle T4
   ×2, `full_loss` 6.455224567232022), at `micro_batch` 2. It also serves as
   the Vast path's dress rehearsal, as batch 0 was for Kaggle. It must pass
   the same five checks batch 0 did (M1 plan, "After the plan" step 4), with
   the memory check at the 5070 Ti's limit.
2. Δ_hw = |full_loss(rehearse-m1-5070ti) − 6.455224567232022|.
3. After A0, with noise₀ as M1 spec §8.3 defines it: if batch 2 runs on a
   different GPU model from batch 1 **and** Δ_hw > 0.25 × noise₀, batch 2
   gains a rerun of `m1-a0-cfc-s1` on batch 2's hardware. The early A1 read and
   the LRU's "conv's worth" then use the rerun as their CfC baseline. Otherwise
   the early read uses batch 1's `m1-a0-cfc-s1` and reports Δ_hw beside it.
   **noise₀ always comes from batch 1's `m1-a0-cfc-s1`/`-s2`**, a same-hardware
   pair, even when the rerun is the baseline. Today `m1_verdict.py a1` with
   `--run m1-a0-cfc-s1=<rerun>` would recompute noise₀ from the rerun against
   batch 1's s2, which mixes hardware inside the noise estimate. So the script
   gains a way to replace the early read's baseline without touching noise₀,
   with tests (my call: the purpose of the rerun is a same-hardware
   comparison, and that applies to the noise unit too).
5. Δ_hw measures the whole platform: GPU, driver, CUDA, torch. That is the
   quantity the early read crosses anyway, because batch 2 on Kaggle would run
   Kaggle's stack. So it isn't separated into hardware and software parts.
4. Caveat, stated with the result: an 80-step gap bounds the hardware effect
   only at 80 steps.

Only the early, non-binding A1 read crosses batches. A0's rule compares only
batch 1's own runs, and A1's binding verdict compares only batch 2's.
The M1 spec §8.3 and plan step 5 get a dated amendment pointing here.

## Moving a run between platforms (phase 2)

Only between platforms with the same GPU model. In practice that means Kaggle
T4 ×2 → Vast T4, to finish a long Kaggle batch sooner.

**The move check: does the change matter?** For a platform setup to be
allowed as a move target (my proposal of what "checked" means):

1. Same GPU model. This is hard: if it fails, there is no check, just no.
2. A parity run: `rehearse-m1` on the target setup, compared with batch 0's
   Kaggle result, the same way as the hardware check. Δ_move must be
   ≤ 0.25 × the current noise unit (noise₀, or the batch's own seed noise once
   known). Before any noise unit exists, the user decides with Δ_move in
   front of them.
3. A setup that passes stays allowed: the same GPU model, GPU count and image
   digest. A change to any of them needs a new parity run (~US$0.20).
4. Every move is recorded in the run's history: from where to where, at which
   step, and the parity result it relied on. It is also reported beside that
   run's results.

Preference, my call: rent 2×T4 instances with DataParallel and `micro_batch`
4, mirroring Kaggle exactly. A single T4 with `micro_batch` 2 is acceptable
only if its own parity run passes.

**Mechanics:**
- the Kaggle chain hands a run off without marking it done;
- its newest checkpoint and `log.jsonl` go from the Kaggle output to the HF
  scratch area;
- the Vast watcher picks it up as a resume, with the same refuse-to-restart
  rule.

Moving back (Vast T4 → Kaggle) is the same in reverse.

**Phasing, my call:** batch 1 needs none of this. Phase 1 builds Vast runs and
the hardware check. Phase 2 builds moves and is planned before batch 2, and
only if batch 2 starts on Kaggle. The version logging in phase 1 is what
makes a phase-2 parity comparison interpretable.

## Batch 1, concretely

1. The user sets up Vast (below).
2. Build, test, mirror the data.
3. `rehearse-m1-5070ti`: one instance, ~15 min, about 10¢. Check it the way
   batch 0 was checked. Fix anything and rerun as `-2`.
4. Queue `m1-a0-cfc-s1`, `m1-a0-cfc-s2` and `m1-a0-xfmr`, all on 5070 Tis
   with the same image. Expect ~3.9 h / 3.9 h / 4.9 h including setup, and
   ~US$3.50–5.50 in total.
5. Once all three have exported: `m1_verdict.py a0` as the M1 plan says. The
   budgeting table in `docs/kaggle.md` gains a 5070 Ti column from
   `m1-a0-cfc-s1`'s `tokens_per_second`.

## The user's setup steps

1. Create a Vast.ai account and load credit (≥ US$10 covers the rehearsal,
   batch 1 and slack).
2. Create a Vast API key. `gh secret set VAST_API_KEY`.
3. Create the fine-grained HF token for hosts (scope above).
   `gh secret set HF_HOST_TOKEN`, or whatever the builder names it.

## Left to the builder

- Module and file layout, the queue and state file format, and whether the
  Vast tick shares `chain.yml` or gets its own workflow. It must not disturb
  the Kaggle chain's state or concurrency.
- Choosing the image, pinned by digest. It must carry the Task 17 local stack,
  torch 2.14.0+cu130, because the tok/s, memory and cost figures come from it.
  It must also run sm_75 for a rented T4. This is my call. The repo itself
  stays unpinned (`torch>=2.4`), so Kaggle's install is unchanged.
- Version logging on **both** platforms: torch, CUDA, driver, GPU name and
  count, recorded with every run (provenance only, no behaviour change).
  Today nothing records Kaggle's torch version.
- The offer filters' exact values, `max_dph`, the safety factor, the offline
  timeout N, and the upload cadence.
- The scratch-storage mechanism, within the bound above.
- How the host gets the run spec (env vars, or a rendered file as `kaggle.py`
  does).
- Tests: the watcher's decisions should be a pure function with a test per
  table row, as `deluge/chain/step.py` is.

My calls, which the user hasn't explicitly ruled on: the queue mirrors
`runs.yaml`; the watcher lives in GitHub Actions; on-demand only; the data is
mirrored to HF; the hardware rule's 0.25 × noise₀ threshold; the dress
rehearsal before batch 1; noise₀ from batch 1 even when the baseline is a
rerun; the image on the Task 17 stack; what a move check consists of
(parity run, 0.25 × noise threshold); 2×T4 preferred as a move target;
moves deferred to phase 2.
