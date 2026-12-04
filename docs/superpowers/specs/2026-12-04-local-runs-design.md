# Runs on the owner's own RTX 5070 Ti

Status: approved by the user 2026-12-04, after brainstorming the same day.

## Why

Batch 1 (A0) ran on three rented RTX 5070 Tis on Vast for US$4.03
(`docs/vast.md`). Batch 2 (A1) is far bigger: two screening runs and six dev
runs, about 89 GPU-hours at the owner's card's measured rates
(`docs/kaggle.md`, "Memory": CfC 40,768, conv 51,199, LRU 43,038 tok/s), and
~168 GPU-hours on a rented 5070 Ti, which runs every arm at ~53% of the
owner's card (`docs/vast.md`). On Vast that is about US$32 (≈ A$49). The user
cannot spare that now.

On the owner's card it costs power: ~90 h at an estimated 0.35–0.45 kW at the
wall is 31–41 kWh, about A$11–14 at the user's 33.88c/kWh. The wall draw is an
estimate; only the GPU's own draw was measured (256 W during the A0
diagnosis). Kaggle's free T4s were not chosen: batch 2 there is months of quota
and, by the hardware rule, would add a `m1-a0-cfc-s1` rerun.

## What the user decided

- **Batch 2 runs on the owner's own RTX 5070 Ti**, the same GPU model batch 1
  rented. By the pre-registered hardware rule (`docs/results/m1.md`,
  "Hardware"; noise₀ = 0.01) it gains no `m1-a0-cfc-s1` rerun.
- **When it runs.** For now, only at night: in the daytime the user is at uni
  and the PC is booted into Windows. Soon the user is away for two weeks, and
  it runs flat out for that whole time. After that it can run flat out.
- **Approach B** (below): the PC trains and hands each finished run to the
  existing export workflow through the scratch bucket, as the Vast runs did.
  The PC pushes only small state files to `master`; the workflow writes the
  results and the checkpoint.
- **A Claude Code Remote Control session starts automatically** in the repo,
  so the user can check on and fix things from the Claude phone app while
  away. Sessions from the phone run in the normal permission mode: the user
  approves each command.
- **Email alerts** through a GitHub workflow, as the existing ones email
  failures: within minutes for a failure the PC reports, within about a day
  for a PC that has gone silent.

## Goals

1. Run a queued batch on the owner's card, unattended, with the same results
   contract as Kaggle and Vast: `docs/results/runs/<name>/` (`final_eval.json`,
   `evals.csv`, `train.csv`, `platform.json`, `export.json`) and the newest
   checkpoint in `HeyLain/deluge-runs`, written by the existing exporter.
2. Stop and resume cleanly any number of times (nightly, or a reboot into
   Windows), losing at most the work since the last checkpoint (~10 min of a
   screening run, ~41 min of a dev run at the owner's card's rates).
3. Survive two weeks with nobody at the machine: a crash, a reboot or a power
   cut (if the BIOS powers back on) costs time, not the batch.
4. Let the user see where things stand from the phone: through the Remote
   Control session, a `status` command and the commits on GitHub.
5. Tell the user by email when something needs them.

## Non-goals

- Running two runs at once, or on more than one machine.
- Any change to training, the model, the configs or the verdict.
- Moving a run between the owner's card and Vast or Kaggle mid-run.
- Power capping or scheduling by tariff.
- Cleaning up a run's local files after export (the disk has ~380 GB free;
  batch 2 keeps ~21 GB; the user deletes them by hand).

## Anti-goals: failures even if it "works"

- **A run trained on code other than what it was queued with,** or a run whose
  sessions ran different code. Every session of a run uses the commit the run
  was pinned to at its first start.
- **Two writers of `docs/results/`.** Only the export workflow writes results;
  the PC never does.
- **Anything personal in the public repo.** State files and commit messages
  carry no hostname, username, home path, token or IP: the repo is public.
- **A stop counted as a crash,** or a crash retried forever: a broken run must
  not eat the two weeks.
- **A phone session's edits colliding with the runner,** or changing what a
  live run executes.
- **Silent death.** The PC stopping without the user being told within about a
  day.
- **A run restarted from step 0** after it has made progress: the same rule as
  the chain and Vast (a run that has handed off a checkpoint never starts
  over).

## Constraints

- The PC dual-boots. rEFInd's `default_selection` is `linux-zen` after 20 s,
  and SDDM logs the user into Hyprland automatically. Booting into Windows
  shuts Linux down, which signals every process.
- After an automatic login the GNOME keyring stays locked (CLAUDE.md, "Known
  quirks"). Nothing in the runner may need it. Git pushes through the `store`
  credential helper (`~/.git-credentials`), the Hugging Face CLI reads
  `~/.cache/huggingface/token`, and Claude Code reads
  `~/.claude/.credentials.json`: none of them uses the keyring.
- hypridle suspends the PC after 15 minutes idle (`~/.config/hypr/hypridle.conf`);
  it would freeze a run. Locking and turning the screen off are fine.
- `hf_xet` downloads hung at 0 B on this machine (2026-12-04); plain HTTP
  (`HF_HUB_DISABLE_XET=1`) worked.
- Training uses `.venv-cuda` (torch 2.14.0+cu130, the same torch as the Vast
  image) and `--micro-batch 2`, as batch 1 did. Peak reserved memory is ~11.8
  GiB of the card's 16 GiB.
- The trainer already resumes from the newest checkpoint in `--out`, and on
  SIGTERM it stops at a step boundary, saves and exits 2
  (`deluge/train/loop.py`). A dev step is ~6.4 s and a save ~1.3 GB.
- GitHub's scheduled workflows fire 5–24 h late here (`docs/vast.md`); a
  workflow triggered by a push starts at once. A push made with the workflow's
  own `GITHUB_TOKEN` triggers no workflow, but a push from the PC does.
- Run names are global across the Kaggle chain, Vast and this queue.

## Approaches

- **A. The PC exports its own runs.** The runner calls the exporter with a
  "local" source when a run finishes, and commits and pushes the results
  itself. Results land at once, with no dependence on GitHub Actions. But
  two machines would write `docs/results/` on `master`, and the export path
  would be new and untested until the first real run.
- **B. The PC hands finished runs to the export workflow (chosen).** The
  runner uploads a finished run's files to the scratch bucket and pushes a
  done record. That push triggers the export workflow, which exports it from
  scratch exactly as it exported batch 1's Vast runs, and sweeps the folder.
  One exporter, proven on four runs; the PC pushes only small state files.
  Results appear minutes after a run ends, and only when GitHub Actions is up:
  an outage delays them but loses nothing.
- **A bare script** looping over the eight runs, exported by hand later. It
  can neither run unattended for two weeks nor alert anyone. Rejected.

## How it works

### The pieces

| piece | where | what |
|---|---|---|
| queue | `configs/local/runs.yaml` | the runs, in order |
| state | `.github/local/state.json` | live run, done records, status, alert; committed by the PC |
| runner | `deluge/local/` (`python -m deluge.local`) | trains the queue, hands off, writes state |
| service | `ops/local/deluge-local.service` | the runner as a systemd user service |
| remote control | `ops/local/claude-remote.service` | `claude remote-control` in the repo, as a user service |
| alerts | `.github/workflows/local-watch.yml` | emails on an alert, and on silence |
| export | `deluge/chain/export.py`, `.github/workflows/export.yml` | learns local records; runs on a push of the local state |

### The queue

`configs/local/runs.yaml`, in the same shape as `configs/vast/runs.yaml` less
the Vast fields: `name`, `model`, `train`, `model_impl` (default
`deluge.model:build`), `data` (`<owner>/<repo>:train.bin`), `micro_batch`,
`export`. The runner takes runs in file order and skips a name already done or
live in the chain, Vast or local state (it refuses to start one and alerts).
Batch 2, concretely, all `data: HeyLain/deluge-long4k:train.bin`,
`micro_batch: 2`, `export: true`:

| # | name | model | train | ~hours |
|---|---|---|---|---|
| 1 | `m1-a1s-conv` | `A1_conv_baseline.yaml` | `screen.yaml` | 2.7 |
| 2 | `m1-a1s-lru` | `A1_lru_baseline.yaml` | `screen.yaml` | 3.2 |
| 3 | `m1-a1d-cfc-s1` | `A0_scan_only.yaml` | `dev.yaml` | 15.4 |
| 4 | `m1-a1d-conv-s1` | `A1_conv_baseline.yaml` | `dev.yaml` | 12.3 |
| 5 | `m1-a1d-cfc-s2` | `A0_scan_only.yaml` | `dev_seed2.yaml` | 15.4 |
| 6 | `m1-a1d-conv-s2` | `A1_conv_baseline.yaml` | `dev_seed2.yaml` | 12.3 |
| 7 | `m1-a1d-cfc-s3` | `A0_scan_only.yaml` | `dev_seed3.yaml` | 15.4 |
| 8 | `m1-a1d-conv-s3` | `A1_conv_baseline.yaml` | `dev_seed3.yaml` | 12.3 |

Screening first, so the early A1 read lands on the first night. The dev runs
alternate arms seed by seed, so a batch cut short still holds matched pairs.
That order is a call made in the design, not by the user. The names, models
and train configs are the M1 plan's (`docs/superpowers/plans/2026-10-05-m1.md`,
"After the plan", step 6).

### The runner, one run at a time

The runner lives in its own clone of the repo (under
`~/.local/share/deluge-local/`, the builder's choice of path), never the
user's `~/dev/Deluge`, which the phone sessions use. It runs with a virtual
environment of its own holding the same torch as `.venv-cuda` (2.14.0+cu130)
and `huggingface_hub` 1.33.0, so nothing done to `.venv-cuda` changes a live
run. It commits with the user's normal git identity. At start it waits for
the network (after an automatic login it may come up late), retrying rather
than failing. Before taking a new run it pulls `master`. With the queue empty
it reports `idle` and pulls every 30 min, so a run queued from a phone session
(edit `configs/local/runs.yaml`, push) starts by itself. For each run:

1. **Pin.** At the run's first start, record the commit `master` is at, and
   make a worktree of the clone at that commit, kept for the run's life.
   Every session of the run trains from that worktree. The trainer must
   import the worktree's `deluge`, not an editable install elsewhere; the
   runner checks `deluge.__file__` before training and refuses otherwise.
2. **Data.** Once per machine: download `train.bin`, `heldout.bin`,
   `provenance.json` and `checksums.json` from the dataset repo over plain
   HTTP and check them, as `deluge/vast/host.py` `fetch_data` does. Kept
   outside the clone and reused by every run.
3. **Train.** `python -m deluge.train` with the run's model and train config,
   `--data` the local `train.bin`, `--out` a per-run directory outside the
   worktree, `--micro-batch 2` and `--deadline-minutes 0`, under
   `systemd-inhibit --what=sleep:idle --mode=block`. The trainer resumes from
   the newest checkpoint in `--out` by itself.
4. **Decide**, from the exit code and progress (tokens seen, from `log.jsonl`):
   - **0:** done. Go to hand-off.
   - **2 because the runner was told to stop:** a stop, not a crash. Record it
     and exit.
   - **Anything else, or 2 with no stop asked:** a crash. Retry from the
     newest checkpoint. Three crashes in a row with no progress between them
     give up on the run: record it as failed, raise an alert, take the next
     run. Progress resets the count.
   - A run whose state says it has made progress, but whose `--out` holds no
     checkpoint, is not restarted from step 0. It fails with an alert.
5. **Hand off.** Upload to `HeyLain/deluge-scratch` under `<name>/`, with
   `deluge.vast.scratch.Scratch`: `final_eval.json`, `log.jsonl`,
   `provenance.json` and the newest `step-*.pt`. Only then append the done
   record to the state file and push it. A failed upload does not block the
   next run: the runner retries pending hand-offs between runs and at every
   heartbeat. It raises an alert if one has been pending for 6 h.

Only the final checkpoint is uploaded, never the periodic ones: the run's
`--out` on the local disk is what resumes it. Batch 2 uploads ~10.5 GB in all.

**Stopping.** `systemctl --user stop`, a reboot or a shutdown sends SIGTERM to
the runner. The runner passes it to the trainer, which saves and exits 2. The
runner records the stop and pushes it, best effort: the network may already be
gone. The service allows ~5 minutes to stop (`TimeoutStopSec`), enough for a
step and a save.

**Crash of the runner itself:** systemd restarts it (`Restart=on-failure`).
On start it reads its state, and a run that was live resumes where its `--out`
left it. Repeated restarts raise an alert.

### The state file

`.github/local/state.json`, committed and pushed by the runner to `master`,
pulling and retrying on conflict as `.github/export-commit.sh` does. Commit
messages start `local:`. It is public, so it holds no hostname, username,
path, token or IP. Roughly:

- `status`: `running` | `stopped` | `idle` (queue empty) | `done`;
- `updated`: an ISO time, refreshed at every event and every heartbeat;
- `run`: the live run (name, commit, sessions, crash streak, tokens seen,
  current step, tokens/s), or null;
- `pending`: names whose hand-off has not yet uploaded;
- `alert`: null, or a one-line message and its time;
- `done`: done records in the export's shape: `name`, `run_id`, `commit`,
  `sessions`, `finished`, `export`, `platform: "local"`, `gpu` (the device's
  model name), `history` (each session's start, end and exit code), plus
  `failed: true` for a run given up on.

It is pushed on each run start, finish, failure, stop and alert, and every 6 h
as a heartbeat: about four commits a day while running.

### Export

`deluge/chain/export.py` learns the third state file and the third platform:

- `read_done` also reads `.github/local/state.json`;
- a `local` record's files come from the scratch bucket, like a `vast` one's,
  and its checkpoint step waits for its results marker; the sweep deletes its
  folder once `export.json` is committed;
- `platform_info` adds `gpu` and `history`; `export.json`'s source is
  `local`;
- `pinned_entry` reads a local record's entry from `configs/local/runs.yaml`
  at the record's commit;
- a record with `failed: true` is not exported.

`export.yml` gains a `push` trigger on `.github/local/state.json` on `master`,
so a hand-off is exported within minutes, not hours. It keeps its schedule.

### Alerts

`.github/workflows/local-watch.yml`, which fails (and GitHub emails the user)
when:

- **on a push of the state file,** `alert` is set and differs from the
  previous commit's, so each new alert emails once, not at every heartbeat: a
  run given up on, a hand-off pending for 6 h, a name already taken, the data
  failing its checksums, the runner restarting repeatedly, or free disk under
  ~20 GB;
- **once a day,** `status` is `running` and `updated` is more than 24 h old:
  the PC has gone silent (powered off, stuck in Windows, crashed).

A stop leaves `status: stopped`, which the daily check ignores, so nights-only
use raises nothing. Before leaving the user starts it, and a reboot brings it
back (see "Operating it").

### Remote Control

`claude remote-control --name deluge --spawn same-dir` as a user service with
`WorkingDirectory` the user's `~/dev/Deluge`, `Restart=always`, starting at
login. New sessions use the default permission mode, so the user approves each
command from the app. It shares nothing with the runner but the repo's
remote: the runner trains from its own clone, so a phone session can edit,
commit and push in `~/dev/Deluge` without touching a live run. A fix pushed
mid-batch reaches the next run that starts, not one already pinned.

Whether `claude remote-control` runs with no terminal attached is unverified.
If it does not, the service runs it inside a detached `tmux` session.

### Operating it

- **`python -m deluge.local status`** prints the live run, its step, tokens
  seen, tokens/s and time left, the queue behind it, pending hand-offs, the
  alert and the last done records. It reads the local state and the live
  run's `log.jsonl`. A phone session can run it.
- **Nights:** `systemctl --user start deluge-local` at bedtime. A reboot into
  Windows in the morning stops it. The service is not enabled, so it does not
  start by itself in the evening.
- **Away:** `systemctl --user enable --now deluge-local` before leaving: it
  then starts at every login, so after any reboot that lands in Linux. Disable
  it on return if nights-only is wanted again.
- The user's own setup steps: install the two units (`ops/local/README.md`
  says how), enable `claude-remote`, and check the BIOS powers the PC back on
  after a power cut ("Restore on AC power loss"); that cannot be seen from
  Linux.

### Failure cases

| what happens | what the runner does | what the user sees |
|---|---|---|
| reboot into Windows / shutdown | trainer saves, exits 2; stop recorded | `status: stopped` |
| power cut, BIOS powers back on | boots Linux, logs in, service resumes from the last checkpoint | nothing |
| power cut, PC stays off | — | daily silence email |
| trainer crashes | retried from checkpoint; 3 in a row without progress: failed, next run | alert email |
| runner crashes | systemd restarts it; repeated: alert | alert email if repeated |
| hand-off upload fails | retried; pending 6 h: alert | alert email |
| export workflow fails | the existing export emails (overdue after 3 h) | GitHub email |
| suspend timer fires | blocked by the inhibitor | nothing |
| disk under ~20 GB | alert, and no new run starts | alert email |

## Testing

- The runner's decisions are a pure function, like `deluge/vast/step.py`:
  state + what happened → new state + actions. Unit tests cover each row of
  "Decide" and the failure table, against fakes for training, scratch and git.
- The export changes get the same tests the Vast record has: `due`, the
  sweep, `platform_info`, `export.json`'s source, a `failed` record skipped.
- A local rehearsal before batch 2, on the real machine: a short run
  (`rehearse.yaml`, 80 steps) through the whole path, stopped part-way and
  restarted, then handed off and exported by the workflow. It passes on the
  same criteria as `rehearse-m1-5070ti` (Vast plan, Task 12), plus: the stop
  was not counted as a crash, and the resumed run continued from the
  checkpoint.
- The alert workflow tested on a branch-free dry run: a state with an alert
  fails it; a stale `running` fails it; `stopped` passes.

## Left to the builder

- Paths for the clone, data and run directories, under
  `~/.local/share/deluge-local/`.
- The `status` output's layout.
- How the runner talks to the trainer (subprocess with the signal passed on),
  and how it detects progress (`log.jsonl` tokens, as `deluge/chain/session.py`
  `tokens_seen`).
- Reusing `deluge/chain/session.py` `train_command` and
  `deluge/vast/host.py` `fetch_data`, or factoring shared parts out.
- Whether the chain's and Vast's name checks also learn the local state (the
  chain is idle; Vast is the one that matters).
- The heartbeat interval (6 h proposed) and the disk threshold.

## Calls made in this design, not by the user

- The batch-2 order (screening first; dev runs alternating arms by seed).
- Three crashes without progress give up on a run. The chain and Vast halt
  after two (`MAX_CRASHES`), and the user resumes by hand; here nobody can for
  two weeks, so one more try, then the queue moves on.
- The runner's own clone and pinned worktrees.
- The heartbeat every 6 h through state commits (~4 commits a day).
- A failed run moves the queue on rather than halting it.
- `export.yml` triggered by a push of the local state.
