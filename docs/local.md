# Running on your own PC

Batch 2 trains on this machine's RTX 5070 Ti, one run at a time, unattended.
A systemd user service, the runner (`python -m deluge.local run`), picks the
next run from `configs/local/runs.yaml`, trains it with the trainer, hands the
result off through the scratch bucket, and moves on. It works from its own
clone, `~/.local/share/deluge-local/clone`, so your own `~/dev/Deluge` is never
touched. A second service keeps Claude Remote Control running in
`~/dev/Deluge`, so you can use the Claude phone app while away.

**Cost.** Power is 33.88c/kWh. Batch 2 is about 90 GPU-hours. Only the GPU's
256 W was measured; the wall draw is an estimate of 0.35-0.45 kW, so about
31-41 kWh, roughly A$11-14 for the batch.

## Setup

Once:

```
~/dev/Deluge/ops/local/setup.sh
```

It clones the repo into `~/.local/share/deluge-local/clone` (with the `store`
credential helper), makes a venv there with the pinned versions (torch
2.14.0+cu130, triton 3.8.0, numpy 2.5.4, pyyaml 6.0.3, huggingface_hub 1.33.0
and hf-xet 1.8.0, as the Vast image had it: bucket uploads always go through
hf-xet), copies the two units into `~/.config/systemd/user/` and reloads
systemd. It enables and starts nothing, and it is safe to run again (an
existing clone and venv are reused). After pulling a change to a unit file, run
it again to copy the new one.

Then log in to Claude Code once (`claude` in a terminal) before enabling
claude-remote: the service cannot log in by itself. Then:

```
systemctl --user enable --now claude-remote
```

and check the BIOS has "Restore on AC power loss" set to power on. Linux
cannot see that setting; without it a power cut leaves the PC off.

Remote Control runs as a plain user service and needs no terminal (checked
2026-12-04: it connected, attached a session and stayed active), so no `tmux`
wrapper is used. Its output is a terminal UI, so `journalctl --user -u
claude-remote` shows its status lines mixed with escape codes. The phone app is
the real interface.

## Nights

At bedtime:

```
systemctl --user start deluge-local
```

The service is not enabled, so it does not start by itself. Rebooting into
Windows in the morning stops it cleanly: the trainer saves, the state says
`stopped`, and nothing alerts. A reboot or shutdown gives the user manager
120 s (not the unit's 300 s); the trainer's save fits in that. The `stopped`
push is best effort (the network may already be down), but it is committed in
the clone first, so the next start reads it and pushes it.

## Away

Before leaving:

```
systemctl --user enable --now deluge-local
```

It then starts at every login, so after any reboot that lands in Linux (SDDM
autologin) it resumes from the last checkpoint.

While away, a `stopped` status is never alerted: a reboot that lands in
Windows, or a runner that cannot start after a pushed code change, stays
quiet. So check `status` from the phone every couple of days (a Remote Control
session; if that is offline too, the PC is off or in Windows), and do not push
untested changes to `deluge/local/` while away: the runner runs its clone's
latest code on its next start, and each hand-off upload runs
`deluge/local/upload.py` and `deluge/vast/` from the clone as it is then.

Back home, if you want nights only again:

```
systemctl --user disable deluge-local
```

## Status

```
cd ~/dev/Deluge && .venv/bin/python -m deluge.local status
```

It prints the live run, its step, tokens seen, tokens/s and time left, the
queue left (entries not done, pending or live), pending hand-offs with how
long ago they finished, the alert and the last finished runs: `exported` once
the export workflow has committed the run's `export.json`, `handed off` before
that, or `failed`. A phone session can run it too.

To watch live:

```
journalctl --user -u deluge-local -f
tail -f ~/.local/share/deluge-local/runs/<name>/train.out
```

The runner owns `.github/local/state.json`. Edit it on master (from
`~/dev/Deluge` or GitHub) only while the runner is stopped; it is picked up at
the next start, since the runner pulls before it reads the state. A hand edit
made while it runs is overwritten. If the file is unreadable (a typo, bytes
that are not UTF-8), the runner falls back to the copy in its clone's last
commit. A typo pushed to master is in that commit too, since the runner pulls
before it reads: it then keeps its own state from before the pull, and alerts
that the edit was not applied (fix the edit and push it again, with the runner
stopped). Only if no copy is readable does it start from an empty state, with
an alert. (The file is public, so it holds names, commits, times and counts
only.)

## Adding a run from the phone

In a Remote Control session (approve each command in the app): edit
`configs/local/runs.yaml`, commit with a message starting `local:`, and push.
The runner pulls before it picks, so the run is taken after the current one.
A fix pushed mid-batch reaches the next run that starts, not one already
running. Run names must be unused across the Kaggle, Vast and local state
files, and must have no `docs/results/runs/<name>/`. A name that already ran
here is skipped without an email: to run it again, use a new name (below).

## Reviving a failed run

A failed run is never run again under its name. To give it another go from
its last checkpoint, copy its run directory to a new name first:

```
cp -r ~/.local/share/deluge-local/runs/<old> ~/.local/share/deluge-local/runs/<new>
```

then queue `<new>` (same model and train config) in `configs/local/runs.yaml`
and push. It resumes from the copied checkpoint in `runs/<new>/`, on the code
at master when it starts. Copy before queueing, or it may start from step 0.

## What each email means

GitHub emails you when `local-watch` fails. Each new alert emails once. The
alert text is also in `status`.

- **Gave up on a run:** the trainer crashed 3 times in a row without progress
  (the runner waits 10 min after the first crash and 30 min after the
  second). "the runner died mid-session" means the runner itself was cut off
  during each session (a power cut, or something taking the machine down).
  The run is marked failed and the runner moved on. Read
  `runs/<name>/train.out` and the journal; to retry it, see "Reviving a
  failed run".
- **No training progress for 30 min:** `log.jsonl` stopped changing (a driver
  hang, say). The runner killed the trainer and counts it as a crash, so it is
  retried from the last checkpoint.
- **Refused a run:** it will not start, and the message says why: a missing
  config, the code imports from outside the run's worktree, the state records a
  checkpoint but none is on disk, or no `final_eval.json` where one is needed.
- **Name already taken:** the run's name is used in the Kaggle or Vast state,
  or has results in `docs/results/runs/`. Rename it in `runs.yaml`. (A name
  that already ran here is skipped without an email.)
- **State file on master unreadable; kept the runner's last state:** a hand
  edit pushed to master did not parse. The runner went on from its state
  before the pull and pushed it over the edit. Stop the runner, redo the edit
  and push it again.
- **State file unreadable:** no readable state in the clone, its last commit
  or master, so the runner started from an empty state. The `done` history is
  still in git: with the runner stopped, restore the file from an earlier
  commit on master.
- **Hand-off pending 6 h:** a finished run has not reached the scratch bucket.
  The runner keeps retrying (each upload is cut off after 45 min); check the
  network and the Hub login.
- **Data failing its checksums:** the downloaded dataset does not match.
  Nothing trains until it does.
- **Data fetch failing for an hour:** the Hub or network is down.
- **Low disk (under 20 GB):** no new run starts. Clean `runs/` (below).
- **Wrong GPU:** the device is not the one the run asks for.
- **No sleep block:** `systemd-inhibit` failed, so the PC may suspend mid-run.
- **Runner restarted 3 times in 6 h:** systemd keeps bringing it back (each
  time a little later, up to 1 h apart), but something is crashing it. Read
  `journalctl --user -u deluge-local`. Starts after a clean stop (by hand, or
  a reboot) do not count.
- **Silent for 13 h:** the check, every 6 h, found `running` with no update
  for 13 h (the runner refreshes it at least every 6 h, also while it waits):
  the PC is off, stuck in Windows or crashed. If the BIOS setting is right,
  check the power.

## Stopping

```
systemctl --user stop deluge-local
```

The runner stops the trainer, which saves; the unit allows 300 s for that
(a reboot or shutdown, 120 s). State goes to `stopped` and the silence check
ignores it. If it was enabled for being away, also `systemctl --user disable
deluge-local`.

## Cleaning up

After the batch, once every run is handed off (`status` shows no pending
hand-offs and the checkpoints are in `HeyLain/deluge-runs`):

```
rm -rf ~/.local/share/deluge-local/runs/<name>
git -C ~/.local/share/deluge-local/clone worktree remove --force ~/.local/share/deluge-local/worktrees/<name>
```

The worktree goes through git so the clone forgets it too. If it was already
deleted with `rm -rf`, run `git -C ~/.local/share/deluge-local/clone worktree
prune`.

Keep `data/` (the dataset) unless the disk needs it. Whole removal: stop and
disable both services, delete `~/.config/systemd/user/deluge-local.service`
and `claude-remote.service`, run `systemctl --user daemon-reload`, then delete
`~/.local/share/deluge-local/`.

## Rehearsal

Run 2026-12-09 (`rehearse-local`: A0_scan_only, `configs/train/rehearse.yaml`,
80 steps, micro_batch 2, this PC's RTX 5070 Ti, driver 620.85.02). Every check
in plan Task 10 held.

| What | Measured |
|---|---|
| Dataset fetch (4.6 GB, first start) | about 3 min, start push to session 1 |
| Training rate | 39.5k tok/s (Vast's rented 5070 Ti: 21.9k) |
| Stop (`systemctl --user stop`) | 8 s, with a stop-point save at step 28, so session 2 resumed from 28, not 20 |
| Final eval | 197 s, against the 30 min stall limit |
| Session 2 (steps 28-80 plus evals) | 10 min wall, 587 s in the trainer |
| Hand-off upload (1.32 GB checkpoint) | 71 s (about 150 Mbit/s on a 200 Mbit/s uplink), against the 45 min limit |
| Export | `handed off` push 22:35:58 UTC, results and checkpoint committed by the following export run, scratch bucket empty after |
| `full_loss` | 6.4512, against `rehearse-m1-5070ti`'s 6.4493: +0.0019 (limit 0.02) |

State: `done` has `rehearse-local` with platform `local`, 2 sessions, exit codes
`[2, 0]`, no `failed`. The Hub's size and sha256 match `export.json`. The text
has no home path, username or hostname. `systemd-inhibit --list` showed
`deluge-local` (sleep:idle) while training, and nothing when stopped or idle.

Alert path: a pushed state with `"alert": "test alert"` failed `local-watch`
(which is what sends GitHub's email), and the revert passed. The failure was a
traceback: watch reads `alert["message"]`, and the runner always writes
`{"message": ..., "time": ...}`. To fake an alert by hand, use that object
form.
