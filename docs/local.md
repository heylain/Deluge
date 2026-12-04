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
credential helper), makes a venv there with the pinned torch, triton, numpy,
pyyaml and huggingface_hub, copies the two units into `~/.config/systemd/user/`
and reloads systemd. It enables and starts nothing, and it is safe to run again
(an existing clone and venv are reused). After pulling a change to a unit file,
run it again to copy the new one.

Then:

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
`stopped`, and nothing alerts.

## Away

Before leaving:

```
systemctl --user enable --now deluge-local
```

It then starts at every login, so after any reboot that lands in Linux (SDDM
autologin) it resumes from the last checkpoint. Back home, if you want nights
only again:

```
systemctl --user disable deluge-local
```

## Status

```
cd ~/dev/Deluge && .venv/bin/python -m deluge.local status
```

It prints the live run, its step, tokens seen, tokens/s and time left, the
queue behind it, pending hand-offs, the alert and the last finished runs. A
phone session can run it too.

To watch live:

```
journalctl --user -u deluge-local -f
tail -f ~/.local/share/deluge-local/runs/<name>/train.out
```

The runner owns `.github/local/state.json`. Edit it by hand only while the
runner is stopped: a hand edit made during a run is overwritten. (The file is
public, so it holds names, commits, times and counts only.)

## Adding a run from the phone

In a Remote Control session (approve each command in the app): edit
`configs/local/runs.yaml`, commit with a message starting `local:`, and push.
The runner pulls before it picks, so the run is taken after the current one.
A fix pushed mid-batch reaches the next run that starts, not one already
running. Run names must be unused across the Kaggle, Vast and local state
files.

## What each email means

GitHub emails you when `local-watch` fails. Each new alert emails once. The
alert text is also in `status`.

- **Gave up on a run:** the trainer crashed 3 times in a row without progress.
  The run is marked failed and the runner moved on. Read
  `runs/<name>/train.out` and the journal.
- **Refused a run:** it will not start, and the message says why: a missing
  config, the code imports from outside the run's worktree, the state records a
  checkpoint but none is on disk, or no `final_eval.json` where one is needed.
- **Name already taken:** the run's name is used in the Kaggle or Vast state
  or already finished here. Rename it in `runs.yaml`.
- **Hand-off pending 6 h:** a finished run has not reached the scratch bucket.
  The runner keeps retrying; check the network and the Hub login.
- **Data failing its checksums:** the downloaded dataset does not match.
  Nothing trains until it does.
- **Data fetch failing for an hour:** the Hub or network is down.
- **Low disk (under 20 GB):** no new run starts. Clean `runs/` (below).
- **Wrong GPU:** the device is not the one the run asks for.
- **No sleep block:** `systemd-inhibit` failed, so the PC may suspend mid-run.
- **Runner restarted 3 times in 6 h:** systemd keeps bringing it back, but
  something is crashing it. Read `journalctl --user -u deluge-local`.
- **Silent for 24 h:** the daily check found `running` with no update for a
  day: the PC is off, stuck in Windows or crashed. If the BIOS setting is
  right, check the power.

## Stopping

```
systemctl --user stop deluge-local
```

The runner stops the trainer, which saves; allow up to 5 minutes. State goes
to `stopped` and the daily check ignores it. If it was enabled for being away,
also `systemctl --user disable deluge-local`.

## Cleaning up

After the batch, once every run is handed off (`status` shows no pending
hand-offs and the checkpoints are in `HeyLain/deluge-runs`):

```
rm -rf ~/.local/share/deluge-local/runs/<name> ~/.local/share/deluge-local/worktrees/<name>
```

Keep `data/` (the dataset) unless the disk needs it. Whole removal: stop and
disable both services, delete `~/.config/systemd/user/deluge-local.service`
and `claude-remote.service`, run `systemctl --user daemon-reload`, then delete
`~/.local/share/deluge-local/`.

## Rehearsal

Not yet run.
