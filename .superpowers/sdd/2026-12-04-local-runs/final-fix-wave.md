# Final review fix wave: the controller's rulings (binding)

Source: the final whole-branch review of e039507..a601001 (opus). Each item: the finding, then what to build. Tests for every item; real git where git is involved. Keep the state public (no paths, hostnames, user names, tokens).

## Important

**F1 (R32). A hung trainer is never detected.** While `proc.poll()` is None, heartbeats keep `updated` fresh, so a trainer stuck in a driver hang keeps `running` for two weeks.
Build: while training, if `runs/<name>/log.jsonl` has not been modified for `STALL = timedelta(minutes=30)` (measured from the later of the session's start and the log's last mtime, using the runner's clock and the file's mtime), the runner sets an alert once per session — `"<name>: no training progress for 30 min; killed the trainer"` — and kills the trainer with SIGKILL to its process group via a new idempotent `TrainProcess.kill()` (then `wait()` as usual). The session then goes through `after_session` as a crash (`stop_requested` False). Tests: a fake process whose log stops changing is killed after 30 fake minutes and the outcome is a crash/retry; a slow but advancing log is never killed; `TrainProcess.kill()` on the fixture trainer (which ignores nothing) returns a negative exit code and leaves no process.

**F2 (R33). The pinned commit can be one GitHub never receives.** `_start` pins `git rev-parse HEAD`, which can be the runner's own unpushed state commit; after a rebase or the conflict reset it exists nowhere, and the exporter's `git show <commit>:configs/local/runs.yaml` then fails forever.
Build: `Clone.head()` returns `git rev-parse origin/master` (the code and queue are identical; the runner's local commits only touch the state file). Real-git test: with an unpushed local state commit, `head()` equals origin's master, and that commit stays reachable from origin after a later push.

**F3 (R34). A corrupt state file silently resets the runner.** `read_state` returns `initial_state()` on any ValueError (a truncated write after a power cut, or a phone hand-edit typo), and the runner then pushes an empty state over the public `done` history.
Build: a missing file → `initial_state()`; an unreadable one → fall back to `git show HEAD:<STATE>`, then `git show origin/master:<STATE>`; only if all fail, `initial_state()` with an alert `"state file unreadable; started from an empty state"`. Write the state atomically (write a temp file in the same directory, `os.replace`). Real-git tests for each fallback.

**F4 (R35). A hand edit made while the runner is stopped is overwritten.** `run()` reads the working copy before any pull.
Build: `run()` pulls first (best effort), then reads the state. Real-git or fake test: an edit pushed to master while stopped survives the next start. Runbook: edit the state on master (from `~/dev/Deluge` or GitHub) only while the runner is stopped; it is picked up at the next start.

**F5 (R36). Crash retries are immediate; re-queued done names are skipped silently; no way to revive a failed run.**
Build: (a) after a `retry` outcome, wait before the next session: 10 min after the first crash in a row, 30 min after the second (in `poll_seconds` slices that end early on a stop; refresh `updated`/heartbeat as in F11). (b) `pick` (step.py) alerts once per name (via `skipped`, as R15) when a queued name is already in the local `done` list: `"<name>: already ran here; queue it under a new name"`. (c) The runner also treats a name that already has `docs/results/runs/<name>/` in its clone as taken. (d) Runbook: how to revive a failed run — copy `runs/<old>/` to `runs/<new>/` and queue `<new>` (it resumes from the copied checkpoint); fix the runbook line that says the "name already taken" email covers names finished here (it now does, via (b)). Tests for (a)–(c).

**F6 (R37). `status` misreports the queue and pending hand-offs.** `pending` holds done records, not names; "queue:" lists every entry but the live run; "exported" means only that export was asked.
Build: the queue left = entries whose names are not in done, pending or the live run; pending lines print names (with `finished` age); done lines say `failed`, `exported` (only if `docs/results/runs/<name>/export.json` exists in the clone) or `handed off`. Fix the test fixture to use real record shapes (built with step.py functions).

**F7 (R38). Hand-off uploads go through hf_xet, unpinned and with no time limit.** Bucket uploads always use hf_xet (HF_HUB_DISABLE_XET does not apply), hf_xet hung on this machine once, and `host.upload` has no limit and runs inside the training watch loop at heartbeats.
Build: (a) setup.sh pins `hf-xet==1.8.0` (as the Vast image did) and the runbook's version list says so. (b) Each hand-off upload runs in a child process (`sys.executable -m deluge.local.upload <bucket> <name> <files...>` or `multiprocessing` with the spawn context — your call) with `UPLOAD_LIMIT = timedelta(minutes=45)`; on timeout the child's process group is killed and the upload counts as failed (stays pending). The child uses the same token source and `HF_HUB_DISABLE_XET=1` env as the runner. (c) The runner logs each upload's duration (and the runbook's rehearsal checklist asks for it). Tests: a fake upload callable that hangs is cut off at the limit (fake clock or a short limit injected) and the record stays pending.

## Minor, fixed now

**F8 (R39).** `deluge-local.service`: add `RestartSteps=5` and `RestartMaxDelaySec=1h` (a crash loop must not push a "runner started" commit every minute). Runbook: a reboot or shutdown allows the user manager 120 s (not 300 s) — the trainer's save fits; the stop push is best effort.
**F9 (R40).** local-watch: run every 6 h (`cron: "41 3,9,15,21 * * *"`) with a 13 h silence limit (heartbeats every 6 h, F11 keeps pre-flight waits fresh), so a silent PC is reported within about a day despite GitHub's schedule lag. Update the tests and the runbook.
**F10 (R41).** `_public()` also strips `str(Path.home())` (replace with `~`).
**F11 (R42).** Every wait with a live run (pre-flight waits for low disk / wrong GPU / data, F5's crash backoff) refreshes `updated` with a heartbeat push every `HEARTBEAT`, so a specific alert is not followed by a misleading "silent" email.
**F12 (R43).** At `run()` start, a live run whose last history entry is still open (`end` null: the runner died — power cut, SIGKILL) is closed as a crash: `end` = now, `exit_code` null, the crash rule applied with the log's tokens (a pure step.py helper, tested). A run that takes the machine down on every start then fails after `MAX_CRASHES`.
**F13 (R44).** `import_check`: keep the child's stderr (include it in the raised error's message, truncated) and raise a clear error on empty stdout instead of IndexError; the runner logs it (not into the public state).
**F14 (R45).** Runbook: Setup includes "log in to Claude Code once (`claude` in a terminal) before enabling claude-remote"; cleaning a finished run uses `git -C ~/.local/share/deluge-local/clone worktree remove --force worktrees/<name>` (or `worktree prune` after `rm -rf`); while away, a `stopped` status is not alerted (a reboot that lands in Windows, or a runner that cannot start after a pushed code change) — check `status` from the phone every couple of days, and do not push untested changes to `deluge/local/` while away (the runner runs its clone's latest code on its next start).

## Parked (no change)

- `stopped` is never watched (R46): any rule that alerts on a long `stopped` would email nights-only users on every day off; the runbook (F14) tells the owner to check `status` every couple of days while away. Cost if wrong: a runner that cannot restart while away is found by the owner, not by email.
