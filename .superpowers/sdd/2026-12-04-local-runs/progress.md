# SDD ledger — plan: docs/superpowers/plans/2026-12-04-local-runs.md

Spec: docs/superpowers/specs/2026-12-04-local-runs-design.md (approved, e039507).
Branch `local` from master e039507, in place (not a worktree: the .venv editable install points at this checkout, as for the Vast plan). Plan committed on the branch as 56a7b2d.
User leaves 2026-12-19. Tasks 10 and 11 need the user's explicit yes (push to master, GPU, enabling services).
Baseline at 56a7b2d: .venv 837 passed 1 skipped; .venv-cuda 830 passed 8 skipped.
Execution order: 1, 2, 3, 4, 5, 7, 6, 8, 9, then 10 and 11 with the user (see R1).

## Pre-flight scan

| tasks | shared file / interface | found | ruling |
|---|---|---|---|
| 1 ↔ 2 | `taken_names` (local) → `pick(..., taken)` | consistent | — |
| 1 ↔ 7 | local state shape read by Vast `taken_names` and export `read_done` | consistent (pending holds done records; export reads `done` only) | — |
| 2 ↔ 3 | `initial_state()` used by `Clone.read_state` | consistent (3 after 2) | — |
| 2 ↔ 5 | `touch(progress)` merges `tokens_seen` into the live run; crash rule compares `session.tokens_seen > run["tokens_seen"]` | **conflict**: a heartbeat would raise `run["tokens_seen"]` mid-session, so a session that progressed then crashed reads as no progress | R2 |
| 2 ↔ 8 | `alert` shape: plan a string; spec "a one-line message and its time" | **conflict** with spec; a repeated identical message would never email again | R3 |
| 2 (self) | `done_record` gpu = entry's gpu; spec says device's model name | Vast's done records use the entry's `gpu` ("RTX 5070 Ti"), and the hardware rule compares runs by it | R4 |
| 3 (self) | `__init__(path, run_cmd)` but tests pass `sleep` through the constructor | interface lacks `sleep` | R5 |
| 4 ↔ 5 | `TrainProcess`, `import_check(python, worktree)` bound to `Callable[[Path], Path]` in 6 | consistent | — |
| 4 (self) | `stop()` SIGTERMs the trainer's process group | group signal also hits ptxas/helper children mid-JIT and can turn a clean save into a crash; trainer's own handler (loop.py:142) is what saves | R6 |
| 5 ↔ host | `host.upload` sleeps `BACKOFF_SECONDS * attempt` for real | tests with failing uploads would sleep 30 s each | R7 |
| 5 (self) | `test_one_run_end_to_end` push order omits `runner started`, which `run()` pushes first | internal inconsistency | R8 |
| 5 ↔ spec | spec retries pending hand-offs "between runs and at every heartbeat"; plan only between runs | gap | R9 |
| 5 ↔ spec | spec alerts on "the data failing its checksums"; plan retries every failed fetch silently | gap: a bad checksum would loop silently forever | R10 |
| 5 ↔ 6 | `gpu_name` bound to "torch's device name" in the runner process | importing torch / touching CUDA in the long-lived runner holds a context and RAM for weeks | R11 |
| 6 ↔ 7 | Task 6 binds `host.fetch_data` with a token param that Task 7 adds | ordering conflict | R1 |
| 6 (self) | `HF_HUB_DISABLE_XET` set via os.environ | huggingface_hub reads it at import; must be set before the import | R12 |
| 7 ↔ chain_workflow tests | `test_export_runs_hourly_and_by_hand_only` renamed | consistent | — |
| 8 (self) | push event compares `HEAD~1` | a push carrying several commits (backlog after a network outage) would miss an alert set in an earlier commit | R13 |
| 3 ↔ 10 | push_state rebase conflicts if a human edits state.json on master | Task 10 step 6 edits it with the runner stopped; otherwise only the runner writes it | R14 |
| 9 (self) | units, setup.sh, runbook; tests vs files | consistent | — |
| 10, 11 | real machine, master pushes | need the user's yes | stop and ask there |
| all | Python floor | pyproject `requires-python >=3.10`, workflows use 3.12 | code must run on 3.10+ |

## Rulings

- Ruling R1: execute Task 7 before Task 6 — Task 6 binds `fetch_data(..., token=...)`, which Task 7 adds — costs nothing if wrong (7 does not depend on 6).
- Ruling R2: `touch(progress)` stores heartbeat progress under `run["progress"]` (`step`, `tokens_seen`, `tokens_per_second`); `run["tokens_seen"]` changes only in `after_session` — keeps the crash rule's "progress since the last session" meaning — if wrong, status shows progress from a different key.
- Ruling R3: `alert` is `null` or `{"message": str, "time": iso}`; `set_alert` writes both; watch's `new_alert` fires when the object is set and differs from the previous one, returning its message — the spec says "a one-line message and its time", and a re-raised identical message must email again — costs a slightly larger state file.
- Ruling R4: done records' `gpu` is the entry's `gpu` string (as Vast's) — the runner has already checked the device matches it with `gpu_matches`, and m1 results compare runs by this string — platform.json says "RTX 5070 Ti" rather than torch's full name.
- Ruling R5: `Clone.__init__(self, path, run_cmd=subprocess.run, sleep=time.sleep)` — the plan's tests need it.
- Ruling R6: `TrainProcess.stop()` sends SIGTERM to the trainer's pid only; after the trainer exits, `wait()` sends SIGTERM to whatever is left of its process group (ignoring ProcessLookupError), then ends the holder — the trainer's handler is what saves — a leftover child lives a moment longer.
- Ruling R7: Task 5 tests monkeypatch `deluge.vast.host.BACKOFF_SECONDS` to 0 (or equivalent) — no real sleeps in tests.
- Ruling R8: the push order in `test_one_run_end_to_end` is `runner started`, `start <name>`, `session 1 of <name>`, `handoff <name>`, `handed off <name>` (then an idle push).
- Ruling R9: at each heartbeat while training, the runner also retries pending hand-offs and checks the 6 h pending alert — the spec says so — costs an upload during training (network only).
- Ruling R10: a `ValueError` from `fetch_data` (checksums/provenance mismatch) sets an alert once and keeps retrying at `IDLE_POLL`; any other exception (network) retries at `poll_seconds` silently — the spec lists checksum failure as an alert.
- Ruling R11: `gpu_name` in Task 6 runs `nvidia-smi --query-gpu=name --format=csv,noheader` (first line), not torch — keeps CUDA out of the long-lived runner.
- Ruling R12: `__main__` sets `HF_HUB_DISABLE_XET=1` before anything imports huggingface_hub (imports inside `run`).
- Ruling R13: on push, watch compares the state at `github.event.before` (missing, or all zeros → None) with HEAD; checkout uses `fetch-depth: 0` — a backlog push must not lose an alert — costs a full-history checkout.
- Ruling R14: no change to push_state; the runbook says the runner owns `.github/local/state.json` and it is edited by hand only while the runner is stopped — a hand edit during a run stalls state pushes until fixed (the daily silence check would then email).

## Progress
- Task 1: dispatched implementer (sonnet), BASE 56a7b2d, brief task-1-brief.md, report task-1-report.md
- Task 1: implementer DONE 7a071e5 (852 passed 1 skipped); reviewer dispatched (sonnet) on review-56a7b2d..7a071e5.diff
- Task 1: review ✅ Approved; minors (not fixed): redundant duplicate-name param case beside test_duplicate_names_name_the_second_entry; KeyError on a malformed hand-edited state (same as Vast); tick test not red on its own (collection error)
- Task 1: complete (commits 56a7b2d..7a071e5, review clean)
- Task 2: dispatched implementer (sonnet), BASE 7a071e5
- Task 2: implementer DONE c262f81 (871 passed 1 skipped); its calls: status idle after hand-off/failure, failed alert "<name>: gave up after 3 crashes in a row (last exit code N)"
- Task 2: reviewer dispatched (sonnet) on review-7a071e5..c262f81.diff
- Task 2: review Needs fixes — Important: pick's once-per-name taken alert flips between two taken names (new alert time each pick → an email every idle poll); partly ruling-mandated (R3 compared only the current message)
- Ruling R15: the state gains `"skipped": []`, the names already alerted as taken; `pick` alerts a taken name only if it is not in `skipped`, then appends it (one alert per name, ever) — replaces R3's taken-name clause — costs one more public list of run names
- Ruling R16: subagents end commits with the Co-Authored-By trailer their own harness gives them (not a fixed model name) — attribution stays accurate — cosmetic if wrong
- Task 2: minor (deferred): begin_session/after_session raise TypeError with no live run while refuse/handed_off tolerate it
- Task 2: minor (deferred): test_a_stop_is_never_a_crash starts at crash_streak 0, so "unchanged" is nearly vacuous; seed a prior crash
- Task 2: minor (deferred): hostname substring check in test_state_is_json_and_public fails on a very short hostname; lifecycle skips failed/alert paths
- Task 2: minor (deferred): failed-record + alert logic repeated in refuse and after_session; unused RESUMABLE import (noqa); loop-built asserts in test_progress_resets_the_crash_count
- Task 2: fix round 1 dispatched to the same implementer → 40865ce (872 passed 1 skipped); scoped re-review (haiku) on review-c262f81..40865ce.diff
- Task 2: fix round 1/5 (1 addressed, 0 open — pick taken-name alert flip; commits c262f81..40865ce)
- Task 2: minor (deferred): pick indexes new["skipped"] directly (KeyError on a pre-R15 state file) → carried into Task 3: read_state fills missing keys from initial_state()
- Task 2: minor (deferred): single alert slot — two different alerts between pushes, the first is overwritten (and a skipped taken name is then never announced)
- Task 2: minor (deferred): pick stops at the first pickable entry, so a taken name further down is only alerted when reached
- Task 2: complete (commits 7a071e5..40865ce, review clean)
- Task 3: dispatched implementer (sonnet), BASE 40865ce
- Task 3: implementer DONE 33e1996 (880 passed 1 skipped); its call: pull/push rounds use rebase.autoStash=true
- Task 3: reviewer dispatched (sonnet) on review-40865ce..33e1996.diff
- Task 3: review Needs fixes — Important 1: rebase.autoStash=true wedges the clone (pull exits 0 with an autostash conflict, unmerged files, every later pull fails; reproduced by reviewer). Important 2: a local state commit that conflicts with master is never recovered (every later push stacks on it and conflicts) — R14 accepted this
- Ruling R17 (replaces R14): the runner owns its clone and the state file is a full snapshot, so: no autostash; before a pull, uncommitted changes to tracked files are set aside with `git stash push -m "deluge-local: stray edits"` (never popped; recoverable by hand); a pull exiting 0 is checked for unmerged files and treated as a conflict if any; a conflict is aborted; in push_state a conflict then resets to origin/master (`git reset --hard origin/master`), rewrites the state from memory and commits it again, so the runner's state wins and the next round pushes; write errors (OSError) return False — a stuck clone must never wedge pushes for two weeks — a hand edit of the state file during a run is overwritten (runbook says so)
- Task 3: minor (deferred): worktree reuse check uses rev-parse HEAD in dest (a plain dir inside any repo passes; a deleted-but-registered worktree is never pruned); failures silent (stderr dropped)
- Task 3: fix round 1 → e42f412 (883 passed 1 skipped); scoped re-review (sonnet) on review-33e1996..e42f412.diff
- Task 3: fix round 1/5 (2 addressed, 0 open — autostash wedge; conflicting state commit never recovered; commits 33e1996..e42f412)
- Task 3: minor (deferred): no test that pull() itself returns False on a conflict; a stray untracked file colliding with an upstream file fails every pull (outside R17)
- Task 3: minor (deferred): test_a_racing_push_is_rebased_and_retried had noise (len(calls) guard, unasserted rev-parse) — check it survived the fix round
- Task 3: complete (commits 40865ce..e42f412, review clean)
- Task 4: dispatched implementer (sonnet), BASE e42f412
- Task 4: implementer DONE_WITH_CONCERNS 2c7df10 (891 passed 1 skipped); concerns are observations: the holder group-kill test cannot distinguish pid vs group kill here (sleep dies with systemd-inhibit); import_check failure test uses `false` as python since .venv has deluge installed
- Task 4: reviewer dispatched (sonnet) on review-e42f412..2c7df10.diff
- Task 4: review Approved with 1 Important — holder leaks (sleep block until reboot) if mkdir/open(log_path) raises in start() (process.py:53-56)
- Task 4: controller confirms two minors as real gaps and adds them to the round: (a) the test fixture kills only the holder pid, so a failed test leaves `sleep infinity` behind — violates the dispatch's binding "tests never leave processes behind"; (b) tests grep the global `systemd-inhibit --list` for `deluge-local`, so they fail or pass falsely while a real run is live — the phone sessions will run the suite during batch 2
- Task 4: minor (deferred): wait() has no try/finally; wait() before start() → AttributeError; a second wait() killpg's a reaped pid (guard with a flag); inhibited stays True if the holder dies later; import_check loses stderr and IndexError on empty stdout; no-op test line `p.cmd[0] = sys.executable`
- Task 4: note for Task 5: wait() blocks forever if the trainer ignores SIGTERM; systemd TimeoutStopSec + KillMode=mixed is the backstop
- Task 4: fix round 1 → 8b1e866 (892 passed 1 skipped); scoped re-review (haiku)
- Task 4: fix round 1/5 (3 addressed, 0 open — holder leak on failed start; fixture kills groups; unique lock why in tests; commits 2c7df10..8b1e866)
- Task 4: minor (deferred): _start_holder swallows OSError silently (Task 5 alerts on inhibited False, R23)
- Task 4: complete (commits e42f412..8b1e866, review clean)
- Rulings R18–R24 for Task 5 written to task-5-decisions.md: R18 provenance.json from the data dir (as Vast host.py:282), missing final_eval.json → refuse; R19 overdue pending alerts once per name per process; R20 stop handling, no upload after a stop; R21 small pure status helpers allowed in step.py; R22 pre-flight alerts not re-set; R23 alert when the sleep block failed; R24 refusal messages with no absolute paths
- Task 5: dispatched implementer (opus: integration of 4 modules, unattended for two weeks), BASE 8b1e866
- Task 5: implementer DONE_WITH_CONCERNS 0f646b2 (920 passed 1 skipped; runner.py 343 lines; step.py helpers set_status, close_session). Concerns are correctness → ruled before review:
- Ruling R25: "progress but no checkpoint → refuse" keys on checkpoints, not tokens: after each session the live run records `"checkpoint"` = the newest `step-*.pt` file name in its run dir (or None); pre-flight refuses only when the state names a checkpoint and the run dir holds none. A crash before the first checkpoint retries from step 0 under the normal crash rule — the spec's anti-goal is "a run that has a checkpoint never starts over"; the token rule failed a dev run on any crash in its first ~41 min — costs a duplicate step range in log.jsonl (as any resume already has)
- Ruling R26: data fetch failing with a non-checksum error for over 1 h → alert once (`"<repo>: data fetch failing since <time>: <error type>"`), retries continue — a missing token or mistyped repo must not retry silently for two weeks
- Ruling R27: request_stop() also forwards the stop to the live trainer at once (TrainProcess.stop() is a single os.kill, idempotent), so a stop arriving during an upload or a push still lets the trainer save within TimeoutStopSec
- Ruling R28: every git call in Clone gets a timeout (120 s); TimeoutExpired counts as a failure and never raises — a hung push must not block the loop for days
- Note for Task 6: `now` must be timezone-aware UTC
- Task 5: concerns fixed in 974b185 (926 passed 1 skipped; runner.py 378 lines). Its calls: a named checkpoint is never cleared, and is also recorded at each heartbeat (protects power-cut mid-session). Open concern: a git killed by the 120 s timeout could leave .git/index.lock → given to the reviewer as a named risk
- Task 5: reviewer dispatched (opus) on review-8b1e866..974b185.diff
- Task 5: review (opus) Needs fixes — Important: R27 forward + the loop's own proc.stop() send two SIGTERMs; the trainer restores the default SIGTERM action before its stop-point save (loop.py:227-232), so the second can kill it mid-save (atomic write, no corruption, but the save is lost); the instant-exit FakeProcess hides it
- Task 5: controller confirms Minor 2 as a real gap (R28 created it): a stale .git/index.lock fails every later index-touching git call forever, silently while idle (phone queue edits never arrive) → in the round: remove an index.lock older than the git timeout at the start of a pull/push (Clone owns the clone and runs git one call at a time)
- Task 5: minor (deferred): stop during _start's push still fetches; stop during the "session n" push still launches the trainer (wasted history entry, not a crash)
- Task 5: minor (deferred): R25 + token-based progress: crashes before the first checkpoint at drifting points reset the streak (bounded in expectation); consider "no newer checkpoint" = no progress
- Task 5: minor (deferred): a session left open by a runner death (SIGKILL/power loss) keeps end null forever; empty head() retries silently forever; host.upload inner retries continue after a stop; pending hand-offs take provenance from the shared data dir (wrong if datasets differ); test_a_live_run_ignores_queue_edits should also edit r1's own fields
- Task 5: fix round 1 → e2d258f (931 passed 1 skipped); scoped re-review (sonnet)
- Task 5: fix round 1/5 (2 addressed, 0 open — double SIGTERM mid-save; stale index.lock; commits 974b185..e2d258f)
- Task 5: minor (deferred): the runner test's signals==1 is enforced by FakeProcess itself (only calls==2 and the process test carry weight)
- Task 5: complete (commits 8b1e866..e2d258f, review clean after 1 round; concerns ruled R25–R28 before review)
- Task 7 (before 6, R1): dispatched implementer (sonnet), BASE e2d258f
- Task 7: implementer DONE dca0f24 (.venv 941/1, .venv-cuda 934/8); token tests not seen red first
- Task 7: reviewer dispatched (sonnet)
- Task 7: review ✅ Approved; minors (deferred): inline platform=="local" test in platform_info (an is_local helper); ragged docstring rewrap; a failed local record still makes main build the scratch bucket (harmless)
- Task 7: complete (commits e2d258f..dca0f24, review clean)
- Task 6: dispatched implementer (sonnet), BASE dca0f24
- Task 6: implementer DONE_WITH_CONCERNS a250b51 (948 passed 1 skipped); observations: build_runner (real wiring) untested (needs HF); render gained total_steps/batch_tokens kwargs
- Task 6: reviewer dispatched (sonnet)
- Task 6: review ✅ Approved (build_runner checked against every real signature by reading); minors (deferred): status imports deluge.train (numpy) via load_train_config; get_token() None → late KeyError at first fetch (surfaces only via R26 after 1 h); unused timedelta import; unsanitised run name in a read path; no smoke test of build_runner with fakes, of the worktree-first config, or of the no-log progress fallback
- Task 6: complete (commits dca0f24..a250b51, review clean)
- Task 8: dispatched implementer (sonnet), BASE a250b51
- Task 8: implementer DONE 10e0433 (956 passed 1 skipped); reviewer dispatched (sonnet)
- Task 8: review ✅ Approved; ⚠️ checked by controller: actions pinned @v4/@v5 like all 5 other workflows; pyyaml is a base dependency
- Task 8: minor (deferred): a corrupt state file or malformed alert crashes watch with a traceback (still emails, without alert text); after a force-push an unchanged standing alert emails again; the --event expression is not asserted by the workflow test; `assert third` is a dummy assertion
- Task 8: complete (commits a250b51..10e0433, review clean)
- Ruling R29: setup.sh installs the units by copying them (install -m 644) into ~/.config/systemd/user/, not symlinking — enabling a unit symlinked from outside the search path is fragile — costs re-running setup.sh after a unit edit
- Ruling R30: claude-remote.service sets Environment=PATH with %h/.local/bin first (the user manager's PATH lacks it, and claude, uv and gh live there)
- Ruling R31: Task 9 step 4 (remote control without a terminal) is run by the controller after the implementer, not by the subagent: it starts a session on the owner's account and needs the owner to look at the app; the implementer writes the direct form, and a tmux fallback only if the check fails
- Task 9: dispatched implementer (sonnet) for steps 1-3 and 5, BASE 10e0433
- Task 9: implementer DONE_WITH_CONCERNS 6aeae30 (960 passed 1 skipped; shellcheck not installed)
- Task 9 step 4 (controller, R31): systemd-run --user transient unit with the unit's PATH ran `claude remote-control --name deluge-check --spawn same-dir --permission-mode default` with no TTY: journal shows "Connected · Deluge · local", a session attached (capacity 1/32), is-active = active after 30 s; stopped cleanly, no leftover process. The direct form holds; no tmux fallback. App-side confirmation folded into Task 10 step 1.
- Task 9: runbook records the step 4 result (a601001); reviewer dispatched (sonnet)
- Task 9: review ✅ Approved; minors (deferred): uv --extra-index-url relies on the PyTorch index carrying numpy 2.5.4/triton 3.8.0 pins (it does today; --index-strategy unsafe-best-match would be robust); After=network-online.target is a no-op in user units; the runbook's Setup omits "log in to Claude Code once" (setup.sh says it); setup.sh fetches but does not fast-forward an existing clone; overlapping test regexes
- Task 9: complete (commits 10e0433..a601001, review clean)
- Final whole-branch review: dispatched (opus), merge-base e039507
- Final review (opus): Ready to merge "with fixes" — 0 Critical, 7 Important (hung trainer undetected; pinned commit may never reach origin; corrupt state resets runner; hand edit while stopped overwritten; immediate crash retries / silent skip of re-queued names; status misreports queue/pending; hf_xet uploads unpinned and unbounded), 8 Minor; declined-to-judge: hypridle.conf half-commented listeners, logind same-uid sleep inhibitors, keyring and network, chain name check, BIOS, Actions policy, trainer resume, Tasks 10-11, Remote Control security, test_local_process not run
- Rulings R32–R45 (fix wave, final-fix-wave.md): R32 stall 30 min → alert + SIGKILL as a crash; R33 pin origin/master; R34 state read falls back to git HEAD/origin, atomic writes; R35 pull before reading state at start; R36 crash backoff 10/30 min, alert on re-queued done names, results dir counts as taken, revive procedure in runbook; R37 status fixes; R38 hf-xet==1.8.0, uploads in a child process with a 45 min limit, durations logged; R39 RestartSteps/RestartMaxDelaySec, 120 s at reboot documented; R40 watch every 6 h with 13 h limit; R41 _public strips home; R42 waits refresh updated; R43 open session at start closed as a crash; R44 import_check keeps stderr; R45 runbook additions
- Ruling R46 (parked): `stopped` is never watched — alerting on a long stop would email nights-only users on every day off; the runbook tells the owner to check status every couple of days while away — costs: a runner that cannot restart while away is found by the owner, not by email
- Declined-to-judge rulings: hypridle.conf (17-26) has `#listener {` with active bodies — machine config outside the branch; the rehearsal observes whether suspend happens and whether the idle lock holds hypridle off; logind may ignore a user's own sleep block for that user's `systemctl suspend` — the `idle` half is what holds hypridle; rehearsal checks. Others accepted as out of scope.
- Final fix wave: dispatched ONE fixer (opus), FIX_BASE a601001
- 2026-12-04: usage limit reached; the fix-wave fixer was stopped mid-work (it had reached F7, the upload child). Commits after a601001 and uncommitted changes are as `git log a601001..HEAD` / `git status` show. Resume: check them against final-fix-wave.md F1–F14, finish the rest (a fresh fixer with final-fix-report.md if present), then ONE scoped re-review over a601001..HEAD, then finishing-a-development-branch (merge needs the user; push needs their yes), then Tasks 10–11 with the user.
- 2026-12-06 resume: the fixer had committed F1–F14 (763a995, 3473ec2, 56e81c0, c6933f8, 2e48c45) and left one uncommitted test tightening (old-log stall test: a trainer that writes nothing, plus the alert assert); suite 999 passed 1 skipped with it; controller committed it as-is. No final-fix-report.md was written.
- Fix wave check: every F item present except F5(b) (alert on a queued name already in local done); the runbook says such a name "is skipped without an email"
- Ruling R47 (replaces R36(b)): no alert for a queued name already in the local done list — the spec keeps finished entries in runs.yaml (file order, done names skipped), so R36(b) would email "already ran here" after every finished run; the revive procedure (R36(d), copy runs/<old>/ to runs/<new>/ and queue <new>) is the documented path — costs: an owner who re-queues a failed run under its old name sees it silently skipped, and finds out only from `status` (it is absent from the queue left) or the runbook
- Final fix wave: scoped re-review dispatched (opus) on review-a601001..dd64778.diff → final-fix-rereview.md
- Final fix wave re-review (opus): F1–F14 all ADDRESSED (F5(b) per R47); new breakage 0 Critical, 1 Important (N1), 7 Minor (N2–N8); full report final-fix-rereview.md
- Final: Ruling: N1 (pull-before-read lets a typo'd hand edit pushed to master reach HEAD and origin/master, so every F3 fallback reads the same bad file and the runner starts empty: pending hand-offs forgotten, live run failed, public done replaced; pre-pull state is at ORIG_HEAD) — real and load-bearing (the runbook tells the owner to hand-edit the state on master while away); no second fix wave, so it surfaces to the owner at finish with the proposed fix: read ORIG_HEAD's state first among the git fallbacks and treat UnicodeDecodeError as unreadable (N2), with real-git tests; not merged without their call — costs if wrong: one typo while away resets the runner; the done history survives in git and is restored by hand
- Final: parked — N2 (non-UTF-8 state file crash-loops the runner; was caught before) — Ruling: real, folded into N1's proposed fix (one except clause); atomic writes make it reachable only by a hand edit — costs: a crash loop the restart backoff slows to once an hour until the file is fixed
- Final: parked — N3 (a stop push that never landed makes a later hand edit conflict and be overwritten) — Ruling: real, needs a failed stop push and a hand edit together; the runbook's "edit only while stopped" is checkable on GitHub (the status there reads stopped) — costs: a lost hand edit, redone by hand
- Final: parked — N4 (after a conflicting pull a run can pin a newer commit than the queue entry it was picked from) — Ruling: real, narrow window; the runner's code and the entry agree unless the queue entry itself changed in that window — costs: a run whose recorded commit has a different queue line than the one it ran
- Final: parked — N5 (a final eval past the 30 min stall limit is killed every session; a later stall in the same run sends no new email) — Ruling: real but the eval is estimated at 7–10 min; carried into Task 10: the rehearsal records the final eval's wall time on this card — costs: a run failed after 3 kills if the estimate is wrong, caught at the rehearsal
- Final: parked — N6 (an uplink of ~4 Mbit/s or less never fits a checkpoint hand-off in 45 min; it stays pending forever) — Ruling: real; the rehearsal already records upload durations (F7c); carried into Task 10 — costs: hand-offs that never land, visible in status as pending
- Final: parked — N7 (killed between state write and commit → restarts from the older committed state, one spurious crash count) — Ruling: real, bounded (one crash count of MAX_CRASHES) — costs: a run that fails one crash early in a rare case
- Final: parked — N8 (a session left open by a dead runner is retried with no crash backoff) — Ruling: real, bounded by MAX_CRASHES — costs: a machine-killing run retries faster than the 10/30 min backoff before failing
- 2026-12-06: with the user's "merge and push latest", merged local --no-ff into master as 1f2bde8 (suite 999 passed 1 skipped before and after), pushed 6c00520..1f2bde8 (also carried e039507). N1/N2 still open (not fixed before merge). Branch local kept. Next: N1 fix if the user wants it, then Tasks 10–11 with the user.
- 2026-12-06: N1+N2 fixed on local (7a52344), the user's call: pull() records the pre-pull HEAD; read_state falls back working copy -> HEAD -> pre-pull HEAD (alert KEPT) -> origin/master -> empty (UNREADABLE); _git decodes with surrogateescape, _parse rejects non-UTF-8, read_text catches ValueError. Chose an explicit pre-pull HEAD over ORIG_HEAD (ORIG_HEAD can be stale from an old reset). Real-git tests (typo json + not-utf8 pushed to master, readable hand edit, non-UTF-8 at working copy and HEAD); each N2 guard mutation-checked. Runbook docs/local.md updated. Suites .venv 1003/1, .venv-cuda local 155. Not merged: awaiting the user.
- 2026-12-06: with the user's yes, merged local --no-ff into master as 2e7a662 (1003 passed 1 skipped), pushed. Next: Tasks 10-11 with the user.
- 2026-12-09: user's uplink 200 Mbit/s (eth NBN) → a 1.3 GB checkpoint ~1 min vs the 45 min UPLOAD_LIMIT; N6 closed for this line (rehearsal still records it). User said yes to Task 10 now.
- Task 10 (2026-12-09, user's yes): setup.sh ran; claude-remote enabled --now (journal: Attached, capacity 1/32; app confirmation asked of the user). Queued rehearse-local 09b5b46. Stop at step 27 → stop-point save step 28 (8 s), stopped pushed; session 2 resumed from 28 and finished; 39.5k tok/s; final eval 197 s (N5 clear); hand-off upload 71 s for 1.32 GB (N6 clear); export green, Hub sha/size match, scratch empty; full_loss 6.4512 vs 6.4493 (+0.0019); done: local, sessions 2, exits [2,0]; inhibitor seen while training only; no leak in state text. Step 6: test alert c8d0acf failed local-watch (via traceback: the plan's bare-string alert, watch expects {"message","time"}; Task 8 deferred minor), revert 4641568 passed. Runbook Rehearsal section + plan ticks committed. Runner stopped. Next: Task 11 (queue batch 2, user's yes).
- 2026-12-09: Task 11 step 1: batch 2 queued 2dd5ba4 (after 879a570: three export tests read the real local state by default; two runbook needles followed the replaced stub). User started the runner ~09:50 ACDT; m1-a1s-conv at 49.4k tok/s, ETA 2.8 h.
- 2026-12-09: false alert "runner restarted 3 times in 6 h" (local-watch failed on "runner started" push): note_start counted starts after clean stops (rehearsal start, resume, today's start). Fix ce58f14 (local, not pushed): a start finding status `stopped` does not count; test red without/green with; suite 1004/1. The alert stays in the live state until the next alert (watch emails only on change).
- 2026-12-09: ce58f14 pushed as 2909279 (user's yes). train.out was block-buffered (empty while running; rehearsal's appeared at exit): trainer now gets PYTHONUNBUFFERED=1, test red/green, pushed. Both take effect at the runner's next start.
- 2026-12-17: batch 2 complete. All eight runs done and exported (last export 83174ac, 2026-12-16 17:28 UTC). Exit codes all end in 0, earlier sessions are stops (2), no crashes and no failed runs. The runner is idle and `deluge-local` is disabled (manual starts). Training code is identical from dc70ad9 (batch 1) to a500f9d. Task 11 step 4: `m1_verdict.py a1` → **A1: GO** (gap +0.1197, noise at its 0.01 floor, bar 0.0115). Early read: conv +12.62 noise₀, LRU +0.33 noise₀. Prose and caveats written in docs/results/m1.md. Spec §13 and §16 updated, plan Task 11 ticked. Not committed: waiting for the user's yes.
- 2026-12-17: committed and pushed as 64f8946 (the user's yes). M1 done.
