# Task 7 report: the tick and its workflow

Status: DONE_WITH_CONCERNS (concerns are open questions the brief and rulings didn't settle, not known defects)
Commit: 474ff2c `vast: tick and workflow` (BASE a9c71c1)

## What I implemented

`deluge/vast/tick.py`:
- `tick(api, scratch, state_path, queue_path, chain_state_path, config, now, command, commit, host_token, *, repo, sleep=time.sleep) -> (code, message)`.
- `_Tick`, a small class for one tick's I/O. It records the runs launched, the instances destroyed and the Fails.
- `api_error`, `taken_names`, `describe` and `main` (the CLI).

The tick does this, in order:
1. **Reads.** It calls `api.balance()`, `api.instances(label)` and `scratch.session(name)` for every run in `state["runs"]`. Halted runs and runs awaiting an instance are included, which is the brief's "every live run" taken literally.
   - **Any exception** from these reads (Ruling 19) is handled by `api_error`. It prints `[vast] read failed: <Type>: <msg>`, raises `api_errors` by 1 (a missing key reads as 0), changes nothing else (no decide, destroy or launch, and no queue load), and fails once at `MAX_API_ERRORS`.
   - A tick whose reads succeed resets `api_errors` to 0, but only when the key is present, so `initial_state()` stays unchanged.
2. **Queue.** It loads the queue only when the watcher could start a run: `command == "resume"`, or `tick` while the state is `active`.
   - A queue that fails to load is a `Fail`, never a crash. That tick uses an empty queue, so live runs are still observed and settled.
3. **Taken names.** It reads the Kaggle chain state: every `done` name, plus `run.name` when the chain has a run.
4. **Decide.** It calls `decide(...)` with the balance and the now-aware `now`.
5. **Destroys first** (Ruling 20).
   - It calls `destroy` for each one. Any exception is printed and then ignored, because the list decides.
   - It then lists up to 3 times, sleeping 20 s between listings, and only when ids are still listed.
   - An id absent from a listing counts as done for good. A listing that errors confirms nothing.
   - Ids still listed give `Fail("destroy not confirmed: instance(s) … still listed after 3 listings")`. The state is untouched, so rows 12, 13 and 17 retry on the next tick.
6. **Launches** (Rulings 21 and 22).
   - For each `Launch`, it calls `api.offers(gpu, num_gpus, config)` and takes the cheapest offer that is under `max_dph`, not on an excluded machine, and not already chosen for another run in the same tick.
   - It then calls `affordable` once, on the post-decide state, for all the chosen launches together.
   - If they don't fit: no launches, and `Fail("balance $X, but $Y needed … launched none of …")`.
   - Otherwise it calls `create` for each run with:
     - label `<label>-<name>`, `config.image`, `config.disk_gb` and `ENTRYPOINT`;
     - an env of exactly 3 keys: `DELUGE_BOOT_B64`, `DELUGE_RUN_B64`, `HF_TOKEN`.
   - The spec is `{run: entry + commit + run_id, session, first, repo, scratch_bucket, data_repo, machine_id (the offer's), upload_minutes, deadline_minutes}`.
   - On success it records `instance_id`, `machine_id`, `dph` and `launched_at` (via `_iso`) and appends a `history` entry.
   - A create (or render) that raises leaves the run awaiting an instance. It is printed and becomes a Fail at the end; the other launches go on.
7. **State and exit.**
   - The state is written only if it changed.
   - The commit message reads `vast: launched …; done …; destroyed name (id); now <status>`. It falls back to `Vast API error n/6`, then `needs attention`, then `state updated`. Every Fail reason goes in the body.
   - Every Fail is printed to stderr. The exit code is 1 if there were any Fails.
   - The host token is replaced by `***` in every printed error, every Fail line and the commit message.

**CLI.** `python -m deluge.vast.tick --command {tick,resume,halt} --state --queue --config --chain-state --commit (default GITHUB_SHA) --message-file`.
- It requires `GITHUB_REPOSITORY`, `HF_TOKEN` and `HF_HOST_TOKEN`. When one is missing, `parser.error` names the variable and never prints a value.
- It builds `VastCLI()` and `Scratch(config["scratch_bucket"], HfApi(token=HF_TOKEN))`, importing HfApi lazily.

**Workflow and state.**
- `.github/workflows/vast.yml` follows chain.yml:
  - cron `7,37 * * * *` plus dispatch with `[tick, resume, halt]`;
  - concurrency group `vast`, not cancelling in progress;
  - `contents: write`, master only, `ref: master`, `fetch-depth: 0`;
  - the brief's pip line;
  - secrets only as env values, and only on the Tick step;
  - commit `.github/vast/state.json` only, with the pull-rebase retry loop;
  - a failing step when the tick's code is non-zero.
- `.github/vast/state.json` is `initial_state()`.

### Decisions the brief and rulings didn't settle
1. **`repo` is a keyword-only argument of `tick`.** The brief's signature has no repo; `main` passes `GITHUB_REPOSITORY`. `sleep` is also keyword-only, so tests don't wait 20 s.
2. **Interpreting "load the queue only when there are idle entries".** You can't know about idle entries without parsing the queue. Instead the tick loads it only when the watcher is active or resuming, and a load failure is a Fail rather than a crash. That meets the stated goal ("a typo can't stall live runs"). The Fail repeats every tick until the queue is fixed, which is one email per tick, like the chain's crash on a broken queue.
3. **No allowed offer** (all are over `max_dph`, on excluded machines, or already chosen this tick): the tick prints a line to stdout and the run waits. This is not a Fail. See concerns.
4. **An offer search that raises** is a Fail for that run (it waits); other runs still launch. This mirrors Ruling 21. It is not counted as an API error, because decide's changes and the destroys have already happened by then.
5. **No offer is used twice in one tick.** Batch 1 launches 3 runs on the same GPU model, and the per-run searches return the same list.
6. **Rounding.** `limit_minutes = round(limit_hours × 60)`, an int, and `deadline_minutes = limit_minutes − 20`. That gives `timeout … 468m` rather than `468.0m`.
7. **`data_repo`** is the `<owner>/<repo>` part of `entry.data`, or `None` for `synthetic`; the host doesn't read it in that case.
8. **Launches still go ahead when a destroy is unconfirmed.** Ruling 20 orders destroys before launches but doesn't say an unconfirmed destroy blocks them. See concerns.

## Tests and results

New: `tests/test_vast_tick.py` (27 tests) and `tests/test_vast_workflow.py` (8 tests).
- Every name in the brief is present.
- Extras:
  - no allowed offer → waits;
  - a Fail from decide (row 5) never skips a Destroy;
  - the token is never printed from a create error;
  - a synthetic run has `data_repo` None;
  - a destroy confirmed on a later listing;
  - read errors count, then fail (parametrised over a VastError from balance, an AttributeError, and a scratch OSError), and reset on success;
  - the API-error message;
  - a broken queue doesn't stall live runs;
  - a halted watcher doesn't read the queue;
  - the committed state file has the state's shape;
  - the CLI wires the environment through, and refuses to run without it;
  - the workflow installs the pinned CLIs, and fails the job on a non-zero tick.

Full suite, last lines (`.venv/bin/python -m pytest -q`):
```
....................................................                     [100%]
771 passed, 1 skipped in 9.19s
```
Focused (`.venv/bin/python -m pytest tests/test_vast_tick.py tests/test_vast_workflow.py -q`):
```
...................................                                      [100%]
35 passed in 0.14s
```
The output is clean: the focused files plus the chain workflow and orchestrate tests also pass under `-W error` (64 passed).

**Mutation check.** I applied each mutant to `tick.py`, ran `tests/test_vast_tick.py`, and every one was killed:
- dropping the exclude filter, the max_dph filter, the same-offer guard, the affordability check, the destroy-error catch, the api_errors reset or the history append;
- reading sessions only for runs that hold an instance;
- skipping the confirm sleep;
- launching before destroying;
- always loading the queue, or crashing on a bad queue;
- always writing the state;
- dropping the deadline margin;
- dropping the chain's taken names;
- removing the outer token redaction, from the print or from the message.

One mutant survived: the inner redaction on the create-error reason. It was redundant, because `tick()` redacts every Fail on print and in the message, so I removed it.

## TDD evidence

RED, before tick.py and vast.yml existed:
- `.venv/bin/python -m pytest tests/test_vast_tick.py tests/test_vast_workflow.py -q` gave:
  ```
  E   ImportError: cannot import name 'tick' from 'deluge.vast' (/home/LAIN/dev/Deluge/deluge/vast/__init__.py)
  ERROR tests/test_vast_tick.py
  !!!!!!!!!!!!!!!!!!!! Interrupted: 1 error during collection !!!!!!!!!!!!!!!!!!!!
  ```
- `.venv/bin/python -m pytest tests/test_vast_workflow.py -q` gave:
  ```
  E       FileNotFoundError: [Errno 2] No such file or directory: '/home/LAIN/dev/Deluge/.github/workflows/vast.yml'
  8 failed in 0.11s
  ```
- Both failures were expected: the module and the workflow didn't exist yet.

GREEN, after implementing:
- The first run had 1 failure. It was a bug in the test, not the code: `test_commits_only_vast_state` compared steps by identity, but `steps()` reloads the YAML on every call. I fixed it to compare by name.
- Then: `35 passed in 0.15s`.

## Files changed
- `deluge/vast/tick.py` (new)
- `.github/workflows/vast.yml` (new)
- `.github/vast/state.json` (new, `initial_state()`)
- `tests/test_vast_tick.py` (new)
- `tests/test_vast_workflow.py` (new)

## Self-review findings
- All brief test names are present, with assertions on the stated properties.
- Rulings 19 to 22 are implemented as written. Destroy confirmation treats absent-from-the-list as done, whatever the destroy call returned.
- The env has exactly 3 keys.
- The host token appears nowhere outside `env["HF_TOKEN"]`. Tests check it is absent from the decoded spec, the decoded bootstrap, the state file, stdout/stderr and the commit message, including when a create error's text contains it.
- `history` gets one entry per launch, and the state is written only when it changed.
- Fixed during the review:
  - `_Tick` was missing `scratch`; caught by the first run.
  - A local variable named `done`, which read like "runs done", is now `work`.
  - The redundant inner redaction is removed.
  - `test_vast_key_only_in_env` raised IndexError instead of a clean assertion when the key was missing.

## Concerns
1. **No allowed offer is silent.** It is only a stdout line, and the run waits indefinitely. A GPU name the market never offers, such as a typo the queue check can't catch, would stall with no email. A Fail every tick would email every 30 minutes while 5070 Tis are scarce. A middle ground, a Fail once after N ticks like the chain's `MAX_GPU_WAITS`, would need a counter in the state. That is the controller's call.
2. **Launches don't wait for unconfirmed destroys.** An instance still listed isn't counted by `affordable`, because no run holds it, so the worst-case guard briefly ignores it until row 12 destroys it on the next tick. Ruling 20 doesn't say whether that should block launches. I chose not to block, so a lagging listing can't stall relaunches.
3. **Very short runs aren't guarded.** If `hours < 1/6`, `limit_minutes ≤ 20` and `deadline_minutes ≤ 0`, which the trainer's config rejects. The session would crash twice and then halt. Not guarded, because the brief fixes the formula.
4. **A broken queue emails every tick** until it is fixed (decision 2).
5. **Recovering from API errors gets a vague message.** The tick where reads recover resets `api_errors` and commits, and its message is the generic `vast: state updated` unless something else happened.

## Fix round 1
Finding: a halt/resume dispatched during a failed read exited 0 and did nothing (Ruling 23).

Changed:
- `deluge/vast/tick.py:116-121` (in `_Tick.run`'s read-failure branch): for command != "tick", append Fail `<command> not done: Vast/scratch reads failed (<reason>); dispatch it again`; for "halt" also set `new["status"] = "halted"`. api_errors and the MAX_API_ERRORS Fail are unchanged (both reasons may print at 6). Printing and the commit message still go through `redact`.
- `tests/test_vast_tick.py`: new tests.

RED (before the fix): `2 failed, 29 passed` - both params of `test_a_halt_or_resume_on_a_failed_read_fails_loudly` failed (exit 0 at the code assertion). The out-of-credit test passed at once: it closes a coverage gap and needed no code change.

Covering tests:
- `test_a_halt_or_resume_on_a_failed_read_fails_loudly[halt]` and `[resume]`: exit 1, status halted (halt) or unchanged (resume), api_errors 1, nothing else changed, no destroy/create, reason text.
- `test_a_tick_on_a_failed_read_still_exits_0_below_the_limit`
- `test_an_out_of_credit_sweep_destroys_though_its_fail_comes_first` (balance 0.5 < low_balance, held instance stopped)

Commands and last output lines:
- `.venv/bin/python -m pytest -q tests/test_vast_tick.py tests/test_vast_workflow.py` -> `39 passed in 0.15s`
- `.venv/bin/python -m pytest -q` -> `775 passed, 1 skipped in 10.70s`

Concerns: a halt on a failed read persists "halted" but destroys nothing; the instances are only swept when the halt is re-dispatched, as the ruling says.
