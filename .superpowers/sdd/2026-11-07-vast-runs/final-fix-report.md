# Final whole-branch review: fix report (Rulings 32–36)

Branch `vast`, on top of `dbbabdf`. Six commits, nothing pushed, no network calls.

| SHA | Subject |
|---|---|
| 7a113bd | vast: a run that crashes before its first checkpoint can resume |
| edd030a | vast: a halted watcher destroys every held instance it sees |
| 9065ca0 | vast: a run with no allowed offer for 6 h fails once |
| b05047a | vast: the tick redacts the reader token and the Vast key too |
| 267c0bc | vast: the review's minors (Ruling 36 a-e) |
| f00b27f | docs: the plan and the runbook match the review's fixes |

## Ruling 32: a sticky `handed_off` (7a113bd)

**Changes**
- `deluge/vast/step.py:114-121` (`relaunch`): `first = not run["handed_off"]`, replacing `not last_tokens > 0`.
- `deluge/vast/step.py:148-154` (`settle`): if `session.get("checkpoint", True)`, then `handed_off = True`. A missing field counts as true, and the flag is never cleared. Every fresh session.json passes through `settle`: rows 8–11, 17, row 5's "ended before the stop" case, and the halted row 17.
- `deluge/vast/step.py:272` (`start`): `"handed_off": False`.
- Unchanged: `last_tokens`, `max()` (Ruling 14), progress and the crash streak, and the host.

**Tests** (`tests/test_vast_step.py`)
- `test_a_crash_before_the_first_checkpoint_relaunches_as_first` (:443): the reviewer's scenario A1.
- `test_a_run_that_never_handed_off_resumes_as_first` (:456): scenario A's resume.
- `test_a_session_with_a_checkpoint_hands_off` (:467).
- `test_a_session_json_without_a_checkpoint_field_counts_as_handed_off` (:474).
- `test_handed_off_is_never_cleared` (:484): a checkpoint, then NO_GPU with `checkpoint: false`. `handed_off` stays True and `first` stays False.
- `test_row_1_idle_entries_launch_as_session_1_first` (:123) now expects the field.

**Fixtures**
- The `launched()` fixture defaults `handed_off` to `last_tokens > 0` unless it is overridden. That models a run that trained and landed a checkpoint, so the existing `first is False` assertions (rows 4, 5, 7, 10, 11, 14, 15) keep their meaning.
- `waiting()` uses `not handed_off`.
- `tests/test_vast_tick.py`'s `live_run` gains `handed_off`.

**Review Focus 6**
- The host test `test_resumed_session_without_checkpoint_refuses` is unchanged and passes.
- All the earlier step tests pass.

**RED**
- 6 failures before the fix:
  - `assert (2 == 2 and False is True)`: first was False after a no-checkpoint crash.
  - `assert (3 == 3 and False is True)`: first was False on resume.
  - `assert (False is True)` ×3: `handed_off` was never set.
  - row 1's dict lacked `handed_off`.

## Ruling 33: a halted tick destroys every present held instance (edd030a)

**Changes**
- `deluge/vast/step.py:227-247` (`observe_halted`, which no longer takes `sweep`). In order:
  1. A fresh session.json: destroy and settle (row 17).
  2. `exited`: destroy, decided on resume (row 13).
  3. Anything else: destroy and relaunch, not a crash (as row 14's sweep).
- `decide` calls it without `sweep`; `sweep` still sets the status.

**Tests** (`tests/test_vast_step.py`)
- `test_row_16_halted_tick_destroys_every_present_instance` (:588) replaces `test_row_16_halted_tick_only_destroys_leftovers`. The run 12 h past launch is now destroyed and relaunched: session 2, `first` True, streak 0.
- `test_instance_missed_by_the_halt_sweep_is_destroyed_when_it_reappears` (:616), parametrised over loading, running, unknown and offline. The halt's listing misses 101, and the next halted tick destroys it. Streak stays 1 and nothing is excluded.

**RED:** `assert [102, 103, 999] == [101, 102, 103, 999]`, and `assert [] == [101]` ×4.

## Ruling 34: no-offer wait, Fail once at 6 h (9065ca0)

**Changes**
- `deluge/vast/tick.py:48`: `MAX_OFFER_WAIT_HOURS = 6`.
- `deluge/vast/tick.py:248-273` (`_no_offer`, called from `_cheapest` when nothing is allowed):
  - It sets `waiting_since` (`_iso`) only if unset.
  - At `now − waiting_since ≥ 6 h`, and if `wait_reported` is not already set, it sets `wait_reported = True` and appends one Fail.
- The Fail reason has two variants:
  - `no <gpu> offers on Vast at any price — a typo in gpu?`
  - `Vast lists N <gpu> offers: X over max_dph $0.6/h and Y on machines this run excludes`, plus `, and Z taken by other runs this tick` when Z > 0.
- `deluge/vast/tick.py:292`: a successful create sets `waiting_since=None, wait_reported=False`.
- `deluge/vast/step.py:273`: `start()` puts both fields in the run shape.
- A raising offer search is unchanged.

**Tests** (`tests/test_vast_tick.py`)
- `test_run_without_an_allowed_offer_waits` (:225), updated: it records `waiting_since` and stays silent on the next tick.
- `test_no_offer_waits_silently_under_max_offer_wait` (:244).
- `test_no_offer_for_max_offer_wait_fails_once` (:252): it Fails at exactly 6 h and is quiet at +30 min and +6 h.
- `test_no_allowed_offer_names_what_ruled_each_out` (:269): the counts variant.
- `test_a_successful_launch_ends_the_wait` (:281).
- `test_a_failed_offer_search_is_a_fail_and_starts_no_wait` (:290): passed before the fix; a guard that pins unchanged behaviour.

**RED:** `KeyError: 'waiting_since'`; `AttributeError: … no attribute 'MAX_OFFER_WAIT_HOURS'` ×2; `assert 0 == 1`; `('…', True) == (None, False)`; and row 1's dict.

## Ruling 35: redact HF_HOST_TOKEN, HF_TOKEN and VAST_API_KEY (b05047a)

**Wiring.** `_Tick.redact` (`deluge/vast/tick.py:103-112`) replaces:
- the `host_token` passed in;
- each non-empty value of `SECRETS = ("HF_HOST_TOKEN", "HF_TOKEN", "VAST_API_KEY")` (:45), read from the environment at each call, longest first.

This follows the existing `VastCLI._redact` pattern, which reads `VAST_API_KEY` at call time. `tick()`'s signature is unchanged and no caller can leave a value out. The reviewer's `scen_redact.py`, which calls `tick()` directly, now shows the fix.

**Coverage**
- Every print in the tick goes through `say()` (:114), which redacts. The only remaining `print(` calls are inside `say` and `main`'s print of the already-redacted message.
- Fail reasons are redacted where they are printed and in `describe()`'s message (unchanged path).

**Tests** (`tests/test_vast_tick.py`)
- `test_read_errors_never_leak_a_secret` (:550), with ids `hf_token` and `vast_api_key`, × command `tick`/`halt`. The read error at the 6th failure reaches the message. Neither secret appears in stdout, stderr, the message or the state file, and `***` does.
- `test_errors_after_the_reads_never_leak_a_secret` (:566): create and destroy errors.
- `test_cli_never_prints_a_secret_from_a_read_error` (:641): through `main()` with real env vars. It uses importorskip for huggingface_hub.

**RED:** the message held the raw `hf_readerToken…` or `vastKey…`, for example `'…401 Unauthorized for Bearer hf_readerTokenThatMustNeverLeak0123'` (6 failures).

## Ruling 36: minors (267c0bc, f00b27f)

### a. make_scratch and the hub-less venv

**Changes**
- `deluge/chain/export.py:369-379`: `HF_TOKEN` is checked first, raising `ExportError("HF_TOKEN is not set …")`, before the lazy `HfApi` import.
- `tests/test_vast_tick.py:610`: `test_cli_wires_the_environment_into_the_tick` uses `pytest.importorskip("huggingface_hub")`, as does the new CLI redaction test.

**Test:** `tests/test_chain_export.py:601`, `test_make_scratch_names_a_missing_hf_token_before_importing_the_hub`. It sets `sys.modules["huggingface_hub"] = None`, which simulates `.venv-cuda`.

**RED:** `ModuleNotFoundError: import of huggingface_hub halted`.

**`.venv-cuda` before:** 2 failed (the two named tests). After: 0 failed.

### b. hours ≥ 0.25

- **Changes:** `deluge/vast/queue.py:24` (`MIN_HOURS`) and :94-97. The header in `configs/vast/runs.yaml:14` says "at least 0.25".
- **Test:** `tests/test_vast_queue.py:86`, `test_hours_must_leave_the_trainer_a_deadline`. 0.25 is accepted (deadline 10); 0.2 is refused.
- **RED:** DID NOT RAISE.

### c. data must name train.bin

- **Changes:** `deluge/vast/queue.py:26` (`DATA_FILE`) and :70-78. The ConfigError explains that the host always trains on train.bin (`fetch_data`). The header in `configs/vast/runs.yaml:8-9` now says `synthetic | <owner>/<repo>:train.bin`.
- **Test:** `tests/test_vast_queue.py:121`, `test_data_file_must_be_train_bin`, with `heldout.bin` and `train2.bin`.
- **RED:** DID NOT RAISE ×2.

### d. scripts/mirror_data.py

**Changes**
- (i) :79-85: the set of paths `get_paths_info` returns must equal `UPLOADED`, or `MirrorError` (exit 1).
- (ii) :43-49: `git_blob_sha1` streams, with the header taken from `stat().st_size`. `verify` already called it only for files without LFS info; that is now pinned by a test.
- (iii) :103-109: after `create_repo` / `create_bucket` with `exist_ok`, and before any upload:
  - `api.repo_info(hf, repo_type="dataset").private is not True` gives `MirrorError` (exit 1).
  - So does `api.bucket_info(scratch).private is not True`.
  - The calls were checked against the installed huggingface_hub 1.33.0 source: `HfApi.repo_info` gives `DatasetInfo.private: bool | None`, and `HfApi.bucket_info` gives `BucketInfo.private: bool`.
- The docstring says so.

**Tests** (`tests/test_mirror_data.py`)
- `FakeApi` gains `missing`, `public_repo`, `public_bucket`, `repo_info` and `bucket_info`.
- `test_a_path_missing_from_the_hub_exits_1` (:129).
- `test_git_blob_sha1_streams_the_file` (:134): `Path.read_bytes` patched to raise.
- `test_blob_sha1_only_for_files_without_lfs` (:147): passed before the fix; it pins behaviour that already held.
- `test_a_public_repo_or_bucket_exits_1_before_any_upload` (:157), for both repo and bucket.
- `test_privacy_is_checked_after_creating` (:167).

**RED:** `assert (0 == 1)` ×3; `AssertionError: read the whole file`; `ValueError: list.index(x)`.

### e. offer_id in history

- **Change:** `deluge/vast/tick.py:294`. Each launch's history entry gains `"offer_id": offer.id`. It flows into done records and platform.json unchanged.
- **Test:** `tests/test_vast_tick.py:420`, `test_history_records_each_launch`, now expects offer_id 21 and 22.
- **RED:** the dicts lacked `offer_id`.

### f. The plan (`docs/superpowers/plans/2026-11-07-vast-runs.md`, f00b27f)

Task 6:
- The state shape gains `refused` and `api_errors` (as keys that appear once needed) and, per run, `halted`, `handed_off` and `waiting_since`/`wait_reported`.
- `history` gains `offer_id`.
- Rows 5 and 7 say "`first` as below".
- Row 16 destroys every other held instance still listed and relaunches it, not as a crash (Ruling 33).
- The freshness rule now also requires `vast.instance_id`, when present, to equal the run's (Ruling 18).
- A new paragraph after it gives the `first = not handed_off` rule (Ruling 32).

Task 7, step 4:
- A no-offer wait bullet (Ruling 34).
- The history entry includes `offer_id`.

### g. docs/vast.md (f00b27f)

- (i) The intro and setup step 1 no longer say "never a bill". The balance can go negative: Vast stops instances at zero, and stopped ones bill disk. The guard bounds the worst case.
- (ii) *Run halted*: runs are pinned to their commit. Resume only helps when the cause was outside the code (market, host, credit); a code fix needs a rename and requeue.
- (iii) A new "Check the halt actually ran" paragraph:
  - A scheduled tick queued in concurrency group `vast` cancels a pending halt.
  - Check with `gh run list --workflow vast.yml`, and dispatch again if it was cancelled.
  - The "destroys nothing" sentence now says that later ticks that can read destroy what the halt could not (Ruling 33).
- (iv) `export: false` keeps the scratch folder. Delete `<name>/` in `HeyLain/deluge-scratch` by hand, on the Hub or with this repo's `Scratch(...).delete_run("<name>")`. That is verified code in `deluge/vast/scratch.py`, not an invented CLI.
- (v) The cost estimate leaves out bandwidth: ~20 GB, up to ~$1.40 on the priciest hosts (`docs/vast-spike.md`), and less under `max_inet_cost`.
- Also, for consistency with the code changes:
  - one sentence, "a run waits … and the workflow fails once if it has waited 6 h";
  - a "No offer for 6 h" bullet in "When it emails you";
  - the halt section's "once it has trained" became "once a checkpoint of it has reached scratch".

## Verification

```
$ .venv/bin/python -m pytest -q
834 passed, 1 skipped in 9.79s          (skip: test_torch_backend needs a GPU)
$ .venv-cuda/bin/python -m pytest -q
825 passed, 10 skipped in 9.56s         (skips: 8 test_prep_scripts + 2 test_vast_tick CLI tests: no huggingface_hub)
$ .venv/bin/python -m pytest -q -W error
834 passed, 1 skipped in 9.07s
$ .venv-cuda/bin/python -m pytest -q -W error
825 passed, 10 skipped in 10.25s
```

Baseline before any change: `.venv` 804 passed, 1 skipped; `.venv-cuda` 2 failed, 795 passed, 8 skipped. Neither run printed any warnings.

## The reviewer's scenario scripts, after

Full output: `/tmp/claude-1000/-home-LAIN-dev-Deluge/c9b5b027-ba47-4fcb-8478-a87206eb8db8/scratchpad/rev/after.txt`.

**`scen_step.py`**
- **A1:** after the crash at 13M tokens with no checkpoint, it shows `session 2 first True`; before the fix it was `first False`.
- **A2/A3:** the script still hard-codes a NO_HANDOFF report, so it still halts. With `first=True` and an empty scratch, the real host would train from step 0 instead.
- **A4:** resume gives `first True`.
- **B2:** the instance reappears on a halted tick at +1, +5 and +20 h. Each tick gives `Destroy(201, 'halted')` and relaunches as session 2, streak 0; before, there were no actions.
- **C:** an outage halt with instance 301 running now gives `Destroy(301, 'halted')`.
- **D:** unchanged; row 4 at 8.4 h.

**`scen_redact.py`:** `1 False`. The token shows as `***` in stderr and in the message.

**`scen_e2e.py`:** unchanged and still green: launch, resume from step 10, done, export results and checkpoint, then the sweep empties the bucket.

## Concerns

1. **No way to cancel a live run.** A live run keeps the queue entry it started with. If the no-offer Fail reveals a gpu typo, fixing `runs.yaml` does not change the live run. The only ways out are:
   - delete it from `runs` in `.github/vast/state.json` by hand (it holds no instance while waiting);
   - rename and requeue, which leaves the old run waiting forever. It is quiet after the one Fail, holds nothing, and costs nothing.

   The new Fail reason and docs state the facts but give no remedy, because no tested cancel path exists. That may deserve a ruling.
2. **The halt Fail still says "Fix it, then resume".** `step.py` `halt_run` still ends with "Fix it, then run the vast workflow with command=resume." The docs now explain that a code fix needs a rename and requeue. I left the message as it was, since the ruling named only docs/vast.md.
3. **A halted stretch counts toward the 6 h.** `waiting_since` is not cleared by a halt or resume. A run that waited before a long halt Fails on the first no-offer tick after resume. That is still accurate (no offer), but its "for N h" figure includes the halted time.
4. **Progress after a restart from step 0.** Under Ruling 32, a session that legitimately restarts from step 0 (`first=True`) counts as progress only once its tokens pass the old `last_tokens` (Ruling 14's `max()`, kept as ruled). An early second crash therefore still counts toward MAX_CRASHES. That is conservative and intended by the ruling; noted only.
