### Task 7: The tick and its workflow

**Files:**
- Create: `deluge/vast/tick.py`, `.github/workflows/vast.yml`,
  `.github/vast/state.json` (`initial_state()`)
- Test: `tests/test_vast_tick.py`, `tests/test_vast_workflow.py`

**Interfaces:**
- Consumes: Tasks 2–6.
- Produces: `tick(api: VastCLI, scratch: Scratch, state_path, queue_path, chain_state_path, config, now, command, commit, host_token) -> Tuple[int, Optional[str]]`
  (exit code, commit message), and the
  `python -m deluge.vast.tick --command {tick,resume,halt}` CLI.

**What the tick does:**
1. Load the state. Load the queue, only when there are idle entries, so a
   typo can't stall live runs.
2. Read `api.balance()`, `api.instances(label)`, and `scratch.session(name)`
   for **every** live run: a finished or crashed instance can still read
   `running` (Task 0, V11).
3. Call `decide`, with the balance.
4. For the `Launch` actions:
   - find the cheapest offer per run with `api.offers(gpu, num_gpus, config)`,
     excluding that run's `exclude_machines` and anything with
     `dph > max_dph`;
   - check `affordable` for all new launches together;
   - if that fails, launch none and return 1 with `Fail("balance …
     needed …")`;
   - otherwise `create` each instance with:
     - the label `<label>-<name>`, `config.image`, `config.disk_gb` and
       `bootstrap.ENTRYPOINT`;
     - env of exactly
       `{DELUGE_BOOT_B64: base64(render_bootstrap(spec, limit_hours × 60)), DELUGE_RUN_B64: encode_spec(spec), HF_TOKEN: host_token}`;
     - a spec that carries the offer's `machine_id` and
       `repo` = `$GITHUB_REPOSITORY` (`heylain/Deluge`, public, so the
       tarball needs no token), with `deadline_minutes` =
       `limit_hours × 60 − 20`.
   - Record `instance_id`, `machine_id`, `dph` (the offer's `dph_total`) and
     `launched_at`. Append
     `{session, instance_id, machine_id, dph, image, launched_at}` to the
     run's `history`.
5. Run every `Destroy`, then confirm. `destroy` prints nothing either way
   (Task 0, V3), so list the instances again, up to 3 times, 20 s apart:
   - A destroy is done when its id is absent from the list, whatever the
     destroy call returned. An instance that already destroyed itself may make
     the call error.
   - Ids still listed give `Fail("destroy not confirmed: …")`, and the next
     tick's rows 12, 13 and 17 try again.
6. Write the state only if it changed. The commit message names the runs
   launched, done and destroyed.

A `VastError` on a read means 1 API error. Six in a row means `Fail`,
mirroring the chain.

**The workflow** (`vast.yml`), modelled on `chain.yml`:
- schedule `"7,37 * * * *"`, plus `workflow_dispatch` with `command` in
  `[tick, resume, halt]`;
- concurrency group `vast`, not cancelling in progress;
- `contents: write`, with `ref: master` and `fetch-depth: 0`;
- install with `pip install -e . "vastai==1.12.0" "huggingface_hub==1.33.0"`;
- the secrets:
  - `VAST_API_KEY`, set only as an `env:` value and never on a command line,
    since the CLI reads it from the environment. It is a restricted key
    (`instance_read`, `instance_write`, `user_read`, `misc`; Task 10 says how
    to make it);
  - `HF_TOKEN`, which reads `session.json` from the scratch bucket;
  - `HF_HOST_TOKEN`, which is passed to instances;
- commit only `.github/vast/state.json`, with the chain's pull-rebase retry
  loop;
- fail the job (which emails the user) on a non-zero tick.

- [ ] **Step 1: Failing tests (tick)**, with fakes for the API and scratch:
  - `test_launches_cheapest_allowed_offer_per_run`
  - `test_refuses_all_launches_when_unaffordable`
  - `test_excluded_machine_never_rented`
  - `test_state_unchanged_means_no_message`
  - `test_destroy_runs_even_when_launch_fails`
  - `test_names_live_or_done_in_kaggle_chain_are_taken`
  - `test_host_token_goes_in_env_not_in_spec`: the create's env keys are
    exactly `DELUGE_BOOT_B64`, `DELUGE_RUN_B64` and `HF_TOKEN`. The token is
    in neither the decoded spec nor the decoded bootstrap.
  - `test_reads_session_for_every_live_run`, including one whose instance
    reads `running`.
  - `test_history_records_each_launch`
  - `test_unconfirmed_destroy_fails_loudly`
  - `test_destroy_error_on_vanished_instance_is_fine`
- [ ] **Step 2: Failing tests (workflow)**, written the same way as
  `tests/test_chain_workflow.py`:
  - `test_triggers_schedule_and_dispatch_only`
  - `test_never_overlaps`
  - `test_commits_only_vast_state`
  - `test_acts_on_latest_master`
  - `test_secrets_are_only_vast_and_hf`: no `KAGGLE_KEY` anywhere in
    `vast.yml`.
  - `test_vast_key_only_in_env`: `VAST_API_KEY` appears only as an `env:`
    value, never in a `run:` string.
- [ ] **Step 3: Run them.** Expected: FAIL.
- [ ] **Step 4: Implement.**
- [ ] **Step 5: Run the full suite.** `.venv/bin/python -m pytest -q`.
  Expected: everything passes, including the untouched chain tests.
- [ ] **Step 6: Commit.** `vast: tick and workflow`

---

