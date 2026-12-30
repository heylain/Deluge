### Task 5: The host (what each instance runs) and its bootstrap

**Files:**
- Create: `deluge/vast/host.py`, `deluge/vast/bootstrap.py`
- Test: `tests/test_vast_host.py`, `tests/test_vast_bootstrap.py`

**Interfaces:**
- Consumes:
  - `Scratch` (Task 4);
  - the exit codes `DONE, RESUMABLE, NO_GPU, NO_HANDOFF` from
    `deluge.chain.step`;
  - `session.py`'s `fetch`, `train_command` and `tokens_seen` patterns.
- Produces (in `bootstrap.py` unless noted):
  - `ENTRYPOINT`, the fixed args-mode entrypoint, in Task 0's shape:
    `printf %s "$DELUGE_BOOT_B64" | base64 -d > /tmp/deluge-boot.sh && exec bash /tmp/deluge-boot.sh`.
  - `render_bootstrap(spec: dict, limit_minutes: int) -> str`: the bash script
    that `ENTRYPOINT` runs as PID 1. The tick sends it base64-encoded in the env
    var `DELUGE_BOOT_B64`.
  - `encode_spec(spec: dict) -> str` and `decode_spec(text: str) -> dict`:
    base64 JSON, carried in the env var `DELUGE_RUN_B64`.
  - `host.main(spec, work: Path, scratch: Scratch, run_cmd, gpus, clock) -> int`
    (in `host.py`).

  The spec's fields:
  - `run`: a queue entry plus `commit` and `run_id`;
  - `session` (int) and `first` (bool);
  - `repo`: the GitHub `owner/name`;
  - `scratch_bucket` and `data_repo`;
  - `machine_id`: the offer's, since no env var carries it (Task 0, V10);
  - `upload_minutes` and `deadline_minutes`.

**The host's behaviour, in order** (the `session.py` shape). The bootstrap has
already installed the repo.
1. **Check the GPU.** Count the CUDA devices whose name is `spec.run.gpu` or
   ends with `" " + spec.run.gpu`.
   - torch reports `NVIDIA GeForce RTX 5070 Ti` for Vast's `RTX 5070 Ti`, and
     `RTX 5070` must not match that.
   - If the count is below `num_gpus`, return `NO_GPU`.
2. **Get the data.** Download `train.bin`, `heldout.bin`, `provenance.json`
   and `checksums.json` from `data_repo`.
   - Check each file's size and sha256 against `checksums.json`.
   - Check `train.bin`'s size against 2 × `provenance.tokens.train`.
3. **Resume:**
   - If `Scratch.newest_checkpoint(name)` exists, fetch it and `log.jsonl`
     into `work/runs/<name>/`.
   - Else, if `not first`, fail with `NO_HANDOFF`: refuse to start from 0.
4. **Start an upload thread.** Every `upload_minutes`, if the newest
   `step-*.pt` changed, it calls `Scratch.upload(name, [ckpt, log.jsonl])`.
5. **Train.** Run `deluge.train` with `--micro-batch <run.micro_batch>` and
   `--deadline-minutes <deadline_minutes>`, plus `--data-parallel` iff
   `num_gpus ≥ 2`.
6. **Upload in `finally`:**
   - the newest checkpoint, `log.jsonl`, `final_eval.json` if it exists, and
     `provenance.json`;
   - then `session.json`, **last, in its own call**;
   - each upload retries 3× with backoff, and failures are printed, never
     raised.
7. **SIGTERM raises inside the host**, so step 6's `finally` still runs. It
   comes from `timeout` at the limit, which signals the whole process group,
   or from the bootstrap passing on a Vast stop.

`session.json` has the fields `run_id`, `session`, `exit_code`,
`tokens_seen`, `checkpoint` (bool) and `vast`. `vast` is
`{instance_id: int(CONTAINER_ID), machine_id: spec.machine_id}`.

**The bootstrap** (`render_bootstrap`) uses only bash, `timeout`, `tar`,
`base64` and `python3`. The image has no git, curl or wget (Task 0, V1). In
order:
1. **The self-destroy.** `trap … EXIT` is installed **before** any other
   command.
   - It runs a python3 urllib
     `DELETE https://console.vast.ai/api/v0/instances/$CONTAINER_ID/`, with
     `Authorization: Bearer $CONTAINER_API_KEY` and body `{}`.
   - It retries up to 5 times with backoff until the response has
     `"success": true`.
   - After a success, it waits for the teardown (`sleep 600 & wait $!`)
     instead of exiting at once.
2. **Signals.** TERM, INT and HUP are trapped. The handler sends TERM to the
   work (item 4), waits for it for at most 60 s, then exits, which runs the
   EXIT trap.
3. **Restart-safe** (Task 0, V11):
   - If the marker `${DELUGE_MARKER:-/tmp/deluge-started}` exists, this start
     is a restart. Print that and exit, so the trap destroys the instance with
     no work done. (`/tmp` survived the restart in Task 0.)
   - Otherwise write the marker, then start the work.
4. **The work** runs as
   `timeout --kill-after=5m <limit_minutes>m bash -c '<work>' & wait $!`.
   - It runs in the background because bash runs a trap only after its
     foreground child returns (Task 0, V5). A foreground `timeout` would hold
     back a stop's SIGTERM until training ended.
   - The work fetches `https://github.com/<repo>/archive/<commit>.tar.gz`
     with python3 urllib and unpacks it with `tar`.
   - It installs it with
     `python3 -m pip install --break-system-packages -e <dir> huggingface_hub==1.33.0 hf-xet==1.8.0`.
     There is no `[train]` extra: torch, triton and numpy come from the image,
     and pip leaves them alone (Task 0, V6).
   - It runs `python3 -m deluge.vast.host`, which decodes `DELUGE_RUN_B64`.
5. **Nothing prints a secret.** There is no `set -x`, `env` or `printenv`.
   - `HF_TOKEN` arrives as its own env var and is never in the spec.
   - `CONTAINER_API_KEY`, `JUPYTER_TOKEN` and `OPEN_BUTTON_TOKEN` are never
     echoed.

- [ ] **Step 1: Failing tests (host).** Use a fake `run_cmd`, a fake
  `Scratch` that records calls, and a temp `work` directory.
  - `test_wrong_gpu_reports_no_gpu_and_trains_nothing`
  - `test_gpu_name_match_is_exact_suffix`: `NVIDIA GeForce RTX 5070 Ti`
    matches `RTX 5070 Ti` but not `RTX 5070`.
  - `test_first_session_trains_from_scratch`
  - `test_resume_fetches_newest_checkpoint_from_scratch`
  - `test_resumed_session_without_checkpoint_refuses`: with `first=False` and
    an empty scratch, `exit_code == NO_HANDOFF` and no train command runs.
  - `test_checksum_mismatch_fails_before_training`
  - `test_train_command_has_micro_batch_and_deadline_and_no_dp_on_one_gpu`
  - `test_session_json_uploaded_last_even_after_crash`: a train command that
    raises still leads to a final upload ordered `[…files…]`, then
    `[session.json]`.
  - `test_sigterm_still_uploads_session_json_last`: the fake `run_cmd` sends
    SIGTERM to its own process, and the same final uploads follow.
  - `test_session_json_records_instance_and_machine`: with
    `CONTAINER_ID=63428615` and the spec's `machine_id` 28078, `vast` is
    `{"instance_id": 63428615, "machine_id": 28078}`.
  - `test_upload_failure_is_retried_then_swallowed`
  - `test_periodic_upload_only_when_checkpoint_changes`, with an injected
    clock.
- [ ] **Step 2: Failing tests (bootstrap).**
  - `test_bootstrap_destroys_on_every_exit`: the `trap … EXIT` line comes
    before every command other than function definitions, and its handler
    is the item 1 DELETE.
  - `test_restarted_container_never_trains_twice`:
    - write the rendered text to a file and run it with `bash` twice, both
      times with the same `DELUGE_MARKER` in a temp dir;
    - put stubs for `timeout`, `python3` and `sleep` first on `PATH`; each
      appends its name and arguments to a calls file and exits 0;
    - by command name, the first run's calls are `[timeout, python3, sleep]`,
      and the marker exists afterwards;
    - the second run's calls are `[python3, sleep]`, with no `timeout`.
  - `test_sigterm_during_work_destroys_promptly`:
    - set up as above, except that the `timeout` stub records its call and then
      `exec`s `/bin/sleep 30`;
    - once the calls file shows `timeout`, send SIGTERM to the bash process;
    - it exits within 5 s, and its calls are `[timeout, python3, sleep]`.
  - `test_bootstrap_wraps_work_in_timeout_with_limit`
  - `test_bootstrap_uses_only_tools_the_image_has`:
    - the rendered text has no `git`, `curl` or `wget`;
    - the install line has `--break-system-packages`,
      `huggingface_hub==1.33.0` and `hf-xet==1.8.0`, and no `[train]`.
  - `test_bootstrap_has_no_secret_values`:
    - rendering with a spec that contains a fake token string, the output
      doesn't contain the token;
    - it has no `set -x`, `printenv` or bare `env`.
  - `test_bootstrap_fits_the_env_limit`: for a realistic spec,
    `len(base64(render_bootstrap(…))) + len(encode_spec(spec))`, plus a
    100-char token, is under Task 3's 30,000.
  - `test_entrypoint_runs_the_bootstrap`: `bash -c ENTRYPOINT`, with
    `DELUGE_BOOT_B64` holding a script that writes a file, writes that file.
  - `test_spec_roundtrips_through_base64`
  - `test_bash_syntax_is_valid`: run `bash -n` on the rendered text.
- [ ] **Step 3: Run them.** `.venv/bin/python -m pytest tests/test_vast_host.py tests/test_vast_bootstrap.py -q`. Expected: FAIL.
- [ ] **Step 4: Implement** both modules. `host.py` imports only the
  standard library at module level, as `session.py` does.
- [ ] **Step 5: Run them.** Expected: PASS.
- [ ] **Step 6: Commit.** `vast: host session runner and self-destroying bootstrap`

---

