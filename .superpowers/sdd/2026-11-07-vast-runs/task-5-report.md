# Task 5 report: the host and its bootstrap

**Status:** DONE_WITH_CONCERNS (the concerns are design notes for the reviewer; nothing is broken)
**Commit:** `596d716 vast: host session runner and self-destroying bootstrap`

## What was implemented

### `deluge/vast/bootstrap.py`
- `ENTRYPOINT`: exactly the brief's string.
- `encode_spec` / `decode_spec`: compact JSON, then standard base64 (`decode` uses `validate=True`).
- `work_script(spec)`: the work that runs inside `timeout`:
  - `set -e` and `PYTHONUNBUFFERED=1`, so the host's and trainer's prints reach Vast's log.
  - Fetches `https://github.com/<repo>/archive/<commit>.tar.gz` with python3 `urllib.request.urlretrieve` (120 s socket timeout).
  - `tar -xzf … -C /tmp/deluge-src --strip-components=1`. Stripping the top directory means the code doesn't depend on its `Deluge-<commit>/` name.
  - `python3 -m pip install --quiet --break-system-packages -e /tmp/deluge-src huggingface_hub==1.33.0 hf-xet==1.8.0`. There is no `[train]` extra.
  - `exec python3 -m deluge.vast.host`.
  - `repo` and `commit` are checked against `owner/name` and a 7–40 character lowercase hex sha before they go into the script. Anything else raises `ValueError`.
- `render_bootstrap(spec, limit_minutes)`, in this order:
  1. Two function definitions.
     - `destroy`: the probe's python urllib DELETE to `https://console.vast.ai/api/v0/instances/$CONTAINER_ID/`, with `Authorization: Bearer $CONTAINER_API_KEY` and body `{}`. It makes 5 attempts with a 10·n s backoff, and succeeds only on a JSON body with `"success": true`. After a success it runs `sleep 600 & wait $!`. If every attempt fails the script exits, Vast restarts the container, and the restart destroys again.
     - `on_signal`: ignores further TERM/INT/HUP, sends TERM to the `timeout` pid, polls `kill -0` for up to 60 s, then exits 143/130/129.
  2. `trap destroy EXIT` is the first command. TERM, INT and HUP traps follow.
  3. The marker `${DELUGE_MARKER:-/tmp/deluge-started}`. If it exists, the script prints "restart" and exits 0. Otherwise it writes the marker (`|| exit 1`).
  4. `timeout --kill-after=5m <limit>m bash -c '<work>' &`, then `work_pid=$!` and `wait "$work_pid"`.
- The script has no `set -x`, `env` or `printenv`, and no echo of any secret variable. No spec field except `repo` and `commit` is rendered.

### `deluge/vast/host.py`
Only the standard library is imported at module level. Importing it loads no torch, huggingface_hub, numpy or yaml (checked). The `deluge.chain.session` and `deluge.chain.step` imports are made inside `main`.
- `main(spec, work, scratch, run_cmd=subprocess.run, gpus=cuda_device_names, clock=time.monotonic, *, src=SRC) -> int`. It returns the session's exit code, the same one `session.json` records.
  1. **GPU:** it counts the names where `gpu_matches(name, run.gpu)` (`==`, or ends with `" " + gpu`). Below `num_gpus` it gives `NO_GPU`.
  2. **Data:** `hf_download` calls `hf_hub_download(repo_id=data_repo, repo_type="dataset", filename=…, local_dir=work/data)` for the four files.
     - `train.bin`, `heldout.bin` and `provenance.json` must each be listed in `checksums.json` with a matching size and sha256 (read in 1 MiB blocks).
     - `train.bin` must be 2 × `provenance.tokens.train` bytes.
     - `data: synthetic` skips all of this and calls `session.resolve_data("synthetic", work, work)`.
  3. **Resume:** `Scratch.newest_checkpoint`.
     - If there is one, it fetches that checkpoint and `log.jsonl` into `work/runs/<name>/`.
     - If there is none and `first` is false, it gives `NO_HANDOFF`.
  4. **Uploads:** `Uploader.start()`. A daemon thread polls every 60 s. Once `upload_minutes` have passed on `clock` and the newest `step-*.pt` differs from the last one known to be in scratch, it uploads `[ckpt, log.jsonl]`. The checkpoint fetched at resume counts as already in scratch.
  5. **Train:** `session.train_command({**run, "accelerator": "gpu"}, data, out_dir, num_gpus, src)`, plus `--micro-batch` and `--deadline-minutes`, with `cwd=src`. That adds `--data-parallel` iff `num_gpus ≥ 2`.
  6. **`finally`:**
     - SIGTERM stops raising, and the upload thread is stopped and joined (decision 5).
     - One upload of whichever exist of the newest checkpoint, `log.jsonl`, `final_eval.json` and `provenance.json`.
     - `session.json` is written, then uploaded last in its own call.
     - Every upload tries 3 times with backoff; failures are printed, never raised. The previous SIGTERM handler is restored.
- **SIGTERM (decision 1):** `SigtermHandler` raises `Terminated` once, but only before training. From the train step on it only records the signal. If a TERM was recorded but swallowed before training, training doesn't start.
- **`session.json`** has exactly `run_id, session, exit_code, tokens_seen, checkpoint, vast`.
  - `vast` = `{instance_id: int(CONTAINER_ID) or None, machine_id}`.
  - `exit_code` is the trainer's return code when it ran, `NO_GPU` or `NO_HANDOFF` for those refusals, and 1 for any other failure (as in session.py).
- **`__main__`:** decodes `DELUGE_RUN_B64`, builds `Scratch(spec["scratch_bucket"], HfApi())`, calls `main(spec, WORK, scratch)` and exits 0.
- **Defaults:** `WORK = /tmp/deluge-work`, and `SRC` is the repo root of the installed package (`parents[2]`).

## Tests and results

Focused, last lines:
```
$ .venv/bin/python -m pytest tests/test_vast_host.py tests/test_vast_bootstrap.py -q
..............................                                           [100%]
30 passed in 0.56s
```
Full suite, last line (the skip is the pre-existing `test_torch_backend.py:153: needs a GPU`):
```
$ .venv/bin/python -m pytest -q
672 passed, 1 skipped in 9.60s
```
The output is clean: no warnings.

Every test name in the brief is present: 12 host tests and 10 bootstrap tests. There are three extra host tests:
- `test_final_upload_waits_for_a_periodic_one` pins decision 5. Removing `uploader.stop()` passed every other test.
- `test_synthetic_data_skips_the_download` covers decision 4's synthetic branch.
- `test_data_comes_from_the_dataset_repo` pins the exact `hf_hub_download` call, through a fake `huggingface_hub` module in `sys.modules`. It doesn't need the package installed.

Notes on the bootstrap tests:
- The stubs record `"${0##*/}"` and then `printf " %q" "$@"`. Without `%q`, the multi-line work argument passed to `timeout` broke the one-line-per-call parsing.
- The SIGTERM test runs bash in its own session and `killpg`s it in `finally`. It finishes in about 0.2 s.
- The ENTRYPOINT test replaces `/tmp/deluge-boot.sh` with a path in `tmp_path`, after asserting the path occurs twice, so it never writes the shared `/tmp`.

## TDD evidence

**RED**
```
$ .venv/bin/python -m pytest tests/test_vast_host.py tests/test_vast_bootstrap.py -q
E   ImportError: cannot import name 'bootstrap' from 'deluge.vast' (/home/LAIN/dev/Deluge/deluge/vast/__init__.py)
ERROR tests/test_vast_host.py
ERROR tests/test_vast_bootstrap.py
!!!!!!!!!!!!!!!!!!! Interrupted: 2 errors during collection !!!!!!!!!!!!!!!!!!!!
2 errors in 0.08s
```
Expected: neither module existed yet.

**GREEN**
```
$ .venv/bin/python -m pytest tests/test_vast_host.py tests/test_vast_bootstrap.py -q
30 passed in 0.56s
```

**Mutation checks.** Each mutation was applied to `host.py`, run, and then restored from a backup. `cmp` confirmed the restore.
- Removing `sigterm.raising = False` before training: the SIGTERM test fails.
- Installing no SIGTERM handler: the SIGTERM test first passed by accident, because the fake download did nothing after the signal. I tightened it so the download completes unless the TERM raises. It now fails (`assert 0 == 1`).
- Removing `uploader.stop()`: the new overlap test fails (`overlapped is True`).
- A single upload try: the retry test fails.

**Manual bash checks** (scratchpad, with stubs):
- TERM during the work: exit 143 after 214 ms. The stub's `sleep 30` was killed, and there was exactly one `python3` and one `sleep 600`.
- TERM during the teardown wait after a successful destroy: exit 143 at once. The EXIT trap did not run a second time (one `python3`).

## Files changed
- `deluge/vast/bootstrap.py` (new)
- `deluge/vast/host.py` (new)
- `tests/test_vast_bootstrap.py` (new)
- `tests/test_vast_host.py` (new)

## Self-review findings, fixed before the commit
- The `python3 -c` and `echo` lines were first passed through `shlex.quote`, which nested single quotes inside the outer `bash -c '…'`. Replaced with plain double quotes, made safe by validating `repo` and `commit`.
- The SIGTERM test was vacuous for the "no handler" mutation. Tightened, as above.
- Decision 5 had no test. Added `test_final_upload_waits_for_a_periodic_one`.
- `main`'s try block was three `else` levels deep. Flattened with early returns inside `try`, which is session.py's own shape.
- No unused imports (AST check) and no line over 99 characters. The repo configures no linter.

## Concerns and notes for the reviewer
1. **The 60 s grace on a Vast stop is tight.** On TERM the trainer finishes its current step, saves and exits 2. Then the host joins any in-flight periodic upload and uploads the checkpoint and `session.json`. A 5070 Ti step at 262k tokens is roughly 13–26 s, and a checkpoint upload is tens of seconds. The bootstrap can therefore destroy before the final upload lands. Periodic uploads bound the loss to `upload_minutes`. This is the brief's design, not something I changed. (At the time limit the window is 5 min, because of `--kill-after`.)
2. **`checkpoint` has a Vast-specific meaning.** It is "scratch holds a checkpoint of this run, fetched at resume or uploaded this session". It is not session.py's "the local output has one". A local checkpoint whose upload failed gives `false`.
3. **The final upload always includes the newest checkpoint,** even when the last periodic upload already sent it. That follows the brief literally; xet deduplicates, so the cost is mostly hashing.
4. **`hf_download` is a module-level seam** that the tests monkeypatch, rather than another `main` parameter. This keeps the brief's signature plus decision 3's `src`.
5. **`work_script` raises on a malformed `repo` or `commit`.** Task 7 must pass `owner/name` and a lowercase hex sha. That holds for `$GITHUB_REPOSITORY` and `git rev-parse`.
6. **`on_signal` polls with `/bin/sleep 0.2`, not `sleep`.** As in the controller's skeleton, this keeps the brief's `sleep` stub recording only the teardown wait. `/bin/sleep` exists in the Ubuntu 24.04 image (merged `/usr`).
7. **A refused session downloads the data first.** Following the brief's order (data, then resume), a `NO_HANDOFF` session spends about 2 min downloading before it refuses.

---

## Fix round 1: the resume path trusts the fetch

**Commit:** `40be847 vast: host never re-sends or trusts a missing fetched checkpoint`

### What changed (`deluge/vast/host.py`)
1. **A fetched checkpoint that never arrives is a refusal.**
   - After `scratch.fetch(...)`, if `out_dir / newest` does not exist, the host logs it and returns `NO_HANDOFF`, and no train command runs. This is the same refusal as `first=False` with an empty scratch.
   - `uploader.uploaded = newest` is now set only after that check.
2. **The checkpoint fetched at resume is never sent again.**
   - `main` keeps `fetched`, the name taken from scratch. It is set before the fetch call, so a fetch that raises partway still keeps that name out of the final upload.
   - The final send drops a newest local checkpoint with that name. It still sends `log.jsonl`, `final_eval.json` and `provenance.json` as they exist, then `session.json` last in its own call.
   - A newer checkpoint (another name) is still sent, as `test_resume_fetches_newest_checkpoint_from_scratch` checks.
   - The periodic thread was already told about the fetched checkpoint before `start()`, so its first poll never counts it as changed. A new test now pins this through `main`.
3. **No other behaviour changed.** A checkpoint that a periodic upload already sent this session is still included in the final send (`test_final_upload_waits_for_a_periodic_one` is unchanged).

### New tests (`tests/test_vast_host.py`)
- `test_resume_refuses_when_fetched_checkpoint_missing`: scratch reports `step-000000040.pt`, but its `fetch` writes nothing and returns `[]`. The session gives `NO_HANDOFF`, no train command runs, `session.json` is uploaded last, and the checkpoint's name is in no upload.
- `test_fetched_checkpoint_is_never_reuploaded`, parametrized over `no new checkpoint` (the trainer returns 2) and `crash` (the trainer raises).
  - It sets `POLL_SECONDS` to 0.01 and uses a clock that is always due. The clock sets an Event on its third call, so the fake trainer waits until at least one full periodic poll has run with the fetched checkpoint present.
  - Expected uploads: `[["log.jsonl", "provenance.json"], ["session.json"]]`, with `checkpoint` true.

### Evidence
**RED:** the new tests, before the fix:
```
$ .venv/bin/python -m pytest tests/test_vast_host.py -q -k "fetched_checkpoint"
E       AssertionError: assert 0 == 4          (missing fetch: the session trained, exit 0, not NO_HANDOFF)
E         At index 0 diff: ['step-000000040.pt', 'log.jsonl', 'provenance.json'] != ['log.jsonl', 'provenance.json']
E         At index 0 diff: ['step-000000040.pt', 'log.jsonl', 'provenance.json'] != ['log.jsonl', 'provenance.json']
```

**GREEN:**
```
$ .venv/bin/python -m pytest tests/test_vast_host.py tests/test_vast_bootstrap.py -q
.................................                                        [100%]
33 passed in 0.61s
$ .venv/bin/python -m pytest -q
675 passed, 1 skipped in 8.63s
```

**Mutations.** Each was applied alone to `host.py`, then restored from a backup and confirmed with `cmp`.
- No existence check after the fetch: `test_resume_refuses_when_fetched_checkpoint_missing` fails.
- No exclusion of the fetched name in the final send: both `test_fetched_checkpoint_is_never_reuploaded` cases fail.
- `uploader.uploaded = newest` removed: both cases fail. Because the final-send exclusion was still in place, these failures come from the periodic thread's first poll alone.
