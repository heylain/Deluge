# Pre-Task-0 review (2026-12-01)

Scope: design f1d73c4 and plan c632c45 (the whole plan, Task 0 in detail), plus
branch `vast` (Tasks 1 and 9: 5b06f45, 85b4c07). Done before any Vast spend, at
the user's request ("we can't afford any mistakes").

**Verdict: do not run Task 0 as written.** Its paid step would fail for a reason
that is already known: the image has no curl, so the self-destroy can't work. It
would also test a launch mode production should not use. And three CLI
behaviours would silently break Tasks 3–7. All of it can be fixed before any
spend, and most of it can be checked for free.

## Evidence (all free)

- **vastai:** 1.12.0 is the latest on PyPI (wheel sha256 9623334b…). I read the
  source rather than running it, except for two calls with no key (below).
- **Image:** `pytorch/pytorch:2.14.0-cuda13.0-cudnn9-runtime`
  - Exists, pushed 2026-09-02. Digest
    `sha256:9c99fafa01edfaa3d16da8c209b38b5970bb6fd6e72725ef60efc901489f70c6`.
    3.31 GB compressed, amd64 only.
  - Read from the registry: the config and the three small layers.
    - Base: Ubuntu 24.04, with python3 3.12 from apt. Torch lives in
      `/usr/local/lib/python3.12`.
    - apt installs only: ca-certificates, libjpeg-dev, libpng-dev,
      python-is-python3, python3, python3-dev, python3-pip and gcc.
    - Present: `usr/lib/python3.12/EXTERNALLY-MANAGED`, `timeout`, `pip` and
      `uv`/`uvx`.
    - **Absent: curl, git, wget.**
    - ENTRYPOINT is null, CMD is `/bin/bash`, WORKDIR is `/workspace`.
- **CLI calls with no key** (HOME pointed at an empty dir):
  - `show user --raw`: exit 0, stdout empty, and on stderr
    `{"error": true, "status_code": 403, "msg": "This action requires login."}`.
  - `destroy instance 1 --raw` without `-y`, stdin at EOF: it prints the prompt,
    then `Aborted.`, and exits 0. No request is sent.
- **Market, read anonymously** (POST /api/v0/bundles/ with the JSON the CLI
  sends, allocated_storage 40), 2026-12-01: 23 verified, single-GPU, on-demand
  RTX 5070 Ti offers.
  - All have `cuda_max_good` ≥ 13.0, with drivers 580–615.
  - `dph_total` is $0.171–0.30/h for most of them; 6 cost $0.41–1.49.
  - `dph_total` = `dph_base` + storage for 40 GB. Bandwidth is billed on top, at
    $2.6–80/TB.
  - 3 are in China, including the 3rd cheapest. 1 has a display attached. All
    are amd64.
- **Local:**
  - `.venv-cuda`: torch 2.14.0+cu130, CUDA 13.0, cuDNN 92400. Its arch list
    includes sm_75 and sm_120.
  - `hf auth whoami` = HeyLain. The memory said "never logged in"; that is stale.
  - Docker 29.9.3 and nvidia-container-toolkit are present. Root disk has 43 GB
    free.
- **Suite on `vast` (.venv):** 591 passed, 1 skipped.

## Blockers for Task 0 (fix before the paid step)

**B1. The image has no curl and no git, and pip refuses system installs (PEP 668).**
- Step 4's self-destroy runs `curl …`. It would fail with "command not found",
  so the instance would never destroy itself. Testing that self-destroy is the
  main reason the paid step exists.
- Task 5's bootstrap (git clone, pip install -e) would fail the same way on
  every launch.
- Fix:
  - Do the self-destroy in python3: a urllib DELETE with retries. python3 is in
    every candidate image.
  - Fetch the repo without git: download
    `https://github.com/heylain/Deluge/archive/<sha>.tar.gz` in Python, or run
    `apt-get install -y git`.
  - Install with `python3 -m pip install --break-system-packages …`, or
    `uv pip install --system --break-system-packages …`.
  - Put these in Step 3's checklist and in the spike's script.

**B2. The launch mode is unspecified.**
- With no `--ssh`, `--jupyter` or `--args`, 1.12.0 resolves runtype `ssh`
  (`cli_runtype`, `default='ssh'`).
- In ssh mode, Vast replaces the entrypoint, injects sshd, and runs onstart
  inside its own entrypoint. The container stays up after the script ends.
- So a bootstrap that dies after a failed self-destroy keeps billing GPU time
  until the watcher's limit + 30 min, i.e. 2 × hours + 30 min.
- Recommend args (entrypoint) mode: `--entrypoint bash --args -c '<script>'`,
  with `--args` last.
  - The CLI help: args mode "create[s] a container from your image as is,
    without attempting to inject ssh and or jupyter".
  - The container lives exactly as long as the script. A dead script becomes
    `exited`, which bills storage only as far as the docs say; to confirm.
  - The script's output is the container log, which is what `vastai logs`
    returns.
- Either way, the spike must use exactly the flags production will use, and
  Task 0 must record them.

**B3. `vastai destroy instance <id>` asks for confirmation.**
- Non-interactive (CI, or a subprocess with stdin at EOF), it prints `Aborted.`,
  exits 0 and destroys nothing. Verified above.
- `destroy__instance` drops the response, so with `--raw` it prints nothing even
  on success. An HTTP error shows only as one JSON line on stderr, with exit 0.
- Fix: always pass `-y`, and confirm by listing the instances again. The
  alternative is to call `DELETE /api/v0/instances/<id>/` directly and check
  `success`.

**B4. No `--cancel-unavail`.**
- The help text: "Return error if scheduling fails (rather than creating a
  stopped instance)".
- Without it, losing the race for an offer creates a stopped instance, which
  bills disk.
- Under Task 6 row 5, any stopped instance destroys every live run and halts the
  queue.
- Use the flag in the spike and in Task 3's `create`.

**B5. No safety net if the session dies mid-spike.**
- Sessions have died twice before on the usage limit.
- Before the first `create`, start a detached watchdog. For example:
  `systemd-run --user --on-active=25m` running a script that destroys (`-y`)
  every instance whose label starts with `spike-`.
- End the spike with `show instances --raw` returning `[]`.
- On any surprise, the operator destroys by hand at once.

**B6. The fixtures would put personal data in a public repo.**
- `show user --raw` carries email, fullname, `billaddress_*`, last4,
  paypal_email, ssh_key and username. The CLI strips only `api_key`.
- `create instance --raw` returns `instance_api_key`.
- `show instances --raw` carries:
  - `extra_env`, which holds the HF host token in production;
  - `onstart`;
  - `ssh_host` and `public_ipaddr`;
  - `jupyter_token`.
- "Account ids redacted" is not enough. Whitelist fields: keep the ones the code
  reads, plus a few for illustration.
- Grep the fixtures for the email and name before committing.

## Gaps (Task 0 should record these, or later tasks rest on guesses)

**G1. The CLI's error contract.**
- HTTP errors exit 0, with `{"error": true, "status_code", "msg"}` on stderr.
- Network errors raise and exit 1.
- Task 3's `test_nonzero_exit_raises_vast_error_without_the_key` assumes a
  non-zero exit, which is wrong.
- The wrapper must parse stderr, and treat empty stdout as a failure wherever a
  body is expected.

**G2. The status vocabulary.**
- Vast's notes for the CLI (`vastai/SKILL.md` in 1.12.0) list these
  `actual_status` values: null (provisioning), created, loading, running,
  stopped, frozen, exited, rebooting, unknown ("no recent heartbeat from host")
  and offline.
- They also say: "Storage charges begin at creation. GPU charges begin when
  status reaches running."
- Step 4 sees only loading → running → gone. Observe `exited` and `stopped` with
  a second short instance (B below).
- Map null and created to loading, and rebooting to alive.
- A raw `unknown` means a lost heartbeat. Start the offline clock for it, rather
  than Ruling 2's "alive until limit + slack".
- Record `intended_status`, `cur_state`, `next_state` and `status_msg` alongside
  `actual_status`.

**G3. No machine-id variable is injected.**
- The documented variables:
  - `CONTAINER_API_KEY`, `CONTAINER_ID`, `VAST_CONTAINERLABEL`;
  - `DATA_DIRECTORY`, `GPU_COUNT`, `PUBLIC_IPADDR`, `PYTORCH_VERSION`;
  - `SSH_PUBLIC_KEY`, `JUPYTER_*`, `VAST_TCP_PORT_*`.
- Task 5's `VAST_MACHINE_ID` will not exist. The pre-flight scan's T0→T5
  "machine-id env var name: ok" has no step behind it.
- Fix:
  - In the spike, print every env var name, with values only for non-secrets.
  - Take `machine_id` from the tick's state, since the offer carries it.

**G4. Offer filters.** Add these to Step 2's query and record them for Task 2:
- **`--storage 40`.** The CLI prices offers for 5 GiB by default, and
  `dph_total` includes storage.
- **`cpu_arch=amd64`.** 1.12.0's default query includes arm64, and the image is
  amd64-only.
- **Bandwidth caps**, e.g. `inet_down_cost<=0.01 inet_up_cost<=0.01` ($/GB).
  - A long run moves about 20 GB: 3.3 GB image plus 4.85 GB data down, and about
    10 checkpoint uploads of 1.32 GB up.
  - On today's priciest hosts that is up to ~$1.4, as much as the GPU time.
  - It is also what makes Task 12's "< US$0.50" hold.
- **`geolocation notin [CN]`.**
  - huggingface.co is generally unreachable from mainland China (hence
    hf-mirror.com), so a CN host would fail at the data download every time.
  - Today 3 of 23 offers are in CN, one of them the 3rd cheapest. The spike's
    "cheapest 5070 Ti" could land there.
- **`gpu_display_active=false`.** Without it, Task 12's "< 15.0 GiB because no
  display" isn't guaranteed.
- **`duration>=1`**: days left on the host's listing.
- Unknown filter fields only print a warning on stderr. Check that each filter
  really filters.

**G5. Pin the image by digest in the spike, exactly as production will.**
- Use `--image pytorch/pytorch@sha256:9c99…`. Whether Vast accepts the
  `@sha256` form is part of the test.
- Record `image_uuid` from `show instance`.

**G6.** `show invoices` is deprecated in 1.12.0. For Step 4's charges, use
`show invoices-v1 --charges`, and note how long a charge takes to appear.

**G7.** `show user` has both `balance` and `credit`. Record both, and which one
matches the credit shown in the console.

**G8. Logs.**
- Fetch `vastai logs <id>` (and `--daemon-logs`) during the sleep, before the
  self-destroy. Afterwards they are probably gone.
- A 120 s sleep is tight for a human; use 300 s.

**G9. Env payload (Step 5).**
- 1.12.0's `parse_env` keeps `=` padding and strips quotes at the ends.
- Test with payloads containing `+`, `/` and `==` padding.
- Test several sizes in one instance (e.g. 2 KB, 16 KB and 64 KB), comparing
  sha256 inside and outside.

**G10. HF scratch (Step 6, free).**
- huggingface_hub 1.33.0 has Storage Buckets: `create_bucket`,
  `batch_bucket_files`, `list_bucket_tree`, `bucket_info` and `delete_bucket`.
- Hub docs: buckets are "non-versioned and mutable", "deletions are immediate
  and permanent", and "you only pay for what's currently stored".
- That removes the LFS purge entirely, including:
  - `permanently_delete_lfs_files(rewrite_history=True)` on one scratch repo
    shared by three hosts that commit concurrently;
  - the fallback rule "every LFS object not referenced by the current tree",
    which can race another host's upload-then-commit.
- Test a private bucket first. `create_bucket` makes a public bucket unless you
  pass `private=True`.
  - Upload 10 MB, overwrite it, and read `bucket_info().size`.
  - Delete it, read the size again, and test a download.
  - Check whether a fine-grained token can be scoped to one bucket.
- If staying with LFS:
  - test with a token of exactly the host's scope, not the user's broad token;
  - test with a concurrent writer;
  - note that quota updates after a super-squash can lag up to 36 h.

## Free checks before paying

1. **Dry-run the exact entrypoint script locally**, in the exact image (by
   digest), on the local 5070 Ti. Check that:
   - torch, CUDA and cuDNN equal `.venv-cuda`'s: 2.14.0+cu130, 13.0, 92400;
   - the repo can be fetched without git;
   - pip installs with the PEP 668 flag;
   - `python -m deluge.train --help` runs;
   - the self-destroy request fires on every exit path: normal exit, `exit 1`, a
     failed command under `set -e`, and `timeout`.

   Point the destroy URL at a local listener (so make it overridable), or let it
   return 403 with a dummy key. Cost: ~8 GB of the 43 GB free disk and a few
   minutes of GPU.
2. **Authenticated read-only calls:** `show user`; `search offers` for the 5070
   Ti and the T4; `show instances` (expect empty); and one call that errors.
3. **The HF bucket test** (G10).

After that, the paid part is two short instances, about US$0.10 at today's
prices.

## Proposed paid part

**A. Happy path, shaped like production.**
- Create: args mode, image by digest, `--disk 40`, `--cancel-unavail`, label
  `spike-a`, and the payload env vars.
- The script:
  - sets `trap EXIT` to a Python DELETE with retries;
  - prints the env var names, `CONTAINER_ID`, the length of
    `CONTAINER_API_KEY`, `nvidia-smi`, and torch/CUDA/cuDNN/arch list/device
    name/capability;
  - runs an fp16 matmul, `df -h /` and the payload sha256s;
  - fetches and installs the repo, then runs `python -m deluge.train --help`;
  - sleeps 300 s and exits.
- Record:
  - `show instance` during loading and running (whitelisted fields);
  - the time from create to running;
  - the logs;
  - that the instance is gone after the DELETE;
  - the charges.

**B. Failure path.**
- The same create, with label `spike-b`. The script prints, then exits 1 without
  destroying.
- Record:
  - the status after the exit;
  - whether Vast restarts it (watch about 3 min);
  - whether the logs are still readable;
  - the record after `vastai stop instance`.
- Then run `vastai destroy instance <id> -y` from a subprocess with stdin at EOF,
  and confirm it is gone by listing again.

**Abort rule:** if anything unexpected happens, `destroy -y` at once, then think.

## Interfaces Task 0 should also produce

Add to the plan's list:
- the runtype and the create flags;
- the self-destroy mechanism;
- the destroy flags, and how to confirm a destroy;
- the CLI's error contract;
- the install command (PEP 668);
- the repo fetch method;
- the offer filters;
- the names of the injected env vars (no machine id);
- the status map, as observed;
- the scratch mechanism (bucket, or the LFS rule);
- the balance field.

## Notes for Tasks 2–8 and 12 (not blocking Task 0)

- **T2.** `vast.yaml` gains: runtype, storage, cpu_arch, bandwidth caps,
  excluded geolocations, display and duration.
- **T3:**
  - pass `destroy -y` and verify the destroy;
  - parse stderr;
  - don't put the key in argv, since the CLI reads `VAST_API_KEY` itself;
  - never log the create response (`instance_api_key`) or the show-instances
    JSON (`extra_env`);
  - give GitHub a restricted key: instance_read, instance_write, user_read and
    misc, but no user_write or billing_write;
  - or call the five REST endpoints directly instead of the CLI.
- **T5:**
  - the bootstrap uses only bash, `timeout` and python3;
  - the self-destroy is in Python, with retries;
  - `host.py` handles SIGTERM, because `timeout` signals the whole process
    group, so the final uploads still happen.
- **T6:**
  - Row 5 should halt everything only when the balance really is low. A single
    stopped instance can come from a failed schedule or from the host.
  - A raw `unknown` starts the offline clock.
  - Keep a history per session (instance, machine, dph, image), since a relaunch
    changes hosts.
- **T6/T8:**
  - The image digest is recorded nowhere, which misses design Goal 6. Add it to
    the done record and to platform.json.
  - platform.json should hold every session's start-event env, not just one.
- **T12.** "< 15.0 GiB" needs the display filter, and "< US$0.50" needs the
  bandwidth cap.
- **Labels.** The prefix `deluge` also matches `deluge-spike`, so row 12 would
  destroy manual instances. Give manual ones a separate prefix (`spike-`).

## Tasks 1 and 9 (on `vast`)

Both are correct.

- **Task 1:**
  - `describe_env` is provenance only, and Kaggle's behaviour is unchanged.
  - The start event carries `env`.
  - The tests cover CPU, a missing nvidia-smi, and taking the driver from the
    first line.
- **Task 9:**
  - `--early-baseline` replaces the baseline in every early line, conv and LRU
    alike, and leaves noise0 on the A0 roles.
  - `role_problems` guards the seed, budget and mixer.
  - The tests pin noise0 at 0.02.
  - The deferred minors recorded in progress.md are fine.

The data order does not depend on numpy's version: `deluge/data/stream.py` uses
its own `permute`, not numpy's Generator. So a different numpy on Vast does not
change the run.

## Facts that check out

- The torch 2.14.0+cu130 wheel's arch list runs from sm_75 to sm_120, so both
  the T4 and the 5070 Ti are covered.
- All 23 current 5070 Ti offers have `cuda_max_good` ≥ 13.0.
- The plan's REST destroy matches what the CLI sends:
  `DELETE https://console.vast.ai/api/v0/instances/<id>/` with
  `Authorization: Bearer`.
- Stopped instances bill storage, even at a negative balance. A zero balance
  stops instances; it does not destroy them (Vast billing docs).
