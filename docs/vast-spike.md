# Vast spike: what Vast, the image and HF storage actually do

Date: 2026-12-01 · vastai 1.12.0 · image
`pytorch/pytorch@sha256:9c99fafa01edfaa3d16da8c209b38b5970bb6fd6e72725ef60efc901489f70c6`
· huggingface_hub 1.33.0.

Part A was free: a local dry run on the user's 5070 Ti, read-only calls and an
HF test. Part B rented two short RTX 5070 Ti instances, for US$0.044 in all.
Everything ran on 2026-12-01, and nothing is left open.

The Vast design (`docs/superpowers/specs/2026-11-07-vast-runs-design.md`)
rests on behaviour that Vast's docs and the image don't state. Each claim below
was checked against the real CLI, image or Hub. The plan's Task 0 lists the
steps, and later tasks take their constants from here.

| # | Assumption | Verdict |
|---|---|---|
| V1 | The image carries git, curl, `timeout` and Python ≥ 3.12 | **fails**: no git, curl or wget; pip refuses system installs (PEP 668) |
| V2 | `create` with no launch flag runs the script as given | **no**: the CLI defaults to the `ssh` launch mode; use args mode |
| V3 | `vastai destroy instance` can be scripted | **only with `-y`**; without it, it prints `Aborted.`, exits 0 and destroys nothing |
| V4 | A failed API call exits non-zero | **no**: exit 0, with a JSON error on stderr |
| V5 | A Python self-destroy in an EXIT trap fires on every exit path | **holds** on all six paths locally; on Vast the DELETE returns `200 {"success": true}` and the instance is gone within ~30 s |
| V6 | The repo installs in the image without git, leaving torch alone | **holds**: GitHub tarball plus `--break-system-packages` |
| V7 | An HF Storage Bucket frees storage on overwrite and delete | **holds** |
| V8 | A fine-grained HF token can be scoped to one bucket | **holds**: read and write on the one bucket, nothing account-wide; a private repo outside it is refused |
| V9 | The offer filters return the offers they claim to | **holds**: 11 offers, none breaks a filter; the balance field is `credit` |
| V10 | Args mode runs the probe as PID 1 with Vast's env injected | **holds**: `image_runtype` `args`, the image by digest, `CONTAINER_API_KEY` present (64 chars); no machine-id variable |
| V11 | An exited container stays exited | **fails**: Vast restarts it 6–8 s later, every time, and `actual_status` reads `running` throughout |
| V12 | A stopped instance reads `actual_status: stopped` | **no**: `actual_status` reads `running`, then `exited`, while `intended_status`/`cur_state` read `stopped` |
| V13 | A stop reaches the script | **holds**: SIGTERM reaches PID 1 within 1 s, so the TERM trap can self-destroy |
| V14 | The env can carry a run spec | **holds** up to 32 KB in total: past that the create is refused with HTTP 400 and nothing is rented |

## V2–V4: the CLI (vastai 1.12.0)

Newest on PyPI on 2026-12-01; wheel sha256
`9623334b4c71bb2e5738576e90f52d09514a3f47f109b415a9835f144bc26b4e`. These were
read from its source, and the two outputs below were checked with no key.

- **Launch mode.** With no `--ssh`, `--jupyter` or `--args`, the runtype is
  `ssh` (`cli_runtype`, `default='ssh'`).
  - Vast then replaces the entrypoint with its own and runs the script inside
    it, so the container outlives the script.
  - Args mode (`--entrypoint bash --args -c '…'`, with `--args` last) runs the
    image "as is, without attempting to inject ssh and or jupyter" (CLI help).
- **Errors.** An HTTP error exits **0**, prints nothing on stdout, and prints
  one line on stderr:
  ```
  {"error": true, "status_code": 403, "msg": "This action requires login."}
  ```
  A network error raises and exits 1.
- **Destroy.** `destroy instance <id>` asks for confirmation first. With stdin
  at EOF, it prints `Aborted.`, exits 0 and sends no request. With `-y` and
  `--raw` it prints nothing, even on success, because `destroy__instance` drops
  the response. A destroy is confirmed only by listing the instances again.
- **Create.** It returns `{"success": true, "new_contract": <id>}`, plus
  `instance_api_key`, which must never be logged.
  - `--cancel-unavail` returns an error when scheduling fails. Without it, Vast
    creates a *stopped* instance, which bills disk.
- **Search.** It prices offers for `--storage` GiB (default 5.0), and
  `dph_total` = `dph_base` + storage.
  - Its default query is `verified=true external=false rentable=true` plus
    `cpu_arch in [amd64, arm64]`.
  - String values take `_` for spaces (`gpu_name=RTX_5070_Ti`).
  - An unknown field only prints a warning on stderr.
  - There is a daily search quota (HTTP 429, `search_quota_exceeded`, reset at
    UTC midnight).
- **Other commands.** `show invoices` is deprecated; use
  `show invoices-v1 --charges`. `show user` carries both `balance` and
  `credit`, and its output also holds personal details: fixtures keep only
  those two fields.
- **The key.** The CLI reads `VAST_API_KEY`, then
  `~/.config/vastai/vast_api_key`, so it never needs to be in argv. It sends the
  key as `Authorization: Bearer`, the same as the plan's REST DELETE to
  `https://console.vast.ai/api/v0/instances/<id>/`.
- **Restricted keys.** These exist: `vastai create api-key --permission_file`,
  with the categories `instance_read`, `instance_write`, `user_read`,
  `user_write`, `billing_read`, `billing_write` and `misc` (Vast API docs).
  Search is `misc`, create and destroy are `instance_write`, and listing is
  `instance_read`.

## V1, V6: the image

`pytorch/pytorch:2.14.0-cuda13.0-cudnn9-runtime` was pushed on 2026-09-02. It
is 3.31 GB compressed and 6.31 GB on disk, amd64 only.

- **Base.** Ubuntu 24.04, with python3 3.12.3 from apt. torch lives in
  `/usr/local/lib/python3.12`. ENTRYPOINT is null, CMD is `/bin/bash`, and
  WORKDIR is `/workspace`.
- **Tools.** It carries bash, `timeout`, python3, pip, uv, tar, base64 and
  sha256sum. It has **no git, curl or wget**.
  `/usr/lib/python3.12/EXTERNALLY-MANAGED` is present, so pip refuses system
  installs.
- **Stack.** torch 2.14.0+cu130, CUDA 13.0, cuDNN 92400, triton 3.8.0 and
  numpy 2.5.2.
  - This is the same torch, CUDA and cuDNN as `.venv-cuda` (Task 17's stack).
    numpy differs (2.5.4 locally), which doesn't matter: the data order uses
    `deluge/data/stream.py`'s own `permute`.
  - The arch list is sm_75, 80, 86, 90, 100 and 120, which covers both the T4
    and the 5070 Ti.
- **Installing the repo.** A GitHub tarball, then
  `python3 -m pip install --break-system-packages -e <dir> huggingface_hub==1.33.0`.
  - Pip installs `anyio`, `click 8.5.1`, `h11`, `hf-xet 1.8.0`, `httpcore`,
    `httpx`, `huggingface_hub 1.33.0` and `tqdm`. It warns that the new `click`
    conflicts with `spin`, a dev tool in the image that nothing here uses.
  - torch, triton and numpy are untouched. Afterwards torch imports and runs
    fp16 on CUDA.
  - `hf-xet` is unpinned; pin it in Task 5.

## V5: the self-destroy, dry-run locally

The probe (appendix) ran in the image on the local 5070 Ti, started by the
production-shaped entrypoint:
`bash -c 'printf %s "$PROBE_B64" | base64 -d > /tmp/probe.sh && exec bash /tmp/probe.sh'`.
Its DELETE went to a local listener in place of Vast.

| Variant | Container exit | DELETEs |
|---|---|---|
| normal | 0 | 1 |
| `exit 1` | 1 | 1 |
| failed command under `set -e` | 1 | 1 |
| `timeout` expired, then carried on | 0 | 1 |
| `docker stop` during the sleep | 143, after 0.2 s | 1 |
| `PROBE_NO_DESTROY=1` | 0 | 0 |

- The probe was PID 1. Each DELETE carried `Authorization: Bearer` and body `{}`
  to `/api/v0/instances/<id>/`.
- `docker stop` worked because TERM is trapped and the sleep is
  `sleep N & wait $!`. A PID 1 with no TERM trap ignores SIGTERM, and bash runs
  a trap only after its foreground child returns.
- The 2,004-character base64 payload, which ends in `==`, arrived with the same
  sha256.

## V7: HF Storage Buckets

A private bucket, `HeyLain/deluge-spike-bucket`, was tested with the local
fine-grained token (`repo.write` on HeyLain). Pass `private=True`:
`create_bucket` makes a public bucket by default.

| Step | `bucket_info().size` | files |
|---|---|---|
| created | 0 | 0 |
| 10 MiB uploaded to `a/x.bin`, then overwritten with other bytes | 10,485,760 | 1 |
| deleted | 0 | 0 |

- The size readout lagged a few seconds behind the first upload.
- The download matched the overwrite, not the first upload.
- `list_bucket_tree` gives `path`, `size`, `xet_hash`, `mtime` and
  `uploaded_at`.
- So a bucket needs no LFS purge, and overwriting a checkpoint in place keeps
  storage bounded.

## V8: a token scoped to one bucket

The user made a fine-grained token on the Hub's token page, choosing
`HeyLain/deluge-spike-bucket` under repository permissions with read and
write, and nothing else.
- **What the Hub reports.** `whoami` lists two scoped entries:
  - the bucket, with `repo.content.read`, `repo.access.read`, `repo.write`
    and `discussion.write`;
  - the user `HeyLain`, with no permissions.

  Global permissions are empty.
- **The round trip passes with that token alone.** Upload 10 MiB, overwrite,
  download (it matches the overwrite) and delete (the size returns to 0).
  Creating the bucket isn't needed: Task 8's workflow does that with a broader
  token.
- **It is refused outside its scope.** Listing the private
  `HeyLain/deluge-runs` raises `RepositoryNotFoundError`.
- **Not tested:** a single token holding both a bucket and a dataset, as
  `HF_HOST_TOKEN` will (write the scratch bucket, read `deluge-long4k`). The
  dataset doesn't exist until Task 8's mirror. The same page offers both kinds
  of entry, and Task 11's setup checks the real token with `whoami` the same
  way.

## V9: the offer filters, and the account

These are read-only calls with the account key, run on 2026-12-01.

- **Balance.** `show user` gives `credit` 18.0 and `balance` 0, so the spendable
  amount is `credit`, and the cost guard reads that field.
  - The account is credit-only, with no automatic top-up (`autobill_*` are
    null), so a runaway instance can't charge a card.
  - `balance_threshold` is -0.01: once credit runs out, Vast stops the
    instances.
- **The 5070 Ti search** used Task 0 Step 6's filters with `--storage 40`:
  ```
  gpu_name=RTX_5070_Ti num_gpus=1 verified=true rentable=true reliability>0.98
  cuda_max_good>=13.0 cpu_arch=amd64 gpu_display_active=false duration>=1
  inet_down_cost<=0.01 inet_up_cost<=0.01 geolocation notin [CN]
  ```
  - It returned 10 offers, at $0.171–0.609/h. The cheapest was $0.16 base plus
    $0.0111 for 40 GB, with bandwidth at $3.9/TB each way.
  - Checked field by field against every filter, none breaks one.
- **The same search for `Tesla_T4`** returned 1 offer, at $0.116/h.
- **`show instances`** returned `[]`.

## Part B: two rented instances

Both used the cheapest offer from V9's filters: machine 28078 in South Korea, at
$0.1711/h ($0.16 GPU plus $0.0111 for 40 GB). The image was pinned by digest,
with `--disk 40`, `--cancel-unavail` and args mode
(`--entrypoint bash --args -c <entrypoint>`). A systemd timer stood ready to
destroy any `spike-*` instance after 45 min; it never had to fire.

### A: the happy path (instance 63428615)

**Startup timeline:**
- provisioning (`actual_status` null), then `loading` while the image pulled
  (`status_msg` showed the layer progress), then `running`, 2 min 12 s after
  `create`;
- the daemon log shows the 3.31 GB pull taking about 90 s;
- `status_msg` read
  `success, running pytorch/pytorch@sha256:9c99…`.

**What the probe saw:**
- **Process:** PID 1 was `bash /tmp/probe.sh`, so Vast's args handling passed
  the entrypoint one-liner through intact.
- **Env vars Vast injected:**
  - `CONTAINER_API_KEY` (64 chars), `CONTAINER_ID`, `CONTAINER_LABEL`,
    `CONTAINER_RUNTIME`;
  - `GPU_COUNT`, `NV_GPU`, `VAST_DEVICE_IDXS`, `VAST_CONTAINERLABEL`
    (`C.<id>`);
  - `PUBLIC_IPADDR`, `PUBLIC_KEY`, `SSH_PUBLIC_KEY`, `JUPYTER_TOKEN`,
    `OPEN_BUTTON_TOKEN`.

  None carries a machine id. `JUPYTER_TOKEN` and `OPEN_BUTTON_TOKEN` must never
  be printed.
- **Payload:** the 2,004-character payload with `+`, `/` and `==` arrived with
  the same sha256.
- **GPU:** driver 580.126.09, display off, and 15.24 GiB of 15.47 GiB free.
- **Software:** the same python, torch, CUDA and cuDNN as the local run.
- **Disk:** the root overlay had 40 GB, all free, so `--disk` is the container's
  own space and the image doesn't count against it.
- **Host:** 12 cores and 62.7 GiB of RAM.
- **Repo install:** the GitHub tarball took 0.8 s. The install left torch,
  triton and numpy as they were, and `deluge.train --help` ran.
- **Network:** an HF download ran at 312 Mbit/s, so the 4.85 GB dataset would
  take about 2 min.

**The self-destroy:**
- At 02:59:47 the probe exited 0 and its DELETE returned
  `HTTP 200 {"success": true}`.
- **At 02:59:54 the probe started again**, as PID 1, in the same container:
  `/tmp/deluge-src` from the first run was still there.
- Then the destroy went through. By 03:00:20, `show instances` was `[]`.
- Meanwhile `show instance 63428615` returned a record with every field null.
  "Gone" has to be read from the list.

### B: the failure path (instance 63429811)

- **The env limit.** The first `create` carried 16 KB and 64 KB payloads and
  was refused with HTTP 400, `invalid env arguments, total length > 32KB`.
  Nothing was rented. Without the 64 KB payload it went through, and the 16 KB
  payload arrived intact.
- **Start-up.** On the same machine the image was cached, and B was running
  about 40 s after `create`.
- **The restart loop.** The probe slept 60 s, then exited 1 without destroying.
  Vast restarted the container 8, 6 and 6 s after each of three exits, with no
  backoff. Polling every 30 s, `actual_status` read `running` the whole time.
- **The stop.** `vastai stop` printed `stopping instance 63429811.`. SIGTERM
  reached the probe 1 s later (`got SIGTERM`, `exit 143`).
  - The record read `actual_status running`, `intended_status stopped`,
    `cur_state stopped`, then `actual_status exited` with the same.
  - Logs were still readable.
- **The destroy.** `vastai destroy instance 63429811 -y --raw`, run from a
  subprocess with stdin at EOF, printed nothing and exited 0. The list was `[]`
  3 s later.

### Charges and credit

`show invoices-v1 --charges` had both charges within minutes. Credit went from
18.0 to 17.956, a drop of $0.044.

| Instance | GPU | disk | download | upload | total |
|---|---|---|---|---|---|
| A | 0.168 h × $0.160 = $0.027 | 0.201 h × $0.011 = $0.002 | 0.5 GB × $0.004 = $0.002 | $0 | $0.031 |
| B | 0.074 h × $0.160 = $0.012 | 0.106 h × $0.011 = $0.001 | $0 | $0 | $0.013 |

- **GPU** time is billed while the instance is `running`, restart loops
  included, and stops at a stop.
- **Disk** is billed from `create` to the destroy.
- **Bandwidth** covers only the container's own traffic (the 500 MB probe
  download). The 3.31 GB image pull wasn't billed.
- **A was billed for longer than it lived.** Its billed GPU and disk time is a
  few minutes longer than its observed lifetime of about 8 min. B's billed time
  matches its lifetime.

## What the later tasks take from this

These are the values Task 0 produces. Where a later task's text says otherwise,
this wins.

- **CLI and image:**
  - `VAST_CLI_VERSION` = 1.12.0.
  - `IMAGE` =
    `pytorch/pytorch@sha256:9c99fafa01edfaa3d16da8c209b38b5970bb6fd6e72725ef60efc901489f70c6`.
  - `MIN_CUDA` = 13.0 (`cuda_max_good`).
- **Create:**
  ```
  create instance <offer> --image IMAGE --disk 40 --label <label> --cancel-unavail \
      --env '-e K=V …' --raw --entrypoint bash --args -c '<entrypoint>'
  ```
  - The entrypoint is fixed: it decodes a base64 env var into a script and
    `exec`s it.
  - The total env must stay at or under 32 KB.
  - The response gives `new_contract`. Never log its `instance_api_key`.
- **Offers:** V9's query with `--storage 40 -o dph_total`.
- **The balance** is `credit`.
- **The bootstrap's self-destroy** is Python urllib `DELETE`
  `https://console.vast.ai/api/v0/instances/$CONTAINER_ID/` with
  `Authorization: Bearer $CONTAINER_API_KEY`.
  - It runs from an EXIT trap set before anything else.
  - TERM, INT and HUP are trapped too, and sleeps run as `sleep & wait`.
  - It retries until `success` is true.
- **The bootstrap must be safe to restart (V11).**
  - Write a marker file on the container's disk before any work. A start that
    finds the marker skips the work and goes straight to the self-destroy.
  - After a successful DELETE, wait for the teardown rather than exiting.
- **The watcher's destroy:** `destroy instance <id> -y --raw`, with stdin at
  EOF, then confirmed by `show instances --raw` no longer listing the id. The
  command prints nothing either way.
- **Errors:** the CLI exits 0, prints nothing on stdout, and prints
  `{"error": true, "status_code", "msg"}` on stderr.
- **The status map:**
  - `actual_status` null or `loading`, with `cur_state` running: starting.
  - `running`: running. A crashed bootstrap also reads `running` (V11), so the
    watcher learns of a failure from `session.json` and the time limit, not
    from the status.
  - `cur_state` or `intended_status` `stopped`: stopped, whatever
    `actual_status` reads.
  - Absent from `show instances`: gone.
  - `offline` and `unknown` were not seen (Vast's own notes list them).
- **The machine id** comes from the tick's state (the offer's `machine_id`),
  since no env var carries it.
- **The install:** a GitHub tarball, then
  `python3 -m pip install --break-system-packages -e <dir> huggingface_hub==1.33.0`.
  Also pin `hf-xet`: the image got 1.8.0.
- **The scratch store** is an HF Storage Bucket (V7). `HF_HOST_TOKEN` is a
  fine-grained token scoped to that bucket (read, write) and to the data repo
  (read), with nothing account-wide (V8).

## Market snapshot (anonymous search, 2026-12-01)

The same query the CLI sends, with `allocated_storage` 40, run without a key.
It found 23 verified, single-GPU, on-demand RTX 5070 Ti offers.

- All have `cuda_max_good` ≥ 13.0, with drivers 580–615.
- 17 cost $0.171–0.30/h, and 6 cost $0.41–1.49.
- **Bandwidth is billed on top**, at $2.6–80/TB. A long run moves about 20 GB,
  so on the priciest hosts that is up to ~$1.40, as much as the GPU time. Hence
  the `inet_*_cost` caps.
- 3 are in China, one of them the 3rd cheapest. huggingface.co is generally
  unreachable from mainland China, hence `geolocation notin [CN]`.
- 1 has a display attached. All are amd64.

## Appendix: the probe

```bash
#!/usr/bin/env bash
# Deluge Vast spike probe (plan Task 0, Step 4).
#
# A spike container's whole job, started by the fixed entrypoint
#   bash -c 'printf %s "$PROBE_B64" | base64 -d > /tmp/probe.sh && exec bash /tmp/probe.sh'
# so this script is PID 1. It prints facts about the host and never a secret's
# value. On exit, for any reason, it deletes its own instance through Vast's
# API -- in Python, because the image has no curl -- unless PROBE_NO_DESTROY=1.
#
# Knobs (env): PROBE_LITE=1 skips the install and the download; PROBE_COMMIT
# is the sha to fetch; PROBE_DL_BYTES is how much of a public HF file to time
# (0 skips); PROBE_SLEEP (default 300); PROBE_EXIT (default 0);
# PROBE_FAIL=set-e|timeout; PROBE_NO_DESTROY=1; VAST_DESTROY_URL overrides the
# instance's own URL (the local dry run points it at a listener).

log() { printf '[probe %s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }

destroy() {
    local code=$?
    if [ "${PROBE_NO_DESTROY:-0}" = 1 ]; then
        log "exit $code; destroy skipped (PROBE_NO_DESTROY=1)"
        return
    fi
    log "exit $code; destroying instance ${CONTAINER_ID:-unset}"
    python3 - <<'PY'
import json, os, time, urllib.error, urllib.request

url = (os.environ.get("VAST_DESTROY_URL")
       or f"https://console.vast.ai/api/v0/instances/{os.environ.get('CONTAINER_ID', '')}/")
headers = {"Authorization": "Bearer " + os.environ.get("CONTAINER_API_KEY", ""),
           "Content-Type": "application/json"}
for attempt in range(1, 6):
    request = urllib.request.Request(url, data=b"{}", headers=headers, method="DELETE")
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            body = response.read(300)
            print(f"[probe] destroy {attempt}: HTTP {response.status} {body!r}", flush=True)
            try:
                ok = json.loads(body).get("success") is not False
            except ValueError:
                ok = True
            if ok:
                break
    except urllib.error.HTTPError as error:
        print(f"[probe] destroy {attempt}: HTTP {error.code} {error.read(300)!r}", flush=True)
    except Exception as error:  # noqa: BLE001 - report anything, then retry
        print(f"[probe] destroy {attempt}: {error!r}", flush=True)
    time.sleep(2 * attempt)
PY
}
trap destroy EXIT
trap 'log "got SIGTERM"; exit 143' TERM
trap 'log "got SIGINT"; exit 130' INT
trap 'log "got SIGHUP"; exit 129' HUP

log "start: pid $$; pid 1 is: $(tr '\0' ' ' </proc/1/cmdline 2>/dev/null)"
log "env names: $(compgen -e | sort | tr '\n' ' ')"
log "CONTAINER_ID=${CONTAINER_ID:-unset} VAST_CONTAINERLABEL=${VAST_CONTAINERLABEL:-unset}" \
    "GPU_COUNT=${GPU_COUNT:-unset} CONTAINER_API_KEY length=${#CONTAINER_API_KEY}"
for name in PROBE_B64 T2K T16K T64K; do
    value="${!name:-}"
    if [ -n "$value" ]; then
        log "$name length=${#value} sha256=$(printf %s "$value" | sha256sum | cut -c1-16)"
    fi
done

tools=""
for tool in bash timeout python3 pip uv git curl wget nvidia-smi base64 sha256sum tar; do
    if command -v "$tool" >/dev/null 2>&1; then tools+="$tool=yes "; else tools+="$tool=NO "; fi
done
log "tools: $tools"

nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,display_active \
    --format=csv,noheader 2>&1 | while read -r line; do log "nvidia-smi: $line"; done

python3 - <<'PY' 2>&1 | while read -r line; do log "torch: $line"; done
import sys
import torch
print("python", sys.version.split()[0])
print("torch", torch.__version__, "cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version())
print("available", torch.cuda.is_available(), "devices", torch.cuda.device_count())
if torch.cuda.is_available():
    print("device", torch.cuda.get_device_name(0), "capability", torch.cuda.get_device_capability(0))
    print("arch list", torch.cuda.get_arch_list())
    free, total = torch.cuda.mem_get_info()
    print(f"memory free {free / 2**30:.2f} GiB of {total / 2**30:.2f} GiB")
    a = torch.randn(1024, 1024, device="cuda")
    b = torch.randn(1024, 1024, device="cuda")
    exact = a.double() @ b.double()
    half = (a.half() @ b.half()).double()
    print(f"fp16 matmul relative error {((half - exact).abs().max() / exact.abs().max()).item():.2e}")
PY

log "disk: $(df -h / | tail -1)"
log "cpu: $(nproc) cores; memory: $(awk '/MemTotal/ {printf "%.1f GiB", $2 / 1048576}' /proc/meminfo)"

versions() {
    python3 - <<'PY' | tr '\n' ' '
import importlib.metadata as metadata
for package in ("torch", "triton", "numpy"):
    try:
        print(package, metadata.version(package))
    except metadata.PackageNotFoundError:
        print(package, "absent")
PY
}

if [ "${PROBE_LITE:-0}" != 1 ]; then
    log "before install: $(versions)"
    src=/tmp/deluge-src
    if python3 - "$src" <<'PY'
import io, os, sys, tarfile, time, urllib.request
dest = sys.argv[1]
url = f"https://github.com/heylain/Deluge/archive/{os.environ['PROBE_COMMIT']}.tar.gz"
began = time.time()
data = urllib.request.urlopen(url, timeout=120).read()
with tarfile.open(fileobj=io.BytesIO(data)) as archive:
    archive.extractall("/tmp/deluge-tar", filter="data")
(top,) = os.listdir("/tmp/deluge-tar")
os.rename(os.path.join("/tmp/deluge-tar", top), dest)
print(f"[probe] fetched {len(data)} bytes in {time.time() - began:.1f}s: {url}", flush=True)
PY
    then
        python3 -m pip install --quiet --break-system-packages -e "$src" "huggingface_hub==1.33.0" \
            >/tmp/pip.log 2>&1
        log "pip exit $?; last lines: $(tail -3 /tmp/pip.log | tr '\n' ' ')"
        log "after install: $(versions)"
        log "deluge.train --help: $(cd /tmp && python3 -m deluge.train --help 2>&1 | head -1)"
    else
        log "repo fetch FAILED"
    fi
    if [ "${PROBE_DL_BYTES:-0}" -gt 0 ]; then
        python3 - <<'PY' 2>&1 | while read -r line; do log "download: $line"; done
import os, time, urllib.request
url = "https://huggingface.co/openai-community/gpt2/resolve/main/model.safetensors"
limit = int(os.environ["PROBE_DL_BYTES"])
began, seen = time.time(), 0
with urllib.request.urlopen(url, timeout=60) as response:
    while seen < limit:
        block = response.read(1 << 20)
        if not block:
            break
        seen += len(block)
seconds = time.time() - began
print(f"{seen / 1e6:.0f} MB in {seconds:.1f}s = {seen * 8 / seconds / 1e6:.0f} Mbit/s")
PY
    fi
fi

case "${PROBE_FAIL:-}" in
    set-e)
        log "failing a command under set -e"
        set -e
        false
        ;;
    timeout)
        log "timeout --kill-after=2 3 sleep 60"
        timeout --kill-after=2 3 sleep 60
        log "timeout exited $?"
        ;;
esac

log "PROBE_READY (sleeping ${PROBE_SLEEP:-300}s, then exit ${PROBE_EXIT:-0})"
sleep "${PROBE_SLEEP:-300}" &
wait $!
exit "${PROBE_EXIT:-0}"
```
