### Task 3: VastCLI wrapper

**Files:**
- Create: `deluge/vast/api.py`
- Test: `tests/test_vast_api.py` (replays Task 0's fixtures in
  `tests/fixtures/vast/`)

**Interfaces:**
- Consumes: Task 2's config.
- Produces:
  - `class VastError(RuntimeError)`
  - `@dataclass(frozen=True) Offer(id: int, dph: float, machine_id: int, gpu_name: str, num_gpus: int)`.
    `dph` is the offer's `dph_total`.
  - `@dataclass(frozen=True) Instance(id: int, status: str, label: str, machine_id: int, dph: float)`.
    `status` is one of `loading | running | exited | offline | stopped |
    unknown`, mapped from the raw record by Task 0's status map. The first
    matching row wins:

    | Raw record | `status` |
    |---|---|
    | `cur_state` or `intended_status` is `stopped` | `stopped`, whatever `actual_status` reads |
    | `actual_status` null, `created`, `loading` or `rebooting` | `loading` |
    | `actual_status` `running` | `running` |
    | `actual_status` `exited` | `exited` |
    | `actual_status` `offline` or `unknown` (a lost heartbeat) | `offline` |
    | anything else | `unknown` |

  - `class VastCLI(binary: str = "vastai", runner=subprocess.run)`, with
    methods:
    - `balance() -> float`: the `credit` field of `show user`, not `balance`.
    - `offers(gpu: str, num_gpus: int, config: dict) -> List[Offer]`,
      sorted by `dph`.
    - `instances(label: str) -> List[Instance]`: the rows of
      `show instances` whose label starts with `label + "-"`. An instance
      absent from this list is gone. `show instance <id>` is never used: for a
      destroyed id it returns a record of nulls.
    - `create(offer_id: int, image: str, disk_gb: int, label: str, env: Dict[str, str], entrypoint: str) -> int`,
      returning `new_contract`.
    - `destroy(instance_id: int) -> None`.

**Task 0's CLI contract** (`docs/vast-spike.md`, V2–V4), which the wrapper
follows:
- **The key.** The CLI reads `VAST_API_KEY` from the environment itself. The
  wrapper passes the environment through and never puts the key in argv: no
  `--api-key`.
- **Errors.** An API error exits **0**, prints nothing on stdout, and prints
  `{"error": true, "status_code": …, "msg": …}` on stderr. A network error
  exits non-zero. One `_run` raises `VastError` for either, and also when
  stdout is empty or not JSON where a body is expected. The message carries
  `status_code` and `msg`, never the key. The daily search quota (HTTP 429,
  `search_quota_exceeded`) is an error like any other.
- **Search:** `search offers '<query>' --storage <disk_gb> -o dph_total --raw`.
  The query is:
  ```
  gpu_name=<gpu, spaces as _> num_gpus=<num_gpus> verified=true rentable=true
  reliability><min_reliability> cuda_max_good>=<min_cuda> cpu_arch=<cpu_arch>
  gpu_display_active=false duration>=<min_duration_days>
  inet_down_cost<=<max_inet_cost> inet_up_cost<=<max_inet_cost>
  disk_space>=<disk_gb> geolocation notin [<exclude_geolocations, comma-separated>]
  ```
  - An unknown field only prints a warning, so keep exactly these names. Task 0
    checked every one except `disk_space`, a documented offer field that every
    fixture offer passes.
  - `gpu_display_active=false` is fixed, not configurable: Task 12's
    "< 15.0 GiB" rests on it.
- **Create:**
  ```
  create instance <offer> --image <image> --disk <disk_gb> --label <label>
      --cancel-unavail --env '-e K=V …' --raw --entrypoint bash --args -c <entrypoint>
  ```
  - `--args` comes last. This is args mode; with no launch flag the CLI
    defaults to ssh mode and replaces the image's entrypoint with Vast's own.
  - `--cancel-unavail` matters: without it, a failed schedule creates a stopped
    instance, which bills disk.
  - Before calling the CLI, refuse with `VastError` an env whose total
    Σ `len(k) + len(v) + 4` is over 30,000 (Vast refuses anything over 32 KB
    with HTTP 400). Also refuse any value containing a space, quote or
    backslash, since the CLI splits `--env` on spaces. Base64, with `+`, `/`
    and `=`, gets through intact.
  - The response also carries `instance_api_key`. It is never printed, logged
    or put in an error message.
- **Destroy:** `destroy instance <id> -y --raw`, with stdin closed.
  - Without `-y`, the CLI asks, prints `Aborted.`, exits 0 and destroys
    nothing.
  - With `-y`, it prints nothing even on success, so the caller confirms by
    listing (Task 7).
- **No raw JSON leaves the wrapper.** `show user` holds personal details, and
  `show instances` holds each instance's env, `HF_TOKEN` included. Only the
  dataclasses and the balance come out.

- [ ] **Step 1: Failing tests.** Each one replays a fixture through a fake
  runner.
  - `test_balance_reads_credit`: `show_user.json` gives 18.0, not 0.
  - `test_offers_parse_and_sort_by_dph`
  - `test_offers_query_has_every_filter`: with Task 2's shipped config and
    `gpu="RTX 5070 Ti"`, the query argument is exactly
    `gpu_name=RTX_5070_Ti num_gpus=1 verified=true rentable=true reliability>0.98 cuda_max_good>=13.0 cpu_arch=amd64 gpu_display_active=false duration>=1 inet_down_cost<=0.01 inet_up_cost<=0.01 disk_space>=40 geolocation notin [CN]`.
    The argv also holds `--storage 40` and `-o dph_total`.
  - `test_instances_map_every_fixture_status`:
    - in `show_instances.json`, provisioning and loading map to `loading`,
      running to `running`, and stopping and stopped to `stopped`;
    - a raw `unknown` maps to `offline`;
    - an unseen value maps to `unknown`.
  - `test_instances_filter_by_label_dash_prefix`: with `label="deluge"`,
    `deluge-a` is kept, and `spike-a` and `delugex-a` are not.
  - `test_create_argv_is_args_mode`:
    - `--cancel-unavail` is present;
    - the argv ends with `--entrypoint bash --args -c <entrypoint>`;
    - the method returns 63428615 from `create_instance.json`.
  - `test_create_refuses_bad_env_without_calling_cli`: a 31,000-char value,
    and then a value with a space, each raise `VastError`, and the runner is
    never called.
  - `test_create_never_leaks_instance_api_key`: a response with a fake
    `instance_api_key`. Nothing printed contains it, and nor does the error
    when `new_contract` is missing.
  - `test_destroy_passes_yes_and_closes_stdin`
  - `test_api_error_on_stderr_raises`: exit 0, empty stdout, and
    `error.json`'s `no_login` on stderr raise `VastError` naming 403.
  - `test_empty_stdout_raises_where_body_expected`
  - `test_key_never_in_argv`: with `VAST_API_KEY` set, no argv element of any
    call contains it, and none is `--api-key`.
  - `test_instances_never_expose_env`: for a row whose `extra_env` holds a
    fake token, the result's repr doesn't contain the token.
- [ ] **Step 2: Run them.** `.venv/bin/python -m pytest tests/test_vast_api.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement.** Model it on `deluge/chain/kaggle.py`'s
  `KaggleCLI`, with one `_run(args, body=True)` that:
  - adds `--raw`;
  - runs with `stdin=subprocess.DEVNULL`;
  - checks stderr for the error object;
  - parses stdout.
- [ ] **Step 4: Run them.** Expected: PASS.
- [ ] **Step 5: Commit.** `vast: CLI wrapper (balance, offers, instances, create, destroy)`

---

