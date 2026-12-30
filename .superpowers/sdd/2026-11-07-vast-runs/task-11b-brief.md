### Task 11b: Two instance tokens (added 2026-12-03, the user's choice)

Found at Task 11 step 4: the Hub's fine-grained token form applies ONE set of
repository permissions to every repo selected, so one token cannot both write
the scratch bucket and only read the dataset. A host holding write on
`HeyLain/deluge-long4k` could replace the training data together with its
`checksums.json` (same repo), and later runs would train on it unnoticed. The
user chose two tokens (over pinning the checksums in git, or accepting it).

**Files:** `deluge/vast/tick.py`, `deluge/vast/host.py`,
`deluge/vast/bootstrap.py` (docstring), `.github/workflows/vast.yml`,
`docs/vast.md`, `tests/test_vast_tick.py`, `tests/test_vast_host.py`,
`tests/test_vast_workflow.py`, and this plan's text (Global Constraints'
instance-secrets bullet; Task 7's env line and its test name; Task 11 step 4).

**Contract**
- Repo secrets: `HF_HOST_TOKEN` is fine-grained with read and write on the
  bucket `HeyLain/deluge-scratch` only; `HF_DATA_TOKEN` is fine-grained with
  read on the dataset `HeyLain/deluge-long4k` only ("Read contents of selected
  repos", nothing else). Neither has account-wide permissions.
- An instance's env is exactly four keys: `DELUGE_BOOT_B64`, `DELUGE_RUN_B64`,
  `HF_TOKEN` (the value of `HF_HOST_TOKEN`, so `huggingface_hub`'s default
  auth on the host is the bucket token and `Scratch(..., HfApi())` is
  unchanged) and `HF_DATA_TOKEN` (the value of `HF_DATA_TOKEN`). Neither token
  is in the spec.
- `host.hf_download` passes `token=os.environ["HF_DATA_TOKEN"]` to
  `hf_hub_download` explicitly. With `HF_DATA_TOKEN` unset it raises before
  calling `hf_hub_download`; it never falls back to `HF_TOKEN`.
- `tick.main` requires `HF_DATA_TOKEN` like `HF_HOST_TOKEN` (`parser.error`,
  names only: `HF_DATA_TOKEN is not set (a repo secret: passed to instances,
  reads the dataset)`). `tick()` gains a keyword-only `data_token: str`.
  `SECRETS` gains `HF_DATA_TOKEN`, and the data token's value is redacted
  everywhere the host token's is (Ruling 35).
- `vast.yml`'s tick step env gains `HF_DATA_TOKEN: ${{ secrets.HF_DATA_TOKEN }}`;
  its comment names both instance tokens.
- `docs/vast.md` One-time setup step 4 becomes two tokens with the scopes
  above. Each is checked with `whoami` before `gh secret set`: its scoped list
  holds exactly its one repo with the permissions above (plus the `user` entry
  with no permissions, which the Hub always lists) and empty global
  permissions. The runbook never shows a command that prints a token.

**Tests** (TDD: each fails first)
- `test_host_token_goes_in_env_not_in_spec` (`tests/test_vast_tick.py`): the
  create's env keys are exactly the four above, `HF_TOKEN` equals the host
  token, `HF_DATA_TOKEN` equals the data token, and neither value appears in
  the decoded spec.
- `test_host_token_never_printed_from_a_create_error`: also for the data
  token (parametrise or extend).
- The CLI test parametrised over missing variables gains `HF_DATA_TOKEN`; the
  CLI wiring test passes `data_token` through.
- `tests/test_vast_workflow.py`: `SECRETS` gains `HF_DATA_TOKEN`.
- `tests/test_vast_host.py`: `test_data_comes_from_the_dataset_repo` expects
  `token=<HF_DATA_TOKEN's value>`; a new test: with `HF_DATA_TOKEN` unset and
  `HF_TOKEN` set, `hf_download` raises and `hf_hub_download` is never called.
- Full suite on `.venv` and `.venv-cuda`, both clean under `-W error`.

**After merge (the user's):** narrow the current token to the bucket only;
make the read-only data token; the controller checks each with `whoami`
(scopes printed, never the token); the user sets both secrets; then Task 11
step 4's empty-queue tick.

---

