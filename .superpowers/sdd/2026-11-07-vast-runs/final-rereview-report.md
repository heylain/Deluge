# Final re-review: fix wave dbbabdf..f00b27f (Rulings 32-36)

### Finding Verdicts

- **Ruling 32: a run that crashes before its first checkpoint can never resume (`first` = `last_tokens > 0`)**: ADDRESSED.
  - `deluge/vast/step.py:119`: `relaunch` sets `first = not run["handed_off"]`.
  - `step.py:152-153`: `settle` sets `handed_off` True when `session.get("checkpoint", True)` is true. It never clears it.
  - `step.py:272`: `start` sets `handed_off: False`.
  - This mirrors `deluge/chain/step.py:215-216`, and the host writes `checkpoint = uploader.uploaded is not None` (`deluge/vast/host.py:283`).
  - Every fresh session.json reaches `settle`: rows 8-11 and 17, row 5's ended-before-stop case, and the halted row 17.
  - Covered by `tests/test_vast_step.py:443, 456, 467, 474, 484`. Scenario A no longer gets NO_HANDOFF forever.
  - The live `.github/vast/state.json` has no runs, so the new keys need no migration.
- **Ruling 33: a halted watcher never destroys a present held instance**: ADDRESSED.
  - `step.py:227-244`: `observe_halted` no longer takes `sweep`. On every halted tick it destroys every held instance that is listed:
    - a fresh session.json: destroy, then `settle`;
    - `exited`: destroy;
    - any other status: destroy, then `relaunch` (not a crash).
  - The call site is `step.py:316`.
  - Covered by `tests/test_vast_step.py:588` (the late running instance 101 is now destroyed) and `:616` (an instance the halt's listing missed is destroyed when it reappears, for loading, running, unknown and offline).
  - The outage-halt path (`deluge/vast/tick.py:138-139` records halted) is now cleaned up by the next tick that can read.
- **Ruling 34: a run with no allowed offer waits silently forever**: ADDRESSED.
  - `tick.py:48`: `MAX_OFFER_WAIT_HOURS = 6`.
  - `tick.py:248-270`: `_no_offer` sets `waiting_since` only when it is unset. At 6 h or more it Fails once, guarded by `wait_reported`. The reason is either "no offers … a typo in gpu?" or counts of offers over `max_dph`, on excluded machines and taken this tick. Those three categories cover every listed offer when none is allowed.
  - `tick.py:292`: a successful `create` clears both fields.
  - `step.py:273`: both fields are in the run shape.
  - A failed offer search starts no wait (`tick.py:235-237`).
  - Covered by `tests/test_vast_tick.py:225, 244, 252, 269, 281, 290`.
- **Ruling 35: commit messages and logs redact only the host token**: ADDRESSED.
  - `tick.py:45`: `SECRETS = ("HF_HOST_TOKEN", "HF_TOKEN", "VAST_API_KEY")`.
  - `tick.py:103-112`: `redact` replaces the given host token and every non-empty value of SECRETS, read at call time, longest first.
  - `tick.py:114-116`: `say` redacts every line it prints.
  - Grep check: the only `print(` calls in `deluge/vast/{tick,api,scratch,step}.py` are `tick.py:116` (inside `say`) and `tick.py:366` (the commit message, already redacted at `tick.py:85`).
  - Fail reasons are redacted when printed (`tick.py:88`) and in the commit message (`tick.py:85`). No Fail reason is stored in the state.
  - Covered by `tests/test_vast_tick.py:550` (tick and halt × HF and Vast key, including the state file), `:566` (create and destroy errors) and `:641` (through `main`).
- **Ruling 36(a): .venv-cuda failures (`make_scratch` imports the hub before checking `HF_TOKEN`; tests import the hub unconditionally)**: ADDRESSED.
  - `deluge/chain/export.py:372-374` raises `ExportError("HF_TOKEN is not set …")` before the lazy import at `:375`.
  - `tests/test_vast_tick.py:610` and `:642` use `pytest.importorskip("huggingface_hub")`.
  - Covered by `tests/test_chain_export.py:601`, which sets `sys.modules["huggingface_hub"]` to None.
  - The report shows .venv-cuda going from 2 failed to 825 passed and 10 skipped.
- **Ruling 36(b): hours ≥ 0.25**: ADDRESSED.
  - `deluge/vast/queue.py:24` (`MIN_HOURS`) and `:94-97`.
  - At 0.25 the deadline is `round(0.5 × 60) − 20 = 10` (`tick.py:273-274`).
  - Covered by `tests/test_vast_queue.py:86`.
  - The header in `configs/vast/runs.yaml:14` is updated.
  - The rehearse entry in the plan (`plan:1216`) uses 0.5.
- **Ruling 36(c): data must be `synthetic` or `<owner>/<repo>:train.bin`**: ADDRESSED.
  - `queue.py:26` and `:74-78`. `DATA_RE` (`deluge/chain/queue.py:20`) guarantees the `:`, so the split is safe.
  - Covered by `tests/test_vast_queue.py:121`.
  - The examples in `docs/vast.md:78` and `plan:1212` already name `train.bin`.
- **Ruling 36(d): mirror checks**: ADDRESSED.
  - The returned path set must equal UPLOADED: `scripts/mirror_data.py:79-85`.
  - `git_blob_sha1` streams (`:43-49`) and is used only when there is no LFS info (`:86-90`).
  - The repo and bucket privacy checks come after create and before any upload (`:103-109`). A `MirrorError` exits 1 (`main`).
  - Checked: `HfApi.bucket_info` and `repo_info` exist in the installed huggingface_hub 1.33.0 (`.venv/.../hf_api.py:13936, 3578`), and `BucketInfo.private: bool` (`_buckets.py:82`).
  - Covered by `tests/test_mirror_data.py:129, 134, 147, 157, 167`.
- **Ruling 36(e): history entries lack `offer_id`**: ADDRESSED.
  - `tick.py:294`. The history flows unchanged into done records (`step.py:143`) and platform.json (`export.py:197`).
  - Covered by `tests/test_vast_tick.py:420`.
- **Ruling 36(f): the plan text**: ADDRESSED.
  - State shape with `refused`, `api_errors`, `halted`, `handed_off`, `waiting_since` and `wait_reported` (`plan:832-846`).
  - Row 16 per Ruling 33 (`plan:887`).
  - Rows 5 and 7 say "`first` as below" (`plan:876, 878`).
  - Ruling 18 freshness (`plan:890-893`).
  - The `first = not handed_off` paragraph (`plan:899-905`).
  - Task 7's no-offer bullet (`plan:956-960`) and `offer_id` (`plan:975`).
  - Grep found no stale `first=False if last_tokens>0`.
- **Ruling 36(g): docs/vast.md**: ADDRESSED.
  - The balance can go negative, and "never a bill" is gone (`docs/vast.md:11-15, 25`).
  - A code fix needs a rename and requeue (`:148-153`).
  - A pending halt can be cancelled by the concurrency group. The doc says to check with `gh run list` (`:182-186`), which matches `.github/workflows/vast.yml:22-24` (`cancel-in-progress: false`).
  - `export: false` keeps its scratch folder; delete it by hand with `Scratch(...).delete_run` (`:139-144`), which exists at `deluge/vast/scratch.py:93`.
  - Bandwidth is excluded from the estimate (`:221-223`), and the ~$1.40 matches `docs/vast-spike.md:350`.
- **Ruling 37: no change, by decision**: consistent. The balance still appears only in the Fails at `step.py:306-310` and `tick.py:222-226`.

### New Breakage in the Fix Diff

None of the following blocks the merge.

- **Minor: the no-offer message overstates.** `tick.py:258` reads "no <gpu> offers on Vast at any price — a typo in gpu?", and `docs/vast.md:158-159` repeats it.
  - Zero rows from `api.offers` means nothing passed the search filters: verified, reliability, CUDA, cpu_arch, duration, inet cost, disk and geolocation (`deluge/vast/api.py:121-135`). It does not mean Vast has none.
  - Composed at `tick.py:268-270`, the public message also reads "…a typo in gpu?. It keeps waiting".
  - Suggested wording: "no <gpu> offers pass the search filters at any price".
- **Minor: the Fail points at a typo but gives no remedy, and the obvious one silently does nothing.** The Fail is at `tick.py:268-270` and the doc bullet at `docs/vast.md:158-161`.
  - Fixing `gpu` in `runs.yaml` does not reach the live run. It keeps its frozen entry, and `step.py:253` skips the queue name as live.
  - `wait_reported` (`tick.py:253`) then keeps the run quiet for good.
  - The only exits are deleting the run from `runs` in `.github/vast/state.json` by hand, or renaming it. Neither is documented. This is implementer concern 1.
- **Minor: the wait clock survives a queue halt and resume.** `waiting_since` and `wait_reported` are cleared only at `tick.py:292`.
  - A run that was waiting when the queue was halted Fails on its first no-offer tick after resume, with an hours figure that includes the halt.
  - If it had already reported, the new stretch after resume is never reported.
  - The cost is at most one early or missing email. This is implementer concern 3.
- **Implementer concern 4 is not a defect.** A restart from step 0 counts as progress only past the old `last_tokens`. That matches the chain (`deluge/chain/step.py:218-220`) and Ruling 14's `max()`, which Ruling 32 kept.

### Out-of-Scope Observations

- **Minor: the halt Fail contradicts the new runbook.** `step.py:125-126` (`halt_run`, not touched by the diff) still says "Fix it, then run the vast workflow with command=resume". When the cause is in the code, `docs/vast.md:148-153` now says the run must be renamed and requeued, because it is pinned to its commit. A resume after a code fix reruns the old code. This is implementer concern 2.

### Verdict

**Fix wave:** All findings addressed, no new Critical/Important breakage. Rulings 32, 33, 34, 35 and 36(a)-(g) are ADDRESSED. 3 Minor new items (no-offer wording, no remedy for a gpu typo, wait clock across a halt) and 1 out-of-scope Minor (halt Fail text).
