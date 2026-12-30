### Task 13: The exporter and its workflow

Design §9. `python -m deluge.chain.export --step results|checkpoint` is idempotent. It reads the work off the done records, and each step is skipped once its marker exists. The workflow commits results before the checkpoint step starts, so a Hugging Face failure never holds up a verdict. A step that fails stays quiet until the run has been done for 3 h.

**Files:**
- Modify: `deluge/chain/kaggle.py` (adds `fetch_output`)
- Create: `deluge/chain/export.py`, `configs/chain/export.yaml`, `.github/workflows/export.yml`, `.github/export-commit.sh`
- Test: `tests/test_chain_export.py`; `tests/test_chain_kaggle.py` and `tests/test_chain_workflow.py` change

**Interfaces:**
- Consumes: done records with `side` and `export` (Task 12), `kernel_slug` (step.py), `KaggleCLI._run`, and the training output `runs/<name>/{final_eval.json, log.jsonl, provenance.json, step-*.pt}` (Tasks 9–10).
- Produces:
  - `KaggleCLI.fetch_output(slug, dest, pattern)`, a wrapper for `kaggle kernels output <owner>/<slug> -p dest --file-pattern pattern`.
  - `export.due(state, step, root)`, `overdue(record, now)`, `read_log(path)`, `downsample(rows)`, `eval_row(record)` and `write_csv(path, rows, columns=None)`.
  - `export_results(record, kaggle, root)`, `export_checkpoint(record, kaggle, upload, root, hf_repo, entry, owner)`, `hf_upload(folder, repo, name)`, `queue_entry(queue, name)`, `run_step(step, state, kaggle, root, now, upload=hf_upload, hf_repo=None, queue=QUEUE, owner="")` and `main(argv)`.
  - The files it writes: `docs/results/runs/<name>/{final_eval.json, evals.csv, train.csv, export.json}`. `evals.csv` has the columns `step`, `tokens_seen`, `subset_loss`, `loss_<bucket>`, `a_min_i`, `a_median_i`, `a_max_i` and `h_rms_i`.

- [ ] **Step 1: Check what the real CLI reports (read-only)**

The exporter's file patterns are anchored on `(^|/)` so they match a nested path or a flat one. kaggle 2.2.4's source (`kernels_output`) `re.search()`es the pattern against each output file's name and writes the file under `-p` at that name, so nested is expected. Confirm it against the rehearsal's own output. This only reads from the user's account.

```bash
S=$(mktemp -d)
python -m venv $S/venv && $S/venv/bin/pip install -q "kaggle==2.2.4"
KAGGLE_CONFIG_DIR=~/Downloads $S/venv/bin/kaggle kernels output heylaine/deluge-smoke-b -p $S/out --file-pattern '(^|/)log\.jsonl$'
find $S/out -type f
```

Expected: `$S/out/runs/smoke/log.jsonl` (nested), plus `deluge-smoke-b.log`. If the file lands at `$S/out/log.jsonl` instead, nothing changes, because the tests cover both. If nothing matches at all, look at the names `find` printed and fix `RESULTS_FILES` and `CHECKPOINT_FILES` in Step 4 before going on.

- [ ] **Step 2: Write the failing tests**

**Create `tests/test_chain_export.py`:**

```python
"""The exporter (M1 design 9) against a fake Kaggle and a fake Hugging Face."""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from deluge.chain.export import (GRACE, TRAIN_ROWS, downsample, due, eval_row,
                                 export_checkpoint, export_results, queue_entry,
                                 read_log, run_step)

NOW = datetime(2026, 10, 20, 12, 0, tzinfo=timezone.utc)
DONE = {"name": "m1-a0-cfc-s1", "run_id": "m1-a0-cfc-s1@t", "commit": "abc123",
        "sessions": 1, "finished": (NOW - timedelta(hours=1)).isoformat(timespec="seconds"),
        "side": "a", "export": True}
FINAL = {"step": 1907, "full_loss": 3.21, "subset_loss": 3.2, "skipped_steps": 2}


def log_lines(n_steps=1200):
    lines = [json.dumps({"event": "start", "step": 0})]
    for step in range(1, n_steps + 1):
        lines.append(json.dumps({"event": "step", "step": step, "loss": 10.0 / step,
                                 "lr": 1e-4, "tokens_seen": step * 262144,
                                 "loss_scale": 65536.0, "skipped_steps": 0,
                                 "grad_norm": 0.5, "tokens_per_second": 20000.0,
                                 "peak_alloc_gib": 9.0, "peak_reserved_gib": 11.0}))
    # A resumed session replays steps 1001-1002 with different losses.
    lines += [json.dumps({"event": "step", "step": s, "loss": 1.0, "lr": 1e-4})
              for s in (1001, 1002)]
    for step in (190, 380):
        lines.append(json.dumps({"event": "eval", "step": step, "tokens_seen": step * 262144,
                                 "subset_loss": 4.0, "buckets": {"0-512": 4.1,
                                 "512-1536": 4.0, "1536-4096": 3.9},
                                 "decay": {"min": [0.9, 0.8], "median": [0.95, 0.9],
                                           "max": [0.999, 0.99]},
                                 "state_rms": [1.0, 1.1]}))
    lines.append(json.dumps({"event": "eval", "step": 380, "subset_loss": 3.9}))
    lines.append('{"event": "step", "step": 1201, "lo')          # cut off by a kill
    return "\n".join(lines) + "\n"


class FakeKaggle:
    """Writes a kernel output under dest the way kaggle 2.2.4 does: at the
    file's path inside the output (runs/<name>/...), or flat if nested=False."""

    def __init__(self, files, nested=True, error=None):
        self.files, self.nested, self.error = files, nested, error
        self.calls = []

    def fetch_output(self, slug, dest, pattern):
        import re
        self.calls.append((slug, pattern))
        if self.error:
            raise self.error
        for name, content in self.files.items():
            path = f"runs/{DONE['name']}/{name}" if self.nested else name
            if re.search(pattern, path):
                target = Path(dest) / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content if isinstance(content, bytes) else content.encode())


def kernel_files():
    return {"final_eval.json": json.dumps(FINAL), "log.jsonl": log_lines(),
            "provenance.json": json.dumps({"piece_len": 4097}),
            "step-000001905.pt": b"older", "step-000001907.pt": b"newest",
            "session.json": "{}"}


def state(*records):
    return {"done": list(records)}


# ---- selection ----------------------------------------------------------------- #

def test_only_exportable_records_without_a_marker_are_due(tmp_path):
    records = [DONE,
               {**DONE, "name": "smoke", "export": False},
               {**DONE, "name": "old"} | {"side": None},
               {**DONE, "name": "skipped", "skipped": True},
               {**DONE, "name": "legacy"} | {"export": None}]
    assert [r["name"] for r in due(state(*records), "results", tmp_path)] == ["m1-a0-cfc-s1"]
    (tmp_path / "m1-a0-cfc-s1").mkdir()
    (tmp_path / "m1-a0-cfc-s1" / "final_eval.json").write_text("{}")
    assert due(state(DONE), "results", tmp_path) == []
    # Each step has its own marker: the checkpoint is still due.
    assert due(state(DONE), "checkpoint", tmp_path) == [DONE]


# ---- results ------------------------------------------------------------------- #

def test_the_log_is_deduplicated_last_write_wins(tmp_path):
    path = tmp_path / "log.jsonl"
    path.write_text(log_lines())
    steps, evals = read_log(path)
    assert [s["step"] for s in steps] == list(range(1, 1201))
    assert steps[1000]["loss"] == 1.0                      # step 1001, replayed
    assert [e["step"] for e in evals] == [190, 380] and evals[1]["subset_loss"] == 3.9


def test_downsampling_keeps_about_the_limit_and_the_last_row():
    rows = [{"step": i} for i in range(1, 1908)]
    kept = downsample(rows)
    assert len(kept) <= TRAIN_ROWS + 1 and kept[0]["step"] == 1 and kept[-1]["step"] == 1907
    assert downsample(rows[:10]) == rows[:10]


def test_an_eval_row_flattens_buckets_and_per_layer_monitors():
    row = eval_row({"step": 190, "tokens_seen": 5, "subset_loss": 4.0,
                    "buckets": {"0-512": 4.1}, "decay": {"min": [0.9], "median": [0.95],
                                                         "max": [0.99]}, "state_rms": [1.2]})
    assert row == {"step": 190, "tokens_seen": 5, "subset_loss": 4.0, "loss_0_512": 4.1,
                   "a_min_0": 0.9, "a_median_0": 0.95, "a_max_0": 0.99, "h_rms_0": 1.2}


@pytest.mark.parametrize("nested", [True, False])
def test_results_are_written_from_the_last_sessions_kernel(tmp_path, nested):
    # Review focus: whether the CLI reports runs/<name>/x or x, the files are found.
    kaggle = FakeKaggle(kernel_files(), nested=nested)
    out = export_results(DONE, kaggle, tmp_path)
    assert kaggle.calls[0][0] == "deluge-m1-a0-cfc-s1-a"
    assert json.loads((out / "final_eval.json").read_text()) == FINAL
    train = (out / "train.csv").read_text().splitlines()
    assert train[0].startswith("step,tokens_seen,loss,lr,loss_scale,skipped_steps")
    assert len(train) - 1 <= TRAIN_ROWS + 1
    evals = (out / "evals.csv").read_text().splitlines()
    assert len(evals) == 3 and "a_max_1" in evals[0]


def test_results_without_a_final_eval_write_nothing(tmp_path):
    files = kernel_files()
    del files["final_eval.json"]
    with pytest.raises(Exception, match="final_eval.json"):
        export_results(DONE, FakeKaggle(files), tmp_path)
    assert not (tmp_path / DONE["name"] / "final_eval.json").exists()


# ---- checkpoint ---------------------------------------------------------------- #

def test_the_newest_checkpoint_goes_to_hf_with_its_log_and_run_json(tmp_path):
    uploads = []

    def upload(folder, repo, name):
        uploads.append((repo, name, sorted(p.name for p in folder.iterdir()),
                        json.loads((folder / "run.json").read_text()),
                        (folder / "step-000001907.pt").read_bytes()))

    entry = {"name": DONE["name"], "model": "configs/ablations/A0_scan_only.yaml"}
    out = export_checkpoint(DONE, FakeKaggle(kernel_files()), upload, tmp_path,
                            "heylain/deluge-runs", entry, "heylaine")
    [(repo, name, files, run_json, content)] = uploads
    assert (repo, name) == ("heylain/deluge-runs", "m1-a0-cfc-s1")
    assert files == ["log.jsonl", "run.json", "step-000001907.pt"] and content == b"newest"
    assert run_json["run"] == entry and run_json["done"] == DONE
    assert run_json["provenance"] == {"piece_len": 4097}
    marker = json.loads((out / "export.json").read_text())
    assert marker["path"] == "m1-a0-cfc-s1/step-000001907.pt" and marker["size"] == 6
    assert marker["source_kernel"] == "heylaine/deluge-m1-a0-cfc-s1-a"
    assert len(marker["sha256"]) == 64


def test_no_hf_repo_fails_the_checkpoint_step_only(tmp_path):
    with pytest.raises(Exception, match="hf_repo"):
        export_checkpoint(DONE, FakeKaggle(kernel_files()), None, tmp_path, None, None, "o")
    assert not (tmp_path / DONE["name"] / "export.json").exists()


def test_a_failed_upload_writes_no_marker(tmp_path):
    def upload(*_):
        raise RuntimeError("HF is down")

    with pytest.raises(RuntimeError):
        export_checkpoint(DONE, FakeKaggle(kernel_files()), upload, tmp_path,
                          "heylain/deluge-runs", None, "o")
    assert not (tmp_path / DONE["name"] / "export.json").exists()


# ---- one workflow run -------------------------------------------------------------- #

def test_a_transient_failure_is_quiet_until_the_grace_runs_out(tmp_path):
    # Review focus: an expired HF token or a Kaggle outage must not email
    # every hour from the first; it must once the run has waited past GRACE.
    broken = FakeKaggle({}, error=RuntimeError("Kaggle is down"))
    assert run_step("results", state(DONE), broken, tmp_path, NOW) == 0
    late = {**DONE, "finished": (NOW - GRACE - timedelta(minutes=1)).isoformat()}
    assert run_step("results", state(late), broken, tmp_path, NOW) == 1


def test_a_step_already_done_is_not_repeated(tmp_path):
    kaggle = FakeKaggle(kernel_files())
    assert run_step("results", state(DONE), kaggle, tmp_path, NOW) == 0
    assert run_step("results", state(DONE), kaggle, tmp_path, NOW) == 0
    assert len(kaggle.calls) == 1


def test_results_do_not_wait_on_the_checkpoint(tmp_path):
    kaggle = FakeKaggle(kernel_files())
    late = {**DONE, "finished": (NOW - GRACE * 2).isoformat()}
    assert run_step("checkpoint", state(late), kaggle, tmp_path, NOW, hf_repo=None) == 1
    assert run_step("results", state(late), kaggle, tmp_path, NOW) == 0
    assert (tmp_path / DONE["name"] / "final_eval.json").exists()


def test_the_queue_entry_is_read_without_validating_other_entries(tmp_path):
    queue = tmp_path / "runs.yaml"
    queue.write_text("runs:\n  - name: m1-a0-cfc-s1\n    model: m.yaml\n"
                     "  - name: Bad_Name\n")
    assert queue_entry(queue, "m1-a0-cfc-s1") == {"name": "m1-a0-cfc-s1", "model": "m.yaml"}
    assert queue_entry(queue, "gone") is None
```

**Modify `tests/test_chain_kaggle.py`:**

```diff
--- a/tests/test_chain_kaggle.py
+++ b/tests/test_chain_kaggle.py
@@ -162,3 +162,17 @@ def test_git_show_reads_session_py_at_a_commit():
     assert "RUN_MARKER" in git_show("HEAD")
     with pytest.raises(KaggleError, match="0000000"):
         git_show("0000000000000000000000000000000000000000")
+
+
+def test_fetch_output_passes_the_pattern_through(tmp_path):
+    runner = FakeRunner()
+    KaggleCLI("heylain", runner=runner, **LOCAL).fetch_output(
+        "deluge-x-a", tmp_path, r"(^|/)log\.jsonl$")
+    assert runner.calls[0] == ["kaggle", "kernels", "output", "heylain/deluge-x-a",
+                               "-p", str(tmp_path), "--file-pattern", r"(^|/)log\.jsonl$"]
+
+
+def test_fetch_output_raises_when_the_cli_fails(tmp_path):
+    with pytest.raises(KaggleError):
+        KaggleCLI("heylain", runner=FakeRunner(returncode=1, stderr="404"),
+                  **LOCAL).fetch_output("deluge-x-a", tmp_path, "x")
```

**Modify `tests/test_chain_workflow.py`:**

```diff
--- a/tests/test_chain_workflow.py
+++ b/tests/test_chain_workflow.py
@@ -1,7 +1,9 @@
 """The chain workflow's safety properties, read from the YAML itself."""
 
+import subprocess
 from pathlib import Path
 
+import pytest
 import yaml
 
 WORKFLOW = Path(__file__).resolve().parents[1] / ".github/workflows/chain.yml"
@@ -60,3 +62,68 @@ def test_a_state_push_that_races_a_human_push_is_retried():
     workflow, _ = load()
     commit = next(s for s in workflow["jobs"]["tick"]["steps"] if s.get("name") == "Commit state")
     assert "for attempt in" in commit["run"] and "exit 1" in commit["run"]
+
+
+# ---- export.yml (M1 design 9) ------------------------------------------------- #
+
+EXPORT = WORKFLOW.with_name("export.yml")
+
+
+def load_export():
+    workflow = yaml.safe_load(EXPORT.read_text())
+    return workflow, workflow.get("on", workflow.get(True))
+
+
+def test_export_runs_hourly_and_by_hand_only():
+    workflow, triggers = load_export()
+    assert set(triggers) == {"schedule", "workflow_dispatch"}
+    assert triggers["schedule"] == [{"cron": "17 * * * *"}]
+    assert workflow["concurrency"] == {"group": "export", "cancel-in-progress": False}
+    assert workflow["permissions"] == {"contents": "write"}
+
+
+def test_export_runs_on_master_with_a_timeout():
+    workflow, _ = load_export()
+    job = workflow["jobs"]["export"]
+    assert job["if"] == "github.ref == 'refs/heads/master'"
+    assert job["timeout-minutes"] == 60
+    assert job["steps"][0]["with"]["ref"] == "master"
+
+
+def test_results_are_committed_before_the_checkpoint_step_starts():
+    workflow, _ = load_export()
+    names = [s.get("name") or s.get("id") for s in workflow["jobs"]["export"]["steps"]]
+    assert names.index("Commit results") < names.index("Checkpoints")
+
+
+def test_only_the_checkpoint_step_sees_the_hf_token():
+    workflow, _ = load_export()
+    steps = {s.get("id"): s for s in workflow["jobs"]["export"]["steps"] if s.get("id")}
+    assert "HF_TOKEN" in steps["checkpoint"]["env"]
+    assert "HF_TOKEN" not in steps["results"]["env"]
+
+
+def test_export_pins_the_clis_it_parses():
+    workflow, _ = load_export()
+    install = next(s for s in workflow["jobs"]["export"]["steps"] if "pip install" in s.get("run", ""))
+    assert '"kaggle==2.2.4"' in install["run"] and '"huggingface_hub==' in install["run"]
+
+
+def test_the_commit_script_retries_a_racing_push():
+    script = (EXPORT.parents[1] / "export-commit.sh").read_text()
+    assert "git add docs/results/runs" in script
+    assert "git pull --rebase" in script and "for attempt in" in script
+
+
+@pytest.mark.parametrize("path", ["docs/results/runs/m1-a0-cfc-s1/final_eval.json",
+                                  "docs/results/runs/m1-a0-cfc-s1/export.json",
+                                  "deluge/data/tokenizer.py"])
+def test_nothing_the_repo_commits_is_gitignored(path):
+    # An unanchored `runs/` in .gitignore matches docs/results/runs too: every
+    # export commit would come out empty while the workflow stayed green.
+    # `data/` would likewise hide new files in deluge/data. Anchor them: /runs/.
+    code = subprocess.run(["git", "check-ignore", "-q", path],
+                          cwd=EXPORT.parents[2]).returncode
+    if code == 128:
+        pytest.skip("not a git checkout")
+    assert code == 1, f"{path} is gitignored"
```

- [ ] **Step 3: Run them to see them fail**

Run: `$PY -m pytest tests/test_chain_export.py tests/test_chain_kaggle.py tests/test_chain_workflow.py -q`
Expected: collection error, `ModuleNotFoundError: No module named 'deluge.chain.export'`.

- [ ] **Step 4: Write the exporter, its config and the workflow**

**Modify `deluge/chain/kaggle.py`:**

```diff
--- a/deluge/chain/kaggle.py
+++ b/deluge/chain/kaggle.py
@@ -125,6 +125,18 @@ class KaggleCLI:
             except json.JSONDecodeError:
                 return None
 
+    def fetch_output(self, slug: str, dest: Path, pattern: str) -> None:
+        """Download the files of a kernel's output whose path matches pattern.
+
+        The CLI re.search()es the pattern against each file's path inside the
+        output -- runs/<name>/log.jsonl for a training session -- and writes
+        the matches under dest at those paths (kaggle 2.2.4,
+        kernels_output). Nothing matching is not an error here; the caller
+        decides what it needed.
+        """
+        self._run("kernels", "output", f"{self.owner}/{slug}", "-p", str(dest),
+                  "--file-pattern", pattern)
+
     def push(self, state: dict, action: Push) -> None:
         with tempfile.TemporaryDirectory() as tmp:
             render(Path(tmp), self.owner, state, action,
```

**Create `deluge/chain/export.py`:**

```python
"""Export finished runs: results into the repo, checkpoints to Hugging Face.

Run hourly by .github/workflows/export.yml, apart from the chain's tick so a
tick never waits on a multi-GB transfer (M1 design 9). Idempotent, with no
ledger of its own: the work is read off the done records in
.github/chain/state.json, and each of a run's two steps is skipped once its
marker is in the repo.

  results     docs/results/runs/<name>/: final_eval.json (the marker),
              evals.csv and a downsampled train.csv, from the output of the
              kernel that ran the last session. The workflow commits them at
              once, so a verdict never waits on Hugging Face.
  checkpoint  the newest step-*.pt, the full log.jsonl and a run.json to
              <name>/ in the private HF repo configs/chain/export.yaml names;
              then docs/results/runs/<name>/export.json (the marker).

A failed step writes nothing and the next hourly run tries again. The exit
code is 1 -- the failed workflow emails you -- only for a run done more than
GRACE ago whose step still fails, so a transient Kaggle or HF error retries
quietly.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import yaml

from .kaggle import KaggleCLI
from .step import kernel_slug

STATE = Path(".github/chain/state.json")
QUEUE = Path("configs/chain/runs.yaml")
CONFIG = Path("configs/chain/export.yaml")
RESULTS = Path("docs/results/runs")
GRACE = timedelta(hours=3)
STEPS = ("results", "checkpoint")
MARKERS = {"results": "final_eval.json", "checkpoint": "export.json"}
TRAIN_ROWS = 500
TRAIN_COLUMNS = ("step", "tokens_seen", "loss", "lr", "loss_scale", "skipped_steps",
                 "grad_norm", "tokens_per_second", "peak_alloc_gib", "peak_reserved_gib")
RESULTS_FILES = r"(^|/)(final_eval\.json|log\.jsonl)$"
CHECKPOINT_FILES = r"(^|/)(step-\d{9}\.pt|log\.jsonl|provenance\.json)$"


class ExportError(RuntimeError):
    """A step could not finish. It wrote nothing; the next run retries it."""


# ---- what to do ------------------------------------------------------------ #

def due(state: Dict[str, Any], step: str, root: Path) -> List[Dict[str, Any]]:
    """Done records that asked for export and still lack this step's marker."""
    return [record for record in state["done"]
            if record.get("export") and not record.get("skipped") and record.get("side")
            and not (root / record["name"] / MARKERS[step]).exists()]


def overdue(record: Dict[str, Any], now: datetime) -> bool:
    return now - datetime.fromisoformat(record["finished"]) > GRACE


# ---- log.jsonl to csv -------------------------------------------------------- #

def read_log(path: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """(step records, eval records), each deduplicated by step -- a resumed
    session replays steps since its checkpoint, and the last write wins --
    and sorted by step."""
    steps: Dict[int, Dict[str, Any]] = {}
    evals: Dict[int, Dict[str, Any]] = {}
    for line in path.read_text().splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue                     # a line cut off by a kill
        if record.get("event") == "step":
            steps[record["step"]] = record
        elif record.get("event") == "eval":
            evals[record["step"]] = record
    return [steps[k] for k in sorted(steps)], [evals[k] for k in sorted(evals)]


def downsample(rows: List[Dict[str, Any]], limit: int = TRAIN_ROWS) -> List[Dict[str, Any]]:
    """Every k-th row, so at most about `limit`, always keeping the last."""
    if len(rows) <= limit:
        return rows
    every = math.ceil(len(rows) / limit)
    kept = rows[::every]
    return kept if kept[-1] is rows[-1] else kept + [rows[-1]]


def eval_row(record: Dict[str, Any]) -> Dict[str, Any]:
    """One evals.csv row: the subset loss, the buckets, and per recurrent layer
    i the decay summary (a_min_i, a_median_i, a_max_i) and h_rms_i."""
    row = {"step": record["step"], "tokens_seen": record.get("tokens_seen"),
           "subset_loss": record["subset_loss"]}
    for bucket, loss in (record.get("buckets") or {}).items():
        row[f"loss_{bucket.replace('-', '_')}"] = loss
    decay = record.get("decay") or {}
    for i, (lo, mid, hi) in enumerate(zip(decay.get("min", []), decay.get("median", []),
                                          decay.get("max", []))):
        row.update({f"a_min_{i}": lo, f"a_median_{i}": mid, f"a_max_{i}": hi})
    for i, rms in enumerate(record.get("state_rms") or []):
        row[f"h_rms_{i}"] = rms
    return row


def write_csv(path: Path, rows: List[Dict[str, Any]], columns=None) -> None:
    columns = list(columns or (rows[0].keys() if rows else []))
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


# ---- the two steps ------------------------------------------------------------ #

def _find(directory: Path, name: str) -> Path:
    found = sorted(directory.rglob(name))
    if not found:
        raise ExportError(f"the kernel output has no {name}")
    return found[0]


def export_results(record: Dict[str, Any], kaggle, root: Path) -> Path:
    slug = kernel_slug(record["name"], record["side"])
    with tempfile.TemporaryDirectory() as tmp:
        kaggle.fetch_output(slug, Path(tmp), RESULTS_FILES)
        final = _find(Path(tmp), "final_eval.json")
        steps, evals = read_log(_find(Path(tmp), "log.jsonl"))
        out = root / record["name"]
        out.mkdir(parents=True, exist_ok=True)
        write_csv(out / "train.csv", downsample(steps), TRAIN_COLUMNS)
        write_csv(out / "evals.csv", [eval_row(r) for r in evals])
        shutil.copy2(final, out / "final_eval.json")        # last: the marker
    return out


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def hf_upload(folder: Path, repo: str, name: str) -> None:
    """Upload folder to <repo>/<name>/ in one commit, creating repo private."""
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise ExportError("HF_TOKEN is not set (a repo secret, in the workflow)")
    api = HfApi(token=token)
    api.create_repo(repo, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(folder_path=str(folder), path_in_repo=name, repo_id=repo,
                      repo_type="model", commit_message=f"{name}: checkpoint, log, run.json")


def export_checkpoint(record: Dict[str, Any], kaggle, upload: Callable, root: Path,
                      hf_repo: Optional[str], entry: Optional[Dict[str, Any]],
                      owner: str) -> Path:
    if not hf_repo:
        raise ExportError(f"set hf_repo in {CONFIG}: the checkpoint has nowhere to go")
    name, slug = record["name"], kernel_slug(record["name"], record["side"])
    with tempfile.TemporaryDirectory() as tmp:
        fetched = Path(tmp) / "fetched"
        kaggle.fetch_output(slug, fetched, CHECKPOINT_FILES)
        checkpoints = sorted(fetched.rglob("step-*.pt"), key=lambda p: p.name)
        if not checkpoints:
            raise ExportError(f"the output of {slug} has no step-*.pt")
        newest = checkpoints[-1]
        stage = Path(tmp) / "stage"
        stage.mkdir()
        shutil.move(str(newest), stage / newest.name)
        shutil.move(str(_find(fetched, "log.jsonl")), stage / "log.jsonl")
        provenance = sorted(fetched.rglob("provenance.json"))
        (stage / "run.json").write_text(json.dumps({
            "run": entry, "done": record,
            "provenance": json.loads(provenance[0].read_text()) if provenance else None,
        }, indent=2) + "\n")
        size, digest = (stage / newest.name).stat().st_size, sha256(stage / newest.name)
        upload(stage, hf_repo, name)
    out = root / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "export.json").write_text(json.dumps({
        "hf_repo": hf_repo, "path": f"{name}/{newest.name}", "sha256": digest,
        "size": size, "source_kernel": f"{owner}/{slug}"}, indent=2) + "\n")
    return out


# ---- one run of the workflow step ------------------------------------------- #

def queue_entry(queue: Path, name: str) -> Optional[Dict[str, Any]]:
    """The run's entry in runs.yaml, unvalidated: a typo in a later entry must
    not block exporting an earlier run."""
    runs = (yaml.safe_load(queue.read_text()) or {}).get("runs") or []
    return next((run for run in runs if isinstance(run, dict) and run.get("name") == name), None)


def run_step(step: str, state: Dict[str, Any], kaggle, root: Path, now: datetime,
             upload: Callable = hf_upload, hf_repo: Optional[str] = None,
             queue: Path = QUEUE, owner: str = "") -> int:
    code = 0
    for record in due(state, step, root):
        name = record["name"]
        try:
            if step == "results":
                export_results(record, kaggle, root)
            else:
                export_checkpoint(record, kaggle, upload, root, hf_repo,
                                  queue_entry(queue, name), owner)
        except Exception as error:  # noqa: BLE001 - any failure: retry next hour
            late = overdue(record, now)
            print(f"[export] {name}: {step} failed{' (overdue)' if late else ''}: "
                  f"{error!r}", file=sys.stderr)
            code = 1 if late else code
            continue
        print(f"[export] {name}: {step} exported")
    return code


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--step", choices=STEPS, required=True)
    parser.add_argument("--state", type=Path, default=STATE)
    parser.add_argument("--queue", type=Path, default=QUEUE)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--root", type=Path, default=RESULTS)
    args = parser.parse_args(argv)

    owner = os.environ.get("KAGGLE_USERNAME")
    if not owner:
        parser.error("KAGGLE_USERNAME is not set (a repo secret, in the workflow)")
    config = yaml.safe_load(args.config.read_text()) or {}
    state = json.loads(args.state.read_text())
    return run_step(args.step, state, KaggleCLI(owner), args.root,
                    datetime.now(timezone.utc), hf_repo=config.get("hf_repo"),
                    queue=args.queue, owner=owner)


if __name__ == "__main__":
    sys.exit(main())
```

**Create `configs/chain/export.yaml`:**

```yaml
# Where .github/workflows/export.yml puts checkpoints (deluge/chain/export.py):
# a private Hugging Face model repo, "<hf-user>/<repo>", created private if it
# does not exist. The workflow also needs the HF_TOKEN repo secret, a token
# that can write to and create repos in that namespace (docs/kaggle.md,
# "Results and checkpoints").
#
# null until you set it. Checkpoint exports fail until then; results do not.
hf_repo: null
```

**Create `.github/workflows/export.yml`:**

```yaml
# Exports finished runs (deluge/chain/export.py): results into the repo, and
# checkpoints to the private Hugging Face repo in configs/chain/export.yaml.
# See docs/kaggle.md ("Results and checkpoints").
#
# Apart from chain.yml so a tick never waits on a multi-GB transfer. As there:
# no pull_request trigger, so the Kaggle and HF tokens are never reachable
# from a fork's code.
name: export

on:
  schedule:
    - cron: "17 * * * *"
  workflow_dispatch:

concurrency:
  group: export
  cancel-in-progress: false

permissions:
  contents: write

jobs:
  export:
    # Results are committed to master, where the chain's state lives.
    if: github.ref == 'refs/heads/master'
    runs-on: ubuntu-latest
    timeout-minutes: 60
    steps:
      - uses: actions/checkout@v4
        with:
          ref: master
          fetch-depth: 0
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      # kaggle pinned as in chain.yml; huggingface_hub to the 1.x API that
      # export.py calls (create_repo, upload_folder).
      - run: pip install -e . "kaggle==2.2.4" "huggingface_hub==1.33.0"
      - id: results
        name: Results
        env:
          KAGGLE_USERNAME: ${{ secrets.KAGGLE_USERNAME }}
          KAGGLE_KEY: ${{ secrets.KAGGLE_KEY }}
        run: |
          set +e
          python -m deluge.chain.export --step results
          echo "code=$?" >> "$GITHUB_OUTPUT"
      # Committed before the checkpoint step starts: a verdict never waits on HF.
      - name: Commit results
        if: always()
        run: bash .github/export-commit.sh results
      - id: checkpoint
        name: Checkpoints
        env:
          KAGGLE_USERNAME: ${{ secrets.KAGGLE_USERNAME }}
          KAGGLE_KEY: ${{ secrets.KAGGLE_KEY }}
          HF_TOKEN: ${{ secrets.HF_TOKEN }}
        run: |
          set +e
          python -m deluge.chain.export --step checkpoint
          echo "code=$?" >> "$GITHUB_OUTPUT"
      - name: Commit checkpoint markers
        if: always()
        run: bash .github/export-commit.sh checkpoints
      - name: Fail if an export is overdue
        if: steps.results.outputs.code != '0' || steps.checkpoint.outputs.code != '0'
        run: exit 1
```

**Create `.github/export-commit.sh`:**

```bash
#!/usr/bin/env bash
# Commit what deluge/chain/export.py wrote under docs/results/runs, and push
# it. Called twice by .github/workflows/export.yml, once per step. The push
# retries because the chain's tick commits state.json to the same branch.
# -e: a failed `git add` (a path .gitignore matches) must fail the step, not
# leave the commit silently empty.
set -euo pipefail
what="$1"                       # results | checkpoints
[ -d docs/results/runs ] || exit 0
git add docs/results/runs
git diff --cached --quiet && exit 0
runs=$(git diff --cached --name-only | cut -d/ -f4 | sort -u | paste -sd, -)
git config user.name "github-actions[bot]"
git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
git commit --quiet -m "export: $what ($runs)"
for attempt in 1 2 3 4 5; do
  git pull --rebase --quiet && git push --quiet && exit 0
  sleep $((attempt * 5))
done
echo "::error::could not push the export after 5 attempts"
exit 1
```

- [ ] **Step 5: Run them to see them pass**

Run: `$PY -m pytest tests/test_chain_export.py tests/test_chain_kaggle.py tests/test_chain_workflow.py -q`
Expected: `54 passed`. Then `$PY -m pytest -q`: `479 passed, 1 skipped`.

Check the commit script against a throwaway repo. It must make one commit naming both runs, do nothing when there is nothing new, and fail loudly when `.gitignore` hides the results:
```bash
T=$(mktemp -d) && git init -q --bare $T/remote.git && git clone -q $T/remote.git $T/w 2>/dev/null
cd $T/w && git commit -q --allow-empty -m init && git branch -M master && git push -q -u origin master
mkdir -p .github docs/results/runs/a docs/results/runs/b && cp /home/LAIN/dev/Deluge/.github/export-commit.sh .github/
echo 1 > docs/results/runs/a/final_eval.json && echo 2 > docs/results/runs/b/evals.csv
bash .github/export-commit.sh results && git log --oneline -1 && bash .github/export-commit.sh results; echo "exit $?"
echo 'runs/' > .gitignore && mkdir docs/results/runs/c && echo 3 > docs/results/runs/c/final_eval.json
bash .github/export-commit.sh results; echo "exit $?"
cd /home/LAIN/dev/Deluge
```
Expected: `export: results (a,b)`, then `exit 0`, then git's "paths are ignored by one of your .gitignore files" and `exit 1`.

- [ ] **Step 6: Commit**

```bash
git add deluge/chain/kaggle.py deluge/chain/export.py configs/chain/export.yaml .github/workflows/export.yml .github/export-commit.sh tests/test_chain_export.py tests/test_chain_kaggle.py tests/test_chain_workflow.py
git commit -F - <<'EOF'
chain: hourly export of results to the repo and checkpoints to HF

Two idempotent steps per done run with export: true, each keyed on its
own marker: results (final_eval.json, evals.csv, a downsampled
train.csv) committed at once, then the newest checkpoint, the full log
and run.json uploaded to the private HF repo in configs/chain/export.yaml.
Failures retry quietly for 3 h before the workflow fails. The commit step
fails loudly if git ignores the results, and a test keeps .gitignore from
matching docs/results/runs.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_014aUsWk2mR3EEzk211iLJE2
EOF
```

---

