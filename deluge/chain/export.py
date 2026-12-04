"""Export finished runs: results into the repo, checkpoints to Hugging Face.

Run hourly by .github/workflows/export.yml, apart from the chain's tick so a
tick never waits on a multi-GB transfer (M1 design 9). Idempotent, with no
ledger of its own: the work is read off the done records in
.github/chain/state.json, .github/vast/state.json and .github/local/state.json,
and each of a run's two
steps is skipped once its marker is in the repo. A Kaggle record's files come
from its kernel's output; a Vast or local record's (platform == "vast" or
"local") from its folder in the scratch bucket. Each checkpoint step starts by sweeping the bucket: a
folder is deleted only once its run's export.json is in the checkout, that is
committed, so a failed marker commit leaves the source for the retry.

  results     docs/results/runs/<name>/: final_eval.json (the marker),
              evals.csv, a downsampled train.csv and platform.json (the env of
              every session; a Vast run's GPU, image and history too, a local run's GPU and
              history), from the
              output of the kernel that ran the last session. The workflow commits them at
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
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import yaml

from .kaggle import KaggleCLI, git_show
from .step import kernel_slug

STATE = Path(".github/chain/state.json")
VAST_STATE = Path(".github/vast/state.json")
QUEUE = Path("configs/chain/runs.yaml")
VAST_QUEUE = Path("configs/vast/runs.yaml")
LOCAL_STATE = Path(".github/local/state.json")
LOCAL_QUEUE = Path("configs/local/runs.yaml")
VAST_CONFIG = Path("configs/vast/vast.yaml")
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

def is_vast(record: Dict[str, Any]) -> bool:
    return record.get("platform") == "vast"


def from_scratch(record: Dict[str, Any]) -> bool:
    """Its files are in the scratch bucket: a Vast run's, or a local run's."""
    return record.get("platform") in ("vast", "local")


def read_done(*paths: Path) -> Dict[str, Any]:
    """The done records of every state file there is, as one state."""
    done: List[Dict[str, Any]] = []
    for path in paths:
        if Path(path).exists():
            done += json.loads(Path(path).read_text())["done"]
    return {"done": done}


def due(state: Dict[str, Any], step: str, root: Path) -> List[Dict[str, Any]]:
    """Done records that asked for export and still lack this step's marker.

    A Kaggle record needs its side. A scratch record's checkpoint step waits for
    its results marker: the sweep deletes the scratch folder once the
    checkpoint is exported, and it is the results step's only source.
    """
    def wanted(record: Dict[str, Any]) -> bool:
        if not record.get("export") or record.get("skipped"):
            return False
        if not from_scratch(record) and not record.get("side"):
            return False
        if (root / record["name"] / MARKERS[step]).exists():
            return False
        return not (from_scratch(record) and step == "checkpoint"
                    and not (root / record["name"] / MARKERS["results"]).exists())

    return [record for record in state["done"] if wanted(record)]


def overdue(record: Dict[str, Any], now: datetime) -> bool:
    return now - datetime.fromisoformat(record["finished"]) > GRACE


# ---- log.jsonl to csv -------------------------------------------------------- #

def start_envs(path: Path) -> List[Any]:
    """The env of every start event in log.jsonl: one per session."""
    envs = []
    for line in path.read_text().splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if record.get("event") == "start":
            envs.append(record.get("env"))
    return envs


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


def source_for(record: Dict[str, Any], kaggle, scratch) -> Callable[[Path, str], None]:
    """fetch(dest, pattern) for the place the record's files are: its scratch
    folder if it ran on Vast or locally, else its Kaggle kernel's output."""
    if from_scratch(record):
        if scratch is None:
            raise ExportError("no scratch bucket to fetch a Vast or local run from")
        return lambda dest, pattern: scratch.fetch(record["name"], dest, pattern)
    slug = kernel_slug(record["name"], record["side"])
    return lambda dest, pattern: kaggle.fetch_output(slug, dest, pattern)


def platform_info(record: Dict[str, Any], log: Path) -> Dict[str, Any]:
    info: Dict[str, Any] = {"env": start_envs(log)}
    if is_vast(record):
        info.update(gpu=record.get("gpu"), image=record.get("image"),
                    history=record.get("history"))
    elif record.get("platform") == "local":
        info.update(gpu=record.get("gpu"), history=record.get("history"))
    return info


def export_results(record: Dict[str, Any], kaggle, root: Path, scratch=None) -> Path:
    """Every row is built and every file written outside the repo first, then
    moved in with the marker last: export.yml commits whatever is under
    docs/results/runs, so a step that fails part-way must leave nothing there."""
    fetch = source_for(record, kaggle, scratch)
    with tempfile.TemporaryDirectory() as fetched, tempfile.TemporaryDirectory() as stage:
        fetch(Path(fetched), RESULTS_FILES)
        final = _find(Path(fetched), "final_eval.json")
        log = _find(Path(fetched), "log.jsonl")
        steps, evals = read_log(log)
        train_rows, eval_rows = downsample(steps), [eval_row(r) for r in evals]
        write_csv(Path(stage) / "train.csv", train_rows, TRAIN_COLUMNS)
        write_csv(Path(stage) / "evals.csv", eval_rows)
        platform = json.dumps(platform_info(record, log), indent=2) + "\n"
        shutil.copy2(final, Path(stage) / "final_eval.json")
        out = root / record["name"]
        out.mkdir(parents=True, exist_ok=True)
        for name in ("train.csv", "evals.csv"):
            shutil.move(str(Path(stage) / name), out / name)
        (out / "platform.json").write_text(platform)           # before the marker
        shutil.move(str(Path(stage) / MARKERS["results"]), out / MARKERS["results"])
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
                      owner: str, scratch=None) -> Path:
    if not hf_repo:
        raise ExportError(f"set hf_repo in {CONFIG}: the checkpoint has nowhere to go")
    name = record["name"]
    where = f"scratch:{name}" if from_scratch(record) else kernel_slug(name, record["side"])
    fetch = source_for(record, kaggle, scratch)
    with tempfile.TemporaryDirectory() as tmp:
        fetched = Path(tmp) / "fetched"
        fetch(fetched, CHECKPOINT_FILES)
        checkpoints = sorted(fetched.rglob("step-*.pt"), key=lambda p: p.name)
        if not checkpoints:
            raise ExportError(f"the output of {where} has no step-*.pt")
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
    if is_vast(record):
        source = {"source": f"vast:{record['instance_id']}"}
    elif from_scratch(record):
        source = {"source": "local"}
    else:
        source = {"source_kernel": f"{owner}/{where}"}
    out = root / name
    out.mkdir(parents=True, exist_ok=True)
    marker = out / MARKERS["checkpoint"]
    marker.write_text(json.dumps({
        "hf_repo": hf_repo, "path": f"{name}/{newest.name}", "sha256": digest,
        "size": size, **source}, indent=2) + "\n")
    return out


def sweep_scratch(state: Dict[str, Any], root: Path, scratch, now: datetime) -> int:
    """Delete the scratch folder of every Vast or local run whose export.json is already
    in the checkout (so committed: the workflow commits after this step, and the
    next hour's run sees it), and which the bucket still holds. Not in the run
    that exports: if that run's commit failed, the folder is the retry's source.
    A failure is reported and retried next hour; the exit code is 1 only for a
    run past GRACE, as for an export."""
    exported = [r for r in state["done"] if from_scratch(r)
                and (root / r["name"] / MARKERS["checkpoint"]).exists()]
    if not exported:
        return 0
    code = 0
    try:
        if scratch is None:
            raise ExportError("no scratch bucket (is HF_TOKEN set?)")
        held = scratch.run_names()
    except Exception as error:  # noqa: BLE001
        late = any(overdue(r, now) for r in exported)
        print(f"[export] scratch sweep failed{' (overdue)' if late else ''}: {error!r}",
              file=sys.stderr)
        return 1 if late else 0
    for record in exported:
        if record["name"] not in held:
            continue
        try:
            scratch.delete_run(record["name"])
        except Exception as error:  # noqa: BLE001
            late = overdue(record, now)
            print(f"[export] {record['name']}: scratch sweep failed"
                  f"{' (overdue)' if late else ''}: {error!r}", file=sys.stderr)
            code = 1 if late else code
            continue
        print(f"[export] {record['name']}: scratch folder deleted")
    return code


# ---- one run of the workflow step ------------------------------------------- #

def queue_entry(text: str, name: str) -> Optional[Dict[str, Any]]:
    """The run's entry in runs.yaml's text, unvalidated: a typo in a later
    entry must not block exporting an earlier run."""
    runs = (yaml.safe_load(text) or {}).get("runs") or []
    return next((run for run in runs if isinstance(run, dict) and run.get("name") == name), None)


def pinned_entry(record: Dict[str, Any], queue: Path,
                 show: Callable[[str, str], str] = git_show,
                 path: Path = QUEUE) -> Optional[Dict[str, Any]]:
    """The run's queue entry as it read at the commit the run pinned, which is
    what ran: runs.yaml may have been edited since, which only matters for runs
    not yet started. Today's queue only for a record with no commit. `path` is
    the queue's place in the repo: the chain's, the Vast one or the local one."""
    commit = record.get("commit")
    text = show(commit, path.as_posix()) if commit else queue.read_text()
    return queue_entry(text, record["name"])


def run_step(step: str, state: Dict[str, Any], kaggle, root: Path, now: datetime,
             upload: Callable = hf_upload, hf_repo: Optional[str] = None,
             queue: Path = QUEUE, owner: str = "", show: Callable = git_show,
             scratch=None, vast_queue: Path = VAST_QUEUE,
             local_queue: Path = LOCAL_QUEUE) -> int:
    code = sweep_scratch(state, root, scratch, now) if step == "checkpoint" else 0
    for record in due(state, step, root):
        name = record["name"]
        try:
            if step == "results":
                export_results(record, kaggle, root, scratch)
            else:
                if is_vast(record):
                    entry = pinned_entry(record, vast_queue, show, VAST_QUEUE)
                elif from_scratch(record):
                    entry = pinned_entry(record, local_queue, show, LOCAL_QUEUE)
                else:
                    entry = pinned_entry(record, queue, show)
                export_checkpoint(record, kaggle, upload, root, hf_repo, entry, owner,
                                  scratch)
        except Exception as error:  # noqa: BLE001 - any failure: retry next hour
            late = overdue(record, now)
            print(f"[export] {name}: {step} failed{' (overdue)' if late else ''}: "
                  f"{error!r}", file=sys.stderr)
            if not isinstance(error, ExportError):
                # Not a step that could not finish but code that broke: in an
                # unattended job the traceback is the only report there is.
                traceback.print_exc()
            code = 1 if late else code
            continue
        print(f"[export] {name}: {step} exported")
    return code


def make_scratch(config_path: Path):
    """The scratch bucket named in vast.yaml. HfApi is imported here so a
    Kaggle-only export needs neither huggingface_hub nor HF_TOKEN."""
    token = os.environ.get("HF_TOKEN")
    if not token:       # checked first: the more useful message of the two
        raise ExportError("HF_TOKEN is not set (a repo secret, in the workflow)")
    from huggingface_hub import HfApi

    from ..vast.scratch import Scratch

    bucket = yaml.safe_load(config_path.read_text())["scratch_bucket"]
    return Scratch(bucket, HfApi(token=token))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--step", choices=STEPS, required=True)
    parser.add_argument("--state", type=Path, default=STATE)
    parser.add_argument("--vast-state", type=Path, default=VAST_STATE)
    parser.add_argument("--queue", type=Path, default=QUEUE)
    parser.add_argument("--vast-queue", type=Path, default=VAST_QUEUE)
    parser.add_argument("--local-state", type=Path, default=LOCAL_STATE)
    parser.add_argument("--local-queue", type=Path, default=LOCAL_QUEUE)
    parser.add_argument("--vast-config", type=Path, default=VAST_CONFIG)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--root", type=Path, default=RESULTS)
    args = parser.parse_args(argv)

    owner = os.environ.get("KAGGLE_USERNAME")
    if not owner:
        parser.error("KAGGLE_USERNAME is not set (a repo secret, in the workflow)")
    config = yaml.safe_load(args.config.read_text()) or {}
    state = read_done(args.state, args.vast_state, args.local_state)
    scratch = None
    if any(from_scratch(record) for record in state["done"]):
        try:
            scratch = make_scratch(args.vast_config)
        except Exception as error:  # noqa: BLE001 - Kaggle records still export
            print(f"[export] no scratch bucket: {error!r}", file=sys.stderr)
    return run_step(args.step, state, KaggleCLI(owner), args.root,
                    datetime.now(timezone.utc), hf_repo=config.get("hf_repo"),
                    queue=args.queue, owner=owner, scratch=scratch,
                    vast_queue=args.vast_queue, local_queue=args.local_queue)


if __name__ == "__main__":
    sys.exit(main())
