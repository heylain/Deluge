"""One Vast session of a run: what `python3 -m deluge.vast.host` does on the instance.

The bootstrap (deluge/vast/bootstrap.py) has installed the repo at the run's
commit and passes the spec in DELUGE_RUN_B64. This is deluge/chain/session.py's
shape, with an HF scratch bucket in place of Kaggle outputs:

  1. fewer CUDA devices of the run's GPU model than num_gpus -> report NO_GPU
  2. download the data from the HF dataset repo and check it against its
     checksums and provenance
  3. fetch the run's newest checkpoint and log from scratch; a session that is
     not the run's first and finds none refuses to train from step 0
  4. upload the newest checkpoint every upload_minutes while
  5. python -m deluge.train runs
  6. always: upload the newest checkpoint, the log, the final eval and the
     provenance, then session.json last, on its own; the watcher reads that

Uploads retry and then give up quietly: the instance is about to be destroyed
whatever happens, so a raise would only lose the session.json behind it.

Only the standard library is imported at module level, as in session.py: torch
and huggingface_hub are imported where they are used.
"""

import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Callable, List, Optional

WORK = Path("/tmp/deluge-work")     # /tmp is on the instance's own disk (Task 0)
SRC = Path(__file__).resolve().parents[2]
DATA_FILES = ("train.bin", "heldout.bin", "provenance.json", "checksums.json")
CHECKPOINT = re.compile(r"step-\d{9}\.pt")
LOG, FINAL_EVAL, SESSION = "log.jsonl", "final_eval.json", "session.json"
UPLOAD_TRIES = 3
BACKOFF_SECONDS = 10
POLL_SECONDS = 60


def log(message: str) -> None:
    print(f"[host] {message}", flush=True)


class Terminated(Exception):
    """SIGTERM arrived before training: stop, and let the finally upload."""


class SigtermHandler:
    """SIGTERM raises Terminated before training, and is only noted from then on.

    It comes from `timeout` at the limit, which signals the whole process group,
    or from the bootstrap passing on a Vast stop to `timeout`. Either way
    deluge.train gets it too, and stops at a step boundary, saves and exits 2.
    Raising inside subprocess.run would SIGKILL it mid-save, so while it runs
    the host waits for it; and once the final uploads start nothing may cut
    them short.
    """

    def __init__(self):
        self.received = False
        self.raising = True

    def __call__(self, signum, frame):
        self.received = True
        if self.raising:
            self.raising = False
            raise Terminated("SIGTERM")


def cuda_device_names() -> List[str]:
    try:
        import torch
    except ImportError:
        return []
    if not torch.cuda.is_available():
        return []
    return [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]


def gpu_matches(name: str, gpu: str) -> bool:
    """torch's `NVIDIA GeForce RTX 5070 Ti` is Vast's `RTX 5070 Ti`, not `RTX 5070`."""
    return name == gpu or name.endswith(" " + gpu)


def hf_download(repo: str, filename: str, dest: Path, token: Optional[str] = None) -> None:
    from huggingface_hub import hf_hub_download
    # The read-only dataset token, never HF_TOKEN (the bucket's, which can write):
    # the one given, else HF_DATA_TOKEN -- a KeyError, before any download, if
    # neither is there.
    hf_hub_download(repo_id=repo, repo_type="dataset", filename=filename, local_dir=dest,
                    token=token if token is not None else os.environ["HF_DATA_TOKEN"])


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_data(repo: str, dest: Path, token: Optional[str] = None) -> Path:
    """The dataset's files in dest, checked; returns train.bin. `token` as in
    hf_download."""
    for filename in DATA_FILES:
        hf_download(repo, filename, dest, token)
    checksums = json.loads((dest / "checksums.json").read_text())
    for filename in DATA_FILES[:-1]:
        expected = checksums.get(filename)
        if expected is None:
            raise ValueError(f"checksums.json does not list {filename}")
        size = (dest / filename).stat().st_size
        if size != expected["size"] or sha256(dest / filename) != expected["sha256"]:
            raise ValueError(f"{filename} does not match checksums.json")
    provenance = json.loads((dest / "provenance.json").read_text())
    train = dest / "train.bin"
    if train.stat().st_size != 2 * provenance["tokens"]["train"]:    # uint16 tokens
        raise ValueError(f"train.bin is {train.stat().st_size} bytes, not 2 x "
                         f"{provenance['tokens']['train']} tokens")
    return train


def newest_checkpoint(out_dir: Path) -> Optional[Path]:
    found = sorted(p for p in out_dir.glob("step-*.pt") if CHECKPOINT.fullmatch(p.name))
    return found[-1] if found else None


def upload(scratch, name: str, files: List[Path]) -> bool:
    """Scratch.upload, tried UPLOAD_TRIES times; a failure is printed, never raised."""
    names = [f.name for f in files]
    for attempt in range(1, UPLOAD_TRIES + 1):
        try:
            scratch.upload(name, files)
            log(f"uploaded {names}")
            return True
        except Exception as error:  # noqa: BLE001 - nothing may stop session.json
            log(f"upload of {names} failed ({attempt}/{UPLOAD_TRIES}): {error!r}")
            if attempt < UPLOAD_TRIES:
                time.sleep(BACKOFF_SECONDS * attempt)
    return False


class Uploader:
    """Sends the run's newest checkpoint, with its log, to scratch.

    `uploaded` names the newest checkpoint known to be in scratch: fetched at
    resume, or sent since. A background thread polls every POLL_SECONDS and
    uploads once every_seconds have passed on `clock` and the checkpoint has
    changed. stop() joins it, so the final upload never runs beside a periodic
    one: Scratch.upload deletes every checkpoint but its own, and an older
    upload finishing last would delete the newer checkpoint.
    """

    def __init__(self, scratch, name: str, out_dir: Path, every_seconds: float,
                 clock: Callable[[], float], uploaded: Optional[str] = None):
        self.scratch, self.name, self.out_dir = scratch, name, out_dir
        self.every, self.clock = every_seconds, clock
        self.uploaded = uploaded
        self.due = clock() + every_seconds
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def send(self, files: List[Path]) -> None:
        files = [f for f in files if f.exists()]
        if files and upload(self.scratch, self.name, files):
            sent = [f.name for f in files if CHECKPOINT.fullmatch(f.name)]
            if sent:
                self.uploaded = sent[-1]

    def poll(self) -> None:
        now = self.clock()
        if now < self.due:
            return
        self.due = now + self.every
        checkpoint = newest_checkpoint(self.out_dir)
        if checkpoint is not None and checkpoint.name != self.uploaded:
            self.send([checkpoint, self.out_dir / LOG])

    def _loop(self) -> None:
        while not self._stop.wait(POLL_SECONDS):
            try:
                self.poll()
            except Exception:  # noqa: BLE001 - a bad poll must not end the uploads
                traceback.print_exc()

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, name="uploader", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()


def instance_id() -> Optional[int]:
    try:
        return int(os.environ.get("CONTAINER_ID", ""))
    except ValueError:
        return None


def main(spec: dict, work: Path, scratch, run_cmd: Callable = subprocess.run,
         gpus: Callable[[], List[str]] = cuda_device_names,
         clock: Callable[[], float] = time.monotonic, *, src: Path = SRC) -> int:
    """Run one session; return its exit code, which session.json also records."""
    from deluge.chain.session import resolve_data, tokens_seen, train_command
    from deluge.chain.step import NO_GPU, NO_HANDOFF

    run = spec["run"]
    name = run["name"]
    out_dir = work / "runs" / name
    data_dir = work / "data"
    record = {"run_id": run["run_id"], "session": spec["session"], "exit_code": 1,
              "tokens_seen": 0, "checkpoint": False,
              "vast": {"instance_id": instance_id(), "machine_id": spec["machine_id"]}}
    uploader = Uploader(scratch, name, out_dir, spec["upload_minutes"] * 60, clock)
    fetched: Optional[str] = None       # the checkpoint fetched from scratch at resume
    sigterm = SigtermHandler()
    previous = signal.signal(signal.SIGTERM, sigterm)
    try:
        found = gpus()
        matching = [n for n in found if gpu_matches(n, run["gpu"])]
        log(f"GPUs {found}; {len(matching)} of the {run['num_gpus']} needed are {run['gpu']}")
        if len(matching) < run["num_gpus"]:
            record["exit_code"] = NO_GPU
            return NO_GPU

        work.mkdir(parents=True, exist_ok=True)
        if run["data"] == "synthetic":
            data = resolve_data("synthetic", work, work)
        else:
            data = fetch_data(spec["data_repo"], data_dir)

        out_dir.mkdir(parents=True, exist_ok=True)
        newest = scratch.newest_checkpoint(name)
        if newest is None and not spec["first"]:
            # The run has made progress, and its checkpoint is missing: training
            # from step 0 would quietly throw that progress away.
            log(f"session {spec['session']} found no checkpoint in scratch; "
                f"refusing to start {name} from scratch")
            record["exit_code"] = NO_HANDOFF
            return NO_HANDOFF
        if newest is not None:
            fetched = newest
            scratch.fetch(name, out_dir, rf"^({re.escape(newest)}|{re.escape(LOG)})$")
            if not (out_dir / newest).exists():
                # Scratch.fetch skips a file gone from its fresh listing: the same
                # refusal as finding no checkpoint at all.
                log(f"{newest} did not arrive from scratch; refusing to start {name} "
                    f"from scratch")
                record["exit_code"] = NO_HANDOFF
                return NO_HANDOFF
            uploader.uploaded = newest
        log(f"{run['run_id']} session {spec['session']}, resuming from {newest}")

        uploader.start()
        # Vast runs are GPU runs; session.train_command adds --data-parallel at 2+.
        cmd = train_command({**run, "accelerator": "gpu"}, data, out_dir,
                            run["num_gpus"], src)
        cmd += ["--micro-batch", str(run["micro_batch"]),
                "--deadline-minutes", str(spec["deadline_minutes"])]
        sigterm.raising = False
        if sigterm.received:
            raise Terminated("SIGTERM before training")
        record["exit_code"] = run_cmd(cmd, cwd=str(src)).returncode
    except Exception:  # noqa: BLE001 - anything at all must still reach session.json
        traceback.print_exc()
    finally:
        sigterm.raising = False
        uploader.stop()
        # Never the checkpoint fetched at resume: scratch has it already, and a copy cut
        # short by a failed fetch would replace the good one under the same name.
        checkpoint = newest_checkpoint(out_dir)
        if checkpoint is not None and checkpoint.name == fetched:
            checkpoint = None
        uploader.send([p for p in (checkpoint, out_dir / LOG, out_dir / FINAL_EVAL,
                                   data_dir / "provenance.json") if p is not None])
        record["tokens_seen"] = tokens_seen(out_dir / LOG)
        # Whether scratch holds a checkpoint of this run: fetched, or sent this session.
        record["checkpoint"] = uploader.uploaded is not None
        work.mkdir(parents=True, exist_ok=True)
        (work / SESSION).write_text(json.dumps(record, indent=2) + "\n")
        log(f"session: {record}")
        upload(scratch, name, [work / SESSION])
        signal.signal(signal.SIGTERM, previous)
    return record["exit_code"]


if __name__ == "__main__":
    from huggingface_hub import HfApi       # reads HF_TOKEN from the environment

    from deluge.vast.bootstrap import decode_spec
    from deluge.vast.scratch import Scratch

    spec = decode_spec(os.environ["DELUGE_RUN_B64"])
    main(spec, WORK, Scratch(spec["scratch_bucket"], HfApi()))
    sys.exit(0)     # the bootstrap destroys the instance whatever happened here
