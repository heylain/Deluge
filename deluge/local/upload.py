"""A hand-off upload in a child process, cut off at a time limit.

Bucket uploads always go through hf_xet (HF_HUB_DISABLE_XET does not apply to
them), and hf_xet hung on this machine once. In the runner's own process a hung
upload would hang the runner, at a heartbeat inside the training watch loop. So
each upload runs as `python -m deluge.local.upload <bucket> <name> <files...>`
in its own process group; at UPLOAD_LIMIT, or as soon as a stop is requested,
the whole group is killed and the upload counts as failed: the hand-off stays
pending and is retried. Scratch.upload adds before it deletes, so a kill leaves
the folder with two checkpoints at worst, never none.

The child imports deluge from its working directory (the runner's clone), reads
the same token as the runner (huggingface_hub's get_token) and runs with
HF_HUB_DISABLE_XET=1, as the runner does.
"""

import os
import signal
import subprocess
import sys
import time
from datetime import timedelta
from pathlib import Path
from typing import Callable, List, Optional, Sequence

UPLOAD_LIMIT = timedelta(minutes=45)
POLL = 1.0                      # seconds between checks for a stop


def log(message: str) -> None:
    print(f"[local] {message}", flush=True)


def command(bucket: str, name: str, files: Sequence[Path],
            python: str = sys.executable) -> List[str]:
    return [python, "-m", "deluge.local.upload", bucket, name, *map(str, files)]


def run_limited(cmd: List[str], limit: timedelta,
                stopping: Callable[[], bool] = lambda: False,
                cwd: Optional[Path] = None) -> bool:
    """True when cmd exits 0 within `limit`. At the limit, or once stopping(),
    SIGKILL to its whole process group, and False."""
    env = {**os.environ, "HF_HUB_DISABLE_XET": "1"}
    try:
        proc = subprocess.Popen(cmd, cwd=None if cwd is None else str(cwd), env=env,
                                stdin=subprocess.DEVNULL, start_new_session=True)
    except OSError as error:
        log(f"the upload did not start: {error!r}")
        return False
    deadline = time.monotonic() + limit.total_seconds()
    while not stopping():
        left = deadline - time.monotonic()
        if left <= 0:
            log(f"upload cut off at the {limit.total_seconds() / 60:.0f} min limit")
            break
        try:
            return proc.wait(timeout=min(POLL, left)) == 0
        except subprocess.TimeoutExpired:
            continue
    if proc.poll() is not None:
        return proc.returncode == 0
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    proc.wait()
    return False


class ChildUpload:
    """The runner's `upload(name, files, stopping) -> bool`, one child per call."""

    def __init__(self, bucket: str, limit: timedelta = UPLOAD_LIMIT,
                 python: str = sys.executable, cwd: Optional[Path] = None):
        self.bucket, self.limit, self.python, self.cwd = bucket, limit, python, cwd

    def __call__(self, name: str, files: Sequence[Path],
                 stopping: Callable[[], bool] = lambda: False) -> bool:
        return run_limited(command(self.bucket, name, files, self.python), self.limit,
                           stopping, self.cwd)


def _scratch(bucket: str):
    from huggingface_hub import HfApi, get_token
    from ..vast.scratch import Scratch
    return Scratch(bucket, HfApi(token=get_token()))


def main(argv: Optional[List[str]] = None) -> int:
    """The child: 0 when host.upload (with its retries) succeeded, else 1."""
    os.environ["HF_HUB_DISABLE_XET"] = "1"     # before huggingface_hub is imported
    args = sys.argv[1:] if argv is None else argv
    if len(args) < 3:
        print("usage: python -m deluge.local.upload BUCKET NAME FILE...", file=sys.stderr)
        return 2
    from ..vast import host
    bucket, name, files = args[0], args[1], [Path(f) for f in args[2:]]
    return 0 if host.upload(_scratch(bucket), name, files) else 1


if __name__ == "__main__":
    sys.exit(main())
