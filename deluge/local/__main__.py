"""`python -m deluge.local run | status [--home DIR]`.

`run` is what the systemd user service starts: WorkingDirectory is the runner's
clone and deluge is imported from there (it is not installed in the venv).
huggingface_hub and deluge.vast.* are imported inside `run` only, so `status`
and importing this module stay light.
"""

import argparse
import os
import shutil
import signal
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from . import DEFAULT_HOME


def gpu_name() -> str:
    """The first GPU's name from nvidia-smi ("" when it fails; the runner then
    alerts on a GPU mismatch). No torch: CUDA stays out of the long-lived runner."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True, check=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return ""
    lines = out.stdout.strip().splitlines()
    return lines[0].strip() if lines else ""


def build_runner(home: Path):
    import time
    import yaml
    from huggingface_hub import get_token
    from ..vast import host
    from . import process
    from .repo import Clone
    from .runner import Runner
    from .upload import ChildUpload

    clone = Clone(home / "clone")
    settings = yaml.safe_load((home / "clone" / "configs/vast/vast.yaml").read_text())
    token = get_token()
    # each hand-off in a child with a time limit; it reads the same token
    upload = ChildUpload(settings["scratch_bucket"], cwd=home / "clone")
    return Runner(
        home, clone, upload,
        gpu_name=gpu_name,
        free_gb=lambda path: shutil.disk_usage(path).free / 1e9,
        fetch_data=lambda repo, dest: host.fetch_data(repo, dest, token),
        process=process.TrainProcess,
        import_check=lambda worktree: process.import_check(sys.executable, worktree),
        now=lambda: datetime.now(timezone.utc),
        sleep=time.sleep)


def run(home: Path) -> int:
    runner = build_runner(home)

    def stop(signum, frame):
        runner.request_stop()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    return runner.run()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m deluge.local")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "status"):
        p = sub.add_parser(name)
        p.add_argument("--home", type=Path, default=DEFAULT_HOME)
    args = parser.parse_args(argv)
    if args.command == "status":
        from .status import status
        print(status(args.home))
        return 0
    os.environ["HF_HUB_DISABLE_XET"] = "1"      # hf_xet hung at 0 B on this machine
    return run(args.home)


if __name__ == "__main__":
    sys.exit(main())
