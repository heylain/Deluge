"""Write the A0 identity fixtures (tests/fixtures/a0_identity_{cpu,cuda}.json).

Run once, on the branch before M2 stage 1 changes any model code, and never
regenerate to make the test pass: the fixtures are the record of what A0
computed in M1. Each run adds an entry under the running torch.__version__ and
keeps the other versions' entries.

    PYTHONPATH=. .venv/bin/python tests/fixtures/make_a0_identity.py --cpu
    PYTHONPATH=. .venv-cuda/bin/python tests/fixtures/make_a0_identity.py --cuda
"""

import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from test_a0_identity import a0_cpu_digest, a0_cuda_digest  # noqa: E402


def add(path: Path, entry) -> None:
    data = json.loads(path.read_text()) if path.exists() else {}
    data[torch.__version__] = entry
    path.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--cuda", action="store_true")
    args = ap.parse_args()
    if not (args.cpu or args.cuda):
        ap.error("pick --cpu and/or --cuda")
    if args.cpu:
        add(HERE / "a0_identity_cpu.json", a0_cpu_digest())
    if args.cuda:
        add(HERE / "a0_identity_cuda.json", a0_cuda_digest())


if __name__ == "__main__":
    main()
