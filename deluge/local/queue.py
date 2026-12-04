"""The local queue, configs/local/runs.yaml: runs on the owner's own GPU.

Checked as hard as the Vast queue: a bad entry should fail the suite, not an
unattended night. The checks are file-local; an entry's train config is not
loaded here.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Set, Union

import yaml

from ..chain.queue import DATA_RE, MAX_NAME, NAME_RE
from ..config import ConfigError
from ..vast.queue import BATCH_SEQUENCES, DATA_FILE

REQUIRED = ("name", "model", "train", "data", "gpu", "micro_batch", "export")
DEFAULTS = {"model_impl": "deluge.model:build"}


def load_queue(path: Union[str, Path]) -> List[Dict[str, Any]]:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    runs = raw.get("runs") or []
    if not isinstance(runs, list):
        raise ConfigError(f"{path}: `runs` must be a list")

    seen, queue = set(), []
    for index, entry in enumerate(runs):
        where = f"{path}: runs[{index}]"
        if not isinstance(entry, dict):
            raise ConfigError(f"{where} must be a mapping")
        missing = [key for key in REQUIRED if key not in entry]
        if missing:
            raise ConfigError(f"{where} is missing {', '.join(missing)}")
        unknown = sorted(set(entry) - set(REQUIRED) - set(DEFAULTS))
        if unknown:
            raise ConfigError(f"{where} has unknown field(s) {', '.join(unknown)}")

        name = entry["name"]
        if not isinstance(name, str) or not NAME_RE.match(name):
            raise ConfigError(
                f"{where}: name {name!r} must be lowercase letters, digits and "
                f"single hyphens")
        if len(name) > MAX_NAME:
            raise ConfigError(f"{where}: name {name!r} is over {MAX_NAME} characters")
        if name in seen:
            raise ConfigError(f"{where}: name {name!r} appears more than once")
        seen.add(name)
        data = entry["data"]
        if data == "synthetic":
            raise ConfigError(
                f"{where}: data `synthetic` has no held-out set, so a local run "
                f"could never finish; use `<owner>/<repo>:{DATA_FILE}`")
        if not (isinstance(data, str) and DATA_RE.match(data)):
            raise ConfigError(f"{where}: data {data!r} must be `<owner>/<repo>:{DATA_FILE}`")
        if data.split(":", 1)[1] != DATA_FILE:
            raise ConfigError(
                f"{where}: data {data!r} must name {DATA_FILE}: the runner always "
                f"trains on {DATA_FILE}, so any other file would be ignored")
        gpu = entry["gpu"]
        if not isinstance(gpu, str) or not gpu.strip():
            raise ConfigError(f"{where}: gpu {gpu!r} must be a non-empty string")
        micro = entry["micro_batch"]
        if (not isinstance(micro, int) or isinstance(micro, bool) or micro < 1
                or BATCH_SEQUENCES % micro):
            raise ConfigError(
                f"{where}: micro_batch {micro!r} must be a positive integer "
                f"dividing {BATCH_SEQUENCES}")
        if not isinstance(entry["export"], bool):
            raise ConfigError(f"{where}: export must be true or false, got "
                              f"{entry['export']!r}")
        queue.append({**DEFAULTS, **entry})
    return queue


def _read(path: Path) -> dict:
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else {}


def taken_names(chain_state: Path, vast_state: Path) -> Set[str]:
    """Every name done or live in the chain or Vast: never run locally.

    A missing file reads as none.
    """
    names: Set[str] = set()
    chain = _read(chain_state)
    names.update(record["name"] for record in chain.get("done") or [])
    if chain.get("run"):
        names.add(chain["run"]["name"])
    vast = _read(vast_state)
    names.update(record["name"] for record in vast.get("done") or [])
    names.update((vast.get("runs") or {}).keys())
    return names
