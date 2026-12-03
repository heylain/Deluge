"""The Vast queue, configs/vast/runs.yaml, and its settings, configs/vast/vast.yaml.

Read, filled in, and checked hard, for the same reason the chain's are: the
first place a bad entry would otherwise surface is a rented GPU, billed by the
hour. The checks are file-local; an entry's train config is not loaded here.
"""

import re
from pathlib import Path
from typing import Any, Dict, List, Union

import yaml

from ..chain.queue import DATA_RE, MAX_NAME, NAME_RE
from ..config import ConfigError

REQUIRED = ("name", "model", "train", "data", "gpu", "num_gpus", "micro_batch",
            "hours", "export")
DEFAULTS = {"model_impl": "deluge.model:build"}
# global_batch_tokens 262,144 / seq_len 4096: the sequences in one optimizer
# step, which micro_batch must divide evenly.
BATCH_SEQUENCES = 64
# The trainer's deadline is 2 x hours x 60 - 20 minutes (tick.py): at least 10.
MIN_HOURS = 0.25
# fetch_data in deluge/vast/host.py fetches a dataset repo's train.bin, always.
DATA_FILE = "train.bin"

IMAGE_RE = re.compile(r"^[^\s@]+@sha256:[0-9a-f]{64}$")
STRINGS = ("image", "vast_cli", "cpu_arch", "scratch_bucket", "label")
NUMBERS = ("min_cuda", "disk_gb", "max_dph", "min_reliability", "max_inet_cost",
           "min_duration_days", "low_balance", "offline_hours", "slack_minutes",
           "upload_minutes", "max_wrong_gpu")
LISTS = ("exclude_geolocations",)
CONFIG_KEYS = STRINGS + NUMBERS + LISTS


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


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
                f"single hyphens -- it becomes the instance label")
        if len(name) > MAX_NAME:
            raise ConfigError(f"{where}: name {name!r} is over {MAX_NAME} characters")
        if name in seen:
            raise ConfigError(f"{where}: name {name!r} appears more than once")
        seen.add(name)
        data = entry["data"]
        if data != "synthetic" and not (isinstance(data, str) and DATA_RE.match(data)):
            raise ConfigError(
                f"{where}: data {data!r} must be `synthetic` or "
                f"`<owner>/<repo>:{DATA_FILE}`")
        if data != "synthetic" and data.split(":", 1)[1] != DATA_FILE:
            raise ConfigError(
                f"{where}: data {data!r} must name {DATA_FILE}: the host always trains "
                f"on {DATA_FILE} (deluge/vast/host.py, fetch_data), so any other file "
                f"would be ignored")
        gpu = entry["gpu"]
        if not isinstance(gpu, str) or not gpu.strip():
            raise ConfigError(f"{where}: gpu {gpu!r} must be a non-empty string")
        if entry["num_gpus"] != 1 or isinstance(entry["num_gpus"], bool):
            raise ConfigError(
                f"{where}: num_gpus {entry['num_gpus']!r} must be 1 in phase 1")
        micro = entry["micro_batch"]
        if (not isinstance(micro, int) or isinstance(micro, bool) or micro < 1
                or BATCH_SEQUENCES % micro):
            raise ConfigError(
                f"{where}: micro_batch {micro!r} must be a positive integer "
                f"dividing {BATCH_SEQUENCES}")
        hours = entry["hours"]
        if not _is_number(hours) or hours <= 0:
            raise ConfigError(f"{where}: hours {hours!r} must be a positive number")
        if hours < MIN_HOURS:
            raise ConfigError(
                f"{where}: hours {hours!r} must be at least {MIN_HOURS}, so the trainer's "
                f"deadline (2 x hours x 60 - 20 minutes) is at least 10 minutes")
        if not isinstance(entry["export"], bool):
            raise ConfigError(f"{where}: export must be true or false, got "
                              f"{entry['export']!r}")
        queue.append({**DEFAULTS, **entry})
    return queue


def load_config(path: Union[str, Path]) -> Dict[str, Any]:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{path} must be a mapping")
    missing = [key for key in CONFIG_KEYS if key not in raw]
    if missing:
        raise ConfigError(f"{path} is missing {', '.join(missing)}")
    unknown = sorted(set(raw) - set(CONFIG_KEYS))
    if unknown:
        raise ConfigError(f"{path} has unknown key(s) {', '.join(unknown)}")

    for key in STRINGS:
        if not isinstance(raw[key], str) or not raw[key].strip():
            raise ConfigError(f"{path}: {key} {raw[key]!r} must be a non-empty string")
    for key in NUMBERS:
        if not _is_number(raw[key]) or raw[key] < 0:
            raise ConfigError(
                f"{path}: {key} {raw[key]!r} must be a non-negative number")
    for key in LISTS:
        value = raw[key]
        if not isinstance(value, list) or not all(
                isinstance(item, str) and item for item in value):
            raise ConfigError(f"{path}: {key} must be a list of strings")
    if not IMAGE_RE.match(raw["image"]):
        raise ConfigError(
            f"{path}: image {raw['image']!r} must be pinned by digest "
            f"(`<repo>@sha256:<64 hex>`), never a tag")
    return dict(raw)
