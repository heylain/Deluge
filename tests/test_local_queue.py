"""The local queue: a typo here should fail the suite, not a night of training."""

import json
from pathlib import Path

import pytest
import yaml

from deluge.config import ConfigError, load_model_config
from deluge.local import QUEUE
from deluge.local.queue import load_queue, taken_names
from deluge.train.config import load_train_config

ROOT = Path(__file__).resolve().parents[1]

ENTRY = {
    "name": "m1-a0-cfc-s3",
    "model": "configs/ablations/A0_scan_only.yaml",
    "train": "configs/train/screen.yaml",
    "data": "HeyLain/deluge-long4k:train.bin",
    "gpu": "RTX 5070 Ti",
    "micro_batch": 2,
    "export": True,
}


def write_queue(tmp_path, entries):
    path = tmp_path / "runs.yaml"
    path.write_text(yaml.safe_dump({"runs": entries}))
    return path


def test_a_valid_entry_is_filled_in(tmp_path):
    (entry,) = load_queue(write_queue(tmp_path, [ENTRY]))
    assert entry["model_impl"] == "deluge.model:build"
    assert entry["name"] == "m1-a0-cfc-s3"


def without(key):
    return {k: v for k, v in ENTRY.items() if k != key}


@pytest.mark.parametrize("entries", [
    [without("gpu")],
    [{**ENTRY, "hours": 4}],
    [{**ENTRY, "name": "Bad_Name"}],
    [ENTRY, {**ENTRY}],
    [ENTRY, {**ENTRY, "name": "other"}, {**ENTRY, "name": "other"}],
    [{**ENTRY, "data": "synthetic"}],
    [{**ENTRY, "data": "HeyLain/deluge-long4k:val.bin"}],
    [{**ENTRY, "gpu": ""}],
    [{**ENTRY, "micro_batch": 3}],
    [{**ENTRY, "export": "yes"}],
])
def test_rejects_bad_entries(tmp_path, entries):
    with pytest.raises(ConfigError, match=r"runs\[\d+\]"):
        load_queue(write_queue(tmp_path, entries))


def test_duplicate_names_name_the_second_entry(tmp_path):
    with pytest.raises(ConfigError, match=r"runs\[1\]"):
        load_queue(write_queue(tmp_path, [ENTRY, ENTRY]))


def test_taken_names_reads_done_and_live(tmp_path):
    chain = tmp_path / "chain.json"
    vast = tmp_path / "vast.json"
    chain.write_text(json.dumps({"run": {"name": "c"}, "done": [{"name": "d"}]}))
    vast.write_text(json.dumps({"runs": {"v": {}}, "done": [{"name": "w"}]}))
    assert taken_names(chain, vast) == {"c", "d", "v", "w"}
    assert taken_names(tmp_path / "no-chain", tmp_path / "no-vast") == set()


def test_shipped_files_load():
    for run in load_queue(ROOT / QUEUE):
        load_model_config(ROOT / run["model"])
        load_train_config(ROOT / run["train"])
