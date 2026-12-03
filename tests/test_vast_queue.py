"""The Vast queue and config: a typo here should fail the suite, not a rented GPU."""

from pathlib import Path

import pytest

from deluge.config import ConfigError, load_model_config
from deluge.train.config import load_train_config
from deluge.vast.queue import load_config, load_queue

ROOT = Path(__file__).resolve().parents[1]
DIGEST = "9c99fafa01edfaa3d16da8c209b38b5970bb6fd6e72725ef60efc901489f70c6"

ENTRY = {
    "name": "m1-a0-cfc-s1",
    "model": "configs/ablations/A0_scan_only.yaml",
    "train": "configs/train/rehearse.yaml",
    "data": "heylain/deluge-long4k:train.bin",
    "gpu": "RTX 5070 Ti",
    "num_gpus": 1,
    "micro_batch": 2,
    "hours": 4,
    "export": True,
}


def write_queue(tmp_path, **overrides):
    entry = {**ENTRY, **overrides}
    lines = ["runs:"]
    first = True
    for key, value in entry.items():
        if value is None:
            continue
        text = "true" if value is True else "false" if value is False else (
            f'"{value}"' if isinstance(value, str) else str(value))
        lines.append(("  - " if first else "    ") + f"{key}: {text}")
        first = False
    path = tmp_path / "runs.yaml"
    path.write_text("\n".join(lines) + "\n")
    return path


def test_valid_entry_gets_defaults(tmp_path):
    (entry,) = load_queue(write_queue(tmp_path))
    assert entry["model_impl"] == "deluge.model:build"
    assert entry["name"] == "m1-a0-cfc-s1"
    assert entry["micro_batch"] == 2


def test_rejects_unknown_field(tmp_path):
    with pytest.raises(ConfigError, match="unknown field"):
        load_queue(write_queue(tmp_path, accelerator="gpu"))


def test_rejects_missing_field(tmp_path):
    with pytest.raises(ConfigError, match="missing hours"):
        load_queue(write_queue(tmp_path, hours=None))


@pytest.mark.parametrize("name", ["Bad_Name", "a--b", "-a", "x" * 60])
def test_rejects_bad_name(tmp_path, name):
    with pytest.raises(ConfigError, match="name"):
        load_queue(write_queue(tmp_path, name=name))


def test_rejects_duplicate_name(tmp_path):
    path = write_queue(tmp_path)
    body = path.read_text()
    path.write_text(body + body.split("runs:\n", 1)[1])
    with pytest.raises(ConfigError, match="more than once"):
        load_queue(path)


@pytest.mark.parametrize("literal", ["0", "-1", '"4"', "true"])
def test_hours_must_be_positive_number(tmp_path, literal):
    path = write_queue(tmp_path, hours=0)
    path.write_text(path.read_text().replace("hours: 0", f"hours: {literal}"))
    with pytest.raises(ConfigError, match="hours"):
        load_queue(path)


def test_fractional_hours_are_fine(tmp_path):
    (entry,) = load_queue(write_queue(tmp_path, hours=0.5))
    assert entry["hours"] == 0.5


def test_hours_must_leave_the_trainer_a_deadline(tmp_path):
    # deadline_minutes = 2 x hours x 60 - 20 must be at least 10.
    (entry,) = load_queue(write_queue(tmp_path, hours=0.25))
    assert 2 * entry["hours"] * 60 - 20 == 10
    with pytest.raises(ConfigError, match="hours 0.2 must be at least 0.25"):
        load_queue(write_queue(tmp_path, hours=0.2))


@pytest.mark.parametrize("num_gpus", [2, 0])
def test_num_gpus_must_be_1_in_phase_1(tmp_path, num_gpus):
    with pytest.raises(ConfigError, match="num_gpus"):
        load_queue(write_queue(tmp_path, num_gpus=num_gpus))


def test_micro_batch_must_divide_64(tmp_path):
    load_queue(write_queue(tmp_path, micro_batch=2))
    with pytest.raises(ConfigError, match="micro_batch"):
        load_queue(write_queue(tmp_path, micro_batch=3))
    with pytest.raises(ConfigError, match="micro_batch"):
        load_queue(write_queue(tmp_path, micro_batch=0))


def test_gpu_must_be_nonempty_string(tmp_path):
    with pytest.raises(ConfigError, match="gpu"):
        load_queue(write_queue(tmp_path, gpu=""))


def test_data_must_be_synthetic_or_hf_ref(tmp_path):
    load_queue(write_queue(tmp_path, data="synthetic"))
    with pytest.raises(ConfigError, match="data"):
        load_queue(write_queue(tmp_path, data="nonsense"))


@pytest.mark.parametrize("data", ["HeyLain/deluge-long4k:heldout.bin",
                                  "HeyLain/deluge-long4k:train2.bin"])
def test_data_file_must_be_train_bin(tmp_path, data):
    # The host always trains on train.bin (deluge/vast/host.py, fetch_data).
    with pytest.raises(ConfigError, match="always trains on train.bin"):
        load_queue(write_queue(tmp_path, data=data))


def test_export_must_be_bool(tmp_path):
    with pytest.raises(ConfigError, match="export"):
        load_queue(write_queue(tmp_path, export="yes"))


def good_config(tmp_path):
    text = (ROOT / "configs/vast/vast.yaml").read_text()
    path = tmp_path / "vast.yaml"
    path.write_text(text)
    return path, text


def test_config_requires_every_key(tmp_path):
    path, text = good_config(tmp_path)
    for key in load_config(path):
        trimmed = "\n".join(
            line for line in text.splitlines() if not line.startswith(f"{key}:"))
        if key == "exclude_geolocations":
            trimmed = "\n".join(
                line for line in trimmed.splitlines()
                if not line.startswith("  - "))
        path.write_text(trimmed + "\n")
        with pytest.raises(ConfigError, match=key):
            load_config(path)


def test_config_rejects_unknown_key(tmp_path):
    path, text = good_config(tmp_path)
    path.write_text(text + "image_has_torch: true\n")
    with pytest.raises(ConfigError, match="unknown"):
        load_config(path)


def test_image_must_be_pinned_by_digest(tmp_path):
    path, text = good_config(tmp_path)
    digest_line = next(l for l in text.splitlines() if l.startswith("image:"))
    path.write_text(text.replace(
        digest_line, "image: pytorch/pytorch:2.14.0-cuda13.0-cudnn9-runtime"))
    with pytest.raises(ConfigError, match="digest"):
        load_config(path)


def test_config_types_are_checked(tmp_path):
    path, text = good_config(tmp_path)
    path.write_text(text.replace("disk_gb: 40", "disk_gb: lots"))
    with pytest.raises(ConfigError, match="disk_gb"):
        load_config(path)


def test_shipped_files_load_and_queued_configs_parse():
    # As the chain's queue test: a wrong path in runs.yaml must fail here, not on
    # a rented instance.
    for run in load_queue(ROOT / "configs/vast/runs.yaml"):
        load_model_config(ROOT / run["model"])
        load_train_config(ROOT / run["train"])
    assert load_config(ROOT / "configs/vast/vast.yaml")


def test_shipped_config_matches_task0():
    config = load_config(ROOT / "configs/vast/vast.yaml")
    assert config["image"].endswith(f"@sha256:{DIGEST}")
    assert config["vast_cli"] == "1.12.0"
    assert config["min_cuda"] == 13.0
    assert config["cpu_arch"] == "amd64"
    assert config["exclude_geolocations"] == ["CN"]
    assert config["disk_gb"] == 40
    assert config["max_dph"] == 0.60
    assert config["min_reliability"] == 0.98
    assert config["max_inet_cost"] == 0.01
    assert config["min_duration_days"] == 1
    assert config["low_balance"] == 1.0
    assert config["offline_hours"] == 2
    assert config["slack_minutes"] == 30
    assert config["upload_minutes"] == 30
    assert config["max_wrong_gpu"] == 3
    assert config["scratch_bucket"] == "HeyLain/deluge-scratch"
    assert config["label"] == "deluge"
