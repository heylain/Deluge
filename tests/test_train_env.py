"""describe_env: what a run records about the machine it ran on."""

import torch

from deluge.train.env import describe_env


def test_describe_env_on_cpu():
    env = describe_env("cpu", micro_batch=4, data_parallel=False,
                       runner=lambda cmd: "570.1\n")
    assert env["gpu_names"] == [] and env["gpu_count"] == 0
    assert env["driver"] is None            # no GPU, so nvidia-smi is not asked
    assert env["torch"] == torch.__version__
    assert env["micro_batch"] == 4 and env["data_parallel"] is False
    assert set(env) == {"torch", "cuda", "cudnn", "gpu_names", "gpu_count",
                        "driver", "micro_batch", "data_parallel"}


def test_driver_is_none_when_nvidia_smi_is_missing(monkeypatch):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i: "Fake GPU")

    def missing(cmd):
        raise FileNotFoundError(cmd[0])

    env = describe_env("cuda", 2, True, runner=missing)
    assert env["driver"] is None and env["gpu_names"] == ["Fake GPU"]


def test_driver_is_the_first_line_of_nvidia_smi(monkeypatch):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i: f"GPU{i}")
    env = describe_env("cuda", 2, True, runner=lambda cmd: "550.54\n550.54\n")
    assert env["driver"] == "550.54" and env["gpu_count"] == 2
