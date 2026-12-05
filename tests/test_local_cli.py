"""`python -m deluge.local run`: signals reach the runner, and it exits 0."""

import os
import signal
import threading

import pytest

from deluge.local import __main__ as cli


@pytest.fixture
def sigterm_guard():
    """A no-op SIGTERM handler, so a stray signal never kills pytest."""
    guard = lambda signum, frame: None  # noqa: E731
    previous = signal.signal(signal.SIGTERM, guard)
    previous_int = signal.signal(signal.SIGINT, signal.default_int_handler)
    yield guard
    signal.signal(signal.SIGTERM, previous)
    signal.signal(signal.SIGINT, previous_int)


class FakeRunner:
    def __init__(self):
        self.stopped = threading.Event()
        self.stops = 0

    def request_stop(self):
        self.stops += 1
        self.stopped.set()

    def run(self):
        assert self.stopped.wait(10)
        return 0


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_run_stops_cleanly_on_signal(tmp_path, monkeypatch, sigterm_guard, sig):
    runner = FakeRunner()
    monkeypatch.setattr(cli, "build_runner", lambda home: runner)
    monkeypatch.delenv("HF_HUB_DISABLE_XET", raising=False)
    timer = threading.Timer(0.2, lambda: os.kill(os.getpid(), sig))
    timer.start()
    try:
        assert cli.main(["run", "--home", str(tmp_path)]) == 0
    finally:
        timer.cancel()
    assert runner.stops == 1
    assert os.environ["HF_HUB_DISABLE_XET"] == "1"
    monkeypatch.delenv("HF_HUB_DISABLE_XET")


def test_gpu_name_first_line_or_empty(monkeypatch):
    import subprocess

    def fake(cmd, **kw):
        assert cmd == ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]
        return subprocess.CompletedProcess(cmd, 0, stdout="NVIDIA GeForce RTX 5070 Ti \nother\n")

    monkeypatch.setattr(cli.subprocess, "run", fake)
    assert cli.gpu_name() == "NVIDIA GeForce RTX 5070 Ti"

    def fail(cmd, **kw):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(cli.subprocess, "run", fail)
    assert cli.gpu_name() == ""


def test_build_runner_hands_off_through_a_child_upload(tmp_path, monkeypatch):
    import huggingface_hub
    from deluge.local.upload import UPLOAD_LIMIT, ChildUpload
    monkeypatch.setattr(huggingface_hub, "get_token", lambda: "hf_test")
    (tmp_path / "clone/configs/vast").mkdir(parents=True)
    (tmp_path / "clone/configs/vast/vast.yaml").write_text("scratch_bucket: o/scratch\n")
    runner = cli.build_runner(tmp_path)
    assert isinstance(runner.upload, ChildUpload)
    assert runner.upload.bucket == "o/scratch" and runner.upload.limit == UPLOAD_LIMIT
    assert runner.upload.cwd == tmp_path / "clone"
