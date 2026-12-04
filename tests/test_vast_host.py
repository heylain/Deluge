"""host.py: one Vast session of a run, with fake commands, scratch and data: no network."""

import hashlib
import itertools
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import pytest

from deluge.chain import step
from deluge.vast import host

NAME = "m1-a0-cfc-s1"
GPU = "NVIDIA GeForce RTX 5070 Ti"      # what torch calls Vast's "RTX 5070 Ti"
DATA = ["train.bin", "heldout.bin", "provenance.json", "checksums.json"]


def make_spec(first=True, data="HeyLain/deluge-long4k:train.bin", gpu="RTX 5070 Ti",
              num_gpus=1):
    return {"run": {"name": NAME, "model": "configs/model/screen.yaml",
                    "train": "configs/train/smoke.yaml", "data": data, "gpu": gpu,
                    "num_gpus": num_gpus, "micro_batch": 2, "hours": 3.9, "export": True,
                    "model_impl": "deluge.model:build", "commit": "abc123",
                    "run_id": f"{NAME}@t0"},
            "session": 2, "first": first, "repo": "heylain/Deluge",
            "scratch_bucket": "HeyLain/deluge-scratch", "data_repo": "HeyLain/deluge-long4k",
            "machine_id": 28078, "upload_minutes": 30, "deadline_minutes": 448}


class FakeScratch:
    """Scratch's interface over a dict of file name -> bytes, recording each upload."""

    def __init__(self, files=None, failures=0):
        self.files = dict(files or {})
        self.uploads = []           # the file names of each upload call, in order
        self.fetched = []
        self.failures = failures    # upload calls still to fail

    def newest_checkpoint(self, name):
        assert name == NAME
        found = sorted(f for f in self.files if f.startswith("step-"))
        return found[-1] if found else None

    def fetch(self, name, dest, pattern):
        assert name == NAME
        got = []
        for rel, content in self.files.items():
            if re.search(pattern, rel):
                (Path(dest) / rel).write_bytes(content)
                got.append(Path(dest) / rel)
        self.fetched += [p.name for p in got]
        return got

    def upload(self, name, files):
        assert name == NAME
        self.uploads.append([Path(f).name for f in files])
        if self.failures:
            self.failures -= 1
            raise RuntimeError("HTTP 503 from the bucket")
        for f in files:
            self.files[Path(f).name] = Path(f).read_bytes()

    def session(self):
        return json.loads(self.files["session.json"])


class FakeCommands:
    """Stands in for subprocess.run; deluge.train does `train`."""

    def __init__(self, train=None):
        self.calls, self.train = [], train

    def __call__(self, cmd, **kwargs):
        self.calls.append(cmd)
        return subprocess.CompletedProcess(cmd, self.train(cmd) if self.train else 0)


def trains(step_no=10, tokens=1000, code=0, final=False):
    """A fake trainer: saves a checkpoint, logs its tokens, and exits `code`."""
    def train(cmd):
        out = Path(cmd[cmd.index("--out") + 1])
        (out / f"step-{step_no:09d}.pt").write_bytes(b"checkpoint %d" % step_no)
        with open(out / "log.jsonl", "a") as log:
            log.write(json.dumps({"event": "step", "tokens_seen": tokens}) + "\n")
        if final:
            (out / "final_eval.json").write_text("{}\n")
        return code
    return train


def write_checksums(repo: Path):
    sums = {}
    for name in DATA[:3]:
        content = (repo / name).read_bytes()
        sums[name] = {"size": len(content), "sha256": hashlib.sha256(content).hexdigest()}
    (repo / "checksums.json").write_text(json.dumps(sums))


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """The data repo, as a local folder that host.hf_download copies from."""
    repo = tmp_path / "hub"
    repo.mkdir()
    (repo / "train.bin").write_bytes(bytes(range(100)))     # 50 uint16 tokens
    (repo / "heldout.bin").write_bytes(bytes(20))
    (repo / "provenance.json").write_text(json.dumps({"tokens": {"train": 50, "heldout": 10}}))
    write_checksums(repo)
    downloads, tokens = [], []

    def download(repo_id, filename, dest, token=None):
        assert repo_id == "HeyLain/deluge-long4k"
        downloads.append(filename)
        tokens.append(token)
        Path(dest).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(repo / filename, Path(dest) / filename)

    monkeypatch.setattr(host, "hf_download", download)
    return types.SimpleNamespace(dir=repo, downloads=downloads, tokens=tokens)


@pytest.fixture
def no_backoff(monkeypatch):
    monkeypatch.setattr(host, "BACKOFF_SECONDS", 0)


def run_host(tmp_path, spec, scratch, commands, gpus=(GPU,), clock=lambda: 0.0):
    return host.main(spec, tmp_path / "work", scratch, run_cmd=commands,
                     gpus=lambda: list(gpus), clock=clock, src=tmp_path / "src")


def train_cmd(commands):
    (cmd,) = [c for c in commands.calls if "deluge.train" in c]
    return cmd


@pytest.mark.parametrize("gpus, num_gpus", [
    (("NVIDIA GeForce RTX 4090",), 1),
    ((), 1),
    ((GPU,), 2),
])
def test_wrong_gpu_reports_no_gpu_and_trains_nothing(tmp_path, hub, gpus, num_gpus):
    scratch, commands = FakeScratch(), FakeCommands(trains())
    code = run_host(tmp_path, make_spec(num_gpus=num_gpus), scratch, commands, gpus=gpus)
    assert code == step.NO_GPU
    assert scratch.session()["exit_code"] == step.NO_GPU
    assert commands.calls == [] and hub.downloads == []
    assert scratch.uploads == [["session.json"]]


def test_gpu_name_match_is_exact_suffix(tmp_path, hub):
    assert host.gpu_matches("NVIDIA GeForce RTX 5070 Ti", "RTX 5070 Ti")
    assert host.gpu_matches("RTX 5070 Ti", "RTX 5070 Ti")
    assert not host.gpu_matches("NVIDIA GeForce RTX 5070 Ti", "RTX 5070")
    assert not host.gpu_matches("NVIDIA GeForce RTX 5070 Ti", "5070 Ti Super")
    code = run_host(tmp_path, make_spec(gpu="RTX 5070"), FakeScratch(), FakeCommands())
    assert code == step.NO_GPU


def test_first_session_trains_from_scratch(tmp_path, hub):
    scratch, commands = FakeScratch(), FakeCommands(trains(final=True))
    assert run_host(tmp_path, make_spec(first=True), scratch, commands) == step.DONE
    assert hub.downloads == DATA
    assert scratch.fetched == []
    assert len(commands.calls) == 1
    assert scratch.uploads == [
        ["step-000000010.pt", "log.jsonl", "final_eval.json", "provenance.json"],
        ["session.json"]]
    record = scratch.session()
    assert record["run_id"] == f"{NAME}@t0" and record["session"] == 2
    assert record["exit_code"] == step.DONE
    assert record["tokens_seen"] == 1000 and record["checkpoint"] is True


def test_resume_fetches_newest_checkpoint_from_scratch(tmp_path, hub):
    log = json.dumps({"event": "step", "tokens_seen": 500}) + "\n"
    scratch = FakeScratch({"step-000000020.pt": b"old", "step-000000040.pt": b"new",
                           "log.jsonl": log.encode(), "session.json": b"{}"})

    def train(cmd):
        out = Path(cmd[cmd.index("--out") + 1])
        assert (out / "step-000000040.pt").read_bytes() == b"new"
        assert not (out / "step-000000020.pt").exists()
        assert (out / "log.jsonl").read_text() == log
        return trains(step_no=50, tokens=800, code=step.RESUMABLE)(cmd)

    commands = FakeCommands(train)
    assert run_host(tmp_path, make_spec(first=False), scratch, commands) == step.RESUMABLE
    assert sorted(scratch.fetched) == ["log.jsonl", "step-000000040.pt"]
    assert scratch.uploads[-2][0] == "step-000000050.pt"
    record = scratch.session()
    assert record["exit_code"] == step.RESUMABLE and record["tokens_seen"] == 800


def test_resumed_session_without_checkpoint_refuses(tmp_path, hub):
    scratch, commands = FakeScratch(), FakeCommands(trains())
    assert run_host(tmp_path, make_spec(first=False), scratch, commands) == step.NO_HANDOFF
    assert scratch.session()["exit_code"] == step.NO_HANDOFF
    assert scratch.session()["checkpoint"] is False
    assert commands.calls == []
    assert scratch.uploads[-1] == ["session.json"]


def test_resume_refuses_when_fetched_checkpoint_missing(tmp_path, hub):
    # Scratch.fetch lists the bucket again and returns [] for a file no longer
    # listed; training from step 0 would then overwrite the run's progress.
    class LosingScratch(FakeScratch):
        def fetch(self, name, dest, pattern):
            return []

    scratch = LosingScratch({"step-000000040.pt": b"new"})
    commands = FakeCommands(trains())
    assert run_host(tmp_path, make_spec(first=False), scratch, commands) == step.NO_HANDOFF
    assert commands.calls == []
    assert scratch.session()["exit_code"] == step.NO_HANDOFF
    assert scratch.uploads[-1] == ["session.json"]
    assert not any("step-000000040.pt" in files for files in scratch.uploads)


@pytest.mark.parametrize("outcome", ["no new checkpoint", "crash"])
def test_fetched_checkpoint_is_never_reuploaded(tmp_path, hub, monkeypatch, outcome):
    # A copy that is partial (an interrupted fetch) must never replace scratch's only
    # good checkpoint under the same name, from the periodic thread or the final send.
    monkeypatch.setattr(host, "POLL_SECONDS", 0.01)
    scratch = FakeScratch({"step-000000040.pt": b"new", "log.jsonl": b"{}\n"})
    ticks = itertools.count()
    polled = threading.Event()

    def always_due():
        tick = next(ticks)
        if tick >= 2:           # tick 0 is the Uploader's start; tick 2 means poll 1 is done
            polled.set()
        return tick * 3600.0

    def train(cmd):
        assert polled.wait(5), "the upload thread never polled"
        if outcome == "crash":
            raise OSError("the trainer could not start")
        return step.RESUMABLE

    run_host(tmp_path, make_spec(first=False), scratch, FakeCommands(train), clock=always_due)
    assert scratch.uploads == [["log.jsonl", "provenance.json"], ["session.json"]]
    assert scratch.session()["checkpoint"] is True


@pytest.mark.parametrize("damage", ["sha256", "size", "tokens", "unlisted"])
def test_checksum_mismatch_fails_before_training(tmp_path, hub, damage):
    sums = json.loads((hub.dir / "checksums.json").read_text())
    if damage == "sha256":
        sums["heldout.bin"]["sha256"] = "0" * 64
    elif damage == "size":
        sums["train.bin"]["size"] += 2
    elif damage == "unlisted":
        del sums["provenance.json"]
    (hub.dir / "checksums.json").write_text(json.dumps(sums))
    if damage == "tokens":
        # Checksums that match the files, but a train.bin short of what provenance says.
        (hub.dir / "provenance.json").write_text(json.dumps({"tokens": {"train": 51}}))
        write_checksums(hub.dir)
    scratch, commands = FakeScratch(), FakeCommands(trains())
    assert run_host(tmp_path, make_spec(), scratch, commands) == 1
    assert commands.calls == []
    assert scratch.session()["exit_code"] == 1
    assert scratch.uploads[-1] == ["session.json"]


def test_train_command_has_micro_batch_and_deadline_and_no_dp_on_one_gpu(tmp_path, hub):
    commands = FakeCommands(trains())
    run_host(tmp_path, make_spec(), FakeScratch(), commands)
    cmd = train_cmd(commands)
    assert cmd[cmd.index("--micro-batch") + 1] == "2"
    assert cmd[cmd.index("--deadline-minutes") + 1] == "448"
    assert "--data-parallel" not in cmd
    work = tmp_path / "work"
    assert cmd[cmd.index("--data") + 1] == str(work / "data" / "train.bin")
    assert cmd[cmd.index("--out") + 1] == str(work / "runs" / NAME)
    assert cmd[cmd.index("--model") + 1] == str(tmp_path / "src" / "configs/model/screen.yaml")
    assert cmd[cmd.index("--model-impl") + 1] == "deluge.model:build"

    commands = FakeCommands(trains())
    run_host(tmp_path, make_spec(num_gpus=2), FakeScratch(), commands, gpus=(GPU, GPU))
    assert "--data-parallel" in train_cmd(commands)


def test_session_json_uploaded_last_even_after_crash(tmp_path, hub):
    def crash(cmd):
        trains()(cmd)
        raise OSError("the trainer could not start")

    scratch = FakeScratch()
    assert run_host(tmp_path, make_spec(), scratch, FakeCommands(crash)) == 1
    assert scratch.uploads == [["step-000000010.pt", "log.jsonl", "provenance.json"],
                               ["session.json"]]
    assert scratch.session()["exit_code"] == 1


@pytest.fixture
def sigterm_guard():
    """A no-op SIGTERM handler, so a stray signal never kills pytest."""
    guard = lambda signum, frame: None  # noqa: E731
    previous = signal.signal(signal.SIGTERM, guard)
    yield guard
    signal.signal(signal.SIGTERM, previous)


def test_sigterm_still_uploads_session_json_last(tmp_path, hub, monkeypatch, sigterm_guard):
    # During training the TERM reaches deluge.train too (timeout signals the whole
    # process group), which saves and exits 2; the host only waits for that.
    def stopped(cmd):
        os.kill(os.getpid(), signal.SIGTERM)
        return trains(code=step.RESUMABLE)(cmd)

    scratch = FakeScratch()
    assert run_host(tmp_path, make_spec(), scratch, FakeCommands(stopped)) == step.RESUMABLE
    assert scratch.uploads == [["step-000000010.pt", "log.jsonl", "provenance.json"],
                               ["session.json"]]
    assert scratch.session()["exit_code"] == step.RESUMABLE

    # Before training, the TERM raises, and the same final upload follows.
    copy = host.hf_download

    def download(repo_id, filename, dest):
        os.kill(os.getpid(), signal.SIGTERM)
        copy(repo_id, filename, dest)       # reached only if the TERM did not raise

    monkeypatch.setattr(host, "hf_download", download)
    scratch, commands = FakeScratch(), FakeCommands(trains())
    assert run_host(tmp_path / "again", make_spec(), scratch, commands) == 1
    assert commands.calls == []
    assert scratch.uploads == [["session.json"]]
    assert signal.getsignal(signal.SIGTERM) is sigterm_guard


def test_session_json_records_instance_and_machine(tmp_path, hub, monkeypatch):
    monkeypatch.setenv("CONTAINER_ID", "63428615")
    scratch = FakeScratch()
    run_host(tmp_path, make_spec(), scratch, FakeCommands(trains()))
    record = scratch.session()
    assert record["vast"] == {"instance_id": 63428615, "machine_id": 28078}
    assert set(record) == {"run_id", "session", "exit_code", "tokens_seen", "checkpoint",
                           "vast"}


def test_upload_failure_is_retried_then_swallowed(tmp_path, hub, no_backoff, capsys):
    # Two failures: the third try lands.
    scratch = FakeScratch(failures=2)
    assert run_host(tmp_path, make_spec(), scratch, FakeCommands(trains())) == step.DONE
    files = ["step-000000010.pt", "log.jsonl", "provenance.json"]
    assert scratch.uploads == [files, files, files, ["session.json"]]
    assert scratch.session()["checkpoint"] is True

    # Every try fails: three of each, nothing raised, and it says so.
    scratch = FakeScratch(failures=100)
    assert run_host(tmp_path / "again", make_spec(), scratch,
                    FakeCommands(trains())) == step.DONE
    assert scratch.uploads == [files] * 3 + [["session.json"]] * 3
    assert "HTTP 503" in capsys.readouterr().out
    record = json.loads((tmp_path / "again" / "work" / "session.json").read_text())
    assert record["exit_code"] == step.DONE and record["checkpoint"] is False


def test_periodic_upload_only_when_checkpoint_changes(tmp_path):
    now = [0.0]
    out = tmp_path / "out"
    out.mkdir()
    scratch = FakeScratch()
    uploader = host.Uploader(scratch, NAME, out, every_seconds=1800, clock=lambda: now[0])

    def save(step_no):
        (out / f"step-{step_no:09d}.pt").write_bytes(b"x")
        (out / "log.jsonl").write_text("{}\n")

    uploader.poll()
    save(10)
    now[0] = 1799
    uploader.poll()
    assert scratch.uploads == []                        # not due yet
    now[0] = 1800
    uploader.poll()
    assert scratch.uploads == [["step-000000010.pt", "log.jsonl"]]
    now[0] = 3600
    uploader.poll()
    assert len(scratch.uploads) == 1                    # due, but unchanged
    save(20)
    now[0] = 3700
    uploader.poll()
    assert len(scratch.uploads) == 1                    # changed, but not due
    now[0] = 5400
    uploader.poll()
    assert scratch.uploads[-1] == ["step-000000020.pt", "log.jsonl"]

    # A checkpoint fetched from scratch at resume is already there.
    resumed = host.Uploader(scratch, NAME, out, every_seconds=1800, clock=lambda: now[0],
                            uploaded="step-000000020.pt")
    now[0] = 9000
    resumed.poll()
    assert len(scratch.uploads) == 2


def test_final_upload_waits_for_a_periodic_one(tmp_path, hub, monkeypatch):
    # Scratch.upload deletes every other checkpoint, so two at once could lose the newest.
    monkeypatch.setattr(host, "POLL_SECONDS", 0.01)
    periodic = threading.Event()

    class SlowScratch(FakeScratch):
        busy = overlapped = False

        def upload(self, name, files):
            self.overlapped |= self.busy
            self.busy = True
            if not periodic.is_set():
                periodic.set()
                time.sleep(0.2)
            super().upload(name, files)
            self.busy = False

    def train(cmd):
        trains()(cmd)
        assert periodic.wait(5), "no periodic upload"
        return 0

    scratch = SlowScratch()
    always_due = itertools.count(0, 3600).__next__
    run_host(tmp_path, make_spec(), scratch, FakeCommands(train), clock=always_due)
    assert not scratch.overlapped
    assert scratch.uploads == [["step-000000010.pt", "log.jsonl"],
                               ["step-000000010.pt", "log.jsonl", "provenance.json"],
                               ["session.json"]]


def test_synthetic_data_skips_the_download(tmp_path, hub):
    scratch, commands = FakeScratch(), FakeCommands(trains())
    run_host(tmp_path, make_spec(data="synthetic"), scratch, commands)
    assert hub.downloads == []
    data = Path(train_cmd(commands)[train_cmd(commands).index("--data") + 1])
    assert data.parent == tmp_path / "work" and data.stat().st_size > 0
    assert scratch.uploads == [["step-000000010.pt", "log.jsonl"], ["session.json"]]


def test_data_comes_from_the_dataset_repo(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATA_TOKEN", "hf_dataToken")
    monkeypatch.setenv("HF_TOKEN", "hf_bucketToken")
    calls = []
    fake = types.ModuleType("huggingface_hub")
    fake.hf_hub_download = lambda **kwargs: calls.append(kwargs)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    host.hf_download("HeyLain/deluge-long4k", "train.bin", tmp_path)
    assert calls == [{"repo_id": "HeyLain/deluge-long4k", "repo_type": "dataset",
                      "filename": "train.bin", "local_dir": tmp_path,
                      "token": "hf_dataToken"}]


def test_fetch_data_takes_an_explicit_token(tmp_path, hub, monkeypatch):
    monkeypatch.delenv("HF_DATA_TOKEN", raising=False)
    host.fetch_data("HeyLain/deluge-long4k", tmp_path / "d", token="hf_given")
    assert hub.tokens == ["hf_given"] * len(DATA)
    host.fetch_data("HeyLain/deluge-long4k", tmp_path / "e")
    assert hub.tokens[len(DATA):] == [None] * len(DATA)


def test_hf_download_uses_an_explicit_token_without_the_env(tmp_path, monkeypatch):
    calls = []
    fake = types.ModuleType("huggingface_hub")
    fake.hf_hub_download = lambda **kwargs: calls.append(kwargs)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    monkeypatch.delenv("HF_DATA_TOKEN", raising=False)
    host.hf_download("r/r", "train.bin", tmp_path, token="hf_given")
    assert calls[0]["token"] == "hf_given"


def test_data_never_falls_back_to_the_bucket_token(tmp_path, monkeypatch):
    calls = []
    fake = types.ModuleType("huggingface_hub")
    fake.hf_hub_download = lambda **kwargs: calls.append(kwargs)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    monkeypatch.delenv("HF_DATA_TOKEN", raising=False)
    monkeypatch.setenv("HF_TOKEN", "hf_bucketToken")
    with pytest.raises(KeyError):
        host.hf_download("HeyLain/deluge-long4k", "train.bin", tmp_path)
    assert calls == []
