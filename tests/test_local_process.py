import os
import shutil
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

import pytest

from deluge.local.process import TrainProcess, import_check, train_command

FAKE = Path(__file__).parent / "fixtures" / "local_fake_trainer.py"


@pytest.fixture
def procs():
    made = []
    yield made
    for p in made:
        for proc in (p.trainer, p.holder):
            if proc is not None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)     # the group, not just the pid
                except (ProcessLookupError, PermissionError):
                    pass
                proc.wait()
        if p._log is not None:
            p._log.close()


def make(procs, tmp_path, *args, inhibit=True):
    p = TrainProcess([sys.executable, str(FAKE), str(tmp_path), *args], tmp_path,
                     tmp_path / "logs" / "train.out", f"deluge test {uuid.uuid4()}", inhibit=inhibit)
    procs.append(p)
    return p


def wait_for(path, seconds=10):
    end = time.time() + seconds
    while not path.exists():
        assert time.time() < end, f"{path} never appeared"
        time.sleep(0.02)


def held(p):
    """Is this test's own lock listed (its why is unique; a real run's is not ours)?"""
    out = subprocess.run(["systemd-inhibit", "--list"], capture_output=True, text=True).stdout
    return p.why in out


def test_stop_waits_for_the_trainer_to_save(procs, tmp_path):
    p = make(procs, tmp_path, inhibit=False)
    p.start()
    wait_for(tmp_path / "ready")
    assert p.poll() is None
    p.stop()
    p.stop()
    assert p.wait() == 2
    assert (tmp_path / "saved").exists()
    p.stop()                      # safe after exit


def test_a_second_stop_sends_no_second_sigterm(procs, tmp_path):
    p = make(procs, tmp_path, inhibit=False)
    p.start()
    wait_for(tmp_path / "ready")
    p.stop()
    wait_for(tmp_path / "saving")     # default SIGTERM back: a second one would kill it
    p.stop()
    assert p.wait() == 2
    assert (tmp_path / "saved").exists()


@pytest.mark.skipif(shutil.which("systemd-inhibit") is None, reason="no systemd-inhibit")
def test_the_sleep_block_lasts_exactly_as_long_as_the_trainer(procs, tmp_path):
    p = make(procs, tmp_path)
    p.start()
    wait_for(tmp_path / "ready")
    assert p.inhibited
    assert held(p)
    pgid = p.holder.pid
    p.stop()
    assert p.wait() == 2
    assert not held(p)
    with pytest.raises(ProcessLookupError):     # nothing of the holder's group lives on
        os.killpg(pgid, 0)


def test_a_crash_returns_its_code(procs, tmp_path):
    p = make(procs, tmp_path, "crash", inhibit=False)
    p.start()
    assert p.wait() == 1
    assert p.poll() == 1
    assert not p.inhibited


def test_a_missing_holder_does_not_stop_training(procs, tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path / "nowhere"))
    p = make(procs, tmp_path, "crash")
    p.cmd[0] = sys.executable
    p.start()
    assert not p.inhibited
    assert p.wait() == 1


def test_the_log_is_appended(procs, tmp_path):
    log = tmp_path / "logs" / "train.out"
    log.parent.mkdir()
    log.write_text("before\n")
    p = make(procs, tmp_path, "crash", inhibit=False)
    p.start()
    p.wait()
    assert log.read_text().startswith("before\n")


def test_train_command_pins_micro_batch_and_no_deadline(tmp_path):
    entry = {"model": "configs/m.yaml", "train": "configs/t.yaml",
             "model_impl": "hybrid", "micro_batch": 2}
    cmd = train_command(entry, tmp_path / "wt", tmp_path / "data", tmp_path / "out")
    assert cmd[-4:] == ["--micro-batch", "2", "--deadline-minutes", "0"]
    assert cmd[cmd.index("--model") + 1].startswith(str(tmp_path / "wt"))
    assert cmd[cmd.index("--train") + 1].startswith(str(tmp_path / "wt"))
    assert "--device" not in cmd


def test_import_check_reports_the_worktrees_package(tmp_path):
    (tmp_path / "deluge").mkdir()
    (tmp_path / "deluge" / "__init__.py").write_text("")
    found = import_check(sys.executable, tmp_path)
    assert found == (tmp_path / "deluge" / "__init__.py").resolve()


def test_import_check_raises_when_the_command_fails(tmp_path):
    with pytest.raises(subprocess.CalledProcessError):
        import_check("false", tmp_path)


@pytest.mark.skipif(shutil.which("systemd-inhibit") is None, reason="no systemd-inhibit")
def test_a_failed_start_leaves_no_sleep_block(procs, tmp_path):
    (tmp_path / "file").write_text("")
    p = TrainProcess([sys.executable, str(FAKE), str(tmp_path)], tmp_path,
                     tmp_path / "file" / "train.out", f"deluge test {uuid.uuid4()}")
    procs.append(p)
    with pytest.raises(OSError):
        p.start()
    assert p.holder is None
    assert not held(p)
