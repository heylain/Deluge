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


def gone(pid, group=False, seconds=5):
    """No such process (or group) within a few seconds: an orphan is reaped by
    whoever adopts it, a moment after it dies."""
    end = time.time() + seconds
    while True:
        try:
            (os.killpg if group else os.kill)(pid, 0)
        except ProcessLookupError:
            return True
        if time.time() > end:
            return False
        time.sleep(0.05)


def test_kill_ends_the_trainer_and_its_whole_group(procs, tmp_path):
    p = make(procs, tmp_path, "helper", inhibit=False)
    p.start()
    wait_for(tmp_path / "ready")
    helper = int((tmp_path / "helper.pid").read_text())
    pgid = p.trainer.pid
    p.kill()
    p.kill()                      # idempotent
    assert p.wait() == -signal.SIGKILL
    assert not (tmp_path / "saving").exists()       # killed, not stopped
    assert gone(helper)           # it ignores SIGTERM: only the group's SIGKILL ends it
    assert gone(pgid, group=True)
    p.kill()                      # safe after exit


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
    with pytest.raises(RuntimeError, match="exit 1"):
        import_check("false", tmp_path)


def test_import_check_keeps_the_childs_stderr(tmp_path):
    (tmp_path / "deluge").mkdir()
    (tmp_path / "deluge" / "__init__.py").write_text("raise ImportError('broken on purpose')\n")
    with pytest.raises(RuntimeError, match="broken on purpose"):
        import_check(sys.executable, tmp_path)


def test_import_check_truncates_a_long_stderr(tmp_path):
    noisy = tmp_path / "noisy"
    noisy.write_text("#!/bin/sh\nhead -c 100000 /dev/zero | tr '\\0' x >&2\necho END >&2\nexit 1\n")
    noisy.chmod(0o755)
    with pytest.raises(RuntimeError) as error:
        import_check(str(noisy), tmp_path)
    text = str(error.value)
    assert len(text) < 2500 and text.rstrip().endswith("END")     # the end is what matters


def test_import_check_with_no_output_is_a_clear_error(tmp_path):
    with pytest.raises(RuntimeError, match="printed nothing"):
        import_check("true", tmp_path)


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


def test_the_trainers_output_reaches_the_log_while_it_runs(procs, tmp_path):
    # A Python child writing to a file buffers 8 KB unless told not to, so
    # `tail -f train.out` would show nothing for hours.
    code = "print('step 10', flush=False); import time; time.sleep(30)"
    p = TrainProcess([sys.executable, "-c", code], tmp_path, tmp_path / "train.out",
                     f"deluge test {uuid.uuid4()}", inhibit=False)
    procs.append(p)
    p.start()
    deadline = time.monotonic() + 10
    while b"step 10" not in (tmp_path / "train.out").read_bytes():
        assert time.monotonic() < deadline, "the line stayed in the child's buffer"
        time.sleep(0.1)
    assert p.trainer.poll() is None                     # still running
