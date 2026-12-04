"""Hand-off uploads in a child process with a time limit (deluge/local/upload.py).

Fake children are small shell scripts given as the `python`: they ignore the
`-m deluge.local.upload ...` arguments, so nothing here touches the network.
"""

import os
import subprocess
import sys
import time
from datetime import timedelta
from pathlib import Path

import pytest

from deluge.local import upload as upload_mod
from deluge.local.upload import ChildUpload, command
from deluge.vast import host


def script(tmp_path, name, body):
    path = tmp_path / name
    path.write_text("#!/bin/sh\n" + body + "\n")
    path.chmod(0o755)
    return str(path)


def gone(pid, seconds=5):
    end = time.time() + seconds
    while True:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        if time.time() > end:
            return False
        time.sleep(0.05)


def test_command_runs_this_module_with_the_runners_python():
    assert command("HeyLain/deluge-scratch", "r1", [Path("/x/a.pt"), Path("/x/log.jsonl")]) == [
        sys.executable, "-m", "deluge.local.upload", "HeyLain/deluge-scratch", "r1",
        "/x/a.pt", "/x/log.jsonl"]


def test_an_upload_that_exits_0_counts_and_runs_without_xet(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_HUB_DISABLE_XET", raising=False)
    seen = tmp_path / "seen"
    ok = script(tmp_path, "ok", f'echo "$HF_HUB_DISABLE_XET $*" > {seen}')
    assert ChildUpload("b", python=ok)("r1", [Path("/x/a.pt")]) is True
    assert seen.read_text().split() == ["1", "-m", "deluge.local.upload", "b", "r1", "/x/a.pt"]


def test_a_failed_upload_is_false(tmp_path):
    assert ChildUpload("b", python=script(tmp_path, "fail", "exit 1"))("r1", []) is False


def test_a_hung_upload_is_cut_off_at_the_limit_with_its_whole_group(tmp_path):
    pid = tmp_path / "helper.pid"
    hang = script(tmp_path, "hang", f"sleep 60 &\necho $! > {pid}\nwait")
    began = time.monotonic()
    assert ChildUpload("b", limit=timedelta(seconds=0.5), python=hang)("r1", []) is False
    assert time.monotonic() - began < 5
    assert gone(int(pid.read_text()))           # the child's own child too


def test_a_stop_cuts_an_upload_short(tmp_path):
    hang = script(tmp_path, "hang", "exec sleep 60")
    began = time.monotonic()
    stopping = lambda: time.monotonic() - began > 0.3      # noqa: E731
    assert ChildUpload("b", python=hang)("r1", [], stopping) is False
    assert time.monotonic() - began < 5


class FakeScratch:
    def __init__(self, fail=False):
        self.fail = fail
        self.calls = []

    def upload(self, name, files):
        self.calls.append((name, [Path(f).name for f in files]))
        if self.fail:
            raise OSError("bucket unreachable")


@pytest.mark.parametrize("fail, code", [(False, 0), (True, 1)])
def test_the_child_uploads_through_scratch_with_retries(monkeypatch, tmp_path, fail, code):
    monkeypatch.setattr(host, "BACKOFF_SECONDS", 0)
    scratch = FakeScratch(fail)
    monkeypatch.setattr(upload_mod, "_scratch", lambda bucket: scratch)
    monkeypatch.delenv("HF_HUB_DISABLE_XET", raising=False)
    f = tmp_path / "log.jsonl"
    f.write_text("{}\n")
    assert upload_mod.main(["b", "r1", str(f)]) == code
    assert scratch.calls == [("r1", ["log.jsonl"])] * (host.UPLOAD_TRIES if fail else 1)
    assert os.environ["HF_HUB_DISABLE_XET"] == "1"


def test_the_module_runs_as_a_program():
    r = subprocess.run([sys.executable, "-m", "deluge.local.upload"], capture_output=True,
                       text=True)
    assert r.returncode == 2 and "usage" in r.stderr
