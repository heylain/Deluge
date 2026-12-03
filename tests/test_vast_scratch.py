"""The HF scratch store, against a fake HfApi holding a bucket in a dict: no network."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from deluge.vast.scratch import Scratch

BUCKET = "HeyLain/deluge-scratch"


class FakeApi:
    """The three bucket methods of huggingface_hub 1.33.0, over a dict."""

    def __init__(self):
        self.files = {}     # remote path -> bytes
        self.calls = []     # (method, detail), in order
        self.fail_add = None

    def batch_bucket_files(self, bucket_id, *, add=None, copy=None, delete=None, token=None):
        assert bucket_id == BUCKET
        if add is not None:
            self.calls.append(("add", [remote for _, remote in add]))
            if self.fail_add:
                raise self.fail_add
            for src, remote in add:
                self.files[remote] = src if isinstance(src, bytes) else Path(src).read_bytes()
        if delete is not None:
            self.calls.append(("delete", list(delete)))
            for remote in delete:
                del self.files[remote]

    def list_bucket_tree(self, bucket_id, prefix=None, *, recursive=None, token=None):
        assert bucket_id == BUCKET and recursive
        assert prefix is None, "server prefix semantics are unproven; filter client-side"
        for path in sorted(self.files):
            yield SimpleNamespace(type="file", path=path)

    def download_bucket_files(self, bucket_id, files, *, raise_on_missing_files=False, token=None):
        assert bucket_id == BUCKET and raise_on_missing_files
        for remote, local in files:
            Path(local).write_bytes(self.files[remote])


@pytest.fixture
def api():
    return FakeApi()


@pytest.fixture
def scratch(api):
    return Scratch(BUCKET, api)


def local(tmp_path, name, content=b"x"):
    path = tmp_path / name
    path.write_bytes(content)
    return path


def test_upload_then_deletes_superseded_checkpoint(tmp_path, api, scratch):
    scratch.upload("run-a", [local(tmp_path, "step-000000020.pt"), local(tmp_path, "log.jsonl")])
    scratch.upload("run-a", [local(tmp_path, "step-000000040.pt")])
    assert sorted(api.files) == ["run-a/log.jsonl", "run-a/step-000000040.pt"]
    methods = [m for m, _ in api.calls]
    assert methods == ["add", "add", "delete"]
    assert api.calls[-1] == ("delete", ["run-a/step-000000020.pt"])


def test_failed_add_deletes_nothing(tmp_path, api, scratch):
    scratch.upload("run-a", [local(tmp_path, "step-000000020.pt")])
    api.fail_add = RuntimeError("503")
    with pytest.raises(RuntimeError, match="503"):
        scratch.upload("run-a", [local(tmp_path, "step-000000040.pt")])
    assert [m for m, _ in api.calls] == ["add", "add"]
    assert "run-a/step-000000020.pt" in api.files


def test_upload_without_checkpoint_makes_no_delete(tmp_path, api, scratch):
    scratch.upload("run-a", [local(tmp_path, "session.json")])
    assert api.calls == [("add", ["run-a/session.json"])]


def test_upload_never_touches_other_runs(tmp_path, api, scratch):
    scratch.upload("ab", [local(tmp_path, "step-000000020.pt")])
    scratch.upload("a", [local(tmp_path, "step-000000020.pt")])
    scratch.upload("a", [local(tmp_path, "step-000000040.pt")])
    assert sorted(api.files) == ["a/step-000000040.pt", "ab/step-000000020.pt"]


def test_session_none_when_missing_or_corrupt(api, scratch):
    assert scratch.session("run-a") is None
    api.files["run-a/session.json"] = b"{not json"
    assert scratch.session("run-a") is None
    api.files["run-a/session.json"] = b"[1, 2]"
    assert scratch.session("run-a") is None
    api.files["run-a/session.json"] = b'{"instance_id": 7}'
    assert scratch.session("run-a") == {"instance_id": 7}


def test_session_propagates_other_errors(api, scratch):
    def boom(*a, **k):
        raise ConnectionError("down")
    api.download_bucket_files = boom
    api.files["run-a/session.json"] = b"{}"
    with pytest.raises(ConnectionError):
        scratch.session("run-a")


def test_fetch_matches_like_kaggle_output(tmp_path, api, scratch):
    api.files.update({
        "run-a/step-000000040.pt": b"ckpt",
        "run-a/log.jsonl": b"log",
        "run-a/final_eval.json": b"{}",
        "run-a/sub/log.jsonl": b"nested",
        "ab/log.jsonl": b"other run",
    })
    dest = tmp_path / "out"
    got = scratch.fetch("run-a", dest, r"(^|/)(final_eval\.json|log\.jsonl)$")
    assert sorted(got) == [dest / "final_eval.json", dest / "log.jsonl", dest / "sub" / "log.jsonl"]
    assert (dest / "sub" / "log.jsonl").read_bytes() == b"nested"
    assert not (dest / "step-000000040.pt").exists()
    assert scratch.fetch("run-a", dest, r"nomatch") == []


def test_newest_checkpoint_orders_by_step(api, scratch):
    assert scratch.newest_checkpoint("run-a") is None
    for step in ("000000040", "000000200", "000000100"):
        api.files[f"run-a/step-{step}.pt"] = b""
    api.files["run-a/log.jsonl"] = b""
    api.files["ab/step-000000900.pt"] = b""
    assert scratch.newest_checkpoint("run-a") == "step-000000200.pt"


def test_delete_run_removes_only_that_folder(api, scratch):
    api.files.update({"a/log.jsonl": b"", "a/step-000000020.pt": b"", "ab/log.jsonl": b""})
    scratch.delete_run("a")
    assert sorted(api.files) == ["ab/log.jsonl"]
    scratch.delete_run("a")     # already empty: no error


def test_run_names_lists_the_top_level_folders_once():
    api = FakeApi()
    api.files = {"a/step-000000001.pt": b"x", "a/log.jsonl": b"y", "b/session.json": b"z",
                 "stray.txt": b"w"}
    calls = []
    real = api.list_bucket_tree
    api.list_bucket_tree = lambda *a, **k: (calls.append(1), real(*a, **k))[1]
    assert Scratch(BUCKET, api).run_names() == {"a", "b"}
    assert len(calls) == 1
