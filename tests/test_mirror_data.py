"""scripts/mirror_data.py against a fake kaggle runner and a fake HfApi: no network."""

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import mirror_data  # noqa: E402

TRAIN, HELDOUT = b"\x01\x00" * 100, b"\x02\x00" * 10
PROVENANCE = {"tokens": {"train": 100, "heldout": 10}}
ARGS = ["--kaggle", "heylaine/deluge-long4k", "--hf", "HeyLain/deluge-long4k",
        "--scratch", "HeyLain/deluge-scratch"]


def fake_kaggle(train=TRAIN, heldout=HELDOUT):
    calls = []

    def runner(cmd, **kwargs):
        calls.append(cmd)
        dest = Path(cmd[cmd.index("-p") + 1])
        (dest / "train.bin").write_bytes(train)
        (dest / "heldout.bin").write_bytes(heldout)
        (dest / "provenance.json").write_text(json.dumps(PROVENANCE))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    runner.calls = calls
    return runner


class FakeApi:
    """Remembers uploads. Big files report an LFS sha256; small ones only a
    git blob id, as the Hub does for JSON. `missing` paths are left out of
    get_paths_info, as the Hub leaves out a path it does not have."""

    def __init__(self, corrupt=None, missing=(), public_repo=False, public_bucket=False):
        self.corrupt, self.missing, self.uploaded, self.calls = corrupt, missing, {}, []
        self.public_repo, self.public_bucket = public_repo, public_bucket

    def create_repo(self, repo, **kwargs):
        self.calls.append(("create_repo", repo, kwargs))

    def create_bucket(self, bucket, **kwargs):
        self.calls.append(("create_bucket", bucket, kwargs))

    def repo_info(self, repo, *, repo_type):
        # huggingface_hub 1.33.0: DatasetInfo.private is bool | None.
        self.calls.append(("repo_info", repo, repo_type))
        return SimpleNamespace(id=repo, private=not self.public_repo)

    def bucket_info(self, bucket):
        # huggingface_hub 1.33.0: BucketInfo.private is a bool.
        self.calls.append(("bucket_info", bucket))
        return SimpleNamespace(id=bucket, private=not self.public_bucket)

    def upload_file(self, *, path_or_fileobj, path_in_repo, repo_id, repo_type, **kwargs):
        self.uploaded[path_in_repo] = Path(path_or_fileobj).read_bytes()

    def get_paths_info(self, repo, paths, *, repo_type):
        out = []
        for path in paths:
            if path in self.missing:
                continue
            data = self.uploaded[path]
            if path == self.corrupt:
                data = data + b"x"
            if path.endswith(".bin"):
                lfs = SimpleNamespace(sha256=hashlib.sha256(data).hexdigest())
                out.append(SimpleNamespace(path=path, lfs=lfs, blob_id="unused"))
            else:
                blob = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
                out.append(SimpleNamespace(path=path, lfs=None, blob_id=blob))
        return out


def run(tmp_path, runner=None, api=None):
    api = api or FakeApi()
    code = mirror_data.main(ARGS, runner=runner or fake_kaggle(), api=api, work=tmp_path)
    return code, api


def test_a_good_mirror_uploads_the_four_files(tmp_path):
    code, api = run(tmp_path)
    assert code == 0
    assert sorted(api.uploaded) == ["checksums.json", "heldout.bin", "provenance.json",
                                    "train.bin"]


def test_size_mismatch_against_provenance_exits_1(tmp_path):
    code, api = run(tmp_path, fake_kaggle(train=TRAIN + b"\0\0"))
    assert code == 1 and api.uploaded == {}


def test_sha_mismatch_after_upload_exits_1(tmp_path):
    assert run(tmp_path, api=FakeApi(corrupt="train.bin"))[0] == 1
    assert run(tmp_path, api=FakeApi(corrupt="provenance.json"))[0] == 1


def test_checksums_json_lists_every_file(tmp_path):
    _, api = run(tmp_path)
    listed = json.loads(api.uploaded["checksums.json"])
    # fetch_data in deluge/vast/host.py requires all three, each {size, sha256}.
    assert sorted(listed) == ["heldout.bin", "provenance.json", "train.bin"]
    assert listed["train.bin"] == {"size": len(TRAIN),
                                   "sha256": hashlib.sha256(TRAIN).hexdigest()}


def test_scratch_bucket_created_private(tmp_path):
    _, api = run(tmp_path)
    assert ("create_bucket", "HeyLain/deluge-scratch",
            {"private": True, "exist_ok": True}) in api.calls
    assert ("create_repo", "HeyLain/deluge-long4k",
            {"repo_type": "dataset", "private": True, "exist_ok": True}) in api.calls


def test_the_dataset_is_downloaded_with_the_kaggle_cli(tmp_path):
    runner = fake_kaggle()
    run(tmp_path, runner)
    [cmd] = runner.calls
    assert cmd[:4] == ["kaggle", "datasets", "download", "heylaine/deluge-long4k"]
    assert "--unzip" in cmd


def test_a_path_missing_from_the_hub_exits_1(tmp_path, capsys):
    code, api = run(tmp_path, api=FakeApi(missing=("provenance.json",)))
    assert code == 1 and "provenance.json" in capsys.readouterr().err


def test_git_blob_sha1_streams_the_file(tmp_path, monkeypatch):
    path = tmp_path / "big.json"
    data = b"0123456789" * 300_000
    path.write_bytes(data)
    expected = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()

    def no_whole_read(self):
        raise AssertionError("read the whole file")

    monkeypatch.setattr(Path, "read_bytes", no_whole_read)
    assert mirror_data.git_blob_sha1(path) == expected


def test_blob_sha1_only_for_files_without_lfs(tmp_path, monkeypatch):
    hashed = []
    real = mirror_data.git_blob_sha1
    monkeypatch.setattr(mirror_data, "git_blob_sha1",
                        lambda path: hashed.append(path.name) or real(path))
    code, _ = run(tmp_path)
    assert code == 0 and sorted(hashed) == ["checksums.json", "provenance.json"]


@pytest.mark.parametrize("public", ["repo", "bucket"])
def test_a_public_repo_or_bucket_exits_1_before_any_upload(tmp_path, capsys, public):
    # create_* with exist_ok leaves an existing public one public.
    api = FakeApi(public_repo=public == "repo", public_bucket=public == "bucket")
    code, api = run(tmp_path, api=api)
    err = capsys.readouterr().err
    assert code == 1 and api.uploaded == {}
    name = "HeyLain/deluge-long4k" if public == "repo" else "HeyLain/deluge-scratch"
    assert name in err and "not private" in err


def test_privacy_is_checked_after_creating(tmp_path):
    _, api = run(tmp_path)
    kinds = [call[0] for call in api.calls]
    assert kinds.index("repo_info") > kinds.index("create_repo")
    assert kinds.index("bucket_info") > kinds.index("create_bucket")
    assert ("repo_info", "HeyLain/deluge-long4k", "dataset") in api.calls
    assert ("bucket_info", "HeyLain/deluge-scratch") in api.calls
