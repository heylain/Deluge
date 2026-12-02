#!/usr/bin/env python
"""Mirror the Kaggle dataset the runs train on to a private Hugging Face dataset repo.

Vast instances fetch their data from the Hub (deluge/vast/host.py, fetch_data),
not from Kaggle. Also creates the private scratch bucket they upload to.

    python scripts/mirror_data.py --kaggle heylaine/deluge-long4k \\
        --hf HeyLain/deluge-long4k --scratch HeyLain/deluge-scratch

It downloads the dataset, checks train.bin and heldout.bin against the token
counts in provenance.json (uint16, so 2 bytes a token), writes checksums.json
({file: {size, sha256}} for those two and provenance.json, the three fetch_data
checks), uploads the four files, and reads each one's checksum back from the
Hub. Exits 1 on any mismatch, or if the dataset repo or the bucket is not
private. Needs HF_TOKEN (write) and the kaggle CLI's login.
"""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

CHECKED = ("train.bin", "heldout.bin", "provenance.json")
UPLOADED = (*CHECKED, "checksums.json")


class MirrorError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git_blob_sha1(path: Path) -> str:
    """The git blob id: sha1 of a "blob <size>" header and the bytes, streamed."""
    digest = hashlib.sha1(b"blob %d\0" % path.stat().st_size)
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(kaggle: str, dest: Path, runner: Callable) -> None:
    result = runner(["kaggle", "datasets", "download", kaggle, "-p", str(dest), "--unzip"],
                    capture_output=True, text=True)
    if result.returncode != 0:
        raise MirrorError(f"kaggle download of {kaggle} failed: {result.stderr}")
    missing = [name for name in CHECKED if not (dest / name).exists()]
    if missing:
        raise MirrorError(f"{kaggle} has no {', '.join(missing)}")


def check_sizes(folder: Path) -> None:
    tokens = json.loads((folder / "provenance.json").read_text())["tokens"]
    for name, split in (("train.bin", "train"), ("heldout.bin", "heldout")):
        size = (folder / name).stat().st_size
        if size != 2 * tokens[split]:
            raise MirrorError(f"{name} is {size} bytes, not 2 x {tokens[split]} tokens")


def write_checksums(folder: Path) -> None:
    sums: Dict[str, Any] = {name: {"size": (folder / name).stat().st_size,
                                   "sha256": sha256(folder / name)} for name in CHECKED}
    (folder / "checksums.json").write_text(json.dumps(sums, indent=2) + "\n")


def verify(api, repo: str, folder: Path) -> None:
    """Each uploaded file against the local copy: by LFS sha256 if the Hub
    stores it in LFS, else (small JSON, a plain git blob) by git blob id. The
    Hub leaves a path it does not have out of its answer: each must be there."""
    infos = api.get_paths_info(repo, list(UPLOADED), repo_type="dataset")
    listed = {info.path for info in infos}
    if listed != set(UPLOADED):
        raise MirrorError(f"the Hub lists {sorted(listed)} after the upload, not "
                          f"{sorted(UPLOADED)}")
    for info in infos:
        local = folder / info.path
        if info.lfs is not None:
            ok = info.lfs.sha256 == sha256(local)
        else:
            ok = info.blob_id == git_blob_sha1(local)
        if not ok:
            raise MirrorError(f"{info.path} on the Hub does not match the local copy")


def mirror(kaggle: str, hf: str, scratch: str, api, runner: Callable, work: Path) -> None:
    folder = work / "data"
    folder.mkdir(parents=True, exist_ok=True)
    download(kaggle, folder, runner)
    check_sizes(folder)
    write_checksums(folder)
    api.create_repo(hf, repo_type="dataset", private=True, exist_ok=True)
    api.create_bucket(scratch, private=True, exist_ok=True)   # public unless private=True
    # exist_ok leaves one that already exists as it is, public or not.
    if api.repo_info(hf, repo_type="dataset").private is not True:
        raise MirrorError(f"the dataset repo {hf} is not private; make it private "
                          f"on the Hub, then run this again")
    if api.bucket_info(scratch).private is not True:
        raise MirrorError(f"the bucket {scratch} is not private; make it private "
                          f"on the Hub, then run this again")
    for name in UPLOADED:
        api.upload_file(path_or_fileobj=str(folder / name), path_in_repo=name,
                        repo_id=hf, repo_type="dataset", commit_message=f"mirror {name}")
    verify(api, hf, folder)


def main(argv: Optional[List[str]] = None, runner: Callable = subprocess.run,
         api=None, work: Optional[Path] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--kaggle", required=True, help="<owner>/<dataset> to download")
    parser.add_argument("--hf", required=True, help="<owner>/<name> of the dataset repo")
    parser.add_argument("--scratch", required=True, help="<owner>/<name> of the scratch bucket")
    args = parser.parse_args(argv)
    if api is None:
        from huggingface_hub import HfApi
        api = HfApi()                      # token from HF_TOKEN
    try:
        if work is None:
            with tempfile.TemporaryDirectory() as tmp:
                mirror(args.kaggle, args.hf, args.scratch, api, runner, Path(tmp))
        else:
            mirror(args.kaggle, args.hf, args.scratch, api, runner, work)
    except MirrorError as error:
        print(f"[mirror] {error}", file=sys.stderr)
        return 1
    print(f"[mirror] {args.kaggle} -> {args.hf}, verified; bucket {args.scratch} is private")
    return 0


if __name__ == "__main__":
    sys.exit(main())
