"""The scratch store: one folder per run in a private HF Storage Bucket.

Instances write checkpoints, log.jsonl and session.json here; the watcher reads
session.json, and export fetches from it and deletes the folder. A bucket is
not versioned, so an overwrite or a delete frees storage at once. Each call
below is a single request; there are no commits.
"""

import json
import re
import tempfile
from pathlib import Path
from typing import List, Optional, Set

CHECKPOINT = re.compile(r"step-(\d{9})\.pt")
SESSION = "session.json"


class Scratch:
    def __init__(self, bucket: str, api):
        self.bucket = bucket
        self.api = api

    def _files(self, name: str) -> List[str]:
        """Paths of the files under `<name>/`, relative to it."""
        prefix = f"{name}/"
        # No server-side prefix: only the unprefixed recursive listing was
        # exercised on the real Hub (Task 0), so filter client-side.
        entries = self.api.list_bucket_tree(self.bucket, recursive=True)
        return [e.path[len(prefix):] for e in entries
                if e.type == "file" and e.path.startswith(prefix)]

    def run_names(self) -> Set[str]:
        """The run folders the bucket holds, from one listing."""
        entries = self.api.list_bucket_tree(self.bucket, recursive=True)
        return {e.path.split("/", 1)[0] for e in entries
                if e.type == "file" and "/" in e.path}

    def upload(self, name: str, files: List[Path]) -> None:
        """Add the files flat under `<name>/`, then drop superseded checkpoints.

        The delete runs only once the add has returned, so a failure in between
        leaves two checkpoints, never none.
        """
        files = [Path(f) for f in files]
        self.api.batch_bucket_files(
            self.bucket, add=[(f, f"{name}/{f.name}") for f in files])
        kept = {f.name for f in files if CHECKPOINT.fullmatch(f.name)}
        if not kept:
            return
        stale = [f"{name}/{rel}" for rel in self._files(name)
                 if CHECKPOINT.fullmatch(rel) and rel not in kept]
        if stale:
            self.api.batch_bucket_files(self.bucket, delete=stale)

    def session(self, name: str) -> Optional[dict]:
        """`<name>/session.json`, or None if absent or not a JSON object."""
        if SESSION not in self._files(name):
            return None
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp) / SESSION
            self.api.download_bucket_files(
                self.bucket, files=[(f"{name}/{SESSION}", local)],
                raise_on_missing_files=True)
            try:
                data = json.loads(local.read_text())
            except ValueError:
                return None
        return data if isinstance(data, dict) else None

    def fetch(self, name: str, dest: Path, pattern: str) -> List[Path]:
        """Download files whose path under `<name>/` re.search()es the pattern.

        Written to dest at that relative path. Nothing matching is not an
        error, as with KaggleCLI.fetch_output.
        """
        dest = Path(dest)
        wanted = [rel for rel in self._files(name) if re.search(pattern, rel)]
        pairs = [(f"{name}/{rel}", dest / rel) for rel in wanted]
        for _, local in pairs:
            local.parent.mkdir(parents=True, exist_ok=True)
        if pairs:
            self.api.download_bucket_files(
                self.bucket, files=pairs, raise_on_missing_files=True)
        return [local for _, local in pairs]

    def newest_checkpoint(self, name: str) -> Optional[str]:
        """File name of the highest-step checkpoint, e.g. step-000000040.pt."""
        steps = {int(m.group(1)): rel for rel in self._files(name)
                 if (m := CHECKPOINT.fullmatch(rel))}
        return steps[max(steps)] if steps else None

    def delete_run(self, name: str) -> None:
        paths = [f"{name}/{rel}" for rel in self._files(name)]
        if paths:
            self.api.batch_bucket_files(self.bucket, delete=paths)
