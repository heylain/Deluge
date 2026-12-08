"""The exporter (M1 design 9) against a fake Kaggle and a fake Hugging Face."""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from deluge.chain.export import (GRACE, RESULTS_FILES, TRAIN_ROWS, downsample, due,
                                 eval_row, export_checkpoint, export_results, queue_entry,
                                 read_done, read_log, run_step, source_for)

NOW = datetime(2026, 10, 20, 12, 0, tzinfo=timezone.utc)
DONE = {"name": "m1-a0-cfc-s1", "run_id": "m1-a0-cfc-s1@t", "commit": "abc123",
        "sessions": 1, "finished": (NOW - timedelta(hours=1)).isoformat(timespec="seconds"),
        "side": "a", "export": True}
FINAL = {"step": 1907, "full_loss": 3.21, "subset_loss": 3.2, "skipped_steps": 2}


def log_lines(n_steps=1200):
    lines = [json.dumps({"event": "start", "step": 0})]
    for step in range(1, n_steps + 1):
        lines.append(json.dumps({"event": "step", "step": step, "loss": 10.0 / step,
                                 "lr": 1e-4, "tokens_seen": step * 262144,
                                 "loss_scale": 65536.0, "skipped_steps": 0,
                                 "grad_norm": 0.5, "tokens_per_second": 20000.0,
                                 "peak_alloc_gib": 9.0, "peak_reserved_gib": 11.0}))
    # A resumed session replays steps 1001-1002 with different losses.
    lines += [json.dumps({"event": "step", "step": s, "loss": 1.0, "lr": 1e-4})
              for s in (1001, 1002)]
    for step in (190, 380):
        lines.append(json.dumps({"event": "eval", "step": step, "tokens_seen": step * 262144,
                                 "subset_loss": 4.0, "buckets": {"0-512": 4.1,
                                 "512-1536": 4.0, "1536-4096": 3.9},
                                 "decay": {"min": [0.9, 0.8], "median": [0.95, 0.9],
                                           "max": [0.999, 0.99]},
                                 "state_rms": [1.0, 1.1]}))
    lines.append(json.dumps({"event": "eval", "step": 380, "subset_loss": 3.9}))
    lines.append('{"event": "step", "step": 1201, "lo')          # cut off by a kill
    return "\n".join(lines) + "\n"


class FakeKaggle:
    """Writes a kernel output under dest the way kaggle 2.2.4 does: at the
    file's path inside the output (runs/<name>/...), or flat if nested=False."""

    def __init__(self, files, nested=True, error=None):
        self.files, self.nested, self.error = files, nested, error
        self.calls = []

    def fetch_output(self, slug, dest, pattern):
        import re
        self.calls.append((slug, pattern))
        if self.error:
            raise self.error
        for name, content in self.files.items():
            path = f"runs/{DONE['name']}/{name}" if self.nested else name
            if re.search(pattern, path):
                target = Path(dest) / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content if isinstance(content, bytes) else content.encode())


def kernel_files():
    return {"final_eval.json": json.dumps(FINAL), "log.jsonl": log_lines(),
            "provenance.json": json.dumps({"piece_len": 4097}),
            "step-000001905.pt": b"older", "step-000001907.pt": b"newest",
            "session.json": "{}"}


def state(*records):
    return {"done": list(records)}


# ---- selection ----------------------------------------------------------------- #

def test_only_exportable_records_without_a_marker_are_due(tmp_path):
    records = [DONE,
               {**DONE, "name": "smoke", "export": False},
               {**DONE, "name": "old"} | {"side": None},
               {**DONE, "name": "skipped", "skipped": True},
               {**DONE, "name": "legacy"} | {"export": None}]
    assert [r["name"] for r in due(state(*records), "results", tmp_path)] == ["m1-a0-cfc-s1"]
    (tmp_path / "m1-a0-cfc-s1").mkdir()
    (tmp_path / "m1-a0-cfc-s1" / "final_eval.json").write_text("{}")
    assert due(state(DONE), "results", tmp_path) == []
    # Each step has its own marker: the checkpoint is still due.
    assert due(state(DONE), "checkpoint", tmp_path) == [DONE]


# ---- results ------------------------------------------------------------------- #

def test_the_log_is_deduplicated_last_write_wins(tmp_path):
    path = tmp_path / "log.jsonl"
    path.write_text(log_lines())
    steps, evals = read_log(path)
    assert [s["step"] for s in steps] == list(range(1, 1201))
    assert steps[1000]["loss"] == 1.0                      # step 1001, replayed
    assert [e["step"] for e in evals] == [190, 380] and evals[1]["subset_loss"] == 3.9


def test_downsampling_keeps_about_the_limit_and_the_last_row():
    rows = [{"step": i} for i in range(1, 1908)]
    kept = downsample(rows)
    assert len(kept) <= TRAIN_ROWS + 1 and kept[0]["step"] == 1 and kept[-1]["step"] == 1907
    assert downsample(rows[:10]) == rows[:10]


def test_an_eval_row_flattens_buckets_and_per_layer_monitors():
    row = eval_row({"step": 190, "tokens_seen": 5, "subset_loss": 4.0,
                    "buckets": {"0-512": 4.1}, "decay": {"min": [0.9], "median": [0.95],
                                                         "max": [0.99]}, "state_rms": [1.2]})
    assert row == {"step": 190, "tokens_seen": 5, "subset_loss": 4.0, "loss_0_512": 4.1,
                   "a_min_0": 0.9, "a_median_0": 0.95, "a_max_0": 0.99, "h_rms_0": 1.2}


@pytest.mark.parametrize("nested", [True, False])
def test_results_are_written_from_the_last_sessions_kernel(tmp_path, nested):
    # Review focus: whether the CLI reports runs/<name>/x or x, the files are found.
    kaggle = FakeKaggle(kernel_files(), nested=nested)
    out = export_results(DONE, kaggle, tmp_path)
    assert kaggle.calls[0][0] == "deluge-m1-a0-cfc-s1-a"
    assert json.loads((out / "final_eval.json").read_text()) == FINAL
    train = (out / "train.csv").read_text().splitlines()
    assert train[0].startswith("step,tokens_seen,loss,lr,loss_scale,skipped_steps")
    assert len(train) - 1 <= TRAIN_ROWS + 1
    evals = (out / "evals.csv").read_text().splitlines()
    assert len(evals) == 3 and "a_max_1" in evals[0]


def test_results_without_a_final_eval_write_nothing(tmp_path):
    files = kernel_files()
    del files["final_eval.json"]
    with pytest.raises(Exception, match="final_eval.json"):
        export_results(DONE, FakeKaggle(files), tmp_path)
    assert not (tmp_path / DONE["name"] / "final_eval.json").exists()


def test_a_results_step_that_fails_on_a_row_writes_nothing(tmp_path):
    # Design 9: a failed step writes nothing. The workflow commits whatever is
    # under docs/results/runs, marker or not, so a train.csv written before an
    # eval row failed would publish half a result.
    files = kernel_files()
    files["log.jsonl"] += json.dumps({"event": "eval", "step": 570}) + "\n"   # no subset_loss
    with pytest.raises(KeyError, match="subset_loss"):
        export_results(DONE, FakeKaggle(files), tmp_path)
    assert not (tmp_path / DONE["name"]).exists()


def test_the_results_marker_is_moved_into_place_last(tmp_path, monkeypatch):
    import shutil

    moved, real = [], shutil.move

    def move(src, dst):
        moved.append(Path(dst).name)
        return real(src, dst)

    monkeypatch.setattr(shutil, "move", move)
    export_results(DONE, FakeKaggle(kernel_files()), tmp_path)
    assert moved[-1] == "final_eval.json" and sorted(moved) == [
        "evals.csv", "final_eval.json", "train.csv"]


# ---- checkpoint ---------------------------------------------------------------- #

def test_the_newest_checkpoint_goes_to_hf_with_its_log_and_run_json(tmp_path):
    uploads = []

    def upload(folder, repo, name):
        uploads.append((repo, name, sorted(p.name for p in folder.iterdir()),
                        json.loads((folder / "run.json").read_text()),
                        (folder / "step-000001907.pt").read_bytes()))

    entry = {"name": DONE["name"], "model": "configs/ablations/A0_scan_only.yaml"}
    out = export_checkpoint(DONE, FakeKaggle(kernel_files()), upload, tmp_path,
                            "heylain/deluge-runs", entry, "heylaine")
    [(repo, name, files, run_json, content)] = uploads
    assert (repo, name) == ("heylain/deluge-runs", "m1-a0-cfc-s1")
    assert files == ["log.jsonl", "run.json", "step-000001907.pt"] and content == b"newest"
    assert run_json["run"] == entry and run_json["done"] == DONE
    assert run_json["provenance"] == {"piece_len": 4097}
    marker = json.loads((out / "export.json").read_text())
    assert marker["path"] == "m1-a0-cfc-s1/step-000001907.pt" and marker["size"] == 6
    assert marker["source_kernel"] == "heylaine/deluge-m1-a0-cfc-s1-a"
    assert len(marker["sha256"]) == 64


def test_no_hf_repo_fails_the_checkpoint_step_only(tmp_path):
    with pytest.raises(Exception, match="hf_repo"):
        export_checkpoint(DONE, FakeKaggle(kernel_files()), None, tmp_path, None, None, "o")
    assert not (tmp_path / DONE["name"] / "export.json").exists()


def test_a_failed_upload_writes_no_marker(tmp_path):
    def upload(*_):
        raise RuntimeError("HF is down")

    with pytest.raises(RuntimeError):
        export_checkpoint(DONE, FakeKaggle(kernel_files()), upload, tmp_path,
                          "heylain/deluge-runs", None, "o")
    assert not (tmp_path / DONE["name"] / "export.json").exists()


# ---- one workflow run -------------------------------------------------------------- #

def test_a_transient_failure_is_quiet_until_the_grace_runs_out(tmp_path):
    # Review focus: an expired HF token or a Kaggle outage must not email
    # every hour from the first; it must once the run has waited past GRACE.
    broken = FakeKaggle({}, error=RuntimeError("Kaggle is down"))
    assert run_step("results", state(DONE), broken, tmp_path, NOW) == 0
    late = {**DONE, "finished": (NOW - GRACE - timedelta(minutes=1)).isoformat()}
    assert run_step("results", state(late), broken, tmp_path, NOW) == 1


def test_a_bug_in_the_exporter_prints_its_traceback(tmp_path, capsys):
    # Unattended, a programming error otherwise surfaces GRACE later as one
    # repr line in the workflow log.
    files = kernel_files()
    files["log.jsonl"] += json.dumps({"event": "eval", "step": 570}) + "\n"   # no subset_loss
    run_step("results", state(DONE), FakeKaggle(files), tmp_path, NOW)
    err = capsys.readouterr().err
    assert "Traceback" in err and "eval_row" in err


def test_an_export_error_is_reported_without_a_traceback(tmp_path, capsys):
    files = kernel_files()
    del files["final_eval.json"]
    run_step("results", state(DONE), FakeKaggle(files), tmp_path, NOW)
    err = capsys.readouterr().err
    assert "has no final_eval.json" in err and "Traceback" not in err


def test_a_step_already_done_is_not_repeated(tmp_path):
    kaggle = FakeKaggle(kernel_files())
    assert run_step("results", state(DONE), kaggle, tmp_path, NOW) == 0
    assert run_step("results", state(DONE), kaggle, tmp_path, NOW) == 0
    assert len(kaggle.calls) == 1


def test_results_do_not_wait_on_the_checkpoint(tmp_path):
    kaggle = FakeKaggle(kernel_files())
    late = {**DONE, "finished": (NOW - GRACE * 2).isoformat()}
    assert run_step("checkpoint", state(late), kaggle, tmp_path, NOW, hf_repo=None) == 1
    assert run_step("results", state(late), kaggle, tmp_path, NOW) == 0
    assert (tmp_path / DONE["name"] / "final_eval.json").exists()


def test_the_queue_entry_is_read_without_validating_other_entries():
    text = "runs:\n  - name: m1-a0-cfc-s1\n    model: m.yaml\n  - name: Bad_Name\n"
    assert queue_entry(text, "m1-a0-cfc-s1") == {"name": "m1-a0-cfc-s1", "model": "m.yaml"}
    assert queue_entry(text, "gone") is None


def queued(model):
    return f"runs:\n  - name: m1-a0-cfc-s1\n    model: {model}\n"


def uploaded_run_json(tmp_path, record, shown):
    """The run.json a checkpoint step uploads, with runs.yaml edited since the
    run started; shown records what was read from git."""
    queue = tmp_path / "runs.yaml"
    queue.write_text(queued("edited-since.yaml"))
    uploads = []

    def show(commit, path):
        shown.append((commit, path))
        return queued("as-it-ran.yaml")

    def upload(folder, repo, name):
        uploads.append(json.loads((folder / "run.json").read_text()))

    assert run_step("checkpoint", state(record), FakeKaggle(kernel_files()), tmp_path / "r",
                    NOW, upload=upload, hf_repo="heylain/deluge-runs", queue=queue,
                    owner="o", show=show) == 0
    [run_json] = uploads
    return run_json


def test_run_json_takes_the_queue_entry_at_the_runs_pinned_commit(tmp_path):
    # runs.yaml: "editing it afterwards only matters for runs not yet started",
    # so today's entry need not be what ran.
    shown = []
    run_json = uploaded_run_json(tmp_path, DONE, shown)
    assert run_json["run"] == {"name": "m1-a0-cfc-s1", "model": "as-it-ran.yaml"}
    assert shown == [("abc123", "configs/chain/runs.yaml")]


def test_a_record_with_no_commit_falls_back_to_todays_queue(tmp_path):
    shown = []
    record = {k: v for k, v in DONE.items() if k != "commit"}
    run_json = uploaded_run_json(tmp_path, record, shown)
    assert run_json["run"] == {"name": "m1-a0-cfc-s1", "model": "edited-since.yaml"}
    assert shown == []


# ---- a second source: the Vast scratch bucket ------------------------------------ #

VAST = {"name": "v1-run", "run_id": "v1-run@t", "commit": "def456", "sessions": 2,
        "finished": (NOW - timedelta(hours=1)).isoformat(timespec="seconds"),
        "export": True, "platform": "vast", "instance_id": 4242, "machine_id": 7,
        "dph": 0.3, "gpu": "RTX 5070 Ti", "image": "pytorch/pytorch@sha256:abc",
        "history": [{"session": 1, "image": "pytorch/pytorch@sha256:abc"}]}


class FakeScratch:
    """Serves a run's files from memory, flat, like Scratch.fetch."""

    def __init__(self, files, error=None, held=None):
        self.files, self.error, self.calls, self.deleted = files, error, [], []
        self.held, self.listings = {"v1-run"} if held is None else held, 0

    def run_names(self):
        self.listings += 1
        return set(self.held)

    def fetch(self, name, dest, pattern):
        import re
        self.calls.append((name, pattern))
        if self.error:
            raise self.error
        for rel, content in self.files.items():
            if re.search(pattern, rel):
                (Path(dest) / rel).parent.mkdir(parents=True, exist_ok=True)
                (Path(dest) / rel).write_bytes(
                    content if isinstance(content, bytes) else content.encode())

    def delete_run(self, name):
        self.deleted.append(name)


def vast_log(*envs):
    lines = []
    for env in envs:
        lines.append(json.dumps({"event": "start", "step": 0, "env": env}))
        lines.append(json.dumps({"event": "step", "step": 1, "loss": 1.0}))
    return "\n".join(lines) + "\n"


def vast_files(*envs):
    files = kernel_files()
    files["log.jsonl"] = vast_log(*(envs or ({"torch": "2.9"},)))
    return files


def test_vast_record_results_come_from_scratch(tmp_path):
    scratch, kaggle = FakeScratch(vast_files()), FakeKaggle({})
    out = export_results(VAST, kaggle, tmp_path, scratch)
    assert scratch.calls == [("v1-run", RESULTS_FILES)] and kaggle.calls == []
    assert json.loads((out / "final_eval.json").read_text()) == FINAL
    assert (out / "train.csv").exists() and (out / "evals.csv").exists()


def test_source_for_picks_by_platform(tmp_path):
    scratch, kaggle = FakeScratch(vast_files()), FakeKaggle(kernel_files())
    source_for(VAST, kaggle, scratch)(tmp_path / "a", "log")
    source_for(DONE, kaggle, scratch)(tmp_path / "b", "log")
    assert scratch.calls == [("v1-run", "log")]
    assert kaggle.calls == [("deluge-m1-a0-cfc-s1-a", "log")]


def test_vast_record_export_json_names_vast_source(tmp_path):
    out = export_checkpoint(VAST, None, lambda *a: None, tmp_path, "heylain/deluge-runs",
                            None, "o", scratch=FakeScratch(vast_files()))
    marker = json.loads((out / "export.json").read_text())
    assert marker["source"] == "vast:4242" and "source_kernel" not in marker
    assert marker["path"] == "v1-run/step-000001907.pt"


def test_kaggle_records_unchanged(tmp_path):
    out = export_checkpoint(DONE, FakeKaggle(kernel_files()), lambda *a: None, tmp_path,
                            "heylain/deluge-runs", None, "heylaine")
    marker = json.loads((out / "export.json").read_text())
    assert marker["source_kernel"] == "heylaine/deluge-m1-a0-cfc-s1-a"
    assert "source" not in marker


def test_platform_json_written_before_marker(tmp_path, monkeypatch):
    import shutil

    seen, real = [], shutil.move

    def move(src, dst):
        if Path(dst).name == "final_eval.json":
            seen.append(sorted(p.name for p in Path(dst).parent.iterdir()))
        return real(src, dst)

    monkeypatch.setattr(shutil, "move", move)
    export_results(VAST, FakeKaggle({}), tmp_path, FakeScratch(vast_files()))
    assert "platform.json" in seen[0]


def test_platform_json_has_every_sessions_env(tmp_path):
    envs = [{"torch": "2.9", "gpu": "a"}, {"torch": "2.9", "gpu": "b"}]
    out = export_results(VAST, None, tmp_path, FakeScratch(vast_files(*envs)))
    platform = json.loads((out / "platform.json").read_text())
    assert platform["env"] == envs
    assert platform["gpu"] == "RTX 5070 Ti" and platform["image"] == VAST["image"]
    assert platform["history"] == VAST["history"]


def test_a_kaggle_platform_json_has_only_env(tmp_path):
    out = export_results(DONE, FakeKaggle(kernel_files()), tmp_path)
    assert json.loads((out / "platform.json").read_text()) == {"env": [None]}


def test_the_export_run_does_not_delete_scratch(tmp_path):
    scratch = FakeScratch(vast_files())
    export_checkpoint(VAST, None, lambda *a: None, tmp_path, "r/r", None, "o", scratch=scratch)
    assert scratch.deleted == [] and (tmp_path / "v1-run" / "export.json").exists()


def checkpoint_step(tmp_path, records, scratch, kaggle=None, now=NOW):
    return run_step("checkpoint", state(*records), kaggle or FakeKaggle(kernel_files()),
                    tmp_path, now, upload=lambda *a: None, hf_repo="r/r", owner="o",
                    scratch=scratch, show=lambda commit, path: "runs: []")


def mark(tmp_path, name, *markers):
    (tmp_path / name).mkdir(parents=True, exist_ok=True)
    for marker in markers:
        (tmp_path / name / marker).write_text("{}")


def test_scratch_deleted_only_after_checkpoint_export_succeeds(tmp_path):
    scratch = FakeScratch(vast_files())
    mark(tmp_path, "v1-run", "final_eval.json")
    # The step that exports it leaves the folder alone ...
    assert checkpoint_step(tmp_path, [VAST], scratch) == 0
    assert (tmp_path / "v1-run" / "export.json").exists() and scratch.deleted == []
    # ... a failed export (no marker) never deletes ...
    (tmp_path / "v1-run" / "export.json").unlink()
    broken = FakeScratch({})
    checkpoint_step(tmp_path, [VAST], broken)
    assert broken.deleted == []
    # ... and a later step, export.json now in the checkout, does.
    (tmp_path / "v1-run" / "export.json").write_text("{}")
    assert checkpoint_step(tmp_path, [VAST], scratch) == 0
    assert scratch.deleted == ["v1-run"]


def test_the_sweep_only_deletes_folders_scratch_still_holds(tmp_path):
    scratch = FakeScratch(vast_files(), held=set())
    mark(tmp_path, "v1-run", "final_eval.json", "export.json")
    checkpoint_step(tmp_path, [VAST], scratch)
    assert scratch.deleted == [] and scratch.listings == 1


def test_a_record_without_export_json_or_a_kaggle_one_is_never_swept(tmp_path):
    scratch = FakeScratch(vast_files(), held={"v1-run", DONE["name"]})
    mark(tmp_path, "v1-run", "final_eval.json")
    mark(tmp_path, DONE["name"], "final_eval.json", "export.json")
    checkpoint_step(tmp_path, [VAST, DONE], scratch)
    assert scratch.deleted == []


def test_a_results_step_does_not_sweep(tmp_path):
    scratch = FakeScratch(vast_files())
    mark(tmp_path, "v1-run", "final_eval.json", "export.json")
    run_step("results", state(VAST), FakeKaggle({}), tmp_path, NOW, scratch=scratch)
    assert scratch.deleted == []


def test_a_sweep_failure_does_not_block_a_kaggle_export_and_is_quiet_until_overdue(
        tmp_path, capsys):
    class Down(FakeScratch):
        def run_names(self):
            raise RuntimeError("HF is down")

    mark(tmp_path, "v1-run", "final_eval.json", "export.json")
    kaggle = FakeKaggle(kernel_files())
    assert checkpoint_step(tmp_path, [VAST, DONE], Down({}), kaggle) == 0
    assert (tmp_path / DONE["name"] / "export.json").exists()
    assert "sweep" in capsys.readouterr().err
    late = {**VAST, "finished": (NOW - GRACE - timedelta(minutes=1)).isoformat()}
    assert checkpoint_step(tmp_path, [late], Down({})) == 1


def test_a_failed_delete_is_reported_and_the_rest_are_swept(tmp_path):
    class Stuck(FakeScratch):
        def delete_run(self, name):
            if name == "v1-run":
                raise RuntimeError("bucket is down")
            super().delete_run(name)

    other = {**VAST, "name": "v2-run"}
    scratch = Stuck(vast_files(), held={"v1-run", "v2-run"})
    for name in ("v1-run", "v2-run"):
        mark(tmp_path, name, "final_eval.json", "export.json")
    late = {**VAST, "finished": (NOW - GRACE - timedelta(minutes=1)).isoformat()}
    assert checkpoint_step(tmp_path, [late, other], scratch) == 1
    assert scratch.deleted == ["v2-run"]


def test_no_scratch_with_an_exported_vast_record_fails_only_vast_work(tmp_path):
    mark(tmp_path, "v1-run", "final_eval.json", "export.json")
    late = {**VAST, "finished": (NOW - GRACE - timedelta(minutes=1)).isoformat()}
    kaggle = FakeKaggle(kernel_files())
    assert checkpoint_step(tmp_path, [DONE], None, kaggle) == 0       # Kaggle only
    assert checkpoint_step(tmp_path, [late, {**DONE, "name": "k2"}], None,
                           FakeKaggle(kernel_files())) == 1
    assert (tmp_path / "k2" / "export.json").exists()


def test_vast_checkpoint_waits_for_the_results_marker(tmp_path):
    assert due(state(VAST), "checkpoint", tmp_path) == []
    assert due(state(VAST), "results", tmp_path) == [VAST]
    (tmp_path / "v1-run").mkdir()
    (tmp_path / "v1-run" / "final_eval.json").write_text("{}")
    assert due(state(VAST), "checkpoint", tmp_path) == [VAST]
    assert due(state(VAST), "results", tmp_path) == []


def test_a_vast_record_needs_no_side_and_a_kaggle_one_still_does(tmp_path):
    assert due(state(VAST, {**DONE, "side": None}), "results", tmp_path) == [VAST]
    assert due(state({**VAST, "export": False}), "results", tmp_path) == []


def test_due_reads_both_state_files(tmp_path):
    chain, vast = tmp_path / "chain.json", tmp_path / "vast.json"
    chain.write_text(json.dumps(state(DONE)))
    vast.write_text(json.dumps(state(VAST)))
    assert [r["name"] for r in due(read_done(chain, vast), "results", tmp_path / "r")] == [
        "m1-a0-cfc-s1", "v1-run"]
    assert read_done(chain, tmp_path / "missing.json") == state(DONE)


def test_vast_run_json_takes_the_vast_queue_at_the_pinned_commit(tmp_path):
    shown, uploads = [], []
    vast_queue = tmp_path / "vast-runs.yaml"
    vast_queue.write_text("runs:\n  - name: v1-run\n    model: edited.yaml\n")

    def show(commit, path):
        shown.append((commit, path))
        return "runs:\n  - name: v1-run\n    model: as-it-ran.yaml\n"

    def upload(folder, repo, name):
        uploads.append(json.loads((folder / "run.json").read_text()))

    assert run_step("checkpoint", state({**VAST}), FakeKaggle({}), tmp_path / "r", NOW,
                    upload=upload, hf_repo="r/r", owner="o", show=show,
                    scratch=FakeScratch(vast_files()), vast_queue=vast_queue) == 0
    # not due yet: no results marker, so nothing was shown or uploaded
    assert shown == [] and uploads == []
    (tmp_path / "r" / "v1-run").mkdir(parents=True)
    (tmp_path / "r" / "v1-run" / "final_eval.json").write_text("{}")
    assert run_step("checkpoint", state({**VAST}), FakeKaggle({}), tmp_path / "r", NOW,
                    upload=upload, hf_repo="r/r", owner="o", show=show,
                    scratch=FakeScratch(vast_files()), vast_queue=vast_queue) == 0
    assert shown == [("def456", "configs/vast/runs.yaml")]
    assert uploads[0]["run"] == {"name": "v1-run", "model": "as-it-ran.yaml"}


def test_main_builds_the_scratch_only_for_a_due_vast_record(tmp_path, monkeypatch):
    from deluge.chain import export

    built, kaggle = [], FakeKaggle(kernel_files())
    monkeypatch.setenv("KAGGLE_USERNAME", "o")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(export, "KaggleCLI", lambda owner: kaggle)
    monkeypatch.setattr(export, "make_scratch", lambda config: built.append(config))
    (tmp_path / "chain.json").write_text(json.dumps(state(DONE)))
    (tmp_path / "vast.json").write_text(json.dumps(state(VAST)))
    (tmp_path / "export.yaml").write_text("hf_repo: r/r\n")
    base = ["--state", str(tmp_path / "chain.json"), "--config", str(tmp_path / "export.yaml"),
            "--vast-state", str(tmp_path / "vast.json"),
            "--local-state", str(tmp_path / "no-local.json"), "--root", str(tmp_path / "r")]
    (tmp_path / "r" / "v1-run").mkdir(parents=True)
    (tmp_path / "r" / "v1-run" / "final_eval.json").write_text("{}")
    # The vast record's results are done, its checkpoint is due: scratch is built.
    export.main(["--step", "checkpoint", *base])
    assert len(built) == 1
    built.clear()
    (tmp_path / "r" / "v1-run" / "export.json").write_text("{}")
    export.main(["--step", "results", "--state", str(tmp_path / "chain.json"),
                 "--config", str(tmp_path / "export.yaml"), "--root", str(tmp_path / "r"),
                 "--vast-state", str(tmp_path / "none.json"),
                 "--local-state", str(tmp_path / "no-local.json")])
    assert built == []


def test_main_without_hf_token_still_exports_kaggle_records(tmp_path, monkeypatch, capsys):
    from deluge.chain import export

    kaggle = FakeKaggle(kernel_files())
    monkeypatch.setenv("KAGGLE_USERNAME", "o")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(export, "KaggleCLI", lambda owner: kaggle)
    (tmp_path / "chain.json").write_text(json.dumps(state(DONE)))
    recent = {**VAST, "finished": datetime.now(timezone.utc).isoformat()}
    (tmp_path / "vast.json").write_text(json.dumps(state(recent)))
    (tmp_path / "export.yaml").write_text("hf_repo: r/r\n")
    (tmp_path / "vast.yaml").write_text("scratch_bucket: b/b\n")
    code = export.main(["--step", "results", "--state", str(tmp_path / "chain.json"),
                        "--vast-state", str(tmp_path / "vast.json"),
                        "--local-state", str(tmp_path / "no-local.json"),
                        "--config", str(tmp_path / "export.yaml"),
                        "--vast-config", str(tmp_path / "vast.yaml"),
                        "--root", str(tmp_path / "r")])
    assert code == 0 and (tmp_path / "r" / DONE["name"] / "final_eval.json").exists()
    assert "HF_TOKEN" in capsys.readouterr().err


def test_make_scratch_names_a_missing_hf_token_before_importing_the_hub(tmp_path,
                                                                        monkeypatch):
    # A missing token is the more useful message, also where huggingface_hub is
    # not installed (sys.modules None makes the import fail, as it would there).
    import sys

    from deluge.chain import export

    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    (tmp_path / "vast.yaml").write_text("scratch_bucket: b/b\n")
    with pytest.raises(export.ExportError, match="HF_TOKEN is not set"):
        export.make_scratch(tmp_path / "vast.yaml")


def test_main_builds_the_scratch_for_an_exported_vast_record_awaiting_the_sweep(
        tmp_path, monkeypatch):
    from deluge.chain import export

    built = []
    monkeypatch.setenv("KAGGLE_USERNAME", "o")
    monkeypatch.setattr(export, "KaggleCLI", lambda owner: FakeKaggle({}))
    monkeypatch.setattr(export, "make_scratch", lambda config: built.append(config))
    (tmp_path / "chain.json").write_text(json.dumps(state()))
    (tmp_path / "vast.json").write_text(json.dumps(state(VAST)))
    (tmp_path / "export.yaml").write_text("hf_repo: r/r\n")
    mark(tmp_path / "r", "v1-run", "final_eval.json", "export.json")
    export.main(["--step", "checkpoint", "--state", str(tmp_path / "chain.json"),
                 "--vast-state", str(tmp_path / "vast.json"),
                 "--local-state", str(tmp_path / "no-local.json"),
                 "--config", str(tmp_path / "export.yaml"), "--root", str(tmp_path / "r")])
    assert len(built) == 1


# ---- a third source: the owner's own GPU ---------------------------------------- #

LOCAL = {"name": "l1-run", "run_id": "l1-run@t", "commit": "fed789", "sessions": 2,
         "finished": (NOW - timedelta(hours=1)).isoformat(timespec="seconds"),
         "export": True, "platform": "local", "gpu": "RTX 5070 Ti",
         "history": [{"session": 1, "start": "2026-12-05T01:00:00Z",
                      "end": "2026-12-05T05:00:00Z", "exit_code": 0}]}


def test_local_record_results_come_from_scratch(tmp_path):
    scratch, kaggle = FakeScratch(vast_files(), held={"l1-run"}), FakeKaggle({})
    out = export_results(LOCAL, kaggle, tmp_path, scratch)
    assert scratch.calls == [("l1-run", RESULTS_FILES)] and kaggle.calls == []
    assert json.loads((out / "final_eval.json").read_text()) == FINAL
    assert due(state(LOCAL), "results", tmp_path / "none") == [LOCAL]   # no side needed


def test_local_record_checkpoint_waits_for_its_results_marker(tmp_path):
    assert due(state(LOCAL), "checkpoint", tmp_path) == []
    mark(tmp_path, "l1-run", "final_eval.json")
    assert due(state(LOCAL), "checkpoint", tmp_path) == [LOCAL]


def test_local_export_json_names_the_local_source(tmp_path):
    out = export_checkpoint(LOCAL, None, lambda *a: None, tmp_path, "heylain/deluge-runs",
                            None, "o", scratch=FakeScratch(vast_files()))
    marker = json.loads((out / "export.json").read_text())
    assert marker["source"] == "local" and "source_kernel" not in marker
    assert marker["path"] == "l1-run/step-000001907.pt"


def test_local_platform_json_has_gpu_and_history(tmp_path):
    out = export_results(LOCAL, None, tmp_path, FakeScratch(vast_files()))
    platform = json.loads((out / "platform.json").read_text())
    assert platform["gpu"] == "RTX 5070 Ti" and platform["history"] == LOCAL["history"]
    assert "image" not in platform and platform["env"] == [{"torch": "2.9"}]


def test_local_run_json_takes_the_local_queue_at_the_pinned_commit(tmp_path):
    shown, uploads = [], []
    local_queue = tmp_path / "local-runs.yaml"
    local_queue.write_text("runs:\n  - name: l1-run\n    model: edited.yaml\n")

    def show(commit, path):
        shown.append((commit, path))
        return "runs:\n  - name: l1-run\n    model: as-it-ran.yaml\n"

    mark(tmp_path / "r", "l1-run", "final_eval.json")
    assert run_step("checkpoint", state(LOCAL), FakeKaggle({}), tmp_path / "r", NOW,
                    upload=lambda folder, repo, name: uploads.append(
                        json.loads((folder / "run.json").read_text())),
                    hf_repo="r/r", owner="o", show=show,
                    scratch=FakeScratch(vast_files()), local_queue=local_queue) == 0
    assert shown == [("fed789", "configs/local/runs.yaml")]
    assert uploads[0]["run"] == {"name": "l1-run", "model": "as-it-ran.yaml"}


def test_the_sweep_deletes_a_local_folder_once_exported(tmp_path):
    scratch = FakeScratch(vast_files(), held={"l1-run"})
    mark(tmp_path, "l1-run", "final_eval.json", "export.json")
    assert checkpoint_step(tmp_path, [LOCAL], scratch) == 0
    assert scratch.deleted == ["l1-run"]


def test_a_failed_local_record_is_not_exported(tmp_path):
    failed = {**LOCAL, "failed": True, "export": False}
    assert due(state(failed), "results", tmp_path) == []
    mark(tmp_path, "l1-run", "final_eval.json")
    assert due(state(failed), "checkpoint", tmp_path) == []


def test_main_reads_all_three_state_files(tmp_path, monkeypatch):
    from deluge.chain import export

    built = []
    monkeypatch.setenv("KAGGLE_USERNAME", "o")
    monkeypatch.setattr(export, "KaggleCLI", lambda owner: FakeKaggle({}))
    monkeypatch.setattr(export, "make_scratch",
                        lambda config: built.append(config) or FakeScratch(vast_files(),
                                                                         held={"l1-run"}))
    (tmp_path / "chain.json").write_text(json.dumps(state()))
    (tmp_path / "vast.json").write_text(json.dumps(state()))
    local = tmp_path / "local.json"
    local.write_text(json.dumps({"pending": [{"name": "p1"}], "done": [LOCAL]}))
    (tmp_path / "export.yaml").write_text("hf_repo: r/r\n")
    args = ["--step", "results", "--state", str(tmp_path / "chain.json"),
            "--vast-state", str(tmp_path / "vast.json"), "--local-state", str(local),
            "--config", str(tmp_path / "export.yaml"), "--root", str(tmp_path / "r")]
    assert export.main(args) == 0 and len(built) == 1        # the local record needs scratch
    assert (tmp_path / "r" / "l1-run" / "final_eval.json").exists()
    done = export.read_done(tmp_path / "chain.json", tmp_path / "vast.json", local)
    assert done == state(LOCAL)                              # pending is ignored
