"""`python -m deluge.local status`: a read-only summary (render + the command)."""

import json
import os
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

from deluge.local import __main__ as cli
from deluge.local import status as status_mod
from deluge.local import step
from deluge.local.step import Session, initial_state

ROOT = Path(__file__).resolve().parent.parent
NOW = datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)
GBT = 262144


def iso(minutes_ago):
    return (NOW - timedelta(minutes=minutes_ago)).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_log(path, steps, rate):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [{"event": "step", "step": s, "tokens_seen": s * GBT, "tokens_per_second": rate}
            for s in range(1, steps + 1)]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def entry(name, train="configs/train/a0.yaml"):
    return {"name": name, "model": "configs/m.yaml", "train": train,
            "model_impl": "deluge.model:build", "data": "o/r:train.bin",
            "gpu": "RTX 5070 Ti", "micro_batch": 2, "export": True}


def ago(minutes):
    return NOW - timedelta(minutes=minutes)


def finish(state, name, minutes_ago, handed_off=True):
    """A run trained in one session and finished `minutes_ago`, in the runner's shapes."""
    began = ago(minutes_ago + 60)
    state = step.begin_session(step.start(state, entry(name), "c" * 40, began), began)
    state, outcome = step.after_session(state, Session(0, 10, False, began), ago(minutes_ago))
    assert outcome == "handoff"
    return step.handed_off(state, name, ago(minutes_ago)) if handed_off else state


def live_state(state=None):
    """a0 live in its second session (the first was stopped), on top of `state`."""
    state = step.begin_session(step.start(state or initial_state(), entry("a0"), "c" * 40,
                                          ago(300)), ago(300))
    state, _ = step.after_session(state, Session(2, 0, True, ago(300)), ago(200))
    state = step.begin_session(state, ago(100))
    state = step.set_status(state, "running", ago(12))
    return state


def make_home(tmp_path, state=None, queue=True):
    home = tmp_path / "home"
    clone = home / "clone"
    (clone / "configs/train").mkdir(parents=True)
    shutil.copy(ROOT / "configs/train/base.yaml", clone / "configs/train/base.yaml")
    (clone / "configs/train/a0.yaml").write_text(
        f"extends: base.yaml\ntotal_tokens: {381 * GBT}\nwarmup_tokens: 1000000\n")
    (clone / ".github/local").mkdir(parents=True)
    if state is not None:
        (clone / ".github/local/state.json").write_text(json.dumps(state))
    (clone / "configs/local").mkdir(parents=True)
    (clone / "configs/local/runs.yaml").write_text(
        "runs: []\n" if queue else "runs: [this is: [not valid\n")
    return home


def test_render_shows_live_progress_and_eta(tmp_path):
    log = tmp_path / "log.jsonl"
    write_log(log, 100, 40000)
    queue = [entry("old-run"), entry("a0"), entry("a1"), entry("a2")]
    state = live_state(finish(initial_state(), "old-run", 125, handed_off=False))
    text = status_mod.render(state, queue, log, NOW, total_steps=381, batch_tokens=GBT)
    assert "status: running (updated 12 min ago)" in text
    assert "a0, session 2" in text
    assert "step 100 of 381" in text
    assert "40,000 tok/s" in text
    eta = (381 - 100) * GBT / 40000                       # 1841 s, about 31 min
    assert f"ETA {round(eta / 60)} min" in text
    assert "queue: a1, a2" in text
    assert "pending hand-offs:\n  old-run: finished 2 h ago" in text


def done_state():
    state = initial_state()
    for i in range(4):
        state = finish(state, f"r{i}", 1000 - i)
    began = ago(90)
    state = step.begin_session(step.start(state, entry("bad"), "c" * 40, began), began)
    state = step.refuse(state, "bad: configs/m.yaml not found at ccccccc", ago(30))
    state = step.set_alert(state, "free disk 12 GB < 20 GB; no run starts", ago(120))
    state["updated"] = iso(180)
    return state


def test_render_idle_with_an_alert_and_done_records():
    state = done_state()
    queue = [entry(n) for n in ("r0", "r1", "r2", "r3", "bad")]
    text = status_mod.render(state, queue, None, NOW, exported={"r2"})
    assert "status: idle (updated 3 h ago)" in text
    assert "run: none" in text and "queue: empty" in text
    assert "pending hand-offs: none" in text
    assert "ALERT (2 h ago): free disk 12 GB < 20 GB; no run starts" in text
    assert "r0" not in text and "r1" not in text
    assert "r2: exported" in text and "r3: handed off" in text
    assert "bad: failed" in text


def snapshot(root):
    return {str(p): p.stat().st_mtime_ns for p in Path(root).rglob("*")}


def test_status_reads_exports_from_the_clone(tmp_path, capsys):
    home = make_home(tmp_path, done_state())
    (home / "clone/docs/results/runs/r3").mkdir(parents=True)
    (home / "clone/docs/results/runs/r3/export.json").write_text("{}\n")
    (home / "clone/docs/results/runs/r2").mkdir(parents=True)     # results, no export.json yet
    assert cli.main(["status", "--home", str(home)]) == 0
    out = capsys.readouterr().out
    assert "r3: exported" in out and "r2: handed off" in out and "bad: failed" in out


def test_status_never_writes(tmp_path, capsys):
    home = make_home(tmp_path, live_state())
    write_log(home / "runs/a0/log.jsonl", 100, 40000)
    before = snapshot(tmp_path)
    assert cli.main(["status", "--home", str(home)]) == 0
    assert snapshot(tmp_path) == before
    out = capsys.readouterr().out
    assert out.splitlines()[0] == f"home: {home}"
    assert "step 100 of 381" in out
    assert str(tmp_path) not in "\n".join(out.splitlines()[1:])


def test_status_missing_state_or_broken_files(tmp_path, capsys):
    home = tmp_path / "nowhere"
    assert cli.main(["status", "--home", str(home)]) == 0
    assert "no state file" in capsys.readouterr().out
    assert not home.exists()

    home = make_home(tmp_path / "b", live_state(), queue=False)
    assert cli.main(["status", "--home", str(home)]) == 0
    out = capsys.readouterr().out
    assert "queue: unreadable" in out and "status: running" in out

    (home / "clone/.github/local/state.json").write_text("{not json")
    assert cli.main(["status", "--home", str(home)]) == 0
    assert "state file is unreadable" in capsys.readouterr().out
