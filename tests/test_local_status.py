"""`python -m deluge.local status`: a read-only summary (render + the command)."""

import json
import os
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

from deluge.local import __main__ as cli
from deluge.local import status as status_mod
from deluge.local.step import initial_state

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


def live_state():
    state = initial_state()
    state["status"] = "running"
    state["updated"] = iso(12)
    state["run"] = {"name": "a0", "sessions": 2, "tokens_seen": 0, "history": [],
                    "entry": {"name": "a0", "train": "configs/train/a0.yaml"}}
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
    queue = [{"name": "a0"}, {"name": "a1"}, {"name": "a2"}]
    state = live_state()
    state["pending"] = ["old-run"]
    text = status_mod.render(state, queue, log, NOW, total_steps=381, batch_tokens=GBT)
    assert "status: running (updated 12 min ago)" in text
    assert "a0, session 2" in text
    assert "step 100 of 381" in text
    assert "40,000 tok/s" in text
    eta = (381 - 100) * GBT / 40000                       # 1841 s, about 31 min
    assert f"ETA {round(eta / 60)} min" in text
    assert "queue: a1, a2" in text
    assert "pending hand-offs: old-run" in text


def test_render_idle_with_an_alert_and_done_records():
    state = initial_state()
    state["updated"] = iso(180)
    state["alert"] = {"message": "free disk under 20 GB", "time": iso(120)}
    state["done"] = [
        {"name": f"r{i}", "finished": iso(1000 - i), "export": True} for i in range(4)
    ] + [{"name": "bad", "finished": iso(30), "failed": True, "export": False}]
    text = status_mod.render(state, [], None, NOW)
    assert "status: idle (updated 3 h ago)" in text
    assert "run: none" in text and "queue: empty" in text
    assert "ALERT (2 h ago): free disk under 20 GB" in text
    assert "r0" not in text and "r1" not in text
    assert "r2: exported" in text and "r3: exported" in text
    assert "bad: failed" in text


def snapshot(root):
    return {str(p): p.stat().st_mtime_ns for p in Path(root).rglob("*")}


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
