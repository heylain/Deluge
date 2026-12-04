"""local-watch: alert emails and the silence check."""

import json
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

from deluge.local.watch import main, new_alert, silent

WORKFLOW = Path(__file__).resolve().parents[1] / ".github/workflows/local-watch.yml"
NOW = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)


def alert(message, time="2026-12-04T01:00:00+00:00"):
    return {"message": message, "time": time}


def test_a_new_alert_fires_once():
    a, b = {"alert": alert("x")}, {"alert": alert("y")}
    assert new_alert(a, dict(a)) is None
    assert new_alert(a, b) == "y"
    assert new_alert(a, {"alert": None}) is None
    assert new_alert(None, a) == "x"
    assert new_alert({}, a) == "x"
    # the same message raised again later carries a new time and emails again
    assert new_alert(a, {"alert": alert("x", "2026-12-04T05:00:00+00:00")}) == "x"


def test_silence_only_while_running():
    def state(status, hours):
        return {"status": status, "updated": (NOW - timedelta(hours=hours)).isoformat()}

    assert not silent(state("stopped", 72), NOW)
    assert not silent(state("idle", 72), NOW)
    assert silent(state("running", 14), NOW)          # heartbeats every 6 h: 13 h is two missed
    assert not silent(state("running", 12), NOW)
    assert silent({"status": "running"}, NOW)


def test_workflow_triggers_and_permissions():
    text = WORKFLOW.read_text()
    workflow = yaml.safe_load(text)
    triggers = workflow.get("on", workflow.get(True))
    assert set(triggers) == {"push", "schedule", "workflow_dispatch"}
    assert triggers["push"] == {"branches": ["master"], "paths": [".github/local/state.json"]}
    assert triggers["schedule"] == [{"cron": "41 3,9,15,21 * * *"}]     # every 6 h
    assert workflow["permissions"] == {"contents": "read"}
    assert "secrets." not in text
    steps = workflow["jobs"]["watch"]["steps"]
    assert steps[0]["with"]["fetch-depth"] == 0
    assert "--before" in "".join(s.get("run", "") for s in steps)


def git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True,
                          text=True).stdout.strip()


def commit(repo, state):
    path = repo / ".github/local/state.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state))
    git(repo, "add", "-A")
    git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "s")
    return git(repo, "rev-parse", "HEAD")


def repo_at(tmp_path, monkeypatch):
    git(tmp_path, "init", "-q")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def base(**kw):
    return {"status": "running", "updated": datetime.now(timezone.utc).isoformat(),
            "alert": None, **kw}


def test_the_first_push_has_no_previous_state(tmp_path, monkeypatch, capsys):
    repo = repo_at(tmp_path, monkeypatch)
    commit(repo, base(alert=alert("boom")))
    zeros = "0" * 40
    assert main(["--event", "push", "--before", zeros]) == 1
    assert "::error::boom" in capsys.readouterr().out
    assert main(["--event", "push", "--before", ""]) == 1
    assert main(["--event", "push"]) == 1


def test_push_compares_with_the_commit_before(tmp_path, monkeypatch, capsys):
    repo = repo_at(tmp_path, monkeypatch)
    first = commit(repo, base())
    second = commit(repo, base(alert=alert("boom")))
    assert main(["--event", "push", "--before", first]) == 1
    third = commit(repo, base(alert=alert("boom")))
    assert main(["--event", "push", "--before", second]) == 0
    # comparing HEAD with itself raises nothing
    assert main(["--event", "push", "--before", git(repo, "rev-parse", "HEAD")]) == 0
    assert third


def test_a_backlog_push_keeps_the_alert(tmp_path, monkeypatch):
    repo = repo_at(tmp_path, monkeypatch)
    before = commit(repo, base())
    commit(repo, base(alert=alert("boom")))
    commit(repo, base(alert=alert("boom")))   # heartbeat
    assert main(["--event", "push", "--before", before]) == 1


def test_before_with_no_file_is_no_previous(tmp_path, monkeypatch):
    repo = repo_at(tmp_path, monkeypatch)
    (repo / "x").write_text("x")
    git(repo, "add", "x")
    git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "x")
    before = git(repo, "rev-parse", "HEAD")
    commit(repo, base(alert=alert("boom")))
    assert main(["--event", "push", "--before", before]) == 1


def test_schedule_fails_only_on_silence(tmp_path, monkeypatch, capsys):
    repo_at(tmp_path, monkeypatch)
    assert main(["--event", "schedule"]) == 0   # no state file yet
    old = (datetime.now(timezone.utc) - timedelta(hours=30)).isoformat()
    commit(tmp_path, base(updated=old, alert=alert("old")))
    assert main(["--event", "schedule"]) == 1
    assert "::error::" in capsys.readouterr().out
    commit(tmp_path, base(status="stopped", updated=old))
    assert main(["--event", "schedule"]) == 0
    commit(tmp_path, base())
    assert main(["--event", "schedule"]) == 0
