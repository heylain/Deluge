"""The systemd units and setup.sh under ops/local/ (text checks, nothing is run)."""

import re
import subprocess
from pathlib import Path

OPS = Path(__file__).resolve().parent.parent / "ops" / "local"
RUNBOOK = Path(__file__).resolve().parent.parent / "docs" / "local.md"


def _section(text, name):
    match = re.search(rf"^\[{name}\]\n(.*?)(?=^\[|\Z)", text, re.S | re.M)
    assert match, name
    return match.group(1)


def _keys(text, name):
    return [line.strip() for line in _section(text, name).splitlines() if "=" in line]


def test_runner_unit():
    text = (OPS / "deluge-local.service").read_text()
    service = _keys(text, "Service")
    for line in ("TimeoutStopSec=300", "Restart=on-failure", "RestartSec=60",
                 "RestartSteps=5", "RestartMaxDelaySec=1h",
                 "KillMode=mixed", "Environment=HF_HUB_DISABLE_XET=1",
                 "WorkingDirectory=%h/.local/share/deluge-local/clone"):
        assert line in service
    assert ("ExecStart=%h/.local/share/deluge-local/venv/bin/python "
            "-m deluge.local run") in service
    assert "After=network-online.target" in _keys(text, "Unit")
    assert "WantedBy=default.target" in _keys(text, "Install")


def test_remote_unit():
    text = (OPS / "claude-remote.service").read_text()
    service = _keys(text, "Service")
    exec_start = [k for k in service if k.startswith("ExecStart=")][0]
    assert "remote-control" in exec_start
    assert "--permission-mode default" in exec_start
    assert "bypassPermissions" not in text
    assert exec_start.startswith("ExecStart=%h/.local/bin/claude ")
    path = [k for k in service if k.startswith("Environment=PATH=")][0]
    assert path.startswith("Environment=PATH=%h/.local/bin")
    for line in ("Restart=always", "RestartSec=30", "WorkingDirectory=%h/dev/Deluge"):
        assert line in service
    assert "WantedBy=default.target" in _keys(text, "Install")


def test_setup_script():
    script = OPS / "setup.sh"
    assert subprocess.run(["bash", "-n", str(script)]).returncode == 0
    text = script.read_text()
    assert "set -euo pipefail" in text
    assert "systemctl --user enable" not in text
    assert not re.search(r"systemctl\s+(--user\s+)?(enable|start|restart)", text)
    assert not re.search(r"systemctl[^\n]*\b(enable|start)\b", text)
    assert "ln -s" not in text
    assert "install -m 644" in text
    assert "systemctl --user daemon-reload" in text
    assert "https://download.pytorch.org/whl/cu130" in text
    for pin in ("torch==2.14.0+cu130", "triton==3.8.0", "numpy==2.5.4",
                "pyyaml==6.0.3", "huggingface_hub==1.33.0", "hf-xet==1.8.0"):
        assert pin in text


def test_runbook_exists():
    text = RUNBOOK.read_text()
    for needle in ("33.88", "systemctl --user start deluge-local",
                   "enable --now deluge-local", "Restore on AC power loss",
                   "deluge.local status", "state.json", "journalctl --user -u deluge-local -f",
                   "## Rehearsal", "Run 2026-12-09"):
        assert needle in text


def test_runbook_covers_the_final_review_fixes():
    text = " ".join(RUNBOOK.read_text().split())        # wrapping does not matter
    for needle in (
            "log in to Claude Code once",                                   # F14
            "git -C ~/.local/share/deluge-local/clone worktree remove --force "
            "~/.local/share/deluge-local/worktrees/<name>",
            "worktree prune",
            "check `status` from the phone every couple of days",
            "do not push untested changes to `deluge/local/`",
            "only while the runner is stopped",                              # F4
            "picked up at the next start",
            "runs/<new>/",                                                  # F5 revive
            "hf-xet 1.8.0",                                                  # F7
            "Hand-off upload",
            "120 s",                                                         # F8
            "every 6 h", "13 h",                                             # F9
            "No training progress for 30 min",                               # F1
            "State file unreadable",                                         # F3
            "the runner died mid-session"):                                  # F12
        assert needle in text, needle
    assert "Silent for 24 h" not in text and "allow up to 5 minutes" not in text
