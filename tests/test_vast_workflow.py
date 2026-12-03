"""The vast workflow's safety properties, read from the YAML itself."""

import re
from pathlib import Path

import yaml

WORKFLOW = Path(__file__).resolve().parents[1] / ".github/workflows/vast.yml"
SECRETS = {"VAST_API_KEY", "HF_TOKEN", "HF_HOST_TOKEN", "HF_DATA_TOKEN"}


def load():
    workflow = yaml.safe_load(WORKFLOW.read_text())
    # PyYAML reads the bare key `on` as boolean True.
    return workflow, workflow.get("on", workflow.get(True))


def steps():
    return load()[0]["jobs"]["tick"]["steps"]


def step(name):
    return next(s for s in steps() if s.get("name") == name or s.get("id") == name)


def scalars(node, path=()):
    """Every (path, value) of the YAML's strings, keyed by mapping key or list index."""
    if isinstance(node, dict):
        for key, value in node.items():
            yield from scalars(value, path + (key,))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from scalars(value, path + (index,))
    elif isinstance(node, str):
        yield path, node


def test_triggers_schedule_and_dispatch_only():
    _, triggers = load()
    assert set(triggers) == {"schedule", "workflow_dispatch"}   # no fork reaches the keys
    assert triggers["schedule"] == [{"cron": "7,37 * * * *"}]
    command = triggers["workflow_dispatch"]["inputs"]["command"]
    assert command["options"] == ["tick", "resume", "halt"] and command["default"] == "tick"


def test_never_overlaps():
    workflow, _ = load()
    assert workflow["concurrency"] == {"group": "vast", "cancel-in-progress": False}


def test_commits_only_vast_state():
    workflow, _ = load()
    assert workflow["permissions"] == {"contents": "write"}
    commit = step("Commit state")
    assert re.findall(r"git add .*", commit["run"]) == ["git add .github/vast/state.json"]
    assert all("git add" not in s.get("run", "") for s in steps()
               if s.get("name") != "Commit state")
    # The chain's retry: a human push can land between checkout and here.
    assert "git pull --rebase" in commit["run"] and "for attempt in" in commit["run"]
    assert "exit 1" in commit["run"]
    assert commit["if"] == "always()"       # a halt is recorded before it emails


def test_acts_on_latest_master():
    workflow, _ = load()
    job = workflow["jobs"]["tick"]
    assert job["if"] == "github.ref == 'refs/heads/master'"
    checkout = job["steps"][0]
    assert checkout["uses"].startswith("actions/checkout@")
    assert checkout["with"]["ref"] == "master" and checkout["with"]["fetch-depth"] == 0
    tick = step("tick")
    assert "python -m deluge.vast.tick" in tick["run"]
    assert '--commit "$(git rev-parse HEAD)"' in tick["run"]    # the full sha the bootstrap needs


def test_secrets_are_only_vast_and_hf():
    text = WORKFLOW.read_text()
    assert set(re.findall(r"secrets\.(\w+)", text)) == SECRETS
    assert "KAGGLE_KEY" not in text and "KAGGLE" not in text
    # Only the tick step sees them, as env values.
    for s in steps():
        env = s.get("env") or {}
        held = {name for name, value in env.items() if "secrets." in str(value)}
        assert held == (SECRETS if s.get("id") == "tick" else set())


def test_vast_key_only_in_env():
    workflow, _ = load()
    places = [path for path, value in scalars(workflow) if "VAST_API_KEY" in value]
    assert len(places) == 1, places
    assert places[0][:3] == ("jobs", "tick", "steps")
    assert places[0][4:] == ("env", "VAST_API_KEY")
    assert step("tick")["env"]["VAST_API_KEY"] == "${{ secrets.VAST_API_KEY }}"
    assert all("VAST_API_KEY" not in s.get("run", "") for s in steps())


def test_installs_the_pinned_clis():
    install = next(s for s in steps() if "pip install" in s.get("run", ""))
    assert install["run"].strip() == (
        'pip install -e . "vastai==1.12.0" "huggingface_hub==1.33.0"')


def test_fails_the_job_on_a_nonzero_tick():
    fail = steps()[-1]
    assert fail["if"] == "steps.tick.outputs.code != '0'" and fail["run"].strip() == "exit 1"
    assert 'echo "code=$?" >> "$GITHUB_OUTPUT"' in step("tick")["run"]
