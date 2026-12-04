"""Alert check for the local runner's public state file.

Run by .github/workflows/local-watch.yml: a failed run is what emails the owner.
On a push it fails when the state carries an alert the commit before the push did
not; on the 6-hourly schedule it fails when a `running` state has gone quiet for
SILENCE (the runner refreshes it at least every 6 h, waits included).
"""

import argparse
import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

from . import STATE

State = Dict[str, Any]
SILENCE = timedelta(hours=13)       # two 6 h heartbeats missed, and an hour's slack


def new_alert(previous: Optional[State], current: State) -> Optional[str]:
    """The current alert's message when it is set and differs from the previous one.

    The whole {"message", "time"} object is compared, so the same message raised
    again later (a new time) fires again.
    """
    alert = current.get("alert")
    if not alert or alert == (previous or {}).get("alert"):
        return None
    return alert["message"]


def silent(state: State, now: datetime, limit: timedelta = SILENCE) -> bool:
    """A `running` state not updated for longer than `limit` (or never)."""
    if state.get("status") != "running":
        return False
    try:
        updated = datetime.fromisoformat(state["updated"])
    except (KeyError, TypeError, ValueError):
        return True
    if updated.tzinfo is None:
        updated = updated.replace(tzinfo=timezone.utc)
    return now - updated > limit


def state_at(sha: Optional[str]) -> Optional[State]:
    """The state file as committed at `sha`; None for no/zero sha or no file."""
    if not sha or set(sha) == {"0"}:
        return None
    shown = subprocess.run(["git", "show", f"{sha}:{STATE.as_posix()}"],
                           capture_output=True, text=True)
    if shown.returncode != 0:
        return None
    try:
        return json.loads(shown.stdout)
    except ValueError:
        return None


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="deluge.local.watch")
    parser.add_argument("--event", choices=["push", "schedule"], required=True)
    parser.add_argument("--before", default="")
    args = parser.parse_args(argv)
    if not STATE.exists():
        print("no local state file yet; nothing to watch")
        return 0
    current = json.loads(STATE.read_text())
    if args.event == "push":
        message = new_alert(state_at(args.before), current)
        if message:
            print(f"::error::{message}")
            return 1
        print("checked the pushed state: no new alert")
        return 0
    if silent(current, datetime.now(timezone.utc)):
        print(f"::error::local runner silent: running, last update {current.get('updated')}")
        return 1
    print(f"checked for silence: status {current.get('status')}, updated {current.get('updated')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
