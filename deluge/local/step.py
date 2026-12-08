"""The local runner's decisions, as pure functions.

No clock, no files: callers pass `now` and persist the returned state, as with
deluge/vast/step.py and deluge/chain/step.py (whose exit codes this shares).
The state is the public JSON file .github/local/state.json, so it holds only
names, commits, ISO UTC times, counts, the GPU model string and messages.

`run["tokens_seen"]` is the end of the previous session and changes only in
after_session; a heartbeat's progress goes under `run["progress"]`, so it
cannot mask a session that trained nothing.
"""

import copy
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Dict, Optional, Set, Tuple

from ..chain.step import DONE, RESUMABLE  # noqa: F401  (RESUMABLE: documented exit code)

State = Dict[str, Any]
MAX_CRASHES = 3
RESTART_WINDOW = timedelta(hours=6)
RESTART_ALERT_AT = 3


@dataclass(frozen=True)
class Session:
    exit_code: int
    tokens_seen: int
    stop_requested: bool
    started: datetime


def _iso(t: datetime) -> str:
    return t.isoformat(timespec="seconds")


def initial_state() -> State:
    return {"status": "idle", "updated": None, "run": None, "pending": [],
            "alert": None, "restarts": [], "done": [], "skipped": []}


def _next(state: State, now: datetime) -> State:
    new = copy.deepcopy(state)
    new["updated"] = _iso(now)
    return new


def _alert(state: State, message: str, now: datetime) -> None:
    state["alert"] = {"message": message, "time": _iso(now)}


def done_record(run: Dict[str, Any], now: datetime, failed: bool) -> Dict[str, Any]:
    entry = run["entry"]
    record = {
        "name": run["name"],
        "run_id": run["run_id"],
        "commit": run["commit"],
        "sessions": run["sessions"],
        "finished": _iso(now),
        "export": False if failed else bool(entry.get("export", True)),
        "platform": "local",
        "gpu": entry.get("gpu"),
        "history": copy.deepcopy(run["history"]),
    }
    if failed:
        record["failed"] = True
    return record


def pick(state: State, queue, taken: Set[str], now: datetime
         ) -> Tuple[State, Optional[Dict[str, Any]]]:
    """The first queue entry not done, pending, live or taken; alerts once per taken name."""
    new = _next(state, now)
    mine = {r["name"] for r in new["done"] + new["pending"]}
    if new["run"]:
        mine.add(new["run"]["name"])
    fresh = []
    chosen = None
    for entry in queue:
        name = entry["name"]
        if name in mine:
            continue
        if name in taken:
            # One alert per name, ever (R15): `skipped` remembers who was told.
            if name not in new["skipped"]:
                new["skipped"].append(name)
                fresh.append(f"{name}: name already used by the Kaggle chain, "
                             f"Vast or an exported run; rename it")
            continue
        chosen = entry
        break
    if fresh:
        _alert(new, "; ".join(fresh), now)
    return new, chosen


def start(state: State, entry: Dict[str, Any], commit: str, now: datetime) -> State:
    new = _next(state, now)
    name = entry["name"]
    new["run"] = {"name": name, "run_id": f"{name}@{_iso(now)}", "commit": commit,
                  "entry": copy.deepcopy(entry), "sessions": 0, "crash_streak": 0,
                  "tokens_seen": 0, "history": []}
    new["status"] = "running"
    return new


def begin_session(state: State, now: datetime) -> State:
    new = _next(state, now)
    run = new["run"]
    run["sessions"] += 1
    run["history"].append({"session": run["sessions"], "start": _iso(now),
                           "end": None, "exit_code": None})
    return new


def after_session(state: State, session: Session, now: datetime) -> Tuple[State, str]:
    new = _next(state, now)
    run = new["run"]
    previous = run["tokens_seen"]
    if run["history"]:
        run["history"][-1]["end"] = _iso(now)
        run["history"][-1]["exit_code"] = session.exit_code
    run["tokens_seen"] = session.tokens_seen

    if session.exit_code == DONE:
        new["pending"].append(done_record(run, now, failed=False))
        new["run"] = None
        new["status"] = "idle"
        return new, "handoff"
    if session.stop_requested:
        new["status"] = "stopped"
        return new, "stopped"
    return _crash(new, session.tokens_seen > previous,
                  f"last exit code {session.exit_code}", now)


def _crash(new: State, progressed: bool, last: str, now: datetime) -> Tuple[State, str]:
    """The crash rule on `new` (already a copy): progress since the last session
    resets the streak; MAX_CRASHES in a row fail the run."""
    run = new["run"]
    run["crash_streak"] = 1 if progressed else run["crash_streak"] + 1
    if run["crash_streak"] < MAX_CRASHES:
        new["status"] = "running"
        return new, "retry"
    new["done"].append(done_record(run, now, failed=True))
    new["run"] = None
    new["status"] = "idle"
    _alert(new, f"{run['name']}: gave up after {MAX_CRASHES} crashes in a row ({last})", now)
    return new, "failed"


def close_open_session(state: State, tokens_seen: int, now: datetime
                       ) -> Tuple[State, Optional[str]]:
    """A session left open (`end` null) because the runner died mid-session (a
    power cut, SIGKILL), closed as a crash: `end` now, `exit_code` null, the
    crash rule applied with the tokens its log reached. (state, None) when the
    live run has no open session. A run that takes the machine down on every
    start so fails after MAX_CRASHES."""
    run = state["run"]
    if not run or not run["history"] or run["history"][-1]["end"] is not None:
        return state, None
    new = _next(state, now)
    run = new["run"]
    run["history"][-1]["end"] = _iso(now)
    previous, run["tokens_seen"] = run["tokens_seen"], tokens_seen
    return _crash(new, tokens_seen > previous, "the runner died mid-session", now)


def refuse(state: State, why: str, now: datetime) -> State:
    new = _next(state, now)
    if new["run"]:
        new["done"].append(done_record(new["run"], now, failed=True))
        new["run"] = None
    new["status"] = "idle"
    _alert(new, why, now)
    return new


def handed_off(state: State, name: str, now: datetime) -> State:
    new = _next(state, now)
    moved = [r for r in new["pending"] if r["name"] == name]
    new["pending"] = [r for r in new["pending"] if r["name"] != name]
    new["done"].extend(moved)
    return new


def set_alert(state: State, message: str, now: datetime) -> State:
    new = _next(state, now)
    _alert(new, message, now)
    return new


def note_start(state: State, now: datetime) -> State:
    new = _next(state, now)
    kept = [t for t in new["restarts"]
            if now - datetime.fromisoformat(t) <= RESTART_WINDOW]
    # A state left `stopped` means the last runner stopped cleanly (by hand, at a
    # reboot), so this start is not a restart; one that died leaves `running`.
    if state["status"] != "stopped":
        kept.append(_iso(now))
    new["restarts"] = kept
    if len(kept) == RESTART_ALERT_AT:
        _alert(new, f"runner restarted {len(kept)} times in 6 h", now)
    return new


def touch(state: State, now: datetime, progress: Optional[Dict[str, Any]] = None
          ) -> State:
    new = _next(state, now)
    if progress is not None and new["run"]:
        new["run"]["progress"] = {k: progress.get(k) for k in
                                  ("step", "tokens_seen", "tokens_per_second")}
    return new


STATUSES = ("running", "stopped", "idle")


def set_status(state: State, status: str, now: datetime) -> State:
    """The status alone: a stop outside training, idling, or a resumed session."""
    if status not in STATUSES:
        raise ValueError(f"status {status!r} is not one of {', '.join(STATUSES)}")
    new = _next(state, now)
    new["status"] = status
    return new


def close_session(state: State, exit_code: int, now: datetime) -> State:
    """The live session's end and exit code, and nothing else: for a session
    the runner will not hand off, before `refuse`."""
    new = _next(state, now)
    run = new["run"]
    if run and run["history"]:
        run["history"][-1]["end"] = _iso(now)
        run["history"][-1]["exit_code"] = exit_code
    return new


def note_checkpoint(state: State, checkpoint: Optional[str], now: datetime) -> State:
    """The live run's newest checkpoint file name (None before its first).

    Once named it is never cleared: a run that has a checkpoint never starts
    over, so the runner refuses it if its run directory later holds none.
    """
    new = _next(state, now)
    run = new["run"]
    if run is not None and (checkpoint is not None or "checkpoint" not in run):
        run["checkpoint"] = checkpoint
    return new
