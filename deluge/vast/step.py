"""The Vast watcher's decision: given its runs and what Vast and scratch report, what next.

Pure -- no I/O, no clock, no Vast -- so every row of the watcher's table (the
Vast plan, Task 6) is a unit test (tests/test_vast_step.py). tick.py does the
observing and acting around it, as orchestrate.py does for deluge/chain/step.py,
whose exit codes and crash limit this shares.

The state is a plain dict because it is a JSON file in the repo
(.github/vast/state.json); initial_state() is its shape. A live run, keyed by
name in `runs`, is in one of three conditions:
- holding an instance (`instance_id` set): each tick observes it;
- waiting for one (`instance_id` None): its next session is decided, and every
  active tick asks for a `Launch` until the tick records the new instance;
- halted (`halted` True) at MAX_CRASHES or max_wrong_gpu, until a resume.

A session's end is learned from a fresh session.json, never from the status
alone: a finished or crashed bootstrap can still read `running` (Task 0, V11).
"""

import copy
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple, Union

from ..chain.step import DONE, MAX_CRASHES, NO_GPU, NO_HANDOFF, RESUMABLE, Fail
from .api import Instance

State = Dict[str, Any]
Run = Dict[str, Any]
COMMANDS = ("tick", "resume", "halt")


@dataclass(frozen=True)
class Launch:
    name: str           # the tick reads the run's live record for the rest


@dataclass(frozen=True)
class Destroy:
    instance_id: int
    why: str


Action = Union[Launch, Destroy, Fail]


def initial_state() -> State:
    return {"status": "active", "runs": {}, "done": []}


def _iso(t: datetime) -> str:
    return t.isoformat(timespec="seconds")


def affordable(state: State, new: List[Tuple[float, float]], balance: float) -> bool:
    """Whether every instance alive now, and every new one, fits the balance at its limit.

    `new` holds (limit_hours, dph) pairs. Rounded so float noise cannot flip an
    exact fit (7.8 h x $0.35 + 9.8 h x $0.40 is $6.65).
    """
    live = [(run["limit_hours"], run["dph"]) for run in state["runs"].values()
            if run["instance_id"] is not None]
    worst = sum(hours * dph for hours, dph in live + list(new))
    return round(worst, 9) <= balance


def _fresh(session: Optional[Dict[str, Any]], run: Run) -> Optional[Dict[str, Any]]:
    """session.json only counts if it is this session's, as in deluge.chain.step.

    One that names its instance must also name the run's (Ruling 18). A session
    number is reused when a launch is lost (its commit, or a `create` that errored
    after Vast made the instance), and the orphan's file is not the new one's.
    """
    if not (isinstance(session, dict) and session.get("run_id") == run["run_id"]
            and session.get("session") == run["session"]):
        return None
    vast = session.get("vast")
    named = vast.get("instance_id") if isinstance(vast, dict) else None
    if named is not None and named != run["instance_id"]:
        return None
    return session


def _release(run: Run) -> None:
    """The run no longer holds an instance; what the tick recorded at launch goes."""
    run.update(instance_id=None, machine_id=None, dph=None, launched_at=None,
               offline_since=None)


def _exclude(run: Run) -> None:
    if run["machine_id"] is not None and run["machine_id"] not in run["exclude_machines"]:
        run["exclude_machines"].append(run["machine_id"])


class _Decision:
    """One call's working copy of the state, what it was shown, and its actions."""

    def __init__(self, state: State, instances: Iterable[Instance],
                 sessions: Dict[str, Optional[dict]], balance: float, now: datetime,
                 config: Dict[str, Any]):
        self.s, self.sessions, self.balance = state, sessions, balance
        self.now, self.config = now, config
        self.instances = {inst.id: inst for inst in instances}
        self.actions: List[Action] = []
        self.destroyed: Set[int] = set()

    # ---- building blocks ---------------------------------------------------- #

    def destroy(self, instance_id: int, why: str) -> None:
        if instance_id not in self.destroyed:       # one Destroy per instance per call
            self.destroyed.add(instance_id)
            self.actions.append(Destroy(instance_id, why))

    def relaunch(self, run: Run) -> None:
        """Decide the run's next session. The tick gives it an instance."""
        run["session"] += 1
        # Ruling 32: only a run with a checkpoint in scratch may refuse step 0. Tokens
        # are no guide: a session can train and crash before its first upload.
        run["first"] = not run["handed_off"]
        _release(run)

    def halt_run(self, run: Run, why: str) -> None:
        run["halted"] = True
        _release(run)
        self.actions.append(Fail(f"{run['name']}: {why}. Fix it, then run the vast "
                                 f"workflow with command=resume."))

    def crash(self, run: Run, why: str) -> None:
        run["crash_streak"] += 1
        if run["crash_streak"] >= MAX_CRASHES:
            self.halt_run(run, f"{why} -- {run['crash_streak']} failures in a row "
                               f"without progress")
        else:
            self.relaunch(run)

    def finish(self, run: Run) -> None:
        self.s["done"].append({
            "name": run["name"], "run_id": run["run_id"], "commit": run["commit"],
            "sessions": run["session"], "finished": _iso(self.now),
            "export": bool(run["entry"]["export"]), "platform": "vast",
            "instance_id": run["instance_id"], "machine_id": run["machine_id"],
            "dph": run["dph"], "gpu": run["entry"]["gpu"],
            "image": run["history"][-1]["image"], "history": run["history"]})
        del self.s["runs"][run["name"]]

    # ---- rows 8-11: the session ended, and its session.json says how ------------ #

    def settle(self, run: Run, session: Dict[str, Any]) -> None:
        # Sticky, as the chain's handoff (deluge/chain/step.py): once scratch has held
        # a checkpoint of this run, a later session's empty record never clears it.
        # A record without the field counts as true there too.
        if session.get("checkpoint", True):
            run["handed_off"] = True
        tokens = session.get("tokens_seen") or 0
        progressed = tokens > run["last_tokens"]
        # Never down (Ruling 14): a session that failed before reaching the run
        # reports 0, and the next launch must still refuse to start from step 0.
        run["last_tokens"] = max(run["last_tokens"], tokens)
        if progressed:                              # as in the chain: a new streak
            run["crash_streak"] = 0
        code = session.get("exit_code")
        if code == DONE:                                            # row 8
            self.finish(run)
        elif code == NO_GPU:                                        # row 10
            run["wrong_gpu"] += 1
            _exclude(run)
            if run["wrong_gpu"] >= self.config["max_wrong_gpu"]:
                self.halt_run(run, f"no {run['entry']['gpu']} on "
                                   f"{run['wrong_gpu']} machines in a row")
            else:
                self.relaunch(run)
        elif code == RESUMABLE and progressed:                      # row 9
            self.relaunch(run)
        elif code == RESUMABLE:                                     # row 11
            self.crash(run, "session ended resumable but trained nothing")
        elif code == NO_HANDOFF:
            self.crash(run, "session found no checkpoint in scratch and refused "
                            "to start from step 0")
        else:
            self.crash(run, f"session exited {code}")

    # ---- observing one run's instance ---------------------------------------- #

    def observe(self, run: Run) -> None:
        """An active tick: rows 3-11, 13 and 17."""
        inst = self.instances.get(run["instance_id"])
        session = _fresh(self.sessions.get(run["name"]), run)
        if inst is not None and inst.status == "stopped":           # row 5, with credit
            self.destroy(inst.id, "stopped")
            _exclude(run)
            self.actions.append(Fail(
                f"{run['name']}: instance {inst.id} on machine {run['machine_id']} was "
                f"stopped with ${self.balance:.2f} left; destroyed it and relaunching "
                f"on another machine"))
            if session is not None:     # it ended before the stop: its record stands
                self.settle(run, session)
            else:
                self.relaunch(run)      # not a crash
            return
        if session is not None:                                     # rows 17, 8-11
            if inst is not None:
                self.destroy(inst.id, f"session {run['session']} ended")
            self.settle(run, session)
            return
        if inst is None or inst.status == "exited":                 # rows 13, 11
            if inst is not None:
                self.destroy(inst.id, "exited")
            self.crash(run, f"instance {run['instance_id']} ended without a session.json")
            return
        if inst.status == "offline":                                # rows 6, 7
            if run["offline_since"] is None:
                run["offline_since"] = _iso(self.now)
            elif (self.now - datetime.fromisoformat(run["offline_since"])
                  > timedelta(hours=self.config["offline_hours"])):
                self.destroy(inst.id, f"offline over {self.config['offline_hours']} h")
                _exclude(run)
                self.relaunch(run)      # not a crash
            return
        run["offline_since"] = None     # loading, running or unknown: back, if it was away
        limit = timedelta(hours=run["limit_hours"], minutes=self.config["slack_minutes"])
        if self.now - datetime.fromisoformat(run["launched_at"]) > limit:  # row 4
            self.destroy(inst.id, "past its time limit")
            self.crash(run, f"instance {inst.id} still {inst.status} "
                            f"{run['limit_hours']} h plus slack after its launch")
        # row 3: within its limit, so wait

    def observe_halted(self, run: Run) -> None:
        """A halted tick (rows 14 and 16): every held instance present is destroyed.

        Every halted tick, not only the halt's own (Ruling 33): a halt recorded
        during a read outage destroyed nothing, and a sweep's listing can miss one.
        """
        inst = self.instances.get(run["instance_id"])
        if inst is None:
            return                      # gone: decided by session.json on resume
        session = _fresh(self.sessions.get(run["name"]), run)
        if session is not None:                                     # row 17
            self.destroy(inst.id, f"session {run['session']} ended")
            self.settle(run, session)   # a relaunch waits for the resume
        elif inst.status == "exited":                               # row 13
            self.destroy(inst.id, "exited")     # decided by session.json on resume
        else:                                                       # rows 14, 16, 5
            self.destroy(inst.id, "halted")
            self.relaunch(run)          # the halt ended this session; not a crash

    # ---- rows 1-2: queue entries not yet started ------------------------------ #

    def start(self, queue: List[Dict[str, Any]], taken_names: Set[str],
              commit: Optional[str]) -> None:
        finished = {record["name"] for record in self.s["done"]}
        for entry in queue:
            name = entry["name"]
            if name in finished or name in self.s["runs"]:
                continue
            if name in taken_names:                                 # row 2
                # Said once: the refusal is remembered, so later ticks stay quiet.
                if name not in self.s.get("refused", []):
                    self.s.setdefault("refused", []).append(name)
                    self.actions.append(Fail(
                        f"{name}: the name is taken in the Kaggle chain, so the vast "
                        f"queue will not launch it. Rename the entry."))
                continue
            if not commit:
                raise ValueError("starting a run needs the commit to pin it to")
            self.s["runs"][name] = {                                # row 1
                "name": name, "run_id": f"{name}@{_iso(self.now)}", "commit": commit,
                "entry": dict(entry), "session": 1, "first": True,
                "instance_id": None, "machine_id": None, "dph": None,
                "launched_at": None, "limit_hours": 2 * entry["hours"],
                "last_tokens": 0, "crash_streak": 0, "wrong_gpu": 0,
                "offline_since": None, "exclude_machines": [], "history": [],
                "halted": False, "handed_off": False,
                "waiting_since": None, "wait_reported": False}   # the tick's (Ruling 34)


# ---- the decision ----------------------------------------------------------------- #

def decide(state: State, queue: List[Dict[str, Any]], instances: List[Instance],
           sessions: Dict[str, Optional[dict]], taken_names: Set[str], balance: float,
           now: datetime, command: str, commit: Optional[str],
           config: Dict[str, Any]) -> Tuple[State, List[Action]]:
    if command not in COMMANDS:
        raise ValueError(f"unknown command {command!r}; expected one of {COMMANDS}")
    s = copy.deepcopy(state)
    d = _Decision(s, instances, sessions, balance, now, config)
    runs = s["runs"]

    if command == "resume":                                         # row 15
        s["status"] = "active"
        for run in runs.values():
            if run["halted"]:
                run.update(halted=False, crash_streak=0, wrong_gpu=0)
                d.relaunch(run)

    held = {run["instance_id"] for run in runs.values() if run["instance_id"] is not None}
    for inst in instances:                                          # row 12
        if inst.id not in held:
            d.destroy(inst.id, "unknown instance")

    sweep = command == "halt"                                       # row 14
    stopped = [inst.id for inst in instances
               if inst.id in held and inst.status == "stopped"]
    if (not sweep and s["status"] == "active" and stopped
            and balance < config["low_balance"]):                  # row 5, out of credit
        sweep = True
        d.actions.append(Fail(
            f"stopped — balance ${balance:.2f}: Vast stopped instance(s) "
            f"{', '.join(map(str, stopped))}, so every instance is destroyed and the "
            f"vast queue is halted. Top up, then run the vast workflow with "
            f"command=resume."))
    if sweep:
        s["status"] = "halted"

    for run in [run for run in runs.values() if run["instance_id"] is not None]:
        if s["status"] == "halted":
            d.observe_halted(run)                                   # rows 14, 16
        else:
            d.observe(run)

    if s["status"] == "active":
        d.start(queue, taken_names, commit)                         # rows 1, 2
        d.actions += [Launch(run["name"]) for run in runs.values()
                      if run["instance_id"] is None and not run["halted"]]
    return s, d.actions
