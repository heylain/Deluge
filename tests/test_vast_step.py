"""The Vast watcher's decision table (Task 6), one test per row and then some.

decide() is pure, so these need no Vast, no scratch, no clock and no GitHub.
"""

import copy
from datetime import datetime, timedelta, timezone

import pytest

from deluge.chain.step import DONE, MAX_CRASHES, NO_GPU, NO_HANDOFF, RESUMABLE
from deluge.vast.api import Instance
from deluge.vast.step import (
    Destroy, Fail, Launch, _fresh, affordable, decide, initial_state,
)

NOW = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
FIRST_LAUNCH = NOW - timedelta(days=1)
COMMIT = "0123456789abcdef0123456789abcdef01234567"
IMAGE = "pytorch/pytorch@sha256:" + "9" * 64
CONFIG = {"label": "deluge", "offline_hours": 2, "slack_minutes": 30, "max_wrong_gpu": 3,
          "low_balance": 1.0, "upload_minutes": 30, "image": IMAGE,
          "scratch_bucket": "HeyLain/deluge-scratch"}


def iso(t):
    return t.isoformat(timespec="seconds")


def entry(name="a0", hours=3.9):
    return {"name": name, "model": "configs/model/screen.yaml",
            "train": "configs/train/m1.yaml", "data": "HeyLain/deluge-long4k:train.bin",
            "gpu": "RTX 5070 Ti", "num_gpus": 1, "micro_batch": 2, "hours": hours,
            "export": True, "model_impl": "deluge.model:build"}


def launched(name="a0", session=1, instance_id=101, machine_id=7, dph=0.35,
             at=NOW - timedelta(hours=1), **overrides):
    """A live run in session `session` on instance `instance_id`, as the tick leaves it."""
    history = [{"session": n, "instance_id": 900 + n, "machine_id": 50 + n, "dph": 0.30,
                "image": IMAGE, "launched_at": iso(FIRST_LAUNCH + timedelta(hours=n))}
               for n in range(1, session)]
    history.append({"session": session, "instance_id": instance_id,
                    "machine_id": machine_id, "dph": dph, "image": IMAGE,
                    "launched_at": iso(at)})
    run = {"name": name, "run_id": f"{name}@{iso(FIRST_LAUNCH)}", "commit": COMMIT,
           "entry": entry(name), "session": session, "first": session == 1,
           "instance_id": instance_id, "machine_id": machine_id, "dph": dph,
           "launched_at": iso(at), "limit_hours": 7.8, "last_tokens": 0,
           "crash_streak": 0, "wrong_gpu": 0, "offline_since": None,
           "exclude_machines": [], "history": history, "halted": False,
           "waiting_since": None, "wait_reported": False}
    run.update(overrides)
    if "handed_off" not in overrides:
        # Ruling 32: as a run that has trained leaves it, once a checkpoint landed.
        run["handed_off"] = run["last_tokens"] > 0
    return run


def released(run, **overrides):
    run.update(instance_id=None, machine_id=None, dph=None, launched_at=None,
               offline_since=None)
    run.update(overrides)
    return run


def waiting(name="a0", session=2, **overrides):
    """A run between sessions: relaunch decided, no instance recorded yet."""
    run = launched(name, session=session - 1, **overrides)
    return released(run, session=session, first=not run["handed_off"])


def halted(name="a0", session=2, **overrides):
    """A run halted at MAX_CRASHES or max_wrong_gpu (Ruling 17)."""
    return released(launched(name, session=session, **overrides), halted=True)


def state_of(*runs, **overrides):
    state = initial_state()
    state["runs"] = {run["name"]: run for run in runs}
    state.update(overrides)
    return state


def instance(run, status="running"):
    return Instance(id=run["instance_id"], status=status, label=f"deluge-{run['name']}",
                    machine_id=run["machine_id"], dph=run["dph"])


def stray(instance_id=999, status="running"):
    return Instance(id=instance_id, status=status, label="deluge-zz", machine_id=3,
                    dph=0.40)


def report(run, exit_code, tokens, session=None):
    """The session.json a session of `run` uploads (host.main's record)."""
    return {"run_id": run["run_id"],
            "session": run["session"] if session is None else session,
            "exit_code": exit_code, "tokens_seen": tokens, "checkpoint": tokens > 0,
            "vast": {"instance_id": run["instance_id"], "machine_id": run["machine_id"]}}


def tick(state, queue=(), instances=(), sessions=None, taken=(), balance=10.0, now=NOW,
         command="tick", commit=COMMIT):
    return decide(state, list(queue), list(instances), dict(sessions or {}), set(taken),
                  balance, now, command, commit, CONFIG)


def destroyed(actions):
    return sorted(a.instance_id for a in actions if isinstance(a, Destroy))


def launches(actions):
    return [a for a in actions if isinstance(a, Launch)]


def fails(actions):
    return [a for a in actions if isinstance(a, Fail)]


# ---- rows 1-2: starting runs ----------------------------------------------- #

def test_row_1_idle_entries_launch_as_session_1_first():
    state, actions = tick(initial_state(), queue=[entry("a0"), entry("a1", hours=4.9)])
    assert actions == [Launch("a0"), Launch("a1")]
    assert state["status"] == "active"
    assert state["runs"]["a1"] == {
        "name": "a1", "run_id": f"a1@{iso(NOW)}", "commit": COMMIT,
        "entry": entry("a1", hours=4.9), "session": 1, "first": True,
        "instance_id": None, "machine_id": None, "dph": None, "launched_at": None,
        "limit_hours": 9.8, "last_tokens": 0, "crash_streak": 0, "wrong_gpu": 0,
        "offline_since": None, "exclude_machines": [], "history": [], "halted": False,
        "handed_off": False, "waiting_since": None, "wait_reported": False}
    assert state["runs"]["a0"]["limit_hours"] == 7.8


def test_row_1_skips_names_done_or_live():
    run = launched("a0")
    start = state_of(run, done=[{"name": "a1"}])
    state, actions = tick(start, queue=[entry("a0"), entry("a1"), entry("a2")],
                          instances=[instance(run)])
    assert actions == [Launch("a2")]
    assert state["runs"]["a0"] == run and "a1" not in state["runs"]


def test_starting_a_run_needs_a_commit_to_pin():
    with pytest.raises(ValueError, match="commit"):
        tick(initial_state(), queue=[entry()], commit=None)


def test_row_2_name_taken_by_the_kaggle_chain_is_refused_once():
    state, actions = tick(initial_state(), queue=[entry("a0"), entry("a1")],
                          taken={"a0"})
    assert launches(actions) == [Launch("a1")]
    [fail] = fails(actions)
    assert "a0" in fail.reason and "a1" not in fail.reason
    assert "a0" not in state["runs"]

    again, actions = tick(state, queue=[entry("a0"), entry("a1")], taken={"a0"})
    assert fails(actions) == [] and launches(actions) == [Launch("a1")]
    assert "a0" not in again["runs"]


def test_no_refusal_leaves_the_state_alone():
    state, actions = tick(initial_state(), queue=[], taken={"a0"})
    assert actions == [] and state == initial_state()


# ---- rows 3-4: a live instance and its time limit --------------------------- #

@pytest.mark.parametrize("status", ["loading", "running", "unknown"])
def test_row_3_live_instance_within_its_limit_is_left_alone(status):
    run = launched(at=NOW - timedelta(hours=7.8, minutes=30))   # exactly limit + slack
    start = state_of(run)
    stale = report(run, DONE, 5000, session=0)
    state, actions = tick(start, instances=[instance(run, status)],
                          sessions={"a0": stale})
    assert actions == [] and state == start


@pytest.mark.parametrize("status", ["loading", "running", "unknown"])
def test_row_4_past_limit_plus_slack_is_destroyed_as_a_crash(status):
    run = launched(at=NOW - timedelta(hours=7.8, minutes=31), last_tokens=1000)
    state, actions = tick(state_of(run), instances=[instance(run, status)])
    assert destroyed(actions) == [101]
    assert launches(actions) == [Launch("a0")] and fails(actions) == []
    after = state["runs"]["a0"]
    assert after["crash_streak"] == 1
    assert after["session"] == 2 and after["first"] is False
    assert after["instance_id"] is None and after["launched_at"] is None


def test_row_4_second_crash_in_a_row_halts_the_run():
    run = launched(at=NOW - timedelta(hours=9), crash_streak=MAX_CRASHES - 1)
    state, actions = tick(state_of(run), instances=[instance(run)])
    assert destroyed(actions) == [101] and launches(actions) == []
    [fail] = fails(actions)
    assert "a0" in fail.reason and "resume" in fail.reason
    after = state["runs"]["a0"]
    assert after["halted"] is True and after["instance_id"] is None
    assert after["crash_streak"] == MAX_CRASHES and after["session"] == 1
    assert state["status"] == "active"


# ---- row 5: a stopped instance ----------------------------------------------- #

def test_stopped_instance_is_destroyed_and_halts():
    a0 = launched("a0", instance_id=101, machine_id=7, last_tokens=1000)
    a1 = launched("a1", instance_id=102, machine_id=8)
    state, actions = tick(state_of(a0, a1), queue=[entry("a2")],
                          instances=[instance(a0, "stopped"), instance(a1)], balance=0.0)
    assert destroyed(actions) == [101, 102]
    assert launches(actions) == []
    [fail] = fails(actions)
    assert fail.reason.startswith("stopped — balance $0.00")
    assert state["status"] == "halted"
    assert "a2" not in state["runs"]
    for name, session, first in (("a0", 2, False), ("a1", 2, True)):
        after = state["runs"][name]
        assert after["instance_id"] is None and after["halted"] is False
        assert after["session"] == session and after["first"] is first
        assert after["crash_streak"] == 0 and after["exclude_machines"] == []


def test_stopped_instance_with_credit_relaunches_elsewhere():
    run = launched(last_tokens=1000, crash_streak=1, exclude_machines=[3])
    state, actions = tick(state_of(run), instances=[instance(run, "stopped")],
                          balance=10.0)
    assert destroyed(actions) == [101]
    assert launches(actions) == [Launch("a0")]
    [fail] = fails(actions)
    assert "a0" in fail.reason
    assert state["status"] == "active"
    after = state["runs"]["a0"]
    assert after["crash_streak"] == 1
    assert after["exclude_machines"] == [3, 7]
    assert after["session"] == 2 and after["first"] is False
    assert after["instance_id"] is None


def test_row_5_stop_at_exactly_low_balance_is_not_a_halt():
    run = launched()
    state, actions = tick(state_of(run), instances=[instance(run, "stopped")],
                          balance=CONFIG["low_balance"])
    assert state["status"] == "active" and launches(actions) == [Launch("a0")]


def test_row_5_stopped_instance_whose_session_ended_is_decided_by_it():
    run = launched(last_tokens=1000)
    state, actions = tick(state_of(run), instances=[instance(run, "stopped")],
                          sessions={"a0": report(run, DONE, 5000)}, balance=10.0)
    assert destroyed(actions) == [101] and launches(actions) == []
    assert state["runs"] == {} and [r["name"] for r in state["done"]] == ["a0"]


# ---- rows 6-7: offline ---------------------------------------------------------- #

def test_row_6_offline_instance_first_seen_starts_the_clock():
    run = launched()
    state, actions = tick(state_of(run), instances=[instance(run, "offline")])
    assert actions == []
    assert state["runs"]["a0"]["offline_since"] == iso(NOW)


def test_row_6_offline_for_exactly_offline_hours_still_waits():
    run = launched(offline_since=iso(NOW - timedelta(hours=2)))
    start = state_of(run)
    state, actions = tick(start, instances=[instance(run, "offline")])
    assert actions == [] and state == start


def test_offline_clock_resets_when_the_instance_comes_back():
    run = launched(offline_since=iso(NOW - timedelta(hours=1)))
    state, actions = tick(state_of(run), instances=[instance(run, "running")])
    assert actions == [] and state["runs"]["a0"]["offline_since"] is None


def test_row_7_offline_past_offline_hours_relaunches_elsewhere():
    run = launched(offline_since=iso(NOW - timedelta(hours=2, minutes=1)),
                   last_tokens=1000, crash_streak=1)
    state, actions = tick(state_of(run), instances=[instance(run, "offline")])
    assert destroyed(actions) == [101]
    assert launches(actions) == [Launch("a0")] and fails(actions) == []
    after = state["runs"]["a0"]
    assert after["crash_streak"] == 1
    assert after["exclude_machines"] == [7]
    assert after["session"] == 2 and after["first"] is False
    assert after["offline_since"] is None and after["instance_id"] is None


# ---- rows 8-11: a session that ended ---------------------------------------- #

def test_row_8_gone_instance_with_done_session_moves_to_done():
    run = launched(session=2, instance_id=101, machine_id=7, dph=0.35, last_tokens=1000)
    state, actions = tick(state_of(run), sessions={"a0": report(run, DONE, 5000)})
    assert actions == []
    assert state["runs"] == {}
    assert state["done"] == [{
        "name": "a0", "run_id": run["run_id"], "commit": COMMIT, "sessions": 2,
        "finished": iso(NOW), "export": True, "platform": "vast", "instance_id": 101,
        "machine_id": 7, "dph": 0.35, "gpu": "RTX 5070 Ti", "image": IMAGE,
        "history": run["history"]}]


def test_done_record_keeps_every_sessions_history():
    run = launched(session=3, instance_id=303, machine_id=33, dph=0.41)
    run["history"][-1]["image"] = "pytorch/pytorch@sha256:" + "3" * 64
    state, _ = tick(state_of(run), sessions={"a0": report(run, DONE, 5000)})
    [record] = state["done"]
    assert [h["session"] for h in record["history"]] == [1, 2, 3]
    assert [h["instance_id"] for h in record["history"]] == [901, 902, 303]
    assert [h["machine_id"] for h in record["history"]] == [51, 52, 33]
    assert (record["instance_id"], record["machine_id"], record["dph"]) == (303, 33, 0.41)
    assert record["image"] == "pytorch/pytorch@sha256:" + "3" * 64
    assert record["sessions"] == 3


def test_row_9_resumable_with_progress_relaunches_and_clears_the_streak():
    run = launched(session=2, crash_streak=1)
    state, actions = tick(state_of(run), sessions={"a0": report(run, RESUMABLE, 3000)})
    assert actions == [Launch("a0")]
    after = state["runs"]["a0"]
    assert after["crash_streak"] == 0 and after["last_tokens"] == 3000
    assert after["session"] == 3 and after["first"] is False
    assert after["instance_id"] is None


def test_row_9_resumable_without_progress_is_a_crash():
    run = launched(last_tokens=3000)
    state, actions = tick(state_of(run), sessions={"a0": report(run, RESUMABLE, 3000)})
    assert actions == [Launch("a0")]
    assert state["runs"]["a0"]["crash_streak"] == 1


def test_row_10_no_gpu_relaunches_excluding_the_machine():
    run = launched(session=2, last_tokens=3000, crash_streak=1, exclude_machines=[3])
    state, actions = tick(state_of(run), sessions={"a0": report(run, NO_GPU, 0)})
    assert actions == [Launch("a0")]
    after = state["runs"]["a0"]
    assert after["wrong_gpu"] == 1 and after["exclude_machines"] == [3, 7]
    assert after["crash_streak"] == 1
    assert after["last_tokens"] == 3000          # Ruling 14: never back to 0
    assert after["session"] == 3 and after["first"] is False


def test_row_10_at_max_wrong_gpu_the_run_halts():
    run = launched(wrong_gpu=CONFIG["max_wrong_gpu"] - 1)
    state, actions = tick(state_of(run), sessions={"a0": report(run, NO_GPU, 0)})
    assert launches(actions) == []
    [fail] = fails(actions)
    assert "a0" in fail.reason and "resume" in fail.reason
    after = state["runs"]["a0"]
    assert after["halted"] is True and after["instance_id"] is None
    assert after["wrong_gpu"] == CONFIG["max_wrong_gpu"]
    assert after["exclude_machines"] == [7]


@pytest.mark.parametrize("code", [NO_HANDOFF, 1, None], ids=["no_handoff", "exit_1", "none"])
def test_row_11_crash_counts_and_relaunches(code):
    run = launched(last_tokens=3000)
    sessions = {} if code is None else {"a0": report(run, code, 3000)}
    state, actions = tick(state_of(run), sessions=sessions)
    assert actions == [Launch("a0")]
    after = state["runs"]["a0"]
    assert after["crash_streak"] == 1
    assert after["session"] == 2 and after["first"] is False


def test_row_11_at_max_crashes_the_run_halts_and_others_continue():
    a0 = launched("a0", instance_id=101, crash_streak=MAX_CRASHES - 1)
    a1 = launched("a1", instance_id=102)
    state, actions = tick(state_of(a0, a1), queue=[entry("a2")], instances=[instance(a1)])
    assert destroyed(actions) == []
    [fail] = fails(actions)
    assert "a0" in fail.reason
    assert launches(actions) == [Launch("a2")]
    assert state["runs"]["a0"]["halted"] is True
    assert state["runs"]["a1"] == a1
    assert state["status"] == "active"


def test_a_crash_after_progress_starts_a_new_streak():
    # As in the chain: MAX_CRASHES counts failures in a row *without progress*.
    run = launched(last_tokens=1000, crash_streak=MAX_CRASHES - 1)
    state, actions = tick(state_of(run), sessions={"a0": report(run, 1, 3000)})
    assert actions == [Launch("a0")]
    assert state["runs"]["a0"]["crash_streak"] == 1
    assert state["runs"]["a0"]["last_tokens"] == 3000


def test_stale_session_json_is_ignored():
    run = launched(session=2, last_tokens=1000)
    stale = report(run, DONE, 5000, session=1)
    state, actions = tick(state_of(run), sessions={"a0": stale})
    assert actions == [Launch("a0")]
    assert state["done"] == []
    after = state["runs"]["a0"]
    assert after["crash_streak"] == 1 and after["last_tokens"] == 1000
    assert after["session"] == 3


def test_orphan_session_json_with_other_instance_id_is_ignored():
    # Ruling 18: the launch of instance 201 was lost (its commit, or a create that
    # errored after Vast made it), so 202 runs the same session number. 201's
    # session.json is not 202's result.
    run = launched(session=2, instance_id=202, machine_id=22, last_tokens=1000,
                   crash_streak=1)
    start = state_of(run)
    orphan = report(run, NO_GPU, 0)
    orphan["vast"] = {"instance_id": 201, "machine_id": 21}
    state, actions = tick(start, instances=[instance(run, "running")],
                          sessions={"a0": orphan})
    assert actions == [] and state == start


def test_session_json_naming_an_instance_is_not_fresh_for_a_run_without_one():
    run = waiting("a0", session=2)
    named = {**report(run, DONE, 5000), "vast": {"instance_id": 201, "machine_id": 21}}
    assert _fresh(named, run) is None


def test_session_json_without_an_instance_id_keeps_the_run_and_session_rule():
    run = launched(instance_id=202)
    for vast in ({"instance_id": None, "machine_id": 22}, {"machine_id": 22}, None):
        record = report(run, DONE, 5000)
        if vast is None:
            del record["vast"]
        else:
            record["vast"] = vast
        assert _fresh(record, run) == record
    assert _fresh(report(run, DONE, 5000), run) is not None     # names 202 itself


def test_session_json_of_another_run_id_is_ignored():
    run = launched(last_tokens=1000)
    other = {**report(run, DONE, 5000), "run_id": "a0@2026-11-01T00:00:00+00:00"}
    state, actions = tick(state_of(run), sessions={"a0": other})
    assert actions == [Launch("a0")] and state["done"] == []


# ---- Ruling 32: `first` follows the handoff, not the tokens -------------------- #

def test_a_crash_before_the_first_checkpoint_relaunches_as_first():
    # Session 1 trained, then crashed before any checkpoint reached scratch. Scratch
    # is empty, so the next session must be allowed to start from step 0.
    run = launched(session=1, instance_id=101)
    crashed = {**report(run, 1, 13_000_000), "checkpoint": False}
    state, actions = tick(state_of(run), sessions={"a0": crashed})
    assert actions == [Launch("a0")]
    after = state["runs"]["a0"]
    assert after["session"] == 2 and after["first"] is True
    assert after["handed_off"] is False
    assert after["last_tokens"] == 13_000_000 and after["crash_streak"] == 1


def test_a_run_that_never_handed_off_resumes_as_first():
    # The reviewer's scenario A, to the end: halted at MAX_CRASHES without ever
    # landing a checkpoint, the resume must not demand one.
    run = halted("a0", session=2, crash_streak=MAX_CRASHES, last_tokens=13_000_000,
                 handed_off=False)
    state, actions = tick(state_of(run, status="halted"), command="resume")
    assert actions == [Launch("a0")]
    after = state["runs"]["a0"]
    assert after["session"] == 3 and after["first"] is True


def test_a_session_with_a_checkpoint_hands_off():
    run = launched(session=1, instance_id=101)
    state, _ = tick(state_of(run), sessions={"a0": report(run, 1, 3000)})
    after = state["runs"]["a0"]
    assert after["handed_off"] is True and after["first"] is False


def test_a_session_json_without_a_checkpoint_field_counts_as_handed_off():
    # As in the chain (deluge/chain/step.py): a record without the field hands off.
    run = launched(session=1, instance_id=101)
    record = report(run, RESUMABLE, 3000)
    del record["checkpoint"]
    state, _ = tick(state_of(run), sessions={"a0": record})
    after = state["runs"]["a0"]
    assert after["handed_off"] is True and after["first"] is False


def test_handed_off_is_never_cleared():
    # Session 1 landed a checkpoint; session 2 found no GPU and reports none.
    run = launched(session=1, instance_id=101)
    state, _ = tick(state_of(run), sessions={"a0": report(run, RESUMABLE, 3000)})
    run = state["runs"]["a0"]
    run.update(instance_id=102, machine_id=8, dph=0.35, launched_at=iso(NOW))
    no_gpu = {**report(run, NO_GPU, 0), "checkpoint": False}
    state, actions = tick(state, sessions={"a0": no_gpu})
    assert actions == [Launch("a0")]
    after = state["runs"]["a0"]
    assert after["handed_off"] is True and after["first"] is False
    assert after["session"] == 3


# ---- rows 12-13: leftovers -------------------------------------------------------- #

def test_unknown_labelled_instance_is_destroyed():
    run = launched()
    start = state_of(run)
    state, actions = tick(start, instances=[instance(run), stray(999)])
    assert actions == [Destroy(999, "unknown instance")]
    assert state == start


def test_row_12_instance_no_live_run_holds_any_more_is_unknown():
    # The run moved on to session 2, but session 1's destroy never landed.
    run = waiting("a0", session=2)
    old = Instance(id=101, status="running", label="deluge-a0", machine_id=7, dph=0.35)
    state, actions = tick(state_of(run), instances=[old])
    assert actions == [Destroy(101, "unknown instance"), Launch("a0")]


def test_row_13_exited_instance_is_destroyed_then_decided_by_session_json():
    run = launched(crash_streak=1)
    state, actions = tick(state_of(run), instances=[instance(run, "exited")],
                          sessions={"a0": report(run, RESUMABLE, 3000)})
    assert destroyed(actions) == [101] and launches(actions) == [Launch("a0")]
    assert state["runs"]["a0"]["crash_streak"] == 0
    assert state["runs"]["a0"]["session"] == 2


def test_row_13_exited_instance_without_session_json_is_a_crash():
    run = launched()
    state, actions = tick(state_of(run), instances=[instance(run, "exited")])
    assert destroyed(actions) == [101] and launches(actions) == [Launch("a0")]
    assert state["runs"]["a0"]["crash_streak"] == 1


# ---- rows 14-16: halt and resume ------------------------------------------------ #

def test_row_14_halt_destroys_every_labelled_instance():
    a0 = launched("a0", instance_id=101, last_tokens=1000)
    a1 = launched("a1", instance_id=102, machine_id=8, crash_streak=1)
    a2 = waiting("a2", session=2)
    start = state_of(a0, a1, a2)
    state, actions = tick(start, queue=[entry("a3")], command="halt",
                          instances=[instance(a0), instance(a1, "offline"), stray(999)])
    assert destroyed(actions) == [101, 102, 999]
    assert launches(actions) == [] and fails(actions) == []
    assert state["status"] == "halted"
    assert "a3" not in state["runs"]
    a0_after, a1_after = state["runs"]["a0"], state["runs"]["a1"]
    assert a0_after["instance_id"] is None and a1_after["instance_id"] is None
    assert a0_after["session"] == 2 and a0_after["first"] is False
    assert a0_after["crash_streak"] == 0 and a1_after["crash_streak"] == 1
    assert a0_after["exclude_machines"] == [] and a1_after["exclude_machines"] == []
    assert state["runs"]["a2"] == a2


def test_row_15_resume_relaunches_halted_runs():
    a0 = halted("a0", session=2, crash_streak=2, wrong_gpu=1, last_tokens=1000,
                exclude_machines=[7])
    a1 = waiting("a1", session=3, crash_streak=1)
    state, actions = tick(state_of(a0, a1, status="halted"), queue=[entry("a2")],
                          command="resume")
    assert actions == [Launch("a0"), Launch("a1"), Launch("a2")]
    assert state["status"] == "active"
    after = state["runs"]["a0"]
    assert after["halted"] is False
    assert after["crash_streak"] == 0 and after["wrong_gpu"] == 0
    assert after["session"] == 3 and after["first"] is False
    assert after["exclude_machines"] == [7]
    assert state["runs"]["a1"] == a1


def test_row_15_resume_decides_a_session_that_ended_while_halted():
    # Row 16 left this one alone: its instance was gone, so it waited for the resume.
    run = launched(last_tokens=1000)
    state, actions = tick(state_of(run, status="halted"), command="resume",
                          sessions={"a0": report(run, RESUMABLE, 3000)})
    assert actions == [Launch("a0")]
    after = state["runs"]["a0"]
    assert after["session"] == 2 and after["last_tokens"] == 3000
    assert after["crash_streak"] == 0


def test_halted_run_is_not_relaunched_on_tick():
    run = halted("a0", session=2, wrong_gpu=3)
    start = state_of(run)
    # Its session's session.json is still fresh; reading it again must not count twice.
    state, actions = tick(start, sessions={"a0": report(run, NO_GPU, 0)})
    assert actions == [] and state == start


def test_row_16_halted_tick_destroys_every_present_instance():
    # Ruling 33: halted means nothing bills. A halt recorded during a read outage
    # destroyed nothing, so the next halted tick that can read does it.
    late = launched("a0", instance_id=101, at=NOW - timedelta(hours=12))
    exited = launched("a1", instance_id=102)
    finished = launched("a2", instance_id=103, last_tokens=1000)
    gone = launched("a3", instance_id=104)
    pending = waiting("a4")
    start = state_of(late, exited, finished, gone, pending, status="halted")
    state, actions = tick(start, queue=[entry("a5")],
                          instances=[instance(late), instance(exited, "exited"),
                                     instance(finished), stray(999)],
                          sessions={"a2": report(finished, DONE, 5000)})
    assert destroyed(actions) == [101, 102, 103, 999]
    assert launches(actions) == [] and fails(actions) == []
    assert state["status"] == "halted"
    assert [r["name"] for r in state["done"]] == ["a2"]
    # The running one: its session ended with the halt, not a crash (as row 14).
    after = state["runs"]["a0"]
    assert after["instance_id"] is None and after["session"] == 2
    assert after["first"] is True and after["crash_streak"] == 0
    # The exited one is decided by its session.json on resume (row 13).
    for run in (exited, gone, pending):
        assert state["runs"][run["name"]] == run
    assert "a5" not in state["runs"]


@pytest.mark.parametrize("status", ["loading", "running", "unknown", "offline"])
def test_instance_missed_by_the_halt_sweep_is_destroyed_when_it_reappears(status):
    # The halt's listing missed instance 101, so the sweep destroyed nothing. A
    # later halted tick sees it again and destroys it; the session ended with the
    # halt, which is not a crash.
    run = launched(last_tokens=1000, crash_streak=1)
    state, actions = tick(state_of(run), command="halt")
    assert actions == [] and state["status"] == "halted"
    assert state["runs"]["a0"]["instance_id"] == 101
    state, actions = tick(state, instances=[instance(run, status)],
                          now=NOW + timedelta(hours=1))
    assert destroyed(actions) == [101]
    assert launches(actions) == [] and fails(actions) == []
    after = state["runs"]["a0"]
    assert state["status"] == "halted"
    assert after["instance_id"] is None and after["session"] == 2
    assert after["first"] is False and after["crash_streak"] == 1
    assert after["exclude_machines"] == []


def test_row_16_stopped_instance_seen_while_halted_is_still_destroyed():
    # A stopped instance bills disk and never destroys itself, so it is a leftover
    # too. Its session was cut short by the stop, not by a crash.
    run = launched(last_tokens=1000, crash_streak=1)
    state, actions = tick(state_of(run, status="halted"),
                          instances=[instance(run, "stopped")], balance=0.0)
    assert destroyed(actions) == [101]
    assert launches(actions) == [] and fails(actions) == []
    after = state["runs"]["a0"]
    assert after["instance_id"] is None and after["session"] == 2
    assert after["crash_streak"] == 1 and after["exclude_machines"] == []


# ---- row 17: a session.json while the instance still shows ----------------------- #

def test_row_17_running_instance_with_done_session_is_destroyed_and_done():
    run = launched(at=NOW - timedelta(hours=2), last_tokens=1000, crash_streak=1)
    state, actions = tick(state_of(run), instances=[instance(run, "running")],
                          sessions={"a0": report(run, DONE, 5000)})
    assert destroyed(actions) == [101]
    assert launches(actions) == [] and fails(actions) == []
    assert state["runs"] == {}
    assert [r["name"] for r in state["done"]] == ["a0"]


@pytest.mark.parametrize("status", ["loading", "running", "unknown", "offline", "exited"])
def test_row_17_any_present_instance_with_fresh_session_is_decided_by_it(status):
    run = launched(last_tokens=1000)
    state, actions = tick(state_of(run), instances=[instance(run, status)],
                          sessions={"a0": report(run, RESUMABLE, 3000)})
    assert destroyed(actions) == [101] and launches(actions) == [Launch("a0")]
    assert state["runs"]["a0"]["session"] == 2
    assert state["runs"]["a0"]["crash_streak"] == 0


# ---- across rows --------------------------------------------------------------- #

@pytest.mark.parametrize("status,command,balance", [
    ("exited", "tick", 10.0),       # rows 13 and 17
    ("exited", "halt", 10.0),       # rows 13, 14 and 17
    ("running", "halt", 10.0),      # rows 14 and 17
    ("stopped", "tick", 0.0),       # row 5, out of credit, and a session.json
])
def test_an_instance_gets_one_destroy_even_when_rows_overlap(status, command, balance):
    run = launched()
    _, actions = tick(state_of(run), instances=[instance(run, status)],
                      sessions={"a0": report(run, RESUMABLE, 3000)}, command=command,
                      balance=balance)
    assert destroyed(actions) == [101]


def test_run_waiting_for_an_instance_is_asked_for_again():
    # The tick could not launch it last time (no offer, or not affordable).
    run = waiting("a0", session=2)
    start = state_of(run)
    state, actions = tick(start)
    assert actions == [Launch("a0")] and state == start


def test_decide_does_not_mutate_its_input():
    a0, a1 = launched("a0"), launched("a1", instance_id=102)
    start = state_of(a0, a1)
    before = copy.deepcopy(start)
    tick(start, instances=[instance(a0, "stopped"), instance(a1)], balance=0.0,
         queue=[entry("a2")])
    tick(start, sessions={"a0": report(a0, DONE, 10)}, queue=[entry("a2")])
    assert start == before


def test_unknown_command_is_refused():
    with pytest.raises(ValueError, match="command"):
        tick(initial_state(), command="skip")


# ---- the spend guard --------------------------------------------------------------- #

def test_affordable_counts_live_worst_case():
    state = state_of(launched("a0", dph=0.35))          # limit_hours 7.8
    assert affordable(state, [(9.8, 0.40)], 6.6) is False
    assert affordable(state, [(9.8, 0.40)], 6.65) is True


def test_affordable_counts_only_runs_holding_an_instance():
    state = state_of(waiting("a0"), halted("a1"))
    assert affordable(state, [(9.8, 0.40)], 3.92) is True
    assert affordable(state, [], 0.0) is True
