import json
import socket
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from deluge.local import step
from deluge.local.step import MAX_CRASHES, Session, initial_state

T0 = datetime(2026, 12, 4, 10, 0, 0, tzinfo=timezone.utc)


def at(hours=0.0):
    return T0 + timedelta(hours=hours)


def entry(name="a0", **kw):
    e = {"name": name, "model": "m.yaml", "train": "t.yaml", "data": "o/r:x.bin",
         "gpu": "RTX 5070 Ti", "micro_batch": 2, "export": True}
    e.update(kw)
    return e


def session(code=1, tokens=0, stop=False, started=None):
    return Session(exit_code=code, tokens_seen=tokens, stop_requested=stop,
                   started=started or T0)


def running(name="a0", now=T0):
    s = step.start(initial_state(), entry(name), "abc123", now)
    return step.begin_session(s, now)


def test_pick_skips_done_pending_live_and_taken():
    queue = [entry(n) for n in ("d", "p", "l", "t", "free")]
    s = initial_state()
    s["done"].append({"name": "d"})
    s["pending"].append({"name": "p"})
    s["run"] = {"name": "l"}
    s2, picked = step.pick(s, queue, {"t"}, T0)
    assert picked["name"] == "free"
    assert s2["alert"]["message"] == ("t: name already used by the Kaggle chain, Vast or an "
                                      "exported run; rename it")
    assert s["alert"] is None


def test_a_taken_name_alerts_once():
    s, _ = step.pick(initial_state(), [entry("t")], {"t"}, T0)
    first = s["alert"]
    s2, picked = step.pick(s, [entry("t")], {"t"}, at(1))
    assert picked is None
    assert s2["alert"] == first


def test_two_taken_names_alert_once_each_and_never_again():
    queue = [entry("a"), entry("b")]
    s, picked = step.pick(initial_state(), queue, {"a", "b"}, T0)
    assert picked is None
    assert s["alert"] is not None and s["skipped"] == ["a", "b"]
    first = s["alert"]
    for h in (1, 2, 3):
        s, picked = step.pick(s, queue, {"a", "b"}, at(h))
        assert picked is None
        assert s["alert"] == first
    assert s["skipped"] == ["a", "b"]


def test_start_pins_the_commit_and_entry():
    e = entry()
    s = step.start(initial_state(), e, "abc123", T0)
    assert s["status"] == "running"
    assert s["run"] == {"name": "a0", "run_id": "a0@2026-12-04T10:00:00+00:00",
                        "commit": "abc123", "entry": e, "sessions": 0,
                        "crash_streak": 0, "tokens_seen": 0, "history": []}


def test_begin_session_appends_history():
    s = running()
    assert s["run"]["sessions"] == 1
    assert s["run"]["history"] == [{"session": 1, "start": "2026-12-04T10:00:00+00:00",
                                    "end": None, "exit_code": None}]


def test_exit_0_moves_the_run_to_pending():
    s, outcome = step.after_session(running(), session(0, 100), at(1))
    assert outcome == "handoff"
    assert s["run"] is None
    rec = s["pending"][0]
    assert rec["platform"] == "local" and rec["export"] is True
    assert "failed" not in rec
    assert rec["gpu"] == "RTX 5070 Ti"
    assert rec["history"][0]["exit_code"] == 0
    assert rec["history"][0]["end"] == "2026-12-04T11:00:00+00:00"


@pytest.mark.parametrize("code", [2, -15, 1])
def test_a_stop_is_never_a_crash(code):
    s, outcome = step.after_session(running(), session(code, 0, stop=True), at(1))
    assert outcome == "stopped"
    assert s["status"] == "stopped"
    assert s["run"]["crash_streak"] == 0
    assert s["run"] is not None


def test_exit_0_with_a_stop_still_hands_off():
    s, outcome = step.after_session(running(), session(0, 5, stop=True), at(1))
    assert outcome == "handoff"
    assert len(s["pending"]) == 1


def crash(s, tokens, hours):
    s = step.begin_session(s, at(hours))
    return step.after_session(s, session(1, tokens), at(hours + 0.5))


def test_three_crashes_without_progress_fail_the_run():
    s = running()
    s, o1 = step.after_session(s, session(1, 0), at(1))
    s, o2 = crash(s, 0, 2)
    s, o3 = crash(s, 0, 3)
    assert (o1, o2, o3) == ("retry", "retry", "failed")
    assert s["run"] is None
    assert s["done"][-1]["failed"] is True and s["done"][-1]["export"] is False
    assert s["pending"] == []
    assert "a0" in s["alert"]["message"] and "exit code 1" in s["alert"]["message"]


def test_progress_resets_the_crash_count():
    s = running()
    streaks, outcomes = [], []
    s, o = step.after_session(s, session(1, 0), at(1))
    for i, tokens in enumerate([0, 5_000_000, 5_000_000, 5_000_000]):
        streaks.append(s["run"]["crash_streak"] if s["run"] else None)
        outcomes.append(o)
        s, o = crash(s, tokens, 2 + i)
    assert streaks == [1, 2, 1, 2]
    assert outcomes[:3] == ["retry", "retry", "retry"] and o == "failed"


def test_exit_2_without_a_stop_is_a_crash():
    s, outcome = step.after_session(running(), session(2, 0), at(1))
    assert outcome == "retry"
    assert s["run"]["crash_streak"] == 1
    assert s["status"] == "running"


def test_a_heartbeat_does_not_mask_a_no_progress_crash():
    s = running()
    s = step.touch(s, at(1), {"step": 50, "tokens_seen": 9_000_000,
                              "tokens_per_second": 9000.0})
    assert s["run"]["progress"] == {"step": 50, "tokens_seen": 9_000_000,
                                    "tokens_per_second": 9000.0}
    assert s["run"]["tokens_seen"] == 0
    s, _ = step.after_session(s, session(1, 0), at(2))
    assert s["run"]["crash_streak"] == 1
    s = step.begin_session(s, at(3))
    s = step.touch(s, at(4), {"step": 60, "tokens_seen": 1, "tokens_per_second": 1.0})
    s, _ = step.after_session(s, session(1, 0), at(5))
    assert s["run"]["crash_streak"] == 2


def test_progress_then_crash_resets_streak_despite_heartbeat():
    s, _ = step.after_session(running(), session(1, 0), at(1))
    s = step.begin_session(s, at(2))
    s = step.touch(s, at(3), {"step": 9, "tokens_seen": 5_000_000,
                              "tokens_per_second": 1.0})
    s, _ = step.after_session(s, session(1, 5_000_000), at(4))
    assert s["run"]["crash_streak"] == 1
    assert s["run"]["tokens_seen"] == 5_000_000


def test_handed_off_moves_pending_to_done():
    s, _ = step.after_session(running(), session(0, 1), at(1))
    s = step.handed_off(s, "a0", at(2))
    assert s["pending"] == [] and s["done"][0]["name"] == "a0"


def test_refuse_records_a_failed_run_and_alerts():
    s = step.refuse(running(), "wrong gpu", at(1))
    assert s["run"] is None
    assert s["done"][-1]["failed"] is True and s["done"][-1]["export"] is False
    assert s["alert"]["message"] == "wrong gpu"
    assert s["alert"]["time"] == "2026-12-04T11:00:00+00:00"


def test_every_change_refreshes_updated():
    now = at(5)
    iso = "2026-12-04T15:00:00+00:00"
    s = initial_state()
    assert step.start(s, entry(), "c", now)["updated"] == iso
    assert step.pick(s, [], set(), now)[0]["updated"] == iso
    assert step.set_alert(s, "m", now)["updated"] == iso
    assert step.note_start(s, now)["updated"] == iso
    assert step.touch(s, now)["updated"] == iso
    r = step.start(s, entry(), "c", T0)
    assert step.begin_session(r, now)["updated"] == iso
    assert step.after_session(r, session(1), now)[0]["updated"] == iso
    assert step.refuse(r, "x", now)["updated"] == iso
    assert step.handed_off(r, "a0", now)["updated"] == iso


def test_three_runner_starts_in_six_hours_alert_once():
    s = initial_state()
    s = step.note_start(s, at(0))
    s = step.note_start(s, at(1))
    assert s["alert"] is None
    s = step.note_start(s, at(2))
    assert s["alert"]["message"] == "runner restarted 3 times in 6 h"
    first = s["alert"]
    s = step.note_start(s, at(2.5))
    assert s["alert"] == first
    s = initial_state()
    for h in (0, 7, 14, 21):
        s = step.note_start(s, at(h))
    assert s["alert"] is None


def test_a_start_after_a_clean_stop_is_not_a_restart():
    # Starting by hand after a stop (bedtime, spare time, a reboot) is not a crash.
    s = initial_state()
    for h in (0, 1, 2, 3):
        s = step.note_start(s, at(h))
        s = step.set_status(s, "running", at(h))
        s = step.set_status(s, "stopped", at(h + 0.5))
    assert s["alert"] is None
    # Starts that find the state still `running` (the runner died) still count;
    # the first one here follows the last clean stop, so it does not.
    for h in (10, 11, 12):
        s = step.note_start(s, at(h))
        s = step.set_status(s, "running", at(h))
    assert s["alert"] is None
    s = step.note_start(s, at(13))
    assert s["alert"]["message"] == "runner restarted 3 times in 6 h"


def test_state_is_json_and_public():
    s = initial_state()
    s, _ = step.pick(s, [entry("t")], {"t"}, T0)
    s = step.note_start(s, T0)
    s = step.start(s, entry(), "abc", T0)
    s = step.begin_session(s, T0)
    s = step.touch(s, at(1), {"step": 1, "tokens_seen": 2, "tokens_per_second": 3.0})
    s, _ = step.after_session(s, session(0, 2), at(2))
    s = step.handed_off(s, "a0", at(3))
    assert json.loads(json.dumps(s)) == s
    blob = json.dumps(s)
    for bad in ("/home/", Path.home().name, socket.gethostname()):
        assert bad not in blob


def test_set_status_changes_only_the_status_and_its_time():
    s = running()
    s2 = step.set_status(s, "stopped", at(1))
    assert s2["status"] == "stopped" and s2["updated"] == "2026-12-04T11:00:00+00:00"
    rest = lambda x: {k: v for k, v in x.items() if k not in ("status", "updated")}  # noqa: E731
    assert rest(s2) == rest(s)
    assert s["status"] == "running"
    with pytest.raises(ValueError):
        step.set_status(s, "done", at(1))


def test_close_session_records_only_the_end_and_exit_code():
    s = running()
    s2 = step.close_session(s, 0, at(2))
    assert s2["run"]["history"] == [{"session": 1, "start": "2026-12-04T10:00:00+00:00",
                                     "end": "2026-12-04T12:00:00+00:00", "exit_code": 0}]
    assert {k: v for k, v in s2["run"].items() if k != "history"} == \
        {k: v for k, v in s["run"].items() if k != "history"}
    assert s2["pending"] == [] and s2["status"] == "running"
    assert s["run"]["history"][-1]["end"] is None


def test_note_checkpoint_names_the_newest_and_is_never_cleared():
    s = running()
    assert "checkpoint" not in s["run"]
    s = step.note_checkpoint(s, None, at(1))
    assert s["run"]["checkpoint"] is None
    s = step.note_checkpoint(s, "step-000000020.pt", at(2))
    assert s["run"]["checkpoint"] == "step-000000020.pt" and s["updated"] == "2026-12-04T12:00:00+00:00"
    s2 = step.note_checkpoint(s, None, at(3))       # a run with a checkpoint never starts over
    assert s2["run"]["checkpoint"] == "step-000000020.pt"
    assert step.note_checkpoint(initial_state(), "step-000000020.pt", at(4))["run"] is None


def test_a_session_left_open_is_closed_as_a_crash():
    s = running()                           # the runner died mid-session: end null
    s2, outcome = step.close_open_session(s, 5_000_000, at(3))
    assert outcome == "retry" and s2["status"] == "running"
    assert s2["run"]["history"] == [{"session": 1, "start": "2026-12-04T10:00:00+00:00",
                                     "end": "2026-12-04T13:00:00+00:00", "exit_code": None}]
    assert s2["run"]["crash_streak"] == 1 and s2["run"]["tokens_seen"] == 5_000_000
    assert s["run"]["history"][-1]["end"] is None
    assert step.close_open_session(s2, 9, at(4)) == (s2, None)         # closed: untouched
    assert step.close_open_session(initial_state(), 0, at(4)) == (initial_state(), None)
    started = step.start(initial_state(), entry(), "abc", T0)          # no session yet
    assert step.close_open_session(started, 0, at(4)) == (started, None)


def test_a_run_that_kills_the_runner_every_time_fails_after_max_crashes():
    s = running()
    outcomes = []
    for i in range(MAX_CRASHES):
        s, outcome = step.close_open_session(s, 0, at(i + 1))
        outcomes.append(outcome)
        if s["run"]:
            s = step.begin_session(s, at(i + 1.5))
    assert outcomes == ["retry", "retry", "failed"]
    assert s["run"] is None and s["status"] == "idle"
    assert s["done"][-1]["failed"] is True and s["done"][-1]["export"] is False
    assert [h["exit_code"] for h in s["done"][-1]["history"]] == [None, None, None]
    assert s["alert"]["message"] == ("a0: gave up after 3 crashes in a row (the runner died "
                                     "mid-session)")
