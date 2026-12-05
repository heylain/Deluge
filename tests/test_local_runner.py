"""The runner loop, driven entirely by fakes: no git, no network, no GPU and no
real sleeping. The fake clock moves only when the runner sleeps, and timers set
on it (`clock.at`) fire then, standing in for SIGTERM, a phone's queue edit or
the network coming back.
"""

import copy
import json
import os
import subprocess
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import pytest
import yaml

from deluge.local import QUEUE, step
from deluge.local.runner import Runner
from deluge.local.upload import ChildUpload
from deluge.local.step import initial_state
from deluge.vast import host

T0 = datetime(2026, 12, 4, 20, 0, 0, tzinfo=timezone.utc)
C1 = "c1" + "0" * 38
C2 = "c2" + "0" * 38
TOKENS = 262_144                    # per step
SAVE = timedelta(seconds=45)        # a stopped trainer's stop-point save
TREE = ("configs/m.yaml", "configs/t.yaml", "deluge/__init__.py")
HANDOFF = {"final_eval.json", "log.jsonl", "provenance.json", "step-000000080.pt"}


def iso(hours=0.0):
    return (T0 + timedelta(hours=hours)).isoformat(timespec="seconds")


def iso_min(minutes):
    return (T0 + timedelta(minutes=minutes)).isoformat(timespec="seconds")


def entry(name, **kw):
    e = {"name": name, "model": "configs/m.yaml", "train": "configs/t.yaml",
         "model_impl": "deluge.model:build", "data": "HeyLain/deluge-long4k:train.bin",
         "gpu": "RTX 5070 Ti", "micro_batch": 2, "export": True}
    e.update(kw)
    return e


def step_record(n, rate=40_000.0):
    return {"event": "step", "step": n, "tokens_seen": n * TOKENS, "tokens_per_second": rate}


class Clock:
    def __init__(self):
        self.t = T0
        self.slept = []
        self.timers = []

    def now(self):
        return self.t

    def at(self, hours, fn):
        self.timers.append((T0 + timedelta(hours=hours), fn))

    def sleep(self, seconds):
        assert seconds > 0
        self.slept.append(seconds)
        self.t += timedelta(seconds=seconds)
        assert self.t < T0 + timedelta(days=30), "runaway loop"
        due = [fn for when, fn in self.timers if when <= self.t]
        self.timers = [(when, fn) for when, fn in self.timers if when > self.t]
        for fn in due:
            fn()


class FakeClone:
    """The state file in memory; `pushes` holds what reached origin."""

    def __init__(self, world, path):
        self.world = world
        self.path = path
        self.state = initial_state()
        self.head_commit = C1
        self.missing = {}               # commit -> files absent from its tree
        self.pushes = []                # (message, state)
        self.attempts = []              # every push_state message
        self.fail_pushes = False
        self.pulls = 0
        self.worktrees = []             # the commit of every worktree() call
        self.upstream = None            # a state pushed to master by hand: the next pull lands it

    def pull(self):
        self.pulls += 1
        if self.upstream is not None:
            self.state, self.upstream = self.upstream, None
        return True

    def head(self):
        return self.head_commit

    def read_state(self):
        return copy.deepcopy({**initial_state(), **self.state})

    def worktree(self, commit, dest):
        self.worktrees.append(commit)
        dest = Path(dest)
        if dest.exists():
            at = (dest / "COMMIT").read_text()
            if at != commit:
                raise ValueError(f"{dest} exists at {at}, not {commit}")
            return dest
        for rel in TREE:
            if rel not in self.missing.get(commit, ()):
                (dest / rel).parent.mkdir(parents=True, exist_ok=True)
                (dest / rel).write_text("")
        (dest / "COMMIT").write_text(commit)
        return dest

    def push_state(self, state, message):
        self.state = copy.deepcopy(state)       # committed locally either way
        self.attempts.append(message)
        ok = not self.fail_pushes
        if ok:
            self.pushes.append((message, copy.deepcopy(state)))
        self.world.pushed(message)
        return ok


class FakeScratch:
    def __init__(self):
        self.uploads = []               # (name, {file names})
        self.fail_uploads = False
        self.on_upload = None           # called while an upload is in progress

    def upload(self, name, files):
        if self.on_upload:
            self.on_upload()
        if self.fail_uploads:
            raise OSError("scratch unreachable")
        self.uploads.append((name, {Path(f).name for f in files}))


@dataclass
class Script:
    """One session of the fake trainer."""
    code: int = 0                   # its exit code, unless stopped (then 2)
    steps: int = 80                 # step records 1..steps, and a checkpoint there
    hours: float = 1.0
    final: bool = True              # final_eval.json at exit 0
    checkpoint: bool = True         # step-<steps>.pt; False: crashed before the first
    inhibited: bool = True
    log: Optional[list] = None      # step records in place of 1..steps
    start_error: Optional[Exception] = None
    stall: Optional[float] = None   # hours after its start when log.jsonl stops changing
    every: float = 0                # minutes between log writes (0: at every poll)
    mute: bool = False              # hangs before it writes anything to log.jsonl


class FakeProcess:
    def __init__(self, world, cmd, cwd, log_path):
        self.world, self.cmd, self.cwd, self.log_path = world, cmd, Path(cwd), Path(log_path)
        self.out = Path(cmd[cmd.index("--out") + 1])
        self.name = self.out.name
        scripts = world.scripts.get(self.name, [])
        self.script = scripts.pop(0) if scripts else Script()
        self.inhibited = False
        self.began = False
        self.calls = 0                  # stop() calls
        self.signals = 0                # SIGTERMs delivered: at most one (TrainProcess.stop)
        self.saved_at = None            # when a stopped trainer exits
        self.killed_at = None           # when kill() ended it
        self.commit = None

    def start(self):
        s = self.script
        if s.start_error is not None:
            raise s.start_error
        self.began = True
        if self.world.on_start:
            self.world.on_start()
        self.commit = (self.cwd / "COMMIT").read_text()
        self.began_at = self.world.clock.now()
        self.ends = self.began_at + timedelta(hours=s.hours)
        self.inhibited = s.inhibited
        self.out.mkdir(parents=True, exist_ok=True)
        if s.mute:
            return
        records = s.log if s.log is not None else [step_record(n) for n in range(1, s.steps + 1)]
        with open(self.out / "log.jsonl", "a") as f:
            for record in records:
                f.write(json.dumps(record) + "\n")
        if s.steps and s.checkpoint:
            (self.out / f"step-{s.steps:09d}.pt").write_bytes(b"ckpt")

    def _logged(self, now):
        """log.jsonl's mtime, on the fake clock: the trainer's last write."""
        s = self.script
        if s.stall is not None:
            now = min(now, self.began_at + timedelta(hours=s.stall))
        if s.every:
            every = timedelta(minutes=s.every)
            now = self.began_at + every * ((now - self.began_at) // every)
        t = now.timestamp()
        os.utime(self.out / "log.jsonl", (t, t))

    def poll(self):
        now = self.world.clock.now()
        if self.killed_at is not None:
            return -9
        if self.saved_at is not None:
            return 2 if now >= self.saved_at else None
        if now < self.ends:
            if not self.script.mute:
                self._logged(now)
            return None
        return self.script.code

    def kill(self):
        if self.poll() is None and self.killed_at is None:
            self.killed_at = self.world.clock.now()

    def stop(self):
        self.calls += 1
        if self.poll() is None and not self.signals:
            self.signals += 1
            self.saved_at = self.world.clock.now() + SAVE

    def wait(self):
        if self.saved_at is not None:               # blocks while it saves
            self.world.clock.t = max(self.world.clock.t, self.saved_at)
        code = self.poll()
        assert code is not None, "wait() on a trainer still running and never stopped"
        if code == 0 and self.script.final:
            (self.out / "final_eval.json").write_text('{"full_loss": 6.4}\n')
        return code


class World:
    def __init__(self, tmp_path):
        self.tmp = tmp_path
        self.home = tmp_path / "home"
        self.clock = Clock()
        self.clone = FakeClone(self, tmp_path / "clone")
        self.scratch = FakeScratch()
        self.scripts = {}               # run name -> [Script], one per session
        self.procs = []                 # every FakeProcess made
        self.free = 300.0
        self.device = "NVIDIA GeForce RTX 5070 Ti"
        self.fetches = []
        self.fetch_errors = []
        self.on_fetch = None
        self.on_start = None            # called inside the trainer's start()
        self.deluge_at = None           # import_check's answer; None: in the worktree
        self.hooks = {"idle": self.stop}    # push message -> called after it
        self.runner = None
        self.queue(entry("r1"))

    def queue(self, *entries):
        f = self.clone.path / QUEUE
        f.parent.mkdir(parents=True, exist_ok=True)
        runs = [{k: v for k, v in e.items() if k != "model_impl"} for e in entries]
        f.write_text(yaml.safe_dump({"runs": runs}))

    def stop(self):
        self.runner.request_stop()

    def pushed(self, message):
        assert len(self.clone.attempts) < 500, "runaway pushes"
        hook = self.hooks.get(message)
        if hook:
            hook()

    def fetch(self, repo, dest):
        self.fetches.append(repo)
        if self.on_fetch:
            self.on_fetch()
        if self.fetch_errors:
            raise self.fetch_errors.pop(0)
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "train.bin").write_bytes(b"\0\0")
        (dest / "provenance.json").write_text("{}\n")
        return dest / "train.bin"

    def import_check(self, worktree):
        return self.deluge_at or worktree / "deluge" / "__init__.py"

    def process(self, cmd, cwd, log_path, why):
        proc = FakeProcess(self, cmd, cwd, log_path)
        self.procs.append(proc)
        return proc

    def upload(self, name, files, stopping):
        return host.upload(self.scratch, name, files)

    def run(self):
        self.runner = Runner(
            self.home, self.clone, self.upload, gpu_name=lambda: self.device,
            free_gb=lambda path: self.free, fetch_data=self.fetch, process=self.process,
            import_check=self.import_check, now=self.clock.now, sleep=self.clock.sleep,
            poll_seconds=30)
        assert self.runner.run() == 0
        return self.clone.state


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setattr(host, "BACKOFF_SECONDS", 0)
    return World(tmp_path)


def messages(world):
    return [m for m, _ in world.clone.pushes]


def pushed(world, message):
    return [s for m, s in world.clone.pushes if m == message]


def alerts(world):
    """Each alert set, once, in the order pushes carried it (what watch emails)."""
    seen = []
    for _, s in world.clone.pushes:
        if s["alert"] is not None and s["alert"] not in seen:
            seen.append(s["alert"])
    return [a["message"] for a in seen]


def started(world):
    return [p.name for p in world.procs if p.began]


def test_one_run_end_to_end(world):
    state = world.run()
    assert messages(world) == ["runner started", "start r1", "session 1 of r1",
                               "handoff r1", "handed off r1", "idle", "stopped"]
    assert world.scratch.uploads == [("r1", HANDOFF)]
    [record] = state["done"]
    assert record["platform"] == "local" and record["commit"] == C1
    assert [h["exit_code"] for h in record["history"]] == [0]
    assert state["pending"] == [] and state["run"] is None and state["alert"] is None
    assert state["status"] == "stopped"
    proc = world.procs[0]
    worktree = world.home / "worktrees" / "r1"
    assert proc.cwd == worktree and proc.commit == C1
    assert str(worktree / "configs/m.yaml") in proc.cmd
    assert proc.cmd[proc.cmd.index("--out") + 1] == str(world.home / "runs" / "r1")
    assert proc.cmd[-4:] == ["--micro-batch", "2", "--deadline-minutes", "0"]
    assert proc.log_path == world.home / "runs" / "r1" / "train.out"
    # public: no path of this machine anywhere in what was pushed
    assert "/" not in record["run_id"]
    assert str(world.tmp) not in json.dumps([s for _, s in world.clone.pushes])


def test_a_stop_during_training_is_resumed_on_the_pinned_commit(world):
    world.scripts["r1"] = [Script(steps=40, hours=10), Script(steps=80)]
    world.hooks = {}
    world.clock.at(1, world.stop)
    state = world.run()
    assert state["status"] == "stopped"
    assert messages(world)[-1] == "stopped r1"
    assert world.procs[0].signals == 1
    assert state["run"]["crash_streak"] == 0
    assert state["run"]["checkpoint"] == "step-000000040.pt"
    assert [h["exit_code"] for h in state["run"]["history"]] == [2]

    world.clone.head_commit = C2
    world.hooks = {"idle": world.stop}
    state = world.run()
    assert [p.commit for p in world.procs] == [C1, C1]
    assert set(world.clone.worktrees) == {C1}
    assert pushed(world, "session 2 of r1")[0]["run"]["crash_streak"] == 0
    [record] = state["done"]
    assert record["commit"] == C1 and record["sessions"] == 2
    assert [h["exit_code"] for h in record["history"]] == [2, 0]
    assert world.scratch.uploads == [("r1", HANDOFF)]


def test_a_stop_before_training_is_not_a_crash(world):
    world.on_fetch = world.stop
    state = world.run()
    assert world.procs == []
    run = state["run"]
    assert run["name"] == "r1" and run["sessions"] == 0 and run["history"] == []
    assert run["crash_streak"] == 0
    assert state["status"] == "stopped" and state["done"] == []
    assert messages(world) == ["runner started", "start r1", "stopped r1"]


def test_three_crashes_fail_the_run_and_the_queue_moves_on(world):
    world.queue(entry("r1"), entry("r2"))
    world.scripts["r1"] = [Script(code=1, steps=0, hours=0.5) for _ in range(3)]
    state = world.run()
    assert started(world) == ["r1", "r1", "r1", "r2"]
    failed, ok = state["done"]
    assert failed["name"] == "r1" and failed["failed"] is True and failed["export"] is False
    assert [h["exit_code"] for h in failed["history"]] == [1, 1, 1]
    assert alerts(world) == ["r1: gave up after 3 crashes in a row (last exit code 1)"]
    assert ok["name"] == "r2" and "failed" not in ok
    assert messages(world)[:9] == [
        "runner started", "start r1", "session 1 of r1", "retry r1", "session 2 of r1",
        "retry r1", "session 3 of r1", "failed r1", "start r2"]


def test_a_failed_upload_stays_pending_and_the_next_run_starts(world):
    world.queue(entry("r1"), entry("r2"))
    world.scripts["r2"] = [Script(hours=20)]        # 1 h to 21 h: heartbeats 7, 13, 19 h
    world.scratch.fail_uploads = True
    world.clock.at(15, lambda: setattr(world.scratch, "fail_uploads", False))
    state = world.run()
    assert [r["name"] for r in pushed(world, "start r2")[0]["pending"]] == ["r1"]
    assert alerts(world) == [f"r1: hand-off pending since {iso(1)}"]
    assert pushed(world, "handed off r1")[0]["updated"] == iso(19)    # a heartbeat's retry
    assert [name for name, _ in world.scratch.uploads] == ["r1", "r2"]
    assert [r["name"] for r in state["done"]] == ["r1", "r2"] and state["pending"] == []


def test_each_overdue_hand_off_alerts_once(world):
    world.queue(entry("r1"), entry("r2"), entry("r3"))
    world.scripts["r3"] = [Script(hours=20)]        # 2 h to 22 h: heartbeats 8, 14, 20 h
    world.scratch.fail_uploads = True
    world.clock.at(21, lambda: setattr(world.scratch, "fail_uploads", False))
    state = world.run()
    # at 20 h r2's alert is the current one; r1's must not be raised again
    assert alerts(world) == [f"r1: hand-off pending since {iso(1)}",
                             f"r2: hand-off pending since {iso(2)}"]
    assert [r["name"] for r in state["done"]] == ["r1", "r2", "r3"]


def test_a_missing_config_fails_the_run_without_training(world):
    world.clone.missing[C1] = {"configs/t.yaml"}
    state = world.run()
    assert world.procs == []
    assert alerts(world) == ["r1: configs/t.yaml not found at c100000"]
    [record] = state["done"]
    assert record["failed"] is True and record["sessions"] == 0
    assert messages(world) == ["runner started", "start r1", "refused r1", "idle", "stopped"]


def test_progress_without_a_checkpoint_is_refused(world):
    earlier = T0 - timedelta(days=1)
    s = step.begin_session(step.start(initial_state(), entry("r1"), C1, earlier), earlier)
    s = step.note_checkpoint(s, "step-000000040.pt", earlier + timedelta(hours=1))
    s, _ = step.after_session(s, step.Session(1, 40 * TOKENS, False, earlier),
                              earlier + timedelta(hours=1))
    world.clone.state = s                   # it saved a checkpoint; runs/r1/ is gone
    state = world.run()
    assert world.procs == []
    assert alerts(world) == ["r1: saved step-000000040.pt but its run directory holds "
                             "no checkpoint"]
    assert state["done"][0]["failed"] is True and state["run"] is None


def test_a_crash_before_the_first_checkpoint_retries_from_step_0(world):
    world.scripts["r1"] = [Script(code=1, steps=10, checkpoint=False, hours=0.2), Script()]
    state = world.run()
    [retry] = pushed(world, "retry r1")
    assert retry["run"]["checkpoint"] is None and retry["run"]["tokens_seen"] == 10 * TOKENS
    assert started(world) == ["r1", "r1"]
    [record] = state["done"]
    assert "failed" not in record and [h["exit_code"] for h in record["history"]] == [1, 0]
    assert alerts(world) == []


def test_three_crashes_before_the_first_checkpoint_still_fail_the_run(world):
    world.scripts["r1"] = [Script(code=1, steps=10, checkpoint=False, hours=0.2)
                           for _ in range(3)]
    state = world.run()
    [record] = state["done"]
    assert record["failed"] is True and [h["exit_code"] for h in record["history"]] == [1, 1, 1]
    assert alerts(world) == ["r1: gave up after 3 crashes in a row (last exit code 1)"]


def test_low_disk_alerts_and_starts_nothing(world):
    world.free = 12.7
    world.clock.at(2, lambda: setattr(world, "free", 300.0))
    state = world.run()
    assert alerts(world) == ["free disk 12 GB < 20 GB; no run starts"]
    assert messages(world)[:3] == ["runner started", "alert", "start r1"]
    assert pushed(world, "start r1")[0]["updated"] == iso(2)
    assert state["done"][0]["name"] == "r1"


def test_a_wrong_gpu_alerts_and_starts_nothing(world):
    world.device = "NVIDIA GeForce RTX 5070"
    world.hooks = {}
    world.clock.at(3, world.stop)
    state = world.run()
    assert alerts(world) == ["r1: GPU is NVIDIA GeForce RTX 5070, not RTX 5070 Ti"]
    assert world.procs == [] and state["run"] is None
    assert messages(world) == ["runner started", "alert", "stopped"]


def test_a_live_run_ignores_queue_edits(world):
    world.scripts["r1"] = [Script(code=1, steps=40, hours=1), Script(steps=80)]
    world.queue(entry("r1"))
    # mid-session, r1 is deleted from the queue and r2 put first
    world.clock.at(0.5, lambda: world.queue(entry("r2")))
    state = world.run()
    assert started(world) == ["r1", "r1", "r2"]
    assert [r["name"] for r in state["done"]] == ["r1", "r2"]
    assert state["done"][0]["sessions"] == 2 and "failed" not in state["done"][0]


def test_a_failed_push_does_not_stop_training(world):
    world.clone.fail_pushes = True

    def back_online():
        world.clone.fail_pushes = False
        world.stop()

    world.hooks = {"idle": back_online}
    world.run()
    assert world.clone.attempts[:6] == ["runner started", "start r1", "session 1 of r1",
                                        "handoff r1", "handed off r1", "idle"]
    assert world.scratch.uploads == [("r1", HANDOFF)]
    [(message, state)] = world.clone.pushes
    assert message == "stopped"
    assert [r["name"] for r in state["done"]] == ["r1"]


def test_idle_polls_and_picks_up_a_new_entry(world):
    world.queue()
    world.hooks = {"handed off r1": world.stop}
    world.clock.at(0.75, lambda: world.queue(entry("r1")))      # pushed from a phone
    state = world.run()
    assert messages(world)[:3] == ["runner started", "idle", "start r1"]
    assert pushed(world, "start r1")[0]["updated"] == iso(1)
    assert world.clock.slept[:120] == [30] * 120                # 2 x 30 min, in 30 s slices
    assert world.clone.pulls >= 3
    assert state["done"][0]["name"] == "r1"


def test_heartbeat_every_six_hours_while_training(world):
    records = [step_record(n, rate=None if n in (1, 25) else n * 1000.0)
               for n in range(1, 31)]
    world.scripts["r1"] = [Script(steps=30, hours=13, log=records)]
    world.run()
    beats = pushed(world, "heartbeat")
    assert [s["updated"] for s in beats] == [iso(6), iso(12)]
    # the median of the last 20 step records (11..30), Nones skipped
    assert beats[0]["run"]["progress"] == {"step": 30, "tokens_seen": 30 * TOKENS,
                                           "tokens_per_second": 20000.0}
    assert beats[0]["run"]["tokens_seen"] == 0          # changes only after the session


def test_a_failed_data_fetch_retries(world):
    world.fetch_errors = [OSError("network is unreachable"), RuntimeError("hub timed out")]
    state = world.run()
    assert len(world.fetches) == 3
    assert world.clock.slept[:2] == [30, 30]
    assert pushed(world, "session 1 of r1")[0]["updated"] == \
        (T0 + timedelta(seconds=60)).isoformat()
    assert all(s["alert"] is None for _, s in world.clone.pushes)
    [record] = state["done"]
    assert record["sessions"] == 1 and "failed" not in record


def test_run_notes_its_start(world):
    world.queue()
    world.clone.state = {**initial_state(), "restarts": [iso(-1)]}
    state = world.run()
    message, first = world.clone.pushes[0]
    assert message == "runner started"
    assert first["restarts"] == [iso(-1), iso(0)]
    assert state["restarts"] == [iso(-1), iso(0)]
    assert messages(world) == ["runner started", "idle", "stopped"]


def _deluge_elsewhere(world):
    world.deluge_at = world.tmp / "dev" / "Deluge" / "deluge" / "__init__.py"


def _deluge_broken(world):
    def import_check(worktree):
        raise subprocess.CalledProcessError(1, ["python", "-c", "import deluge"])
    world.import_check = import_check


def _stray_worktree(world):
    dest = world.home / "worktrees" / "r1"
    dest.mkdir(parents=True)
    (dest / "COMMIT").write_text(C2)


@pytest.mark.parametrize("arrange, why", [
    (_deluge_elsewhere, "r1: imports deluge from outside its worktree"),
    (_deluge_broken, "r1: cannot import deluge at c100000"),
    (_stray_worktree, "r1: cannot check out c100000 into its worktree"),
])
def test_a_run_that_cannot_train_its_pinned_code_is_refused(world, arrange, why):
    arrange(world)
    state = world.run()
    assert world.procs == []
    assert alerts(world) == [why]
    assert state["done"][0]["failed"] is True
    assert str(world.tmp) not in json.dumps(state)


def test_no_head_commit_pins_nothing_and_tries_again(world):
    world.clone.head_commit = ""                    # rev-parse failed
    world.clock.at(1 / 120, lambda: setattr(world.clone, "head_commit", C1))
    state = world.run()
    assert messages(world)[:2] == ["runner started", "start r1"]
    assert pushed(world, "start r1")[0]["updated"] == (T0 + timedelta(seconds=30)).isoformat()
    assert state["done"][0]["commit"] == C1


def test_data_failing_its_checksums_alerts_once_and_waits(world):
    world.fetch_errors = [ValueError("train.bin does not match checksums.json")
                          for _ in range(3)]
    state = world.run()
    assert alerts(world) == ["HeyLain/deluge-long4k: data failed its checksums: "
                             "train.bin does not match checksums.json"]
    assert pushed(world, "session 1 of r1")[0]["updated"] == iso(1.5)
    assert state["done"][0]["sessions"] == 1


def test_exit_0_without_final_eval_is_refused(world):
    world.scripts["r1"] = [Script(final=False)]
    state = world.run()
    assert world.scratch.uploads == []
    assert alerts(world) == ["r1: exited 0 without final_eval.json; not handed off"]
    [record] = state["done"]
    assert record["failed"] is True and state["pending"] == []
    assert record["history"] == [{"session": 1, "start": iso(0), "end": iso(1), "exit_code": 0}]


def test_no_sleep_block_alerts_and_training_goes_on(world):
    world.scripts["r1"] = [Script(inhibited=False)]
    state = world.run()
    assert alerts(world) == ["r1: no sleep block (systemd-inhibit failed); the PC may suspend"]
    assert state["done"][0]["name"] == "r1" and "failed" not in state["done"][0]


def test_a_stop_never_begins_an_upload(world):
    world.hooks = {"handoff r1": world.stop}
    state = world.run()
    assert world.scratch.uploads == []
    assert [r["name"] for r in state["pending"]] == ["r1"]
    assert state["status"] == "stopped" and messages(world)[-1] == "stopped"

    world.hooks = {"idle": world.stop}
    state = world.run()
    assert world.scratch.uploads == [("r1", HANDOFF)]
    assert state["pending"] == [] and state["done"][0]["name"] == "r1"


def test_a_broken_queue_alerts_and_idles(world):
    (world.clone.path / QUEUE).write_text("runs:\n  - name: r1\n")
    state = world.run()
    [message] = alerts(world)
    assert message.startswith(
        "queue or chain/Vast state unreadable: configs/local/runs.yaml: runs[0] is missing")
    assert str(world.tmp) not in message
    assert world.procs == [] and state["run"] is None
    assert messages(world) == ["runner started", "alert", "idle", "stopped"]


def test_a_trainer_that_cannot_start_counts_as_a_crash(world):
    world.scripts["r1"] = [Script(start_error=OSError("no such python")) for _ in range(3)]
    state = world.run()
    [record] = state["done"]
    assert record["failed"] is True
    assert [h["exit_code"] for h in record["history"]] == [1, 1, 1]


def test_a_data_fetch_failing_for_over_an_hour_alerts_once(world):
    # the error's text (a URL, maybe a token) never reaches the public state
    world.fetch_errors = [OSError("https://hf.co/x?token=hf_secret") for _ in range(150)]
    state = world.run()
    assert alerts(world) == [f"HeyLain/deluge-long4k: data fetch failing since {iso(0)}: OSError"]
    [alerting] = pushed(world, "alert")
    assert alerting["alert"]["time"] == (T0 + timedelta(minutes=60, seconds=30)).isoformat()
    assert len(world.fetches) == 151
    assert state["done"][0]["sessions"] == 1
    assert "hf_secret" not in json.dumps([s for _, s in world.clone.pushes])


def test_a_stop_during_a_heartbeat_upload_reaches_the_trainer_at_once(world):
    world.queue(entry("r1"), entry("r2"))
    world.scripts["r2"] = [Script(hours=10)]        # 1 h to 11 h: a heartbeat at 7 h
    world.scratch.fail_uploads = True               # r1 stays pending
    seen = []

    def stop_mid_upload():
        world.stop()                                # SIGTERM to the runner
        seen.append(world.procs[-1].signals)

    world.clock.at(2, lambda: setattr(world.scratch, "on_upload", stop_mid_upload))
    world.hooks = {}
    state = world.run()
    assert seen[0] == 1                             # before the upload returned
    assert state["status"] == "stopped" and state["run"]["name"] == "r2"
    assert [h["exit_code"] for h in state["run"]["history"]] == [2]
    assert messages(world)[-1] == "stopped r2"


@pytest.mark.parametrize("arrives", ["during training", "while the trainer starts"])
def test_a_stop_reaches_the_trainer_once_however_it_arrives(world, arrives):
    world.scripts["r1"] = [Script(hours=10)]
    world.hooks = {}
    if arrives == "during training":
        world.clock.at(1, world.stop)       # request_stop forwards it at once
    else:
        world.on_start = world.stop         # before request_stop can forward it
    state = world.run()
    [proc] = world.procs
    assert proc.signals == 1
    # forwarded, then the loop polled it again while it saved: a second call, no signal
    assert proc.calls == (2 if arrives == "during training" else 1)
    assert [h["exit_code"] for h in state["run"]["history"]] == [2]
    assert state["status"] == "stopped" and state["run"]["crash_streak"] == 0


def test_a_state_edit_pushed_while_stopped_survives_the_next_start(world):
    world.queue()
    world.clone.state = {**initial_state(), "status": "stopped",
                         "alert": {"message": "old news", "time": iso(-5)}}
    world.clone.upstream = {**world.clone.state, "alert": None, "skipped": ["x"]}
    world.run()
    [first] = pushed(world, "runner started")
    assert first["alert"] is None and first["skipped"] == ["x"]


# ---- the final review's fix wave ------------------------------------------- #

STALLED = "r1: no training progress for 30 min; killed the trainer"


def test_a_trainer_with_no_progress_for_30_min_is_killed_as_a_crash(world):
    world.scripts["r1"] = [Script(hours=100, stall=1.0), Script()]
    state = world.run()
    hung, resumed = world.procs
    assert hung.killed_at == T0 + timedelta(hours=1.5) and hung.signals == 0
    assert alerts(world) == [STALLED]
    [retry] = pushed(world, "retry r1")
    assert retry["run"]["history"][0]["exit_code"] == -9 and retry["run"]["crash_streak"] == 1
    assert resumed.killed_at is None
    [record] = state["done"]
    assert "failed" not in record and [h["exit_code"] for h in record["history"]] == [-9, 0]


def test_a_stall_counts_from_the_session_start_not_an_old_log(world):
    out = world.home / "runs" / "r1"
    out.mkdir(parents=True)
    (out / "log.jsonl").write_text("")
    old = (T0 - timedelta(days=2)).timestamp()
    os.utime(out / "log.jsonl", (old, old))              # left by an earlier session
    world.scripts["r1"] = [Script(hours=100, mute=True), Script()]
    world.run()
    assert world.procs[0].killed_at == T0 + timedelta(minutes=30)
    assert alerts(world) == [STALLED]


def test_a_slow_but_advancing_log_is_never_killed(world):
    world.scripts["r1"] = [Script(hours=5, every=29)]
    state = world.run()
    assert world.procs[0].killed_at is None
    assert alerts(world) == []
    assert [h["exit_code"] for h in state["done"][0]["history"]] == [0]


def test_crash_retries_wait_10_then_30_min(world):
    world.scripts["r1"] = [Script(code=1, steps=0, hours=0.5) for _ in range(3)]
    world.run()
    starts = [pushed(world, f"session {n} of r1")[0]["updated"] for n in (1, 2, 3)]
    assert starts == [iso_min(0), iso_min(30 + 10), iso_min(40 + 30 + 30)]


def test_a_stop_during_a_crash_backoff_ends_it_at_once(world):
    world.scripts["r1"] = [Script(code=1, steps=10, hours=0.5)]
    world.hooks = {"retry r1": world.stop}
    state = world.run()
    assert len(world.procs) == 1
    assert messages(world)[-2:] == ["retry r1", "stopped r1"]
    assert pushed(world, "stopped r1")[0]["updated"] == iso(0.5)
    assert state["run"]["crash_streak"] == 1


def test_a_name_with_results_in_the_clone_is_taken(world):
    world.queue(entry("r1"), entry("r2"))
    (world.clone.path / "docs/results/runs/r1").mkdir(parents=True)
    state = world.run()
    assert started(world) == ["r2"]
    assert alerts(world) == ["r1: name already used by the Kaggle chain, Vast or an "
                             "exported run; rename it"]
    assert [r["name"] for r in state["done"]] == ["r2"]


def _crashed_once(name="r1"):
    earlier = T0 - timedelta(hours=1)
    s = step.begin_session(step.start(initial_state(), entry(name), C1, earlier), earlier)
    s, outcome = step.after_session(s, step.Session(1, 0, False, earlier),
                                    earlier + timedelta(minutes=30))
    assert outcome == "retry" and s["status"] == "running"
    return s


def test_a_long_wait_with_a_live_run_keeps_the_state_fresh(world):
    world.clone.state = _crashed_once()
    world.free = 12.7
    world.clock.at(13, lambda: setattr(world, "free", 300.0))
    world.run()
    beats = pushed(world, "heartbeat")
    assert [b["updated"] for b in beats] == [iso(6), iso(12)]
    assert all(b["status"] == "running" and b["run"]["name"] == "r1" for b in beats)
    assert pushed(world, "session 2 of r1")[0]["updated"] == iso(13)


def test_a_wait_without_a_live_run_pushes_no_heartbeat(world):
    world.free = 12.7
    world.clock.at(13, lambda: setattr(world, "free", 300.0))
    world.run()
    assert pushed(world, "heartbeat") == []


def _open_session(world, crash_streak=0, tokens=0, steps=40):
    earlier = T0 - timedelta(hours=2)
    s = step.begin_session(step.start(initial_state(), entry("r1"), C1, earlier), earlier)
    s["run"]["crash_streak"], s["run"]["tokens_seen"] = crash_streak, tokens
    world.clone.state = s                   # the runner died mid-session: end null
    out = world.home / "runs" / "r1"
    out.mkdir(parents=True)
    (out / "log.jsonl").write_text("".join(json.dumps(step_record(n)) + "\n"
                                           for n in range(1, steps + 1)))
    (out / f"step-{steps:09d}.pt").write_bytes(b"ckpt")
    return earlier


def test_a_session_left_open_by_a_dead_runner_is_closed_as_a_crash(world):
    earlier = _open_session(world)
    state = world.run()
    assert messages(world)[:3] == ["runner started", "retry r1", "session 2 of r1"]
    [closed] = pushed(world, "retry r1")
    assert closed["run"]["history"] == [{"session": 1, "start": earlier.isoformat(),
                                         "end": iso(0), "exit_code": None}]
    assert closed["run"]["crash_streak"] == 1 and closed["run"]["tokens_seen"] == 40 * TOKENS
    [record] = state["done"]
    assert "failed" not in record and [h["exit_code"] for h in record["history"]] == [None, 0]


def test_a_run_that_kills_the_runner_every_time_fails_at_the_crash_limit(world):
    _open_session(world, crash_streak=2, tokens=40 * TOKENS)
    state = world.run()
    assert world.procs == []
    assert messages(world)[:2] == ["runner started", "failed r1"]
    assert alerts(world) == ["r1: gave up after 3 crashes in a row (the runner died "
                             "mid-session)"]
    assert state["done"][0]["failed"] is True and state["run"] is None


def test_public_text_names_no_home_directory(world):
    where = Path.home() / ".cache" / "huggingface" / "train.bin"
    world.fetch_errors = [ValueError(f"{where} does not match checksums.json")]
    world.run()
    assert alerts(world)[0] == ("HeyLain/deluge-long4k: data failed its checksums: "
                                "~/.cache/huggingface/train.bin does not match checksums.json")
    assert str(Path.home()) not in json.dumps([s for _, s in world.clone.pushes])


def test_an_import_check_failure_is_logged_not_published(world, capsys):
    def import_check(worktree):
        raise RuntimeError("import deluge failed (exit 1): ModuleNotFoundError: "
                           "No module named 'numpy' at /home/someone/x.py")
    world.import_check = import_check
    state = world.run()
    assert alerts(world) == ["r1: cannot import deluge at c100000"]
    assert "No module named 'numpy'" in capsys.readouterr().out
    assert "numpy" not in json.dumps([s for _, s in world.clone.pushes])
    assert state["done"][0]["failed"] is True


def test_a_hung_hand_off_upload_is_cut_off_and_stays_pending(world, tmp_path):
    hang = tmp_path / "hang"
    hang.write_text("#!/bin/sh\nexec sleep 60\n")
    hang.chmod(0o755)
    world.upload = ChildUpload("HeyLain/deluge-scratch", limit=timedelta(seconds=0.3),
                               python=str(hang))
    state = world.run()
    assert [r["name"] for r in state["pending"]] == ["r1"] and state["done"] == []
    assert messages(world)[-2:] == ["idle", "stopped"]


def test_each_upload_logs_its_duration(world, capsys):
    world.scratch.on_upload = lambda: world.clock.sleep(150)
    world.run()
    assert "r1: hand-off upload done after 150 s" in capsys.readouterr().out


def test_an_upload_sees_a_stop_at_once_and_raises_no_alert(world):
    seen = []

    def upload(name, files, stopping):
        seen.append(stopping())
        world.clock.sleep(7 * 3600)         # past the overdue limit before the stop lands
        world.stop()
        seen.append(stopping())
        return False

    world.upload = upload
    world.hooks = {}
    state = world.run()
    assert seen == [False, True]
    assert [r["name"] for r in state["pending"]] == ["r1"]
    assert alerts(world) == [] and messages(world)[-1] == "stopped"
