"""The local runner's loop: train the local queue on the owner's GPU, one run at a time.

One pass: pull master; retry pending hand-offs; take the live run, or pick the
next queued one (idling when there is none); check the disk and the GPU before
anything starts; pin a new run to master's commit; pre-flight (data, worktree,
configs, imports, checkpoint); train one session; decide; hand off through the
scratch bucket. The state lives in memory, is pushed after every event, and a
failed push is never fatal: the next push carries the whole state.

A trainer whose log.jsonl stops changing for STALL is killed and counted as a
crash; a crash waits CRASH_BACKOFF before the next session; a session the
runner itself died in is closed as a crash at the next start.

Every dependency is a constructor argument (`python -m deluge.local run` wires
the real ones), so the tests drive the loop with fakes and a fake clock. A
hand-off upload is `upload(name, files, stopping) -> bool`: in production a
child process with a time limit (deluge/local/upload.py).

The state is public: messages carry run names, repo-relative config paths and
short commits, never a path on this machine.
"""

import json
import statistics
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from ..chain.session import tokens_seen
from ..vast import host
from . import CHAIN_STATE, QUEUE, RESULTS, VAST_STATE, step
from .process import TrainProcess, train_command
from .queue import load_queue, taken_names
from .step import Session

HEARTBEAT = timedelta(hours=6)
PENDING_ALERT = timedelta(hours=6)
MIN_FREE_GB = 20
IDLE_POLL = timedelta(minutes=30)
FETCH_ALERT = timedelta(hours=1)    # a fetch failing this long (not a checksum) alerts
RATE_RECORDS = 20               # step records in the median tokens/s
STALL = timedelta(minutes=30)   # log.jsonl unchanged this long: the trainer is hung
# the wait after a crash, by the crash streak (1, 2); MAX_CRASHES fails the run
CRASH_BACKOFF = (timedelta(minutes=10), timedelta(minutes=30))


def log(message: str) -> None:
    print(f"[local] {message}", flush=True)


def progress(log_path: Path) -> Optional[Dict[str, Any]]:
    """The last step record's step and tokens_seen, and the median tokens/s of the
    last RATE_RECORDS step records (Nones skipped); None before the first step."""
    steps = []
    if log_path.exists():
        for line in log_path.read_text().splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict) and record.get("event") == "step":
                steps.append(record)
    if not steps:
        return None
    rates = [r["tokens_per_second"] for r in steps[-RATE_RECORDS:]
             if r.get("tokens_per_second") is not None]
    return {"step": steps[-1].get("step"), "tokens_seen": steps[-1].get("tokens_seen"),
            "tokens_per_second": statistics.median(rates) if rates else None}


class Runner:
    def __init__(self, home: Path, clone,
                 upload: Callable[[str, List[Path], Callable[[], bool]], bool], *,
                 gpu_name: Callable[[], str],
                 free_gb: Callable[[Path], float],
                 fetch_data: Callable[[str, Path], Path],
                 process: Callable[..., TrainProcess],
                 import_check: Callable[[Path], Path],
                 now: Callable[[], datetime],
                 sleep: Callable[[float], None],
                 poll_seconds: float = 30):
        self.home = Path(home)
        self.clone = clone
        self.upload = upload
        self.gpu_name = gpu_name
        self.free_gb = free_gb
        self.fetch_data = fetch_data
        self.process = process
        self.import_check = import_check
        self.now = now
        self.sleep = sleep
        self.poll_seconds = poll_seconds
        self._poll = timedelta(seconds=poll_seconds)
        self.state = step.initial_state()
        self._stop = False
        self._idle = False                      # "idle" pushed since the last start
        self._data: Optional[Tuple[str, Path]] = None   # (repo, train.bin), checked
        self._overdue = set()                   # pending names alerted (once per process)
        self._failing: Optional[Tuple[datetime, bool]] = None   # fetch: (since, alerted)
        self._proc: Optional[TrainProcess] = None   # the live trainer, for request_stop

    def request_stop(self) -> None:
        """Safe from a signal handler: a flag, and the live trainer's stop() (one
        os.kill, idempotent), so the trainer starts saving even while the loop is
        busy in an upload."""
        self._stop = True
        proc = self._proc
        if proc is not None:
            proc.stop()

    def run(self) -> int:
        self.home.mkdir(parents=True, exist_ok=True)
        # pull first: a state edited on master while the runner was stopped is kept
        if not self.clone.pull():
            log("pull failed; reading the local copy of the state")
        self.state = step.note_start(self.clone.read_state(), self.now())
        self._push("runner started")
        self._close_open_session()
        while not self._stop:
            self._pass()
        run = self.state["run"]
        self.state = step.set_status(self.state, "stopped", self.now())
        self._push(f"stopped {run['name']}" if run else "stopped")
        return 0

    def _close_open_session(self) -> None:
        """A session the runner died in (power cut, SIGKILL) is a crash."""
        run = self.state["run"]
        if run is None:
            return
        tokens = tokens_seen(self._out(run["name"]) / host.LOG)
        self.state, outcome = step.close_open_session(self.state, tokens, self.now())
        if outcome is not None:
            self._push(f"{outcome} {run['name']}")

    # ---- one pass -------------------------------------------------------- #

    def _pass(self) -> None:
        if not self.clone.pull():
            log("pull failed; going on with the local copy")
        self._retry_pending()
        if self._stop:
            return
        entry = self._next_entry()
        if entry is None or self._stop or not self._resources_ok(entry):
            return
        if self.state["run"] is None and not self._start(entry):
            return
        ready = self._preflight()
        if ready is not None and not self._stop:
            self._session(*ready)

    def _next_entry(self) -> Optional[Dict[str, Any]]:
        """The live run's pinned entry (queue edits never reach it), else a pick."""
        if self.state["run"]:
            return self.state["run"]["entry"]
        queue, taken = self._queue()
        before = self.state["alert"]
        self.state, entry = step.pick(self.state, queue, taken, self.now())
        if self.state["alert"] != before:
            self._push("alert")
        if entry is not None:
            return entry
        if self.state["status"] != "idle":
            self.state = step.set_status(self.state, "idle", self.now())
        if not self._idle:
            self._push("idle")
            self._idle = True
        self._wait(IDLE_POLL)
        return None

    def _queue(self) -> Tuple[List[Dict[str, Any]], set]:
        try:
            taken = taken_names(self.clone.path / CHAIN_STATE, self.clone.path / VAST_STATE)
            results = self.clone.path / RESULTS     # exported runs, whoever trained them
            if results.is_dir():
                taken |= {p.name for p in results.iterdir() if p.is_dir()}
            return load_queue(self.clone.path / QUEUE), taken
        except Exception as error:  # noqa: BLE001 - a bad edit must not crash-loop the runner
            self._alert(f"queue or chain/Vast state unreadable: {self._public(error)}")
            return [], set()

    def _resources_ok(self, entry: Dict[str, Any]) -> bool:
        """Free disk, then the GPU model, before a run starts or resumes."""
        free = self.free_gb(self.home)
        if free < MIN_FREE_GB:
            self._alert(f"free disk {int(free)} GB < {MIN_FREE_GB} GB; no run starts")
        else:
            device = self._device()
            if host.gpu_matches(device, entry["gpu"]):
                return True
            self._alert(f"{entry['name']}: GPU is {device}, not {entry['gpu']}")
        self._wait(IDLE_POLL)
        return False

    def _device(self) -> str:
        try:
            return self.gpu_name() or "unknown"
        except Exception as error:  # noqa: BLE001 - e.g. no driver yet at boot
            log(f"no GPU name: {error!r}")
            return "unknown"

    def _start(self, entry: Dict[str, Any]) -> bool:
        commit = self.clone.head()
        if not commit:
            log("no head commit to pin a run to; trying again")
            self._wait(self._poll)
            return False
        self.state = step.start(self.state, entry, commit, self.now())
        self._idle = False
        self._push(f"start {entry['name']}")
        return True

    def _preflight(self) -> Optional[Tuple[Path, Path]]:
        """(worktree, train.bin) when the live run may train; else None, having
        waited or refused the run."""
        run = self.state["run"]
        name, entry, commit = run["name"], run["entry"], run["commit"]
        data = self._fetch(entry["data"].split(":", 1)[0])
        if data is None or self._stop:
            return None
        try:
            worktree = self.clone.worktree(commit, self.home / "worktrees" / name)
        except (ValueError, RuntimeError, OSError) as error:
            log(f"{name}: worktree at {commit}: {error}")
            return self._refuse(f"{name}: cannot check out {commit[:7]} into its worktree")
        root = worktree.resolve()
        for key in ("model", "train"):
            path = (worktree / entry[key]).resolve()
            if not (path.is_relative_to(root) and path.is_file()):
                return self._refuse(f"{name}: {entry[key]} not found at {commit[:7]}")
        try:
            where = Path(self.import_check(worktree)).resolve()
        except Exception as error:  # noqa: BLE001 - it cannot train either way
            log(f"{name}: import check failed: {error}")     # not public: may hold paths
            return self._refuse(f"{name}: cannot import deluge at {commit[:7]}")
        if not where.is_relative_to(root):
            return self._refuse(f"{name}: imports deluge from outside its worktree")
        saved = run.get("checkpoint")
        if saved and host.newest_checkpoint(self._out(name)) is None:
            # never start over from step 0 once a checkpoint was saved
            return self._refuse(f"{name}: saved {saved} but its run directory holds "
                                f"no checkpoint")
        return worktree, data

    def _fetch(self, repo: str) -> Optional[Path]:
        """train.bin, fetched and checked once per process (one data dir: a
        different repo fetches again)."""
        if self._data is not None and self._data[0] == repo:
            return self._data[1]
        try:
            train = Path(self.fetch_data(repo, self.home / "data"))
        except ValueError as error:
            self._failing = None
            self._alert(f"{repo}: data failed its checksums: {self._public(error)}")
            self._wait(IDLE_POLL)
            return None
        except Exception as error:  # noqa: BLE001 - no network yet: wait, never crash
            log(f"fetching {repo} failed ({error!r}); trying again")
            now = self.now()
            since, alerted = self._failing or (now, False)
            if not alerted and now - since > FETCH_ALERT:
                # the type only: the text may hold a URL with a token
                self._alert(f"{repo}: data fetch failing since "
                            f"{since.isoformat(timespec='seconds')}: {type(error).__name__}")
                alerted = True
            self._failing = (since, alerted)
            self._wait(self._poll)
            return None
        self._failing = None
        self._data = (repo, train)
        return train

    # ---- a session ------------------------------------------------------- #

    def _session(self, worktree: Path, data: Path) -> None:
        run = self.state["run"]
        name, entry = run["name"], run["entry"]
        out = self._out(name)
        started = self.now()
        self.state = step.set_status(step.begin_session(self.state, started), "running",
                                     started)
        self._push(f"session {self.state['run']['sessions']} of {name}")
        proc = self.process(train_command(entry, worktree, data, out), worktree,
                            out / "train.out", f"deluge-local: training {name}")
        code = self._train(name, proc, out, started)
        now = self.now()
        self.state = step.note_checkpoint(self.state, self._newest(out), now)
        if code == step.DONE and not (out / host.FINAL_EVAL).is_file():
            # the exporter needs it: never hand off without it
            self.state = step.refuse(step.close_session(self.state, code, now),
                                     f"{name}: exited 0 without {host.FINAL_EVAL}; "
                                     f"not handed off", now)
            self._push(f"refused {name}")
            return
        session = Session(exit_code=code, tokens_seen=tokens_seen(out / host.LOG),
                          stop_requested=self._stop, started=started)
        self.state, outcome = step.after_session(self.state, session, now)
        if outcome == "stopped":
            return                              # run() pushes "stopped <name>"
        self._push(f"{outcome} {name}")
        if outcome == "handoff":
            self._retry_pending()
        elif outcome == "retry":
            # not straight back: a crash at start would otherwise spin through the limit
            self._wait(CRASH_BACKOFF[min(self.state["run"]["crash_streak"],
                                         len(CRASH_BACKOFF)) - 1])

    def _train(self, name: str, proc, out: Path, started: datetime) -> int:
        try:
            proc.start()
        except Exception as error:  # noqa: BLE001 - a crash, not a crash-looping runner
            log(f"{name}: the trainer did not start: {error!r}")
            return 1
        self._proc = proc
        try:
            return self._watch(name, proc, out, started)
        finally:
            self._proc = None

    def _watch(self, name: str, proc, out: Path, started: datetime) -> int:
        if not proc.inhibited:
            self._alert(f"{name}: no sleep block (systemd-inhibit failed); the PC may suspend")
        beat = started + HEARTBEAT
        while proc.poll() is None:
            if self._stop:
                proc.stop()                     # the trainer saves, then exits 2
                break
            if self._stalled(out, started):
                proc.kill()                     # a hang ignores SIGTERM; wait() reaps it
                self._alert(f"{name}: no training progress for "
                            f"{int(STALL.total_seconds() // 60)} min; killed the trainer")
                break
            if self.now() >= beat:
                self._heartbeat(out)
                beat = self.now() + HEARTBEAT
            self.sleep(self.poll_seconds)
        return proc.wait()

    def _stalled(self, out: Path, started: datetime) -> bool:
        """log.jsonl (one record a step) unchanged for STALL, counted from the
        later of the session's start and the file's mtime."""
        last = started
        try:
            written = datetime.fromtimestamp((out / host.LOG).stat().st_mtime, timezone.utc)
        except OSError:                         # no log yet
            written = None
        if written is not None and written > last:
            last = written
        return self.now() - last >= STALL

    def _heartbeat(self, out: Path) -> None:
        now = self.now()
        self.state = step.note_checkpoint(step.touch(self.state, now, progress(out / host.LOG)),
                                          self._newest(out), now)
        self._push("heartbeat")
        self._retry_pending()

    # ---- hand-offs ------------------------------------------------------- #

    def _retry_pending(self) -> None:
        for record in list(self.state["pending"]):
            if self._stop:
                return                          # never begin an upload after a stop
            name = record["name"]
            if self._upload(name):
                self.state = step.handed_off(self.state, name, self.now())
                self._push(f"handed off {name}")
            elif self._stop:
                return                          # cut short by the stop: no alert now
            elif (name not in self._overdue and self.now()
                  - datetime.fromisoformat(record["finished"]) > PENDING_ALERT):
                self._overdue.add(name)
                self._alert(f"{name}: hand-off pending since {record['finished']}")

    def _upload(self, name: str) -> bool:
        out = self._out(name)
        files = [out / host.FINAL_EVAL, out / host.LOG, self.home / "data" / "provenance.json",
                 host.newest_checkpoint(out)]
        if any(f is None or not f.is_file() for f in files):
            log(f"{name}: a hand-off file is missing from {out} or the data dir")
            return False
        began = self.now()
        ok = self.upload(name, files, lambda: self._stop)
        log(f"{name}: hand-off upload {'done' if ok else 'failed'} after "
            f"{(self.now() - began).total_seconds():.0f} s")
        return ok

    # ---- helpers --------------------------------------------------------- #

    def _out(self, name: str) -> Path:
        return self.home / "runs" / name

    @staticmethod
    def _newest(out: Path) -> Optional[str]:
        checkpoint = host.newest_checkpoint(out)
        return checkpoint.name if checkpoint is not None else None

    def _refuse(self, why: str) -> None:
        """Fail the live run with an alert; None, for _preflight to return."""
        name = self.state["run"]["name"]
        self.state = step.refuse(self.state, why, self.now())
        self._push(f"refused {name}")
        return None

    def _alert(self, message: str) -> None:
        """Set and push an alert, unless it is the alert already set."""
        alert = self.state["alert"]
        if alert is not None and alert["message"] == message:
            return
        self.state = step.set_alert(self.state, message, self.now())
        self._push("alert")

    def _push(self, message: str) -> None:
        if not self.clone.push_state(self.state, message):
            log(f"push of {message!r} failed; the next push carries the state")

    def _wait(self, duration: timedelta) -> None:
        """Sleep in poll_seconds slices, ending early on a stop. With a live run,
        a heartbeat push whenever `updated` is HEARTBEAT old, so a long wait (low
        disk, wrong GPU, data, a crash backoff) never reads as a silent PC."""
        end = self.now() + duration
        while not self._stop:
            self._keep_fresh()
            left = (end - self.now()).total_seconds()
            if left <= 0:
                return
            self.sleep(min(self.poll_seconds, left))

    def _keep_fresh(self) -> None:
        if self.state["run"] is None:
            return
        now = self.now()
        try:
            if now - datetime.fromisoformat(self.state["updated"]) < HEARTBEAT:
                return
        except (TypeError, ValueError):         # never set, or unreadable: refresh it
            pass
        self.state = step.touch(self.state, now)
        self._push("heartbeat")

    def _public(self, error: Exception) -> str:
        """An error's text without this machine's paths: the state is public."""
        text = str(error)
        for root in (self.clone.path, self.home):
            text = text.replace(f"{root}/", "").replace(str(root), ".")
        home = str(Path.home())
        return text.replace(f"{home}/", "~/").replace(home, "~")
