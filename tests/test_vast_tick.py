"""tick.tick against a fake Vast and a fake scratch: the I/O around decide(), not decide().

No test here reaches the real vastai CLI, the Hub or the network.
"""

import base64
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

from deluge.chain.step import DONE, MAX_API_ERRORS, NO_GPU, RESUMABLE
from deluge.chain.step import initial_state as chain_initial_state
from deluge.vast import tick as tick_module
from deluge.vast.api import Instance, Offer, VastError
from deluge.vast.bootstrap import ENTRYPOINT, decode_spec
from deluge.vast.step import initial_state
from deluge.vast.tick import tick

NOW = datetime(2026, 12, 2, 12, 7, tzinfo=timezone.utc)
COMMIT = "0123456789abcdef0123456789abcdef01234567"
REPO = "heylain/Deluge"
TOKEN = "hf_hostTokenThatMustNeverLeak0123456789"
DATA_TOKEN = "hf_dataTokenThatMustNeverLeak9876543210"
IMAGE = "pytorch/pytorch@sha256:" + "9" * 64
ROOT = Path(__file__).resolve().parents[1]
CONFIG = {"label": "deluge", "image": IMAGE, "disk_gb": 40, "max_dph": 0.60,
          "scratch_bucket": "HeyLain/deluge-scratch", "upload_minutes": 30,
          "offline_hours": 2, "slack_minutes": 30, "max_wrong_gpu": 3, "low_balance": 1.0}


def iso(t):
    return t.isoformat(timespec="seconds")


def entry(name, hours=3.9, data="HeyLain/deluge-long4k:train.bin"):
    return {"name": name, "model": "configs/model/screen.yaml",
            "train": "configs/train/m1.yaml", "data": data, "gpu": "RTX 5070 Ti",
            "num_gpus": 1, "micro_batch": 2, "hours": hours, "export": True}


def offer(id, dph, machine_id):
    return Offer(id=id, dph=dph, machine_id=machine_id, gpu_name="RTX 5070 Ti", num_gpus=1)


def live_run(name, instance_id, machine_id=7, dph=0.35, session=1, at=NOW - timedelta(hours=1),
             **overrides):
    """A run holding instance `instance_id`, as an earlier tick left it."""
    run = {"name": name, "run_id": f"{name}@{iso(NOW - timedelta(days=1))}",
           "commit": COMMIT, "entry": {**entry(name), "model_impl": "deluge.model:build"},
           "session": session, "first": session == 1, "instance_id": instance_id,
           "machine_id": machine_id, "dph": dph, "launched_at": iso(at),
           "limit_hours": 7.8, "last_tokens": 0, "crash_streak": 0, "wrong_gpu": 0,
           "offline_since": None, "exclude_machines": [], "halted": False,
           "handed_off": session > 1, "waiting_since": None, "wait_reported": False,
           "history": [{"session": session, "instance_id": instance_id,
                        "machine_id": machine_id, "dph": dph, "image": IMAGE,
                        "launched_at": iso(at)}]}
    run.update(overrides)
    return run


def instance_of(run, status="running"):
    return Instance(id=run["instance_id"], status=status, label=f"deluge-{run['name']}",
                    machine_id=run["machine_id"], dph=run["dph"])


def report(run, exit_code, tokens):
    """The session.json host.main uploads for the run's current session."""
    return {"run_id": run["run_id"], "session": run["session"], "exit_code": exit_code,
            "tokens_seen": tokens, "checkpoint": tokens > 0,
            "vast": {"instance_id": run["instance_id"], "machine_id": run["machine_id"]}}


class FakeVast:
    """VastCLI's surface. A destroyed instance leaves the list unless its id is in `keep`."""

    def __init__(self, balance=10.0, offers=(), instances=(), keep=(), create_error=None,
                 destroy_error=None, read_error=None):
        self.credit, self.offer_list = balance, list(offers)
        self.live = {inst.id: inst for inst in instances}
        self.keep = set(keep)
        self.create_error, self.destroy_error, self.read_error = (
            create_error, destroy_error, read_error)
        self.calls, self.created, self.listings = [], [], 0
        self.next_id = 7000

    def balance(self):
        if self.read_error:
            raise self.read_error
        return self.credit

    def instances(self, label):
        self.listings += 1
        if self.read_error:
            raise self.read_error
        return [inst for inst in self.live.values() if inst.label.startswith(label + "-")]

    def offers(self, gpu, num_gpus, config):
        self.calls.append(("offers", gpu))
        return sorted(self.offer_list, key=lambda o: o.dph)

    def create(self, offer_id, image, disk_gb, label, env, entrypoint):
        self.calls.append(("create", label))
        if self.create_error:
            raise self.create_error
        self.next_id += 1
        chosen = next(o for o in self.offer_list if o.id == offer_id)
        self.created.append({"offer_id": offer_id, "image": image, "disk_gb": disk_gb,
                             "label": label, "env": env, "entrypoint": entrypoint,
                             "id": self.next_id})
        self.live[self.next_id] = Instance(id=self.next_id, status="loading", label=label,
                                           machine_id=chosen.machine_id, dph=chosen.dph)
        return self.next_id

    def destroy(self, instance_id):
        self.calls.append(("destroy", instance_id))
        if instance_id not in self.keep:
            self.live.pop(instance_id, None)
        if self.destroy_error:
            raise self.destroy_error

    def destroyed(self):
        return [arg for call, arg in self.calls if call == "destroy"]


class FakeScratch:
    def __init__(self, sessions=None, error=None):
        self.sessions, self.error, self.reads = dict(sessions or {}), error, []

    def session(self, name):
        self.reads.append(name)
        if self.error:
            raise self.error
        return self.sessions.get(name)


@pytest.fixture
def files(tmp_path):
    state = tmp_path / "state.json"
    state.write_text(json.dumps(initial_state(), indent=2) + "\n")
    queue = tmp_path / "runs.yaml"
    queue.write_text("runs: []\n")
    chain = tmp_path / "chain-state.json"
    chain.write_text(json.dumps(chain_initial_state(), indent=2) + "\n")
    return state, queue, chain


def write_queue(files, *entries):
    files[1].write_text(yaml.safe_dump({"runs": list(entries)}))


def write_state(files, *runs, **overrides):
    state = initial_state()
    state["runs"] = {run["name"]: run for run in runs}
    state.update(overrides)
    files[0].write_text(json.dumps(state, indent=2) + "\n")


def read_state(files):
    return json.loads(files[0].read_text())


def run_tick(files, vast, scratch=None, command="tick", now=NOW, sleeps=None):
    state, queue, chain = files
    sleep = sleeps.append if sleeps is not None else (lambda seconds: None)
    return tick(vast, scratch or FakeScratch(), state, queue, chain, CONFIG, now, command,
                COMMIT, TOKEN, data_token=DATA_TOKEN, repo=REPO, sleep=sleep)


# ---- launches -------------------------------------------------------------------- #

def test_launches_cheapest_allowed_offer_per_run(files):
    write_queue(files, entry("a0"), entry("a1"), entry("a2"))
    vast = FakeVast(offers=[offer(31, 0.70, 3), offer(21, 0.25, 2), offer(11, 0.30, 1)])
    code, message = run_tick(files, vast)
    # Cheapest first, one offer per run, and never one over max_dph: a2 waits.
    assert [c["offer_id"] for c in vast.created] == [21, 11]
    assert code == 0 and message.startswith("vast: launched a0")
    first = vast.created[0]
    assert (first["label"], first["image"], first["disk_gb"], first["entrypoint"]) == (
        "deluge-a0", IMAGE, 40, ENTRYPOINT)
    runs = read_state(files)["runs"]
    assert (runs["a0"]["instance_id"], runs["a0"]["machine_id"], runs["a0"]["dph"]) == (
        vast.created[0]["id"], 2, 0.25)
    assert (runs["a1"]["instance_id"], runs["a1"]["machine_id"], runs["a1"]["dph"]) == (
        vast.created[1]["id"], 1, 0.30)
    assert runs["a0"]["launched_at"] == iso(NOW)
    assert runs["a2"]["instance_id"] is None and runs["a2"]["history"] == []


def test_refuses_all_launches_when_unaffordable(files, capsys):
    # Live 7.8 h x $0.35 = $2.73. Each new run alone fits $6 (+ 7.8 h x $0.25 = $1.95);
    # both together ($6.63) do not, so neither is launched.
    held = live_run("held", 101)
    write_state(files, held)
    write_queue(files, entry("a0"), entry("a1"))
    vast = FakeVast(balance=6.0, offers=[offer(21, 0.25, 2), offer(22, 0.25, 3)],
                    instances=[instance_of(held)])
    code, message = run_tick(files, vast)
    assert code == 1 and vast.created == []
    err = capsys.readouterr().err
    assert "balance $6.00" in err and "$6.63 needed" in err
    runs = read_state(files)["runs"]
    assert runs["a0"]["instance_id"] is None and runs["a1"]["instance_id"] is None
    assert runs["held"]["instance_id"] == 101


def test_excluded_machine_never_rented(files):
    # Row 10: session 1 found no 5070 Ti on machine 7, so machine 7 is excluded --
    # even though it offers the cheapest GPU again.
    run = live_run("a0", 101, machine_id=7)
    write_state(files, run)
    vast = FakeVast(offers=[offer(70, 0.20, 7), offer(71, 0.21, 7), offer(80, 0.30, 8)],
                    instances=[instance_of(run, "exited")])
    scratch = FakeScratch({"a0": report(run, NO_GPU, 0)})
    code, _ = run_tick(files, vast, scratch)
    assert code == 0 and [c["offer_id"] for c in vast.created] == [80]
    state = read_state(files)["runs"]["a0"]
    assert state["exclude_machines"] == [7] and state["machine_id"] == 8
    assert vast.destroyed() == [101]


def test_run_without_an_allowed_offer_waits(files, capsys):
    write_queue(files, entry("a0"))
    vast = FakeVast(offers=[offer(31, 0.61, 3)])
    code, message = run_tick(files, vast)
    assert code == 0 and vast.created == []
    run = read_state(files)["runs"]["a0"]
    assert run["instance_id"] is None
    assert (run["waiting_since"], run["wait_reported"]) == (iso(NOW), False)
    assert "no RTX 5070 Ti offer" in capsys.readouterr().out
    # Recorded once as started; the next tick asks again and changes nothing.
    assert run_tick(files, vast, now=NOW + timedelta(minutes=30)) == (0, None)


def waiting_run(name="a0", since=None, **overrides):
    """A run between sessions with no instance yet, waiting for an offer since `since`."""
    return live_run(name, None, machine_id=None, dph=None, launched_at=None, history=[],
                    waiting_since=None if since is None else iso(since), **overrides)


def test_no_offer_waits_silently_under_max_offer_wait(files):
    write_state(files, waiting_run(since=NOW))
    vast = FakeVast(offers=[])
    later = NOW + timedelta(hours=tick_module.MAX_OFFER_WAIT_HOURS) - timedelta(minutes=1)
    assert run_tick(files, vast, now=later) == (0, None)
    assert read_state(files)["runs"]["a0"]["wait_reported"] is False


def test_no_offer_for_max_offer_wait_fails_once(files, capsys):
    assert tick_module.MAX_OFFER_WAIT_HOURS == 6
    write_state(files, waiting_run(since=NOW))
    vast = FakeVast(offers=[])
    at = NOW + timedelta(hours=6)
    code, message = run_tick(files, vast, now=at)
    assert code == 1 and vast.created == []
    err = capsys.readouterr().err
    assert "a0:" in err and "no RTX 5070 Ti offers on Vast at any price" in err
    assert "a typo in gpu?" in err and "a typo in gpu?" in message
    run = read_state(files)["runs"]["a0"]
    assert (run["waiting_since"], run["wait_reported"]) == (iso(NOW), True)
    # Said once per wait: the next ticks stay quiet while it keeps waiting.
    assert run_tick(files, vast, now=at + timedelta(minutes=30)) == (0, None)
    assert run_tick(files, vast, now=at + timedelta(hours=6)) == (0, None)


def test_no_allowed_offer_names_what_ruled_each_out(files, capsys):
    write_state(files, waiting_run(since=NOW - timedelta(hours=7), exclude_machines=[7, 8]))
    vast = FakeVast(offers=[offer(31, 0.61, 3), offer(32, 0.90, 4), offer(33, 0.20, 7),
                            offer(34, 0.30, 8), offer(35, 0.65, 8)])
    code, _ = run_tick(files, vast)
    assert code == 1
    err = capsys.readouterr().err
    assert "Vast lists 5 RTX 5070 Ti offers" in err
    assert "3 over max_dph $0.6/h" in err and "2 on machines this run excludes" in err
    assert "a typo" not in err


def test_a_successful_launch_ends_the_wait(files):
    write_state(files, waiting_run(since=NOW - timedelta(hours=9), wait_reported=True))
    vast = FakeVast(offers=[offer(21, 0.25, 2)])
    code, _ = run_tick(files, vast)
    run = read_state(files)["runs"]["a0"]
    assert code == 0 and run["instance_id"] == vast.created[0]["id"]
    assert (run["waiting_since"], run["wait_reported"]) == (None, False)


def test_a_failed_offer_search_is_a_fail_and_starts_no_wait(files, capsys):
    write_state(files, waiting_run())
    vast = FakeVast()

    def broken(gpu, num_gpus, config):
        raise VastError("vastai search offers: HTTP 503: down")

    vast.offers = broken
    code, _ = run_tick(files, vast)
    assert code == 1 and "the offer search failed" in capsys.readouterr().err
    assert read_state(files)["runs"]["a0"]["waiting_since"] is None


def test_state_unchanged_means_no_message(files):
    run = live_run("a0", 101)
    write_state(files, run)
    before = files[0].read_text()
    vast = FakeVast(instances=[instance_of(run, "running")])
    assert run_tick(files, vast) == (0, None)
    assert files[0].read_text() == before and vast.calls == []


def test_destroy_runs_even_when_launch_fails(files, capsys):
    write_queue(files, entry("a0"))
    stray = Instance(id=999, status="running", label="deluge-zz", machine_id=3, dph=0.4)
    vast = FakeVast(offers=[offer(21, 0.25, 2)], instances=[stray],
                    create_error=VastError("vastai create instance: HTTP 400: no such ask"))
    code, message = run_tick(files, vast)
    assert code == 1
    assert [call for call, _ in vast.calls] == ["destroy", "offers", "create"]
    assert 999 not in vast.live
    assert "no such ask" in capsys.readouterr().err
    run = read_state(files)["runs"]["a0"]
    assert run["instance_id"] is None and run["session"] == 1 and run["history"] == []


def test_a_fail_from_decide_never_skips_a_destroy(files):
    # decide() can put a Fail before a Destroy (row 5); every Destroy still runs.
    run = live_run("a0", 101)
    write_state(files, run)
    vast = FakeVast(offers=[offer(21, 0.25, 2)], instances=[instance_of(run, "stopped")])
    code, _ = run_tick(files, vast)
    assert code == 1 and vast.destroyed() == [101]
    assert read_state(files)["runs"]["a0"]["exclude_machines"] == [7]


def test_an_out_of_credit_sweep_destroys_though_its_fail_comes_first(files):
    # Row 5 with balance under low_balance: decide lists the Fail before the Destroy.
    run = live_run("a0", 101)
    write_state(files, run)
    vast = FakeVast(balance=0.5, instances=[instance_of(run, "stopped")])
    code, _ = run_tick(files, vast)
    assert code == 1 and vast.destroyed() == [101]
    assert read_state(files)["status"] == "halted"


def test_names_live_or_done_in_kaggle_chain_are_taken(files, capsys):
    chain = chain_initial_state()
    chain["done"] = [{"name": "smoke"}]
    chain.update(status="running", run={"name": "rehearse-m1"})
    files[2].write_text(json.dumps(chain))
    write_queue(files, entry("smoke"), entry("rehearse-m1"), entry("fresh"))
    vast = FakeVast(offers=[offer(21, 0.25, 2), offer(22, 0.26, 3), offer(23, 0.27, 4)])
    code, _ = run_tick(files, vast)
    assert code == 1 and [c["label"] for c in vast.created] == ["deluge-fresh"]
    err = capsys.readouterr().err
    assert "smoke: the name is taken" in err and "rehearse-m1: the name is taken" in err
    state = read_state(files)
    assert set(state["runs"]) == {"fresh"}
    assert sorted(state["refused"]) == ["rehearse-m1", "smoke"]


def test_host_token_goes_in_env_not_in_spec(files, capsys):
    write_queue(files, entry("a0"))
    vast = FakeVast(offers=[offer(21, 0.25, 28078)])
    _, message = run_tick(files, vast)
    env = vast.created[0]["env"]
    assert set(env) == {"DELUGE_BOOT_B64", "DELUGE_RUN_B64", "HF_TOKEN", "HF_DATA_TOKEN"}
    assert env["HF_TOKEN"] == TOKEN
    assert env["HF_DATA_TOKEN"] == DATA_TOKEN
    spec = decode_spec(env["DELUGE_RUN_B64"])
    boot = base64.b64decode(env["DELUGE_BOOT_B64"]).decode()
    for token in (TOKEN, DATA_TOKEN):
        assert token not in json.dumps(spec) and token not in boot
    run = read_state(files)["runs"]["a0"]
    assert spec == {
        "run": {**entry("a0"), "model_impl": "deluge.model:build", "commit": COMMIT,
                "run_id": run["run_id"]},
        "session": 1, "first": True, "repo": REPO,
        "scratch_bucket": "HeyLain/deluge-scratch", "data_repo": "HeyLain/deluge-long4k",
        "machine_id": 28078, "upload_minutes": 30, "deadline_minutes": 7.8 * 60 - 20}
    assert "timeout --kill-after=5m 468m" in boot      # limit_hours x 60
    out = capsys.readouterr()
    for token in (TOKEN, DATA_TOKEN):
        assert token not in out.out + out.err + message + files[0].read_text()


@pytest.mark.parametrize("name, token", [("HF_TOKEN", TOKEN), ("HF_DATA_TOKEN", DATA_TOKEN)])
def test_host_token_never_printed_from_a_create_error(files, capsys, name, token):
    write_queue(files, entry("a0"))
    vast = FakeVast(offers=[offer(21, 0.25, 2)],
                    create_error=VastError(f"vastai create instance exited 1: -e {name}={token}"))
    code, message = run_tick(files, vast)
    out = capsys.readouterr()
    assert code == 1 and token not in out.out + out.err + (message or "")


def test_synthetic_run_has_no_data_repo(files):
    write_queue(files, entry("a0", data="synthetic"))
    vast = FakeVast(offers=[offer(21, 0.25, 2)])
    run_tick(files, vast)
    assert decode_spec(vast.created[0]["env"]["DELUGE_RUN_B64"])["data_repo"] is None


# ---- observing ------------------------------------------------------------------ #

def test_reads_session_for_every_live_run(files):
    # a0's bootstrap finished, yet its instance still reads `running` (Task 0, V11):
    # only session.json says so.
    a0, a1 = live_run("a0", 101), live_run("a1", 102, machine_id=8)
    waiting = live_run("a2", None, machine_id=None, dph=None, at=NOW, launched_at=None,
                       history=[])
    write_state(files, a0, a1, waiting)
    vast = FakeVast(offers=[offer(21, 0.25, 2)],
                    instances=[instance_of(a0, "running"), instance_of(a1, "loading")])
    scratch = FakeScratch({"a0": report(a0, DONE, 5000)})
    code, message = run_tick(files, vast, scratch)
    assert sorted(scratch.reads) == ["a0", "a1", "a2"]
    state = read_state(files)
    assert code == 0 and [r["name"] for r in state["done"]] == ["a0"]
    assert vast.destroyed() == [101] and "a0" not in state["runs"]
    assert "done a0" in message and "destroyed a0 (101)" in message


def test_history_records_each_launch(files):
    write_queue(files, entry("a0"))
    vast = FakeVast(offers=[offer(21, 0.25, 2)])
    run_tick(files, vast)
    first = read_state(files)["runs"]["a0"]
    # The spec asks for the offer to be recorded: offer_id is the one rented.
    assert first["history"] == [{"session": 1, "instance_id": 7001, "offer_id": 21,
                                 "machine_id": 2, "dph": 0.25, "image": IMAGE,
                                 "launched_at": iso(NOW)}]
    # Session 1 ends resumable with progress, and its instance has gone: relaunch.
    vast.live.clear()
    vast.offer_list = [offer(22, 0.28, 4)]
    later = NOW + timedelta(hours=8)
    scratch = FakeScratch({"a0": report(first, RESUMABLE, 4096)})
    code, message = run_tick(files, vast, scratch, now=later)
    run = read_state(files)["runs"]["a0"]
    assert code == 0 and run["session"] == 2 and run["instance_id"] == 7002
    assert run["history"] == first["history"] + [
        {"session": 2, "instance_id": 7002, "offer_id": 22, "machine_id": 4, "dph": 0.28,
         "image": IMAGE, "launched_at": iso(later)}]
    assert message.startswith("vast: launched a0 (session 2)")


# ---- destroys ------------------------------------------------------------------- #

def test_unconfirmed_destroy_fails_loudly(files, capsys):
    stray = Instance(id=999, status="running", label="deluge-zz", machine_id=3, dph=0.4)
    vast = FakeVast(instances=[stray], keep={999})
    sleeps = []
    code, message = run_tick(files, vast, sleeps=sleeps)
    assert code == 1 and vast.destroyed() == [999]
    assert "destroy not confirmed" in capsys.readouterr().err
    # The read, then three listings 20 s apart.
    assert vast.listings == 4 and sleeps == [20, 20]
    assert message is None          # nothing in the state changed: row 12 retries it


def test_destroy_confirmed_on_a_later_listing(files):
    stray = Instance(id=999, status="running", label="deluge-zz", machine_id=3, dph=0.4)
    vast = FakeVast(instances=[stray], keep={999})
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        vast.live.pop(999, None)        # the destroy lands while the tick waits

    state, queue, chain = files
    code, _ = tick(vast, FakeScratch(), state, queue, chain, CONFIG, NOW, "tick", COMMIT,
                   TOKEN, data_token=DATA_TOKEN, repo=REPO, sleep=sleep)
    assert code == 0 and sleeps == [20] and vast.listings == 3


def test_destroy_error_on_vanished_instance_is_fine(files, capsys):
    # The instance destroyed itself between the read and the destroy, so the call
    # errors; it is absent from the list, and that is what counts.
    run = live_run("a0", 101)
    write_state(files, run)
    vast = FakeVast(instances=[instance_of(run, "running")],
                    destroy_error=VastError("vastai destroy instance: HTTP 404: no such instance"))
    code, message = run_tick(files, vast, FakeScratch({"a0": report(run, DONE, 5000)}))
    assert code == 0 and vast.destroyed() == [101]
    assert [r["name"] for r in read_state(files)["done"]] == ["a0"]
    assert "destroy not confirmed" not in capsys.readouterr().err


# ---- API errors (Ruling 19) ----------------------------------------------------- #

@pytest.mark.parametrize("vast_error, scratch_error", [
    (VastError("vastai show user: HTTP 503: down"), None),
    (AttributeError("'str' object has no attribute 'get'"), None),
    (None, OSError("hub unreachable")),
])
def test_read_errors_count_then_fail(files, capsys, vast_error, scratch_error):
    run = live_run("a0", 101)
    write_state(files, run)
    write_queue(files, entry("a1"))
    vast = FakeVast(offers=[offer(21, 0.25, 2)], instances=[instance_of(run, "exited")],
                    read_error=vast_error)
    scratch = FakeScratch(error=scratch_error)
    codes = [run_tick(files, vast, scratch)[0] for _ in range(MAX_API_ERRORS)]
    assert codes == [0] * (MAX_API_ERRORS - 1) + [1]
    state = read_state(files)
    assert state["api_errors"] == MAX_API_ERRORS
    assert set(state["runs"]) == {"a0"} and state["runs"]["a0"] == run    # nothing else
    assert [c for c in vast.calls if c[0] != "offers"] == []
    assert str(vast_error or scratch_error) in capsys.readouterr().err
    # Reads that succeed reset the count.
    vast.read_error = scratch.error = None
    run_tick(files, vast, scratch)
    assert read_state(files)["api_errors"] == 0


@pytest.mark.parametrize("command", ["halt", "resume"])
def test_a_halt_or_resume_on_a_failed_read_fails_loudly(files, capsys, command):
    run = live_run("a0", 101)
    write_state(files, run, status="active" if command == "halt" else "halted")
    before = read_state(files)
    vast = FakeVast(instances=[instance_of(run)], read_error=VastError("HTTP 503: down"))
    code, message = run_tick(files, vast, command=command)
    assert code == 1
    state = read_state(files)
    assert state["api_errors"] == 1
    assert state["status"] == ("halted" if command == "halt" else before["status"])
    assert {**state, "status": None, "api_errors": 0} == {**before, "status": None,
                                                         "api_errors": 0}
    assert [c for c in vast.calls if c[0] in ("destroy", "create")] == []
    err = capsys.readouterr().err
    assert f"{command} not done: Vast/scratch reads failed" in err
    assert "dispatch it again" in err and "HTTP 503" in err


def test_a_tick_on_a_failed_read_still_exits_0_below_the_limit(files):
    code, _ = run_tick(files, FakeVast(read_error=VastError("HTTP 503")), command="tick")
    assert code == 0 and read_state(files)["status"] == "active"


def test_an_api_error_names_its_count_in_the_message(files):
    _, message = run_tick(files, FakeVast(read_error=VastError("HTTP 503")))
    assert message == f"vast: Vast API error 1/{MAX_API_ERRORS}"


READER = "hf_readerTokenThatMustNeverLeak0123"
VAST_KEY = "vastKeyThatMustNeverLeak0123456789abcdef"


@pytest.mark.parametrize("command", ["tick", "halt"])
@pytest.mark.parametrize("secret, vast_error, scratch_error", [
    (READER, None, OSError(f"401 Unauthorized for Bearer {READER}")),
    (VAST_KEY, VastError(f"vastai show user exited 1: bad key {VAST_KEY}"), None),
], ids=["hf_token", "vast_api_key"])
def test_read_errors_never_leak_a_secret(files, capsys, monkeypatch, command, secret,
                                         vast_error, scratch_error):
    # Ruling 35: the commit message goes to a public repo, and the log is public too.
    monkeypatch.setenv("HF_TOKEN", READER)
    monkeypatch.setenv("VAST_API_KEY", VAST_KEY)
    monkeypatch.setenv("HF_HOST_TOKEN", TOKEN)
    monkeypatch.setenv("HF_DATA_TOKEN", DATA_TOKEN)
    run = live_run("a0", 101)
    write_state(files, run, api_errors=MAX_API_ERRORS - 1)    # this read's Fail is in it
    vast = FakeVast(instances=[instance_of(run)], read_error=vast_error)
    code, message = run_tick(files, vast, FakeScratch(error=scratch_error), command=command)
    out = capsys.readouterr()
    assert code == 1 and "***" in message and "***" in out.err
    for text in (out.out, out.err, message, files[0].read_text()):
        assert secret not in text


def test_errors_after_the_reads_never_leak_a_secret(files, capsys, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", READER)
    monkeypatch.setenv("VAST_API_KEY", VAST_KEY)
    stray = Instance(id=999, status="running", label="deluge-zz", machine_id=3, dph=0.4)
    write_queue(files, entry("a0"))
    vast = FakeVast(offers=[offer(21, 0.25, 2)], instances=[stray], keep={999},
                    create_error=VastError(f"HTTP 400 {READER} {VAST_KEY}"),
                    destroy_error=VastError(f"HTTP 500 {VAST_KEY}"))
    code, message = run_tick(files, vast)
    out = capsys.readouterr()
    assert code == 1
    for text in (out.out, out.err, message):
        assert READER not in text and VAST_KEY not in text


# ---- the queue ------------------------------------------------------------------ #

def test_a_broken_queue_does_not_stall_live_runs(files, capsys):
    run = live_run("a0", 101)
    write_state(files, run)
    files[1].write_text("runs:\n  - name: Bad_Name\n")
    vast = FakeVast(instances=[instance_of(run, "running")])
    code, _ = run_tick(files, vast, FakeScratch({"a0": report(run, DONE, 5000)}))
    assert code == 1 and "queue" in capsys.readouterr().err
    assert [r["name"] for r in read_state(files)["done"]] == ["a0"]


def test_a_halted_watcher_does_not_read_the_queue(files):
    write_state(files, status="halted")
    files[1].write_text("runs:\n  - name: Bad_Name\n")
    assert run_tick(files, FakeVast()) == (0, None)


def test_committed_state_file_has_the_state_schema():
    # Live, like the chain's: only its shape is fixed. api_errors and refused
    # appear only once a tick has needed them.
    committed = json.loads((ROOT / ".github/vast/state.json").read_text())
    assert set(initial_state()) <= set(committed) <= set(initial_state()) | {
        "api_errors", "refused"}


# ---- the CLI ---------------------------------------------------------------------- #

def test_cli_wires_the_environment_into_the_tick(files, tmp_path, monkeypatch, capsys):
    huggingface_hub = pytest.importorskip("huggingface_hub")

    state, queue, chain = files
    write_queue(files, entry("a0"))
    config = tmp_path / "vast.yaml"
    config.write_text((ROOT / "configs/vast/vast.yaml").read_text())
    vast = FakeVast(offers=[offer(21, 0.25, 2)])
    hub_tokens = []

    class FakeHfApi:
        def __init__(self, token=None):
            hub_tokens.append(token)

    monkeypatch.setattr(tick_module, "VastCLI", lambda: vast)
    monkeypatch.setattr(huggingface_hub, "HfApi", FakeHfApi)
    monkeypatch.setattr(tick_module, "Scratch", lambda bucket, api: FakeScratch())
    monkeypatch.setenv("GITHUB_REPOSITORY", REPO)
    monkeypatch.setenv("HF_TOKEN", "hf_readerToken")
    monkeypatch.setenv("HF_HOST_TOKEN", TOKEN)
    monkeypatch.setenv("HF_DATA_TOKEN", DATA_TOKEN)
    message_file = tmp_path / "message"
    code = tick_module.main(["--state", str(state), "--queue", str(queue),
                             "--config", str(config), "--chain-state", str(chain),
                             "--commit", COMMIT, "--message-file", str(message_file)])
    assert code == 0 and hub_tokens == ["hf_readerToken"]
    assert vast.created[0]["env"]["HF_TOKEN"] == TOKEN
    assert vast.created[0]["env"]["HF_DATA_TOKEN"] == DATA_TOKEN
    assert decode_spec(vast.created[0]["env"]["DELUGE_RUN_B64"])["repo"] == REPO
    assert message_file.read_text().startswith("vast: launched a0")
    out = capsys.readouterr()
    assert TOKEN not in out.out + out.err and DATA_TOKEN not in out.out + out.err
    assert "hf_readerToken" not in out.out + out.err


def test_cli_never_prints_a_secret_from_a_read_error(files, tmp_path, monkeypatch, capsys):
    huggingface_hub = pytest.importorskip("huggingface_hub")
    state, queue, chain = files
    run = live_run("a0", 101)
    write_state(files, run, api_errors=MAX_API_ERRORS - 1)
    config = tmp_path / "vast.yaml"
    config.write_text((ROOT / "configs/vast/vast.yaml").read_text())
    vast = FakeVast(read_error=VastError(f"bad key {VAST_KEY}, token {READER}"))
    monkeypatch.setattr(tick_module, "VastCLI", lambda: vast)
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda token=None: None)
    monkeypatch.setattr(tick_module, "Scratch", lambda bucket, api: FakeScratch())
    monkeypatch.setenv("GITHUB_REPOSITORY", REPO)
    monkeypatch.setenv("HF_TOKEN", READER)
    monkeypatch.setenv("HF_HOST_TOKEN", TOKEN)
    monkeypatch.setenv("HF_DATA_TOKEN", DATA_TOKEN)
    monkeypatch.setenv("VAST_API_KEY", VAST_KEY)
    message_file = tmp_path / "message"
    code = tick_module.main(["--state", str(state), "--queue", str(queue),
                             "--config", str(config), "--chain-state", str(chain),
                             "--commit", COMMIT, "--message-file", str(message_file)])
    out = capsys.readouterr()
    assert code == 1 and "***" in message_file.read_text()
    for text in (out.out, out.err, message_file.read_text()):
        assert READER not in text and VAST_KEY not in text


@pytest.mark.parametrize("missing", ["GITHUB_REPOSITORY", "HF_TOKEN", "HF_HOST_TOKEN",
                                     "HF_DATA_TOKEN"])
def test_cli_refuses_to_run_without_its_environment(files, monkeypatch, capsys, missing):
    for var in ("GITHUB_REPOSITORY", "HF_TOKEN", "HF_HOST_TOKEN", "HF_DATA_TOKEN"):
        monkeypatch.setenv(var, REPO if var == "GITHUB_REPOSITORY" else TOKEN)
    monkeypatch.delenv(missing)
    with pytest.raises(SystemExit):
        tick_module.main(["--state", str(files[0])])
    err = capsys.readouterr().err
    assert missing in err and TOKEN not in err


def test_taken_names_includes_local_runs(tmp_path):
    chain = tmp_path / "chain.json"
    chain.write_text(json.dumps({"run": {"name": "c1"}, "done": [{"name": "c2"}]}))
    missing = tmp_path / "no-local.json"
    assert tick_module.taken_names(chain, missing) == {"c1", "c2"}
    local = tmp_path / "local.json"
    local.write_text(json.dumps({"run": {"name": "l1"}, "pending": [{"name": "l2"}],
                                 "done": [{"name": "l3"}]}))
    assert tick_module.taken_names(chain, local) == {"c1", "c2", "l1", "l2", "l3"}
