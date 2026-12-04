"""One tick of the Vast watcher: observe, decide, act, record.

Run by .github/workflows/vast.yml every 30 minutes. The decision is
deluge.vast.step's; this module only does the I/O around it, as
deluge/chain/orchestrate.py does for the Kaggle chain. It writes the state file
only when the state changed, so that file's git history reads as the watcher's
log, and a failed push is never recorded as a live instance (row 12 destroys
an instance whose record was lost).

Within one tick, every Destroy runs and is confirmed before any launch, and a
Fail never skips either: each Fail is printed and the tick exits 1 at the end.
Exit status 1 means something needs a human: the failed workflow run is what
emails you. Otherwise 0.
"""

import argparse
import base64
import copy
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set, Tuple

from ..chain.step import MAX_API_ERRORS
from .api import Offer, VastCLI
from .bootstrap import ENTRYPOINT, encode_spec, render_bootstrap
from .queue import load_config, load_queue
from .scratch import Scratch
from .step import COMMANDS, Destroy, Fail, Launch, _iso, affordable, decide

STATE = Path(".github/vast/state.json")
QUEUE = Path("configs/vast/runs.yaml")
CONFIG = Path("configs/vast/vast.yaml")
CHAIN_STATE = Path(".github/chain/state.json")
LOCAL_STATE = Path(".github/local/state.json")
# `destroy` prints nothing either way (Task 0, V3): the list says when it is done.
CONFIRM_LISTINGS = 3
CONFIRM_WAIT_SECONDS = 20
# The trainer stops this long before the bootstrap's hard limit, to save and upload.
DEADLINE_MARGIN_MINUTES = 20
# Every value of these is redacted from what the tick prints and commits (Ruling 35):
# the repo, its commit messages and its workflow logs are public.
SECRETS = ("HF_HOST_TOKEN", "HF_DATA_TOKEN", "HF_TOKEN", "VAST_API_KEY")
# A run with no allowed offer for this long is reported, once per wait (Ruling 34):
# a typo in `gpu` matches nothing and would otherwise wait in silence.
MAX_OFFER_WAIT_HOURS = 6


def taken_names(chain_state_path: Path,
                local_state_path: Path = LOCAL_STATE) -> Set[str]:
    """Every name done or live in the Kaggle chain or the local runner: never launched here.

    The local runner's live run, its pending hand-offs and its done runs all count;
    a missing local state file adds nothing.
    """
    chain = json.loads(Path(chain_state_path).read_text())
    names = {record["name"] for record in chain["done"]}
    if chain["run"] is not None:
        names.add(chain["run"]["name"])
    local_path = Path(local_state_path)
    if local_path.exists():
        local = json.loads(local_path.read_text())
        names.update(record["name"] for record in local.get("done") or [])
        names.update(record["name"] for record in local.get("pending") or [])
        if local.get("run"):
            names.add(local["run"]["name"])
    return names


def api_error(state: dict, reason: str) -> Tuple[dict, Optional[Fail]]:
    """A read failed. Change nothing else; fail once at the threshold.

    As deluge.chain.step.api_error, with a missing count read as 0.
    """
    s = copy.deepcopy(state)
    s["api_errors"] = s.get("api_errors", 0) + 1
    if s["api_errors"] == MAX_API_ERRORS:
        return s, Fail(f"Vast or scratch reads failing for {MAX_API_ERRORS} ticks in a "
                       f"row: {reason}")
    return s, None


def tick(api: VastCLI, scratch: Scratch, state_path: Path, queue_path: Path,
         chain_state_path: Path, config: dict, now: datetime, command: str,
         commit: Optional[str], host_token: str, *, data_token: str, repo: str,
         sleep: Callable[[float], None] = time.sleep) -> Tuple[int, Optional[str]]:
    state_path = Path(state_path)
    state = json.loads(state_path.read_text())
    work = _Tick(api, scratch, config, now, host_token, data_token, repo, sleep)
    new = work.run(state, queue_path, chain_state_path, command, commit)

    message = None
    if new != state:
        state_path.write_text(json.dumps(new, indent=2) + "\n")
        message = work.redact(describe(state, new, work.launched, work.destroyed,
                                       work.fails))
    for fail in work.fails:
        work.say(f"[vast] needs attention: {fail.reason}", err=True)
    return (1 if work.fails else 0), message


class _Tick:
    """One tick's I/O, and what it did: the runs launched, the instances destroyed, the Fails."""

    def __init__(self, api, scratch, config: dict, now: datetime, host_token: str,
                 data_token: str, repo: str, sleep: Callable[[float], None]):
        self.api, self.scratch, self.config, self.now = api, scratch, config, now
        self.host_token, self.data_token = host_token, data_token
        self.repo, self.sleep = repo, sleep
        self.launched: List[str] = []
        self.destroyed: List[str] = []
        self.fails: List[Fail] = []

    def redact(self, text: str) -> str:
        """Every secret's value as ***: the two instance tokens given, and each of SECRETS.

        Read from the environment at each call, as VastCLI._redact reads its key,
        so no caller can leave one out. Longest first, in case one holds another.
        """
        values = {self.host_token, self.data_token, *(os.environ.get(var) for var in SECRETS)}
        for value in sorted(filter(None, values), key=len, reverse=True):
            text = text.replace(value, "***")
        return text

    def say(self, text: str, err: bool = False) -> None:
        """Print one line of the tick's log, redacted."""
        print(self.redact(text), file=sys.stderr if err else sys.stdout)

    def run(self, state: dict, queue_path: Path, chain_state_path: Path, command: str,
            commit: Optional[str]) -> dict:
        # Every live run's session.json, whatever its instance's status: a finished
        # or crashed bootstrap can still read `running` (Task 0, V11).
        try:
            balance = self.api.balance()
            instances = self.api.instances(self.config["label"])
            sessions = {name: self.scratch.session(name) for name in state["runs"]}
        except Exception as error:      # noqa: BLE001 - any read failure (Ruling 19)
            # The state keeps only a count, so the workflow log is the one place
            # the reason for ticks 1..MAX_API_ERRORS-1 survives.
            reason = f"{type(error).__name__}: {error}"
            self.say(f"[vast] read failed: {reason}", err=True)
            new, fail = api_error(state, reason)
            if fail is not None:
                self.fails.append(fail)
            if command != "tick":
                # Green would hide that nothing was done (Ruling 23).
                self.fails.append(Fail(f"{command} not done: Vast/scratch reads failed "
                                       f"({reason}); dispatch it again"))
                if command == "halt":
                    new["status"] = "halted"    # no reads needed; ticks launch nothing
            return new
        if state.get("api_errors"):
            state = {**state, "api_errors": 0}

        new, actions = decide(state, self._queue(state, queue_path, command), instances,
                              sessions, taken_names(chain_state_path), balance, self.now,
                              command, commit, self.config)
        self.fails += [a for a in actions if isinstance(a, Fail)]
        labels = {inst.id: inst.label for inst in instances}
        self._destroy([a for a in actions if isinstance(a, Destroy)], labels)
        self._launch(new, [a for a in actions if isinstance(a, Launch)], balance)
        return new

    # ---- observing ------------------------------------------------------------ #

    def _queue(self, state: dict, queue_path: Path, command: str) -> List[dict]:
        """The queue, when the watcher could start a run from it (rows 1-2).

        A broken queue is a Fail, never a crash: a typo in a new entry must not
        stall the runs in flight.
        """
        active = command == "resume" or (command == "tick" and state["status"] == "active")
        if not active:
            return []
        try:
            return load_queue(queue_path)
        except Exception as error:      # noqa: BLE001 - ConfigError, YAML, missing file
            self.fails.append(Fail(f"the vast queue did not load, so no new run starts "
                                   f"until it is fixed: {error}"))
            return []

    # ---- acting ------------------------------------------------------------------ #

    def _destroy(self, destroys: List[Destroy], labels: Dict[int, str]) -> None:
        """Destroy each, then list until each is absent: absent is done, whatever the call said."""
        if not destroys:
            return
        for action in destroys:
            self.say(f"[vast] destroying {action.instance_id}: {action.why}")
            try:
                self.api.destroy(action.instance_id)
            except Exception as error:  # noqa: BLE001 - the list decides
                # An instance that already destroyed itself may make the call error.
                self.say(f"[vast] destroy {action.instance_id} errored: {error}", err=True)
        pending = {action.instance_id for action in destroys}
        for listing in range(CONFIRM_LISTINGS):
            if listing:
                self.sleep(CONFIRM_WAIT_SECONDS)
            try:
                listed = {inst.id for inst in self.api.instances(self.config["label"])}
            except Exception as error:  # noqa: BLE001 - unconfirmed, not an outage
                self.say(f"[vast] listing to confirm destroys failed: {error}", err=True)
                continue
            pending &= listed
            if not pending:
                break
        prefix = self.config["label"] + "-"
        for action in destroys:
            if action.instance_id not in pending:
                name = labels.get(action.instance_id, "")[len(prefix):] or "?"
                self.destroyed.append(f"{name} ({action.instance_id})")
        if pending:
            # Rows 12, 13 and 17 of the next tick try again.
            self.fails.append(Fail(f"destroy not confirmed: instance(s) "
                                   f"{', '.join(map(str, sorted(pending)))} still listed "
                                   f"after {CONFIRM_LISTINGS} listings"))

    def _launch(self, state: dict, launches: List[Launch], balance: float) -> None:
        """Rent the cheapest allowed offer for each run, all or none by the balance."""
        chosen: List[Tuple[dict, Offer]] = []
        for action in launches:
            run = state["runs"][action.name]
            offer = self._cheapest(run, {o.id for _, o in chosen})
            if offer is not None:
                chosen.append((run, offer))
        if not chosen:
            return
        new = [(run["limit_hours"], offer.dph) for run, offer in chosen]
        if not affordable(state, new, balance):
            live = sum(run["limit_hours"] * run["dph"] for run in state["runs"].values()
                       if run["instance_id"] is not None)
            needed = live + sum(hours * dph for hours, dph in new)
            self.fails.append(Fail(
                f"balance ${balance:.2f}, but ${needed:.2f} needed for every live and new "
                f"run at its time limit; launched none of "
                f"{', '.join(run['name'] for run, _ in chosen)}. Top up; the next tick "
                f"tries again"))
            return
        for run, offer in chosen:
            self._create(run, offer)

    def _cheapest(self, run: dict, taken_offers: Set[int]) -> Optional[Offer]:
        entry = run["entry"]
        try:
            offers = self.api.offers(entry["gpu"], entry["num_gpus"], self.config)
        except Exception as error:      # noqa: BLE001 - this run waits; the others go on
            self.fails.append(Fail(f"{run['name']}: the offer search failed: {error}"))
            return None
        allowed = [o for o in offers if o.dph <= self.config["max_dph"]
                   and o.machine_id not in run["exclude_machines"]
                   and o.id not in taken_offers]
        if not allowed:
            self.say(f"[vast] {run['name']}: no {entry['gpu']} offer at or under "
                     f"${self.config['max_dph']}/h on an allowed machine; it waits")
            self._no_offer(run, offers, taken_offers)
            return None
        return min(allowed, key=lambda o: o.dph)

    def _no_offer(self, run: dict, offers: List[Offer], taken_offers: Set[int]) -> None:
        """Time the run's wait for an offer; past MAX_OFFER_WAIT_HOURS, Fail once."""
        if run["waiting_since"] is None:
            run["waiting_since"] = _iso(self.now)
        waited = self.now - datetime.fromisoformat(run["waiting_since"])
        if waited < timedelta(hours=MAX_OFFER_WAIT_HOURS) or run["wait_reported"]:
            return
        run["wait_reported"] = True
        gpu, max_dph = run["entry"]["gpu"], self.config["max_dph"]
        if not offers:
            why = f"no {gpu} offers on Vast at any price — a typo in gpu?"
        else:
            over = [o for o in offers if o.dph > max_dph]
            excluded = [o for o in offers if o not in over
                        and o.machine_id in run["exclude_machines"]]
            taken = [o for o in offers if o not in over and o not in excluded
                     and o.id in taken_offers]
            why = (f"Vast lists {len(offers)} {gpu} offers: {len(over)} over max_dph "
                   f"${max_dph}/h and {len(excluded)} on machines this run excludes"
                   + (f", and {len(taken)} taken by other runs this tick" if taken else ""))
        self.fails.append(Fail(f"{run['name']}: no offer to launch it on for "
                               f"{waited.total_seconds() / 3600:.1f} h: {why}. It keeps "
                               f"waiting; this is said once per wait"))

    def _create(self, run: dict, offer: Offer) -> None:
        limit_minutes = round(run["limit_hours"] * 60)
        spec = self._spec(run, offer, limit_minutes - DEADLINE_MARGIN_MINUTES)
        try:
            boot = render_bootstrap(spec, limit_minutes)
            env = {"DELUGE_BOOT_B64": base64.b64encode(boot.encode()).decode("ascii"),
                   "DELUGE_RUN_B64": encode_spec(spec),
                   # HF_TOKEN is huggingface_hub's default auth: the bucket token. The
                   # host reads the dataset with HF_DATA_TOKEN, passed explicitly.
                   "HF_TOKEN": self.host_token, "HF_DATA_TOKEN": self.data_token}
            instance_id = self.api.create(offer.id, self.config["image"],
                                          self.config["disk_gb"],
                                          f"{self.config['label']}-{run['name']}", env,
                                          ENTRYPOINT)
        except Exception as error:      # noqa: BLE001 - Ruling 21
            # The run still awaits an instance, so the next tick asks again. One
            # Vast made anyway is unknown to the state: row 12 destroys it.
            self.fails.append(Fail(f"{run['name']}: create on offer {offer.id} failed: "
                                   f"{error}"))
            return
        launched_at = _iso(self.now)
        run.update(instance_id=instance_id, machine_id=offer.machine_id, dph=offer.dph,
                   launched_at=launched_at, waiting_since=None, wait_reported=False)
        run["history"].append({"session": run["session"], "instance_id": instance_id,
                               "offer_id": offer.id,     # the spec: record the offer
                               "machine_id": offer.machine_id, "dph": offer.dph,
                               "image": self.config["image"], "launched_at": launched_at})
        self.say(f"[vast] launched {run['name']} session {run['session']} on instance "
                 f"{instance_id} (machine {offer.machine_id}, ${offer.dph}/h)")
        self.launched.append(f"{run['name']} (session {run['session']})")

    def _spec(self, run: dict, offer: Offer, deadline_minutes: int) -> dict:
        """What host.main reads (DELUGE_RUN_B64). The host token is its own env var."""
        entry = run["entry"]
        data = entry["data"]
        return {"run": {**entry, "commit": run["commit"], "run_id": run["run_id"]},
                "session": run["session"], "first": run["first"], "repo": self.repo,
                "scratch_bucket": self.config["scratch_bucket"],
                "data_repo": None if data == "synthetic" else data.split(":", 1)[0],
                "machine_id": offer.machine_id,     # no env var carries it (Task 0, V10)
                "upload_minutes": self.config["upload_minutes"],
                "deadline_minutes": deadline_minutes}


def describe(old: dict, new: dict, launched: List[str], destroyed: List[str],
             fails: List[Fail]) -> str:
    """The commit message: the runs launched, done and destroyed, then each Fail."""
    parts = []
    if launched:
        parts.append("launched " + ", ".join(launched))
    done = [record["name"] for record in new["done"][len(old["done"]):]]
    if done:
        parts.append("done " + ", ".join(done))
    if destroyed:
        parts.append("destroyed " + ", ".join(destroyed))
    if new["status"] != old["status"]:
        parts.append(f"now {new['status']}")
    if parts:
        subject = "; ".join(parts)
    elif new.get("api_errors", 0) > old.get("api_errors", 0):
        subject = f"Vast API error {new['api_errors']}/{MAX_API_ERRORS}"
    elif fails:
        subject = "needs attention"
    else:
        subject = "state updated"
    body = "\n".join(f"needs attention: {fail.reason}" for fail in fails)
    return f"vast: {subject}" + (f"\n\n{body}" if body else "")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--command", choices=COMMANDS, default="tick")
    parser.add_argument("--state", type=Path, default=STATE)
    parser.add_argument("--queue", type=Path, default=QUEUE)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--chain-state", type=Path, default=CHAIN_STATE)
    parser.add_argument("--commit", default=os.environ.get("GITHUB_SHA"),
                        help="the full sha a newly started run is pinned to")
    parser.add_argument("--message-file", type=Path,
                        help="written with the commit message when the state changed")
    args = parser.parse_args(argv)

    # Names only: a value is never printed.
    for var, what in (("GITHUB_REPOSITORY", "set by GitHub Actions"),
                      ("HF_TOKEN", "a repo secret: reads the scratch bucket"),
                      ("HF_HOST_TOKEN", "a repo secret: passed to instances"),
                      ("HF_DATA_TOKEN", "a repo secret: passed to instances, "
                                        "reads the dataset")):
        if not os.environ.get(var):
            parser.error(f"{var} is not set ({what})")
    from huggingface_hub import HfApi

    config = load_config(args.config)
    scratch = Scratch(config["scratch_bucket"], HfApi(token=os.environ["HF_TOKEN"]))
    code, message = tick(VastCLI(), scratch, args.state, args.queue, args.chain_state,
                         config, datetime.now(timezone.utc), args.command, args.commit,
                         os.environ["HF_HOST_TOKEN"], data_token=os.environ["HF_DATA_TOKEN"],
                         repo=os.environ["GITHUB_REPOSITORY"])
    if message:
        print(message)
        if args.message_file:
            args.message_file.write_text(message + "\n")
    return code


if __name__ == "__main__":
    sys.exit(main())
