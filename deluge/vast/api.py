"""The vastai CLI, wrapped: balance, offers, instances, create, destroy.

Thin on purpose, like chain/kaggle.py. Decisions live elsewhere; this turns CLI
output into dataclasses and raises one error type for "Vast did not do it".
The CLI contract was observed on the real CLI (docs/vast-spike.md, V2-V4).

Raw JSON never leaves this module: `show user` holds personal details and
`show instances` holds each instance's env, HF_TOKEN included.
"""

import json
import os
import subprocess
from dataclasses import dataclass
from typing import Any, Callable, Dict, List

MAX_ENV_CHARS = 30_000      # Vast refuses an env over 32 KB with HTTP 400
ENV_OVERHEAD = 4            # per variable: "-e " and "="
ENV_FORBIDDEN = (" ", "'", '"', "\\")   # the CLI splits --env on spaces


class VastError(RuntimeError):
    """Vast did not do what was asked. The caller retries on a later tick."""


@dataclass(frozen=True)
class Offer:
    id: int
    dph: float          # the offer's dph_total
    machine_id: int
    gpu_name: str
    num_gpus: int


@dataclass(frozen=True)
class Instance:
    id: int
    status: str         # loading | running | exited | offline | stopped | unknown
    label: str
    machine_id: int
    dph: float


def _status(record: Dict[str, Any]) -> str:
    """Task 0's status map; the first matching row wins."""
    if "stopped" in (record.get("cur_state"), record.get("intended_status")):
        return "stopped"
    actual = record.get("actual_status")
    if actual in (None, "created", "loading", "rebooting"):
        return "loading"
    if actual == "running":
        return "running"
    if actual == "exited":
        return "exited"
    if actual in ("offline", "unknown"):
        return "offline"
    return "unknown"


def _error_object(stderr: str):
    """The {"error": true, ...} object the CLI prints on stderr, if any.

    Other stderr lines (warnings about unknown fields) are ignored.
    """
    candidates = [stderr] + stderr.splitlines()
    for text in candidates:
        try:
            obj = json.loads(text)
        except ValueError:
            continue
        if isinstance(obj, dict) and obj.get("error"):
            return obj
    return None


class VastCLI:
    def __init__(self, binary: str = "vastai", runner: Callable = subprocess.run):
        self.binary, self.runner = binary, runner

    def _redact(self, text: str) -> str:
        key = os.environ.get("VAST_API_KEY")
        return text.replace(key, "***") if key else text

    def _fail(self, message: str) -> VastError:
        return VastError(self._redact(message))

    def _run(self, args: List[str], body: bool = True) -> Any:
        """Run the CLI; return its parsed stdout, or None when no body is expected.

        The key is never passed: the CLI reads VAST_API_KEY from the environment.
        """
        result = self.runner([self.binary, *args], stdin=subprocess.DEVNULL,
                             capture_output=True, text=True)
        stderr = result.stderr or ""
        error = _error_object(stderr)
        if error is not None:
            raise self._fail(f"vastai {args[0]} {args[1]}: HTTP {error.get('status_code')}: "
                             f"{error.get('msg')}")
        if result.returncode != 0:
            raise self._fail(f"vastai {args[0]} {args[1]} exited {result.returncode}: "
                             f"{stderr.strip() or 'no output'}")
        if not body:
            return None
        if not (result.stdout or "").strip():
            raise self._fail(f"vastai {args[0]} {args[1]} printed nothing")
        try:
            return json.loads(result.stdout)
        except ValueError:
            raise self._fail(f"vastai {args[0]} {args[1]} printed something that is not JSON")

    def balance(self) -> float:
        """The `credit` field, not `balance`."""
        user = self._run(["show", "user", "--raw"])
        try:
            return float(user["credit"])
        except (KeyError, TypeError, ValueError):
            raise self._fail("vastai show user: no credit field")

    def offers(self, gpu: str, num_gpus: int, config: dict) -> List[Offer]:
        # Unknown fields only print a warning, so these names stay exactly as Task 0 checked.
        query = " ".join([
            f"gpu_name={gpu.replace(' ', '_')}",
            f"num_gpus={num_gpus}",
            "verified=true",
            "rentable=true",
            f"reliability>{config['min_reliability']}",
            f"cuda_max_good>={config['min_cuda']}",
            f"cpu_arch={config['cpu_arch']}",
            "gpu_display_active=false",       # fixed: Task 12's "< 15.0 GiB" rests on it
            f"duration>={config['min_duration_days']}",
            f"inet_down_cost<={config['max_inet_cost']}",
            f"inet_up_cost<={config['max_inet_cost']}",
            f"disk_space>={config['disk_gb']}",
            f"geolocation notin [{','.join(config['exclude_geolocations'])}]",
        ])
        rows = self._run(["search", "offers", query, "--storage", str(config["disk_gb"]),
                          "-o", "dph_total", "--raw"])
        try:
            offers = [Offer(id=int(r["id"]), dph=float(r["dph_total"]),
                            machine_id=int(r["machine_id"]), gpu_name=str(r["gpu_name"]),
                            num_gpus=int(r["num_gpus"])) for r in rows]
        except (KeyError, TypeError, ValueError):
            raise self._fail("vastai search offers: unexpected offer records")
        return sorted(offers, key=lambda o: o.dph)

    def instances(self, label: str) -> List[Instance]:
        """Instances labelled `<label>-...`. One absent from the list is gone."""
        rows = self._run(["show", "instances", "--raw"])
        try:
            return [Instance(id=int(r["id"]), status=_status(r), label=r["label"],
                             machine_id=int(r["machine_id"]), dph=float(r["dph_total"]))
                    for r in rows if (r.get("label") or "").startswith(label + "-")]
        except (KeyError, TypeError, ValueError):
            raise self._fail("vastai show instances: unexpected instance records")

    def create(self, offer_id: int, image: str, disk_gb: int, label: str,
               env: Dict[str, str], entrypoint: str) -> int:
        total = sum(len(k) + len(v) + ENV_OVERHEAD for k, v in env.items())
        if total > MAX_ENV_CHARS:
            raise self._fail(f"env is {total} chars, over the {MAX_ENV_CHARS} limit")
        for key, value in env.items():
            if any(c in text for text in (key, value) for c in ENV_FORBIDDEN):
                raise self._fail(f"env {key} holds a space, quote or backslash")
        env_arg = " ".join(f"-e {k}={v}" for k, v in env.items())
        # --raw sits before --args: after it, everything is the container's command line.
        reply = self._run(["create", "instance", str(offer_id), "--image", image,
                           "--disk", str(disk_gb), "--label", label, "--cancel-unavail",
                           "--env", env_arg, "--raw", "--entrypoint", "bash",
                           "--args", "-c", entrypoint])
        # The reply also holds instance_api_key; it is never echoed.
        contract = reply.get("new_contract") if isinstance(reply, dict) else None
        if not isinstance(contract, int) or isinstance(contract, bool):
            raise self._fail("vastai create instance: no new_contract in the reply")
        return contract

    def destroy(self, instance_id: int) -> None:
        # -y or the CLI asks, prints "Aborted." and destroys nothing. It prints
        # nothing on success either, so the caller confirms by listing.
        self._run(["destroy", "instance", str(instance_id), "-y", "--raw"], body=False)
