"""`python -m deluge.local status`: a read-only summary of the local runner.

Never writes (no git, no state push, no mkdir). Times are ages; no absolute path
is printed except `home` itself, on the first line (by `main`).
"""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import QUEUE, STATE
from .runner import progress

DONE_SHOWN = 3


def age(text: Optional[str], now: datetime) -> str:
    if not text:
        return "never"
    try:
        then = datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    except ValueError:
        return "at an unreadable time"
    if then.tzinfo is None:
        then = then.replace(tzinfo=timezone.utc)
    seconds = max(0, int((now - then).total_seconds()))
    if seconds < 90:
        return "just now"
    if seconds < 90 * 60:
        return f"{round(seconds / 60)} min ago"
    if seconds < 48 * 3600:
        return f"{round(seconds / 3600)} h ago"
    return f"{round(seconds / 86400)} d ago"


def duration(seconds: float) -> str:
    seconds = int(seconds)
    if seconds < 90 * 60:
        return f"{max(1, round(seconds / 60))} min"
    if seconds < 48 * 3600:
        return f"{seconds / 3600:.1f} h"
    return f"{seconds / 86400:.1f} d"


def batch_shape(home: Path, entry: Dict[str, Any]) -> Optional[Tuple[int, int]]:
    """(total steps, global batch tokens) from the run's train config: its worktree,
    else the clone. None when neither can be read."""
    from ..train.config import load_train_config
    name, train = entry.get("name"), entry.get("train")
    if not name or not train:
        return None
    for root in (home / "worktrees" / str(name), home / "clone"):
        try:
            config = load_train_config(root / train)
        except Exception:                       # missing, or a broken config
            continue
        return config.total_tokens // config.global_batch_tokens, config.global_batch_tokens
    return None


def render(state: Dict[str, Any], queue: Optional[List[Dict[str, Any]]],
           log: Optional[Path], now: datetime, *,
           total_steps: Optional[int] = None,
           batch_tokens: Optional[int] = None) -> str:
    lines = [f"status: {state.get('status')} (updated {age(state.get('updated'), now)})"]
    run = state.get("run")
    if run:
        lines.append(f"run: {run.get('name')}, session {run.get('sessions')}")
        seen = progress(log) if log is not None else None
        if seen is None:
            seen = run.get("progress") or None
        if seen and seen.get("step") is not None:
            step = seen["step"]
            of = f" of {total_steps}" if total_steps else ""
            lines.append(f"  step {step}{of}, tokens seen {seen.get('tokens_seen')}")
            rate = seen.get("tokens_per_second")
            if rate:
                text = f"  {rate:,.0f} tok/s (median of the last step records)"
                if total_steps and batch_tokens:
                    left = max(0, total_steps - step) * batch_tokens / rate
                    text += f", ETA {duration(left)}"
                lines.append(text)
        else:
            lines.append(f"  no step yet, tokens seen {run.get('tokens_seen', 0)} "
                         "at the last session's end")
    else:
        lines.append("run: none")
    if queue is None:
        lines.append("queue: unreadable")
    else:
        names = [e.get("name") for e in queue
                 if not (run and e.get("name") == run.get("name"))]
        lines.append("queue: " + (", ".join(map(str, names)) if names else "empty"))
    pending = state.get("pending") or []
    lines.append("pending hand-offs: " + (", ".join(map(str, pending)) if pending else "none"))
    alert = state.get("alert")
    if alert:
        lines.append(f"ALERT ({age(alert.get('time'), now)}): {alert.get('message')}")
    else:
        lines.append("alert: none")
    done = (state.get("done") or [])[-DONE_SHOWN:]
    if done:
        lines.append("done (latest last):")
        for r in done:
            outcome = "failed" if r.get("failed") else (
                "exported" if r.get("export") else "not exported")
            lines.append(f"  {r.get('name')}: {outcome}, {age(r.get('finished'), now)}")
    else:
        lines.append("done: none")
    return "\n".join(lines)


def status(home: Path, now: Optional[datetime] = None) -> str:
    import json
    from .queue import load_queue
    now = now or datetime.now(timezone.utc)
    head = f"home: {home}"
    clone = home / "clone"
    try:
        state = json.loads((clone / STATE).read_text())
        if not isinstance(state, dict):
            raise ValueError("not an object")
    except FileNotFoundError:
        return f"{head}\nno state file yet: the runner has not pushed one"
    except (OSError, ValueError):
        return f"{head}\nthe state file is unreadable"
    queue: Optional[List[Dict[str, Any]]]
    try:
        queue = load_queue(clone / QUEUE)
    except Exception:
        queue = None
    run = state.get("run")
    log = home / "runs" / str(run["name"]) / "log.jsonl" if run and run.get("name") else None
    shape = batch_shape(home, run["entry"]) if run and isinstance(run.get("entry"), dict) \
        else None
    text = render(state, queue, log, now,
                  total_steps=shape[0] if shape else None,
                  batch_tokens=shape[1] if shape else None)
    return f"{head}\n{text}"
