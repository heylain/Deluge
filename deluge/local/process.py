"""One local training session: the trainer, and a sleep block held apart from it.

The trainer is never wrapped in systemd-inhibit: on SIGTERM systemd-inhibit
exits at once while its child is still saving. The block is a separate holder
process (`systemd-inhibit ... sleep infinity`) ended after the trainer exits.
"""
import os
import signal
import subprocess
import threading
from pathlib import Path
from typing import Dict, List, Optional

from deluge.chain.session import train_command as _chain_train_command


def train_command(entry: Dict, worktree: Path, data: Path, out_dir: Path) -> List[str]:
    cmd = _chain_train_command({**entry, "accelerator": "gpu"}, data, out_dir, 1, worktree)
    return cmd + ["--micro-batch", str(entry["micro_batch"]), "--deadline-minutes", "0"]


class TrainProcess:
    def __init__(self, cmd: List[str], cwd: Path, log_path: Path, why: str,
                 inhibit: bool = True):
        self.cmd = cmd
        self.cwd = cwd
        self.log_path = log_path
        self.why = why
        self.inhibit = inhibit
        self.inhibited = False
        self.trainer: Optional[subprocess.Popen] = None
        self.holder: Optional[subprocess.Popen] = None
        self._log = None
        self._signalled = threading.Lock()  # taken by the one SIGTERM, never released

    def start(self) -> None:
        # the log first: if it cannot be opened, no holder exists to leak
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(self.log_path, "ab")
        try:
            if self.inhibit:
                self._start_holder()
            # unbuffered: else train.out fills in 8 KB blocks, hours apart
            self.trainer = subprocess.Popen(
                self.cmd, cwd=str(self.cwd), stdout=self._log, stderr=self._log,
                stdin=subprocess.DEVNULL, start_new_session=True,
                env={**os.environ, "PYTHONUNBUFFERED": "1"})
        except BaseException:
            self._log.close()
            self._log = None
            self._end_holder()
            raise

    def _start_holder(self) -> None:
        try:
            self.holder = subprocess.Popen(
                ["systemd-inhibit", "--what=sleep:idle", "--who=deluge-local",
                 f"--why={self.why}", "--mode=block", "sleep", "infinity"],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, start_new_session=True)
        except OSError:
            self.holder = None
            return
        try:
            self.holder.wait(timeout=0.3)       # exiting at once means it failed
        except subprocess.TimeoutExpired:
            self.inhibited = True
        else:
            self.holder = None

    def poll(self) -> Optional[int]:
        return None if self.trainer is None else self.trainer.poll()

    def stop(self) -> None:
        """SIGTERM to the trainer's pid only, and at most once.

        Its pid only: its own handler saves, and a group signal could kill
        helpers (ptxas during Triton JIT) mid-save. Once only: deluge.train puts
        back the default SIGTERM action before its stop-point save, so a second
        one would kill it mid-save. The once-check is a non-blocking acquire, a
        single call, so a signal handler calling stop() while the loop is inside
        stop() still sends one SIGTERM.
        """
        if self.trainer is None or self.trainer.poll() is not None:
            return
        if not self._signalled.acquire(blocking=False):
            return
        try:
            self.trainer.send_signal(signal.SIGTERM)
        except ProcessLookupError:
            pass

    def kill(self) -> None:
        """SIGKILL to the trainer's whole process group: for a trainer that has
        stopped making progress (a driver hang), never for a stop, which must
        let it save. Idempotent; wait() reaps it as usual."""
        if self.trainer is None or self.trainer.poll() is not None:
            return
        try:
            os.killpg(self.trainer.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass

    def wait(self) -> int:
        code = self.trainer.wait()
        try:
            os.killpg(self.trainer.pid, signal.SIGTERM)     # what is left of its group
        except (ProcessLookupError, PermissionError):
            pass
        self._end_holder()
        if self._log is not None:
            self._log.close()
            self._log = None
        return code

    def _end_holder(self) -> None:
        holder, self.holder = self.holder, None
        self.inhibited = False
        if holder is None:
            return
        try:
            # the whole group: signalling systemd-inhibit alone would leave
            # `sleep infinity` alive, and it may hold the lock fd
            os.killpg(holder.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            holder.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(holder.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            holder.wait()


STDERR_KEPT = 2000      # characters of a failed import's stderr kept: its end


def import_check(python: str, worktree: Path) -> Path:
    """Where `import deluge` resolves from `worktree` (no -I: it drops the cwd).

    A failure raises RuntimeError carrying the end of the child's stderr (the
    traceback's last lines), for the runner's log, never the public state.
    """
    out = subprocess.run([python, "-c", "import deluge; print(deluge.__file__)"],
                         cwd=str(worktree), capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(f"import deluge failed (exit {out.returncode}): "
                           f"{out.stderr.strip()[-STDERR_KEPT:]}")
    lines = out.stdout.strip().splitlines()
    if not lines:
        raise RuntimeError(f"import deluge printed nothing (stderr: "
                           f"{out.stderr.strip()[-STDERR_KEPT:]})")
    return Path(lines[-1]).resolve()
