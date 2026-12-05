"""Stands in for deluge.train: sleeps until SIGTERM, "saves", exits 2.

Usage: local_fake_trainer.py DIR [crash|helper]. Touches DIR/ready once its
handler is installed, DIR/saving once it has put back the default SIGTERM action
(as deluge.train does before its stop-point save, so a second SIGTERM kills it
mid-save), and DIR/saved after the "save"; "crash" exits 1 at once. "helper"
first starts a child in its process group that ignores SIGTERM (a stand-in for
a stuck compiler or data worker) and writes its pid to DIR/helper.pid.
"""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

out = Path(sys.argv[1])
mode = sys.argv[2] if len(sys.argv) > 2 else ""
if mode == "crash":
    sys.exit(1)
if mode == "helper":
    helper = subprocess.Popen([sys.executable, "-c",
                               "import signal, time; signal.signal(signal.SIGTERM, "
                               "signal.SIG_IGN); time.sleep(120)"])
    (out / "helper.pid").write_text(str(helper.pid))

stopping = []
signal.signal(signal.SIGTERM, lambda *_: stopping.append(1))
(out / "ready").touch()
while not stopping:
    time.sleep(0.05)
signal.signal(signal.SIGTERM, signal.SIG_DFL)
(out / "saving").touch()
time.sleep(1)
(out / "saved").touch()
sys.exit(2)
