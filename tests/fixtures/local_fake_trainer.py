"""Stands in for deluge.train: sleeps until SIGTERM, "saves", exits 2.

Usage: local_fake_trainer.py DIR [crash]. Touches DIR/ready once its handler
is installed and DIR/saved after the "save"; "crash" exits 1 at once.
"""
import signal
import sys
import time
from pathlib import Path

out = Path(sys.argv[1])
if len(sys.argv) > 2 and sys.argv[2] == "crash":
    sys.exit(1)

stopping = []
signal.signal(signal.SIGTERM, lambda *_: stopping.append(1))
(out / "ready").touch()
while not stopping:
    time.sleep(0.05)
time.sleep(1)
(out / "saved").touch()
sys.exit(2)
