"""The local runner: batch 2 on the owner's own GPU.

Import-light on purpose (no torch, no huggingface_hub): CI imports this package.
"""

from pathlib import Path

STATE = Path(".github/local/state.json")
QUEUE = Path("configs/local/runs.yaml")
CHAIN_STATE = Path(".github/chain/state.json")
VAST_STATE = Path(".github/vast/state.json")
RESULTS = Path("docs/results/runs")     # an exported run's results: <name>/export.json
# clone/, venv/, data/, runs/<name>/ and worktrees/<name>/ live here.
DEFAULT_HOME = Path.home() / ".local/share/deluge-local"
