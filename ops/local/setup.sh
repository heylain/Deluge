#!/usr/bin/env bash
# One-time (and re-runnable) setup for the local runner. Installs the two
# systemd units but does not turn either on: see docs/local.md.
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
base="$HOME/.local/share/deluge-local"
clone="$base/clone"
venv="$base/venv"
units="$HOME/.config/systemd/user"
torch_index="https://download.pytorch.org/whl/cu130"

mkdir -p "$base"/{data,runs,worktrees}

# 1. The runner's own clone (never ~/dev/Deluge's working tree).
if [ -d "$clone/.git" ]; then
    git -C "$clone" fetch origin
    echo "clone: kept $clone (fetched)"
else
    git clone "$(git -C "$repo" remote get-url origin)" "$clone"
    echo "clone: created $clone"
fi
git -C "$clone" config credential.helper store

# 2. The venv (reused if it exists).
if [ -x "$venv/bin/python" ]; then
    echo "venv: reusing $venv"
else
    uv venv --python 3.14 "$venv"
    echo "venv: created $venv"
fi

# 3. The pinned versions. deluge itself is not installed: it is imported from
# the working directory (the clone, or a run's worktree). hf-xet is pinned as the
# Vast image's was: bucket uploads always go through it.
uv pip install --python "$venv/bin/python" --extra-index-url "$torch_index" \
    "torch==2.14.0+cu130" "triton==3.8.0" "numpy==2.5.4" \
    "pyyaml==6.0.3" "huggingface_hub==1.33.0" "hf-xet==1.8.0"
echo "venv: pinned versions installed"

# 4. Copy (not link) the units, then reload.
mkdir -p "$units"
install -m 644 "$repo/ops/local/deluge-local.service" "$units/deluge-local.service"
install -m 644 "$repo/ops/local/claude-remote.service" "$units/claude-remote.service"
systemctl --user daemon-reload
echo "units: installed into $units; systemd reloaded"

cat <<'NEXT'

Nothing is switched on. Next steps, with the commands, are in docs/local.md:
  1. Log in to Claude Code once, then turn on the claude-remote service.
  2. Nights: start the deluge-local service at bedtime.
  3. Away: enable the deluge-local service before leaving.
  4. Check the BIOS "Restore on AC power loss" setting.
  5. Status: cd ~/dev/Deluge && .venv/bin/python -m deluge.local status
NEXT
