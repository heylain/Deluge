### Task 9: The services, setup, and the runbook

**Files:**
- Create:
  - `ops/local/deluge-local.service`;
  - `ops/local/claude-remote.service`;
  - `ops/local/setup.sh`;
  - `docs/local.md`.
- Test: `tests/test_local_ops.py`

**Decisions:**
- `deluge-local.service`:
  - `[Unit] After=network-online.target`;
  - `[Service] WorkingDirectory=%h/.local/share/deluge-local/clone`;
  - `ExecStart=%h/.local/share/deluge-local/venv/bin/python -m deluge.local run`;
  - `Environment=HF_HUB_DISABLE_XET=1`;
  - `Restart=on-failure`, `RestartSec=60`, `TimeoutStopSec=300`, `KillMode=mixed` (SIGTERM to the runner only, which stops the trainer itself; SIGKILL to the rest at the timeout);
  - `[Install] WantedBy=default.target`.
- `claude-remote.service`:
  - `WorkingDirectory=%h/dev/Deluge`;
  - `ExecStart=<path of claude> remote-control --name deluge --spawn same-dir --permission-mode default`;
  - `Restart=always`, `RestartSec=30`;
  - `WantedBy=default.target`.
- `setup.sh`, idempotent:
  1. Clone `origin` into `~/.local/share/deluge-local/clone` (with the same `credential.helper store`).
  2. Create `venv/` with `uv venv --python 3.14`.
  3. Install the Global Constraints versions, torch from `https://download.pytorch.org/whl/cu130`, and **not** the repo.
  4. Symlink both units into `~/.config/systemd/user/`.
  5. `systemctl --user daemon-reload`.

  It enables nothing. Enabling is the user's step, in the runbook.
- `docs/local.md` is the runbook, in `docs/` beside `vast.md` and `kaggle.md`, in place of the spec's `ops/local/README.md`. It covers:
  - what it is, and what it costs (power at 33.88c/kWh);
  - setup;
  - nights (`systemctl --user start deluge-local`);
  - away (`enable --now`, and the BIOS "Restore on AC power loss" check);
  - status (`python -m deluge.local status`, from `~/dev/Deluge` with `.venv/bin/python`);
  - adding a run from the phone (edit `configs/local/runs.yaml`, push);
  - what each email means;
  - stopping;
  - cleaning `runs/` afterwards.

- [ ] **Step 1: Write the failing tests** in `tests/test_local_ops.py`: the runner unit has `TimeoutStopSec=300`, `Restart=on-failure`, `KillMode=mixed`, and an `ExecStart` that runs `-m deluge.local run` from the venv. The remote unit runs `remote-control` with `--permission-mode default`, never `bypassPermissions`. `setup.sh` passes `bash -n` and contains no `systemctl --user enable`.
- [ ] **Step 2: Run them to see them fail.**
- [ ] **Step 3: Write the files.**
- [ ] **Step 4: Check that remote control runs without a terminal.** `systemd-run --user --unit=claude-rc-check <claude> remote-control --name deluge-check --spawn same-dir --permission-mode default`, wait 30 s, then:
  - `systemctl --user is-active claude-rc-check` prints `active`;
  - `journalctl --user -u claude-rc-check -n 20` shows no TTY error;
  - the session `deluge-check` appears in the Claude app (ask the user).

  Then `systemctl --user stop claude-rc-check`. If it needs a TTY, change the unit to `Type=forking` with `ExecStart=/usr/bin/tmux new-session -d -s claude-rc '<claude> remote-control …'` and `ExecStop=/usr/bin/tmux kill-session -t claude-rc`, update the test, and record which form held in `docs/local.md`.
- [ ] **Step 5: Run the suite; commit.** `git commit -m "local: systemd units, setup and the runbook"`

