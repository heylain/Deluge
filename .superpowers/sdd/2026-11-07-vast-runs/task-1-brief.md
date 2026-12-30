### Task 1: Record each run's environment (both platforms)

**Files:**
- Create: `deluge/train/env.py`
- Modify: `deluge/train/trainer.py` (`run()`, where `TrainLoop` is built)
- Modify: `deluge/train/loop.py:164` (the `start` event takes an `env` field)
- Test: `tests/test_train_env.py`, `tests/test_train_cli.py`

**Interfaces:**
- Produces: `describe_env(device: str, micro_batch: int, data_parallel: bool) -> dict`
  with keys `torch`, `cuda`, `cudnn`, `gpu_names` (list), `gpu_count`,
  `driver` (str or None), `micro_batch`, `data_parallel`. `TrainLoop(...,
  env: Optional[dict] = None)` logs it in the `start` event as `"env"`.

- [ ] **Step 1: Failing tests.**
  - `test_describe_env_on_cpu`: with `device="cpu"`, `gpu_names == []`,
    `gpu_count == 0`, `driver is None`, `torch == torch.__version__`,
    `micro_batch` and `data_parallel` are echoed back.
  - `test_driver_is_none_when_nvidia_smi_is_missing`: inject a runner that
    raises `FileNotFoundError`.
  - `test_start_event_carries_env`: in `test_train_cli.py`'s existing CPU
    smoke, the first `log.jsonl` record with `event == "start"` has
    `env["micro_batch"]` equal to the run's micro_batch.
- [ ] **Step 2: Run them.** `.venv/bin/python -m pytest tests/test_train_env.py tests/test_train_cli.py -q`.
  Expected: FAIL (no module `deluge.train.env`; no `env` in the start event).
- [ ] **Step 3: Implement.** `describe_env` reads the driver with
  `nvidia-smi --query-gpu=driver_version --format=csv,noheader` via an
  injectable `runner`, taking the first line, or None on any error. `run()`
  passes `describe_env(args.device, cfg.micro_batch, args.data_parallel)` to
  `TrainLoop`. Print one line, `[train] env torch … cuda … gpus …`.
- [ ] **Step 4: Full suite.** `.venv/bin/python -m pytest -q`. Expected: all
  pass; the count is today's plus the new tests.
- [ ] **Step 5: Commit.** `train: record torch/CUDA/GPU/driver in the start event`

---

