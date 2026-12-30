### Task 10: Monitors, the evaluator, and the trainer's wiring

Design §7.1 and §7.2. `monitors.py` is torch-free: it holds the eval sums (loss, position buckets, the decay summary) and the checkpointed `SkipCounter`. In `trainer.py`:
- `build_evaluator` reads `heldout.bin` in pieces, under the training autocast, in eval mode with no grad;
- `step_fn` logs the loss scale, the skip count and peak memory;
- `run()` copies `provenance.json` into the run directory, builds the stream before the model (so a `piece_len` mismatch fails in a second), and wires the evals when `heldout.bin` sits beside `--data`.

**Files:**
- Create: `deluge/train/monitors.py`
- Modify: `deluge/train/trainer.py`
- Test: `tests/test_monitors.py`; `tests/test_torch_backend.py` changes

**Interfaces:**
- Consumes:
  - `piece_batches`, `load_provenance`, `PROVENANCE` and `TOKEN_DTYPE` (Task 5);
  - `TrainLoop(eval_fn=, final_eval_fn=)` (Task 9);
  - `Model.forward(..., reduction="none")` (Task 8).
- Produces:
  - `monitors.SUBSET_PIECES == 488` and `monitors.BUCKETS`.
  - `EvalAccumulator.add(losses [B,T], stats)` and `EvalAccumulator.result()`, which returns `{"loss", "tokens", "buckets": {"0-512", "512-1536", "1536-4096"}}`, plus `"decay": {"min", "median", "max"}` (per layer) and `"state_rms"` when the arm is recurrent.
  - `SkipCounter`, with `observe(before, after)`, `count`, `state_dict()` and `load_state_dict()`.
  - `trainer.HELDOUT == "heldout.bin"`.
  - `build_backend(...)`'s stateful dict gains `"skips"`. Step records gain `skipped_steps` always, `loss_scale` when the scaler is enabled, and `peak_alloc_gib` and `peak_reserved_gib` on CUDA.
  - `build_evaluator(model, cfg, device, data_parallel, heldout, piece_len) -> evaluate(n_pieces) -> (full, subset)`. It calls the model as `forward(x, y, "none")`, with nothing passed by keyword (Review Focus 3).
  - `in_run_eval(evaluate)` returns the eval-record fields `subset_loss`, `subset_tokens`, `buckets`, `decay` and `state_rms`.
  - `final_eval(evaluate, skips)` returns the `final_eval.json` fields `full_loss`, `full_tokens`, `subset_loss`, `subset_tokens`, `buckets`, `decay`, `state_rms` and `skipped_steps`.

- [ ] **Step 1: Write the failing tests**

**Create `tests/test_monitors.py`:**

```python
"""Eval accounting and the skip counter, without torch."""

import numpy as np
import pytest

from deluge.train.monitors import BUCKETS, EvalAccumulator, SkipCounter


def test_the_loss_is_the_mean_over_every_token():
    acc = EvalAccumulator()
    acc.add(np.full((2, 4096), 3.0), {})
    acc.add(np.full((1, 4096), 6.0), {})
    result = acc.result()
    assert result["loss"] == pytest.approx(4.0) and result["tokens"] == 3 * 4096


def test_position_buckets_split_the_sequence():
    losses = np.concatenate([np.full(512, 1.0), np.full(1024, 2.0), np.full(2560, 3.0)])[None]
    acc = EvalAccumulator()
    acc.add(losses, {})
    assert acc.result()["buckets"] == {"0-512": 1.0, "512-1536": 2.0, "1536-4096": 3.0}


def test_a_short_sequence_leaves_later_buckets_empty():
    acc = EvalAccumulator()
    acc.add(np.ones((2, 64)), {})
    assert acc.result()["buckets"] == {"0-512": 1.0, "512-1536": None, "1536-4096": None}


def test_the_decay_summary_is_a_at_the_mean_lambda_per_layer():
    # Two sequences, two layers, three heads. Mean lambda per head, then
    # a = exp(-mean lambda), then min / median / max over the heads.
    lam = np.array([[[0.1, 0.2, 0.3], [1.0, 1.0, 1.0]],
                    [[0.3, 0.4, 0.5], [3.0, 3.0, 3.0]]])
    rms = np.array([[1.0, 2.0], [3.0, 4.0]])
    acc = EvalAccumulator()
    acc.add(np.ones((2, 8)), {"decay_lambda": lam, "state_rms": rms})
    result = acc.result()
    np.testing.assert_allclose(result["decay"]["min"], np.exp(-np.array([0.4, 2.0])))
    np.testing.assert_allclose(result["decay"]["median"], np.exp(-np.array([0.3, 2.0])))
    np.testing.assert_allclose(result["decay"]["max"], np.exp(-np.array([0.2, 2.0])))
    np.testing.assert_allclose(result["state_rms"], [2.0, 3.0])


def test_arms_without_recurrent_layers_report_no_decay():
    acc = EvalAccumulator()
    acc.add(np.ones((1, 8)), {})
    assert "decay" not in acc.result() and "state_rms" not in acc.result()


def test_an_empty_eval_is_an_error_not_a_zero():
    with pytest.raises(ValueError, match="no held-out tokens"):
        EvalAccumulator().result()


def test_the_buckets_cover_the_training_sequence():
    assert BUCKETS[0][0] == 0 and BUCKETS[-1][1] == 4096
    assert all(a[1] == b[0] for a, b in zip(BUCKETS, BUCKETS[1:]))


def test_a_skip_is_a_drop_in_the_loss_scale():
    counter = SkipCounter()
    counter.observe(65536.0, 32768.0)      # overflow: step skipped, scale halved
    counter.observe(32768.0, 32768.0)      # a normal step
    counter.observe(32768.0, 65536.0)      # growth after 2000 clean steps
    assert counter.count == 1


def test_the_skip_count_round_trips_through_a_checkpoint():
    counter = SkipCounter()
    counter.observe(2.0, 1.0)
    restored = SkipCounter()
    restored.load_state_dict(counter.state_dict())
    assert restored.count == 1
```

**Modify `tests/test_torch_backend.py`:**

```diff
--- a/tests/test_torch_backend.py
+++ b/tests/test_torch_backend.py
@@ -282,3 +282,149 @@ def test_a_no_weight_decay_name_that_is_not_a_parameter_is_refused(model_cfg):
 
     with pytest.raises(ValueError, match="bufer"):
         build_backend(model_cfg, TrainConfig(**BUDGET), "cpu", False, lambda c: Typo())
+
+
+# --------------------------------------------------------------------------- #
+# M1: the held-out evaluator, the skip counter, and a whole CLI run on CPU
+# --------------------------------------------------------------------------- #
+
+import json                                                   # noqa: E402
+
+import yaml                                                   # noqa: E402
+
+from deluge.config import ModelConfig                          # noqa: E402
+from deluge.model import build                                 # noqa: E402
+from deluge.train.trainer import build_evaluator, main         # noqa: E402
+
+TINY_MODEL = dict(
+    d_model=64, n_heads=4, n_kv_heads=2, head_dim=16, window=16, chunk=8,
+    summary_sources=[], vocab_size=128, tie_embeddings=True, n_units=1, n_sink=2,
+    ffn={"type": "dense", "d_ff": 128}, mod=None, mtp=None,
+    mixer={"type": "cfc", "d_inner": 48, "n_decay_heads": 4, "conv_kernel": 4,
+           "delta_aware": True, "a_min": 0.9, "a_max": 0.999})
+
+
+def test_the_skip_count_is_checkpointed(tmp_path, model_cfg):
+    _, stateful = make_loop(tmp_path / "k", TrainConfig(**BUDGET), model_cfg)
+    assert stateful["skips"].state_dict() == {"count": 0}
+
+
+def heldout_pieces(n, piece_len, seed=0):
+    return np.random.default_rng(seed).integers(0, 128, size=n * piece_len, dtype=np.uint16)
+
+
+def test_the_evaluator_reads_every_piece_including_a_ragged_last_batch():
+    # Review focus: 5 pieces at micro_batch 2 leaves a last batch of one.
+    cfg = TrainConfig(**BUDGET)
+    model = build(ModelConfig.from_dict(TINY_MODEL))
+    evaluate = build_evaluator(model, cfg, "cpu", False, heldout_pieces(5, 33), 33)
+    full, subset = evaluate(None)
+    assert full["tokens"] == 5 * 32 and subset["tokens"] == 5 * 32
+    assert len(full["decay"]["min"]) == 3 and len(full["state_rms"]) == 3
+    assert model.training, "the evaluator must hand the model back in train mode"
+    first_two, _ = evaluate(2)
+    assert first_two["tokens"] == 2 * 32
+
+
+def test_the_evaluator_passes_nothing_by_keyword(monkeypatch):
+    # Review focus, on two GPUs: DataParallel splits tensors across the GPUs
+    # but copies keyword arguments to every one, so a last batch of one piece
+    # reaches the second GPU's replica as keywords with no inputs -- a
+    # TypeError in the final eval. Positional arguments split with the batch.
+    # No CPU test can run DataParallel's scatter, so this pins the call.
+    calls = []
+
+    class Recording(nn.Module):
+        def __init__(self, module):
+            super().__init__()
+            self.module = module
+
+        def forward(self, *args, **kwargs):
+            calls.append(kwargs)
+            return self.module(*args, **kwargs)
+
+    monkeypatch.setattr(torch.nn, "DataParallel", Recording)
+    model = build(ModelConfig.from_dict(TINY_MODEL))
+    evaluate = build_evaluator(model, TrainConfig(**BUDGET), "cpu", True,
+                               heldout_pieces(5, 33), 33)
+    full, _ = evaluate(None)
+    assert full["tokens"] == 5 * 32
+    assert calls == [{}, {}, {}]            # batches of 2, 2 and 1
+
+
+def test_evals_leave_training_bit_identical(tmp_path):
+    # Design 7.1: an eval touches neither the training RNG nor the data
+    # position, so a run that evaluates every step trains the same weights.
+    cfg = dataclasses.replace(TrainConfig(**BUDGET), total_tokens=256 * 4)
+    model_cfg = ModelConfig.from_dict(TINY_MODEL)
+
+    def train(directory, every):
+        torch.manual_seed(0)
+        step_fn, stateful = build_backend(model_cfg, cfg, "cpu", False, build)
+        evaluate = build_evaluator(stateful["model"], cfg, "cpu", False,
+                                   heldout_pieces(3, cfg.seq_len + 1, seed=1), cfg.seq_len + 1)
+        tokens = np.random.default_rng(0).integers(0, 128, size=20_000, dtype=np.uint16)
+        TrainLoop(cfg=dataclasses.replace(cfg, eval_every_tokens=every),
+                  stream=TokenStream(tokens, cfg.seq_len, cfg.seed),
+                  checkpointer=Checkpointer(directory), stateful=stateful,
+                  step_fn=step_fn, clock=FakeClock(),
+                  eval_fn=(lambda: evaluate(2)[0]) if every else None).run()
+        return stateful
+
+    plain = train(tmp_path / "plain", None)
+    evaluated = train(tmp_path / "evals", cfg.global_batch_tokens)
+    for name, tensor in plain["model"].state_dict().items():
+        assert torch.equal(tensor, evaluated["model"].state_dict()[name]), name
+    a = plain["optimizer"].state_dict()["state"]
+    b = evaluated["optimizer"].state_dict()["state"]
+    for index in a:
+        for key in ("exp_avg", "exp_avg_sq"):
+            assert torch.equal(a[index][key], b[index][key]), f"{index}.{key}"
+
+
+def write_run_inputs(tmp_path, train_overrides=None, piece_len=33, heldout=True):
+    """A tiny model config, a 4-step budget, and data in pieces of piece_len."""
+    data = tmp_path / "data"
+    data.mkdir()
+    heldout_pieces(40, piece_len).tofile(data / "train.bin")
+    if heldout:
+        heldout_pieces(3, piece_len, seed=1).tofile(data / "heldout.bin")
+    (data / "provenance.json").write_text(json.dumps({"piece_len": piece_len}))
+    (tmp_path / "model.yaml").write_text(yaml.safe_dump(TINY_MODEL))
+    budget = {**BUDGET, "total_tokens": 256 * 4, "checkpoint_every_tokens": 256 * 2,
+              "eval_every_tokens": 256 * 2, **(train_overrides or {})}
+    (tmp_path / "train.yaml").write_text(yaml.safe_dump(budget))
+    return ["--model", str(tmp_path / "model.yaml"), "--train", str(tmp_path / "train.yaml"),
+            "--data", str(data / "train.bin"), "--out", str(tmp_path / "run"),
+            "--device", "cpu"]
+
+
+def test_a_run_with_a_heldout_set_evaluates_and_finishes(tmp_path):
+    argv = write_run_inputs(tmp_path)
+    assert main(argv) == 0
+    run = tmp_path / "run"
+    final = json.loads((run / "final_eval.json").read_text())
+    assert final["step"] == 4 and final["skipped_steps"] == 0
+    assert final["full_tokens"] == 3 * 32 and final["subset_tokens"] == 3 * 32
+    assert set(final["buckets"]) == {"0-512", "512-1536", "1536-4096"}
+    assert len(final["decay"]["max"]) == 3
+    assert json.loads((run / "provenance.json").read_text()) == {"piece_len": 33}
+    records = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
+    assert [r["step"] for r in records if r["event"] == "eval"] == [2, 4]
+    assert [r["event"] for r in records].count("final_eval") == 1
+    # A rerun finds the run complete and does nothing more.
+    assert main(argv) == 0
+    rerun = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
+    assert [r["event"] for r in rerun].count("final_eval") == 1
+
+
+def test_a_heldout_set_without_a_piece_length_is_refused(tmp_path):
+    argv = write_run_inputs(tmp_path)
+    (tmp_path / "data" / "provenance.json").write_text("{}")
+    with pytest.raises(ValueError, match="piece_len"):
+        main(argv)
+
+
+def test_pieces_that_do_not_fit_the_sequence_length_stop_the_run(tmp_path):
+    with pytest.raises(ValueError, match="pieces of 65"):
+        main(write_run_inputs(tmp_path, piece_len=65))
```

- [ ] **Step 2: Run them to see them fail**

Run: `$PY -m pytest tests/test_monitors.py tests/test_torch_backend.py -q`
Expected: collection errors, `ModuleNotFoundError: No module named 'deluge.train.monitors'` and `ImportError: cannot import name 'build_evaluator' from 'deluge.train.trainer'`.

- [ ] **Step 3: Write the monitors and wire the trainer**

**Create `deluge/train/monitors.py`:**

```python
"""Held-out eval accounting and the stability monitors (spec 7's watch-list,
M1 design 7.1-7.2).

Torch-free, like loop.py. The trainer's evaluator feeds EvalAccumulator numpy
arrays, so the arithmetic the "stable" criteria and the A1 verdict read --
position buckets, the decay summary, the skip count -- is testable without a
model.
"""

from typing import Any, Dict, Optional

import numpy as np

# The in-run evals read the first 488 pieces of heldout.bin: 488 x 4096 is
# ~2M tokens, and heldout.bin's hash order makes them a random document sample.
SUBSET_PIECES = 488
# Position ranges the A1 writeup reads: a CfC advantage from long-range state
# should show in the last bucket, beyond the 512-token windows' reach.
BUCKETS = ((0, 512), (512, 1536), (1536, 4096))


class EvalAccumulator:
    """Sums over held-out batches; result() turns them into an eval record."""

    def __init__(self) -> None:
        self.loss_sum, self.tokens, self.sequences = 0.0, 0, 0
        self.bucket_sum = {bucket: 0.0 for bucket in BUCKETS}
        self.bucket_tokens = {bucket: 0 for bucket in BUCKETS}
        self.lambda_sum: Optional[np.ndarray] = None    # [layers, heads]
        self.rms_sum: Optional[np.ndarray] = None       # [layers]

    def add(self, losses: np.ndarray, stats: Dict[str, np.ndarray]) -> None:
        """losses [batch, time] in nats; stats as the model returns them
        (decay_lambda [batch, layers, heads], state_rms [batch, layers]), or
        empty for an arm with no recurrent layer."""
        losses = np.asarray(losses, dtype=np.float64)
        self.loss_sum += losses.sum()
        self.tokens += losses.size
        self.sequences += losses.shape[0]
        for lo, hi in BUCKETS:
            part = losses[:, lo:hi]
            self.bucket_sum[(lo, hi)] += part.sum()
            self.bucket_tokens[(lo, hi)] += part.size
        if "decay_lambda" in stats:
            lam = np.asarray(stats["decay_lambda"], dtype=np.float64).sum(axis=0)
            rms = np.asarray(stats["state_rms"], dtype=np.float64).sum(axis=0)
            self.lambda_sum = lam if self.lambda_sum is None else self.lambda_sum + lam
            self.rms_sum = rms if self.rms_sum is None else self.rms_sum + rms

    def result(self) -> Dict[str, Any]:
        if not self.tokens:
            raise ValueError("no held-out tokens were evaluated")
        out: Dict[str, Any] = {
            "loss": self.loss_sum / self.tokens,
            "tokens": self.tokens,
            "buckets": {f"{lo}-{hi}": (self.bucket_sum[(lo, hi)] / self.bucket_tokens[(lo, hi)]
                                       if self.bucket_tokens[(lo, hi)] else None)
                        for lo, hi in BUCKETS},
        }
        if self.lambda_sum is not None:
            # a = exp(-mean lambda): the geometric mean of a at Delta = 1.
            a = np.exp(-self.lambda_sum / self.sequences)
            out["decay"] = {"min": a.min(axis=1).tolist(),
                            "median": np.median(a, axis=1).tolist(),
                            "max": a.max(axis=1).tolist()}
            out["state_rms"] = (self.rms_sum / self.sequences).tolist()
        return out


class SkipCounter:
    """Optimizer steps the fp16 loss scaler skipped, cumulative over the run.

    A skip shows as the scale dropping across scaler.update(). Checkpointed with
    the optimizer, so steps replayed after a kill are not counted twice;
    design 7.3's 1% bound is read off it.
    """

    def __init__(self) -> None:
        self.count = 0

    def observe(self, scale_before: float, scale_after: float) -> None:
        if scale_after < scale_before:
            self.count += 1

    def state_dict(self) -> Dict[str, int]:
        return {"count": self.count}

    def load_state_dict(self, state: Dict[str, int]) -> None:
        self.count = int(state["count"])
```

**Modify `deluge/train/trainer.py`:**

```diff
--- a/deluge/train/trainer.py
+++ b/deluge/train/trainer.py
@@ -4,8 +4,8 @@ The loop itself is in loop.py and knows nothing about torch. This module is the
 adapter: it builds the model, optimizer and loss scaler, and hands the loop a
 `step_fn` that turns one step's micro-batches into a loss.
 
-The interface M1 has to satisfy
-------------------------------
+The model interface
+-------------------
 `--model-impl` names a factory, "module:attr", defaulting to deluge.model:build.
 
     build(model_config: ModelConfig) -> torch.nn.Module
@@ -20,34 +20,55 @@ loss is L_ce + 0.3 L_mtp + 0.01 L_mod_pred, and the MTP and MoD-predictor terms
 are computed from tensors that never leave the model. Returning them in metrics
 is what lets the run log show which term moved.
 
+Two optional parts, used when present:
+  - model(inputs, targets, "none") -> (token_losses [batch, seq_len], stats),
+    for the held-out eval: reduction is the third positional argument, and the
+    evaluator passes it positionally. stats maps names to tensors with a
+    leading batch dimension (deluge/train/monitors.py reads decay_lambda,
+    state_rms). Needed only when the data has a heldout.bin.
+  - model.no_weight_decay() -> parameter names to leave undecayed beyond the
+    1-D rule.
+
+Data
+----
+`--data` is a uint16 token file. Beside it, optionally:
+  - provenance.json: if it names a piece_len the data is read in pieces
+    (deluge/data/stream.py), and it is copied into the run directory;
+  - heldout.bin: the held-out set. With it the run evaluates every
+    eval_every_tokens and once more when the budget is spent, and completes
+    only once that final eval is written (final_eval.json).
+
 Usage
 -----
     python -m deluge.train \\
-        --model configs/model/dev.yaml \\
+        --model configs/ablations/A0_scan_only.yaml \\
         --train configs/train/screen.yaml \\
-        --data data/tokens.bin \\
+        --data data/long4k/train.bin \\
         --out runs/A0
 
-Exits 0 when the budget is spent and 2 when the session ran out of time and the
+Exits 0 when the run is complete and 2 when the session ran out of time and the
 run is resumable -- see docs/kaggle.md for the loop that reads that.
 """
 
 import argparse
 import contextlib
 import importlib
+import shutil
 import sys
 from pathlib import Path
-from typing import Callable, Dict, List, Tuple
+from typing import Any, Callable, Dict, List, Optional, Tuple
 
 import numpy as np
 
 from ..config import ModelConfig, load_model_config
-from ..data import TokenStream
+from ..data import PROVENANCE, TOKEN_DTYPE, TokenStream, load_provenance, piece_batches
 from .checkpoint import Checkpointer
 from .config import TrainConfig, load_train_config
 from .loop import Outcome, TrainLoop, jsonl_logger
+from .monitors import SUBSET_PIECES, EvalAccumulator, SkipCounter
 
 TORCH_DTYPE = {"fp16": "float16", "bf16": "bfloat16", "fp32": "float32"}
+HELDOUT = "heldout.bin"
 
 
 def resolve_factory(spec: str) -> Callable[[ModelConfig], "torch.nn.Module"]:
@@ -89,6 +110,13 @@ class _ScalerState:
             self.scaler.load_state_dict(state)
 
 
+def _autocast(cfg: TrainConfig, device: str):
+    import torch
+    if device.startswith("cuda") and cfg.dtype != "fp32":
+        return torch.autocast(device_type="cuda", dtype=getattr(torch, TORCH_DTYPE[cfg.dtype]))
+    return contextlib.nullcontext()
+
+
 def build_backend(model_cfg: ModelConfig, cfg: TrainConfig, device: str,
                   data_parallel: bool, factory) -> Tuple[Callable, Dict]:
     """Construct model/optimizer/scaler and the step function that drives them."""
@@ -121,10 +149,8 @@ def build_backend(model_cfg: ModelConfig, cfg: TrainConfig, device: str,
     # so it is checkpointed alongside the optimizer -- resuming with a reset
     # scale replays the ramp and can spike the first steps after a restart.
     scaler = torch.amp.GradScaler(enabled=(cfg.dtype == "fp16" and on_cuda))
-    autocast = (
-        torch.autocast(device_type="cuda", dtype=getattr(torch, TORCH_DTYPE[cfg.dtype]))
-        if on_cuda and cfg.dtype != "fp32" else contextlib.nullcontext()
-    )
+    skips = SkipCounter()
+    autocast = _autocast(cfg, device)
 
     # DataParallel splits each micro-batch across Kaggle's two T4s. It is the
     # inefficient way to use two GPUs (~1.6x, against DDP's ~1.9x) but it is one
@@ -156,12 +182,89 @@ def build_backend(model_cfg: ModelConfig, cfg: TrainConfig, device: str,
             # norm, by whatever factor the scaler happens to be at.
             scaler.unscale_(optimizer)
             totals["grad_norm"] = float(clip_grad_norm_(model.parameters(), cfg.grad_clip))
+        scale = scaler.get_scale() if scaler.is_enabled() else None
         scaler.step(optimizer)
         scaler.update()
+        if scale is not None:
+            skips.observe(scale, scaler.get_scale())
+            totals["loss_scale"] = scaler.get_scale()
+        totals["skipped_steps"] = skips.count
+        if on_cuda:
+            # Peaks since the process started, max over the GPUs DataParallel
+            # uses: what the M1 smoke sizes micro_batch by (docs/kaggle.md).
+            gpus = range(torch.cuda.device_count())
+            totals["peak_alloc_gib"] = round(
+                max(torch.cuda.max_memory_allocated(i) for i in gpus) / 2**30, 3)
+            totals["peak_reserved_gib"] = round(
+                max(torch.cuda.max_memory_reserved(i) for i in gpus) / 2**30, 3)
         return totals
 
     return step_fn, {"model": model, "optimizer": optimizer,
-                     "scaler": _ScalerState(scaler)}
+                     "scaler": _ScalerState(scaler), "skips": skips}
+
+
+def build_evaluator(model, cfg: TrainConfig, device: str, data_parallel: bool,
+                    heldout: np.ndarray, piece_len: int) -> Callable:
+    """The held-out eval: evaluate(n_pieces) -> (full, subset).
+
+    Reads pieces 0 .. n_pieces - 1 of heldout.bin (None: all of them) in
+    batches of micro_batch, under the training autocast, in eval mode with no
+    grad. full covers every piece read; subset the first SUBSET_PIECES of them,
+    or None if fewer were read. It touches neither the training RNG -- the
+    model draws none -- nor the data position, and it leaves the model in the
+    mode it found it in.
+    """
+    import torch
+
+    forward = torch.nn.DataParallel(model) if data_parallel else model
+    autocast = _autocast(cfg, device)
+
+    def evaluate(n_pieces: Optional[int]) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
+        full, subset, seen = EvalAccumulator(), EvalAccumulator(), 0
+        was_training = model.training
+        model.eval()
+        try:
+            with torch.no_grad():
+                for inputs, targets in piece_batches(heldout, piece_len, n_pieces,
+                                                     cfg.micro_batch):
+                    x = torch.from_numpy(inputs).to(device, non_blocking=True)
+                    y = torch.from_numpy(targets).to(device, non_blocking=True)
+                    with autocast:
+                        # "none" positionally: DataParallel copies keyword
+                        # arguments to every GPU, and a last batch of one
+                        # piece would reach the second as keywords alone.
+                        losses, stats = forward(x, y, "none")
+                    losses = losses.float().cpu().numpy()
+                    stats = {k: v.float().cpu().numpy() for k, v in stats.items()}
+                    full.add(losses, stats)
+                    keep = min(len(losses), SUBSET_PIECES - seen)
+                    if keep > 0:
+                        subset.add(losses[:keep], {k: v[:keep] for k, v in stats.items()})
+                    seen += len(losses)
+        finally:
+            model.train(was_training)
+        return full.result(), (subset.result() if subset.tokens else None)
+
+    return evaluate
+
+
+def in_run_eval(evaluate: Callable) -> Dict[str, Any]:
+    """An "eval" record: the first SUBSET_PIECES pieces."""
+    result, _ = evaluate(SUBSET_PIECES)
+    return {"subset_loss": result["loss"], "subset_tokens": result["tokens"],
+            "buckets": result["buckets"], "decay": result.get("decay"),
+            "state_rms": result.get("state_rms")}
+
+
+def final_eval(evaluate: Callable, skips: SkipCounter) -> Dict[str, Any]:
+    """final_eval.json: the full set (the binding A1 metric), the subset (free:
+    it is inside the full set), buckets and monitors over the full set, and the
+    skip count design 7.3 bounds."""
+    full, subset = evaluate(None)
+    return {"full_loss": full["loss"], "full_tokens": full["tokens"],
+            "subset_loss": subset["loss"], "subset_tokens": subset["tokens"],
+            "buckets": full["buckets"], "decay": full.get("decay"),
+            "state_rms": full.get("state_rms"), "skipped_steps": skips.count}
 
 
 
@@ -187,19 +290,43 @@ def run(args: argparse.Namespace) -> Outcome:
           f"= {cfg.total_tokens/1e9:.2f}B, "
           f"{cfg.grad_accum} x micro_batch {cfg.micro_batch}, dtype {cfg.dtype}")
 
+    data = Path(args.data)
+    provenance = load_provenance(data)
+    # Before the model is built: a piece_len that does not fit seq_len stops
+    # the run here, in a second, not after the model is on the GPU.
+    stream = TokenStream.from_path(data, cfg.seq_len, cfg.seed)
+    if provenance is not None:
+        # Travels with the run: the exporter puts it in the HF run.json.
+        shutil.copy2(data.parent / PROVENANCE, out / PROVENANCE)
+
     factory = resolve_factory(args.model_impl)
     step_fn, stateful = build_backend(
         model_cfg, cfg, args.device, args.data_parallel, factory)
 
+    eval_fn = final_eval_fn = None
+    heldout = data.parent / HELDOUT
+    if heldout.exists():
+        if not provenance or "piece_len" not in provenance:
+            raise ValueError(f"{heldout} needs a {PROVENANCE} with piece_len beside "
+                             f"it: the held-out set is read in pieces")
+        evaluate = build_evaluator(
+            stateful["model"], cfg, args.device, args.data_parallel,
+            np.memmap(heldout, dtype=TOKEN_DTYPE, mode="r"), provenance["piece_len"])
+        final_eval_fn = lambda: final_eval(evaluate, stateful["skips"])  # noqa: E731
+        if cfg.eval_every_steps is not None:
+            eval_fn = lambda: in_run_eval(evaluate)  # noqa: E731
+
     loop = TrainLoop(
         cfg=cfg,
-        stream=TokenStream.from_path(args.data, cfg.seq_len, cfg.seed),
+        stream=stream,
         checkpointer=Checkpointer(out, keep_last=cfg.keep_last),
         stateful=stateful,
         step_fn=step_fn,
         meta={"train_fingerprint": cfg.fingerprint,
               "model_fingerprint": repr(model_cfg)},
         log_fn=log,
+        eval_fn=eval_fn,
+        final_eval_fn=final_eval_fn,
     )
     return loop.run(seed_dirs=[Path(d) for d in args.resume_from])
 
@@ -208,7 +335,9 @@ def main(argv=None) -> int:
     parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
     parser.add_argument("--model", required=True, help="model config YAML")
     parser.add_argument("--train", required=True, help="train config YAML")
-    parser.add_argument("--data", required=True, help="uint16 token .bin")
+    parser.add_argument("--data", required=True,
+                        help="uint16 token .bin; provenance.json and heldout.bin "
+                             "beside it are picked up")
     parser.add_argument("--out", required=True, help="checkpoint and log directory")
     parser.add_argument("--resume-from", action="append", default=[],
                         metavar="DIR",
```

- [ ] **Step 4: Run them to see them pass**

Run: `$PY -m pytest tests/test_monitors.py tests/test_torch_backend.py -q`
Expected: `27 passed, 1 skipped`. Then `$PY -m pytest -q`: `433 passed, 1 skipped`.

- [ ] **Step 5: Commit**

```bash
git add deluge/train/monitors.py deluge/train/trainer.py tests/test_monitors.py tests/test_torch_backend.py
git commit -F - <<'EOF'
train: held-out evaluator, stability monitors, skip count, peak memory

With heldout.bin beside --data the run evaluates the first 488 pieces
every eval_every_tokens and the whole set at the end: position buckets,
per-layer decay min/median/max and h RMS, and the checkpointed count of
steps the fp16 scaler skipped. provenance.json is copied into the run
directory; a piece_len that does not fit seq_len stops the run before
the model is built.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_014aUsWk2mR3EEzk211iLJE2
EOF
```

---

