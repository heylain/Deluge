### Task 9: Loop: in-run evals and the final-eval completion marker

Design §7.1. `loop.py` stays torch-free and gains an eval cadence, the way it already has a checkpoint cadence. When both are due, the eval runs first, so a kill during it reruns the eval on resume. Once the budget is spent and a `final_eval_fn` exists, the loop writes `final_eval.json` atomically, and the run is complete only once that file exists. With no `final_eval_fn` (synthetic data, the smoke rehearsal), completion stays as it is today.

**Files:**
- Modify: `deluge/train/loop.py`
- Test: `tests/test_resume.py`

**Interfaces:**
- Consumes: `TrainConfig.eval_every_steps` (Task 4).
- Produces:
  - `TrainLoop(..., eval_fn: Optional[EvalFn] = None, final_eval_fn: Optional[EvalFn] = None)`, where `EvalFn = Callable[[], Dict[str, Any]]`.
  - In-run records are logged as `{"event": "eval", "step", "tokens_seen", **eval_fn()}`.
  - `TrainLoop.final_eval_path` is `out_dir / "final_eval.json"` (`loop.FINAL_EVAL`). It holds `{"step", "tokens_seen", **final_eval_fn()}`, which is also logged as `{"event": "final_eval", ...}`.
  - `write_json_atomic(path, record)`.
  - `Outcome.complete` means the budget is spent and, if there is a `final_eval_fn`, its file exists.

- [ ] **Step 1: Write the failing tests**

**Modify `tests/test_resume.py`:**

```diff
--- a/tests/test_resume.py
+++ b/tests/test_resume.py
@@ -13,6 +13,7 @@ torch objects plug into the same sockets.
 """
 
 import dataclasses
+import json
 from pathlib import Path
 
 import numpy as np
@@ -107,7 +108,8 @@ def make_step_fn(model, optimizer, clock, losses, seconds_per_step=1.0):
     return step_fn
 
 
-def build(tmp_path: Path, cfg: TrainConfig, clock=None, corpus_seed=0):
+def build(tmp_path: Path, cfg: TrainConfig, clock=None, corpus_seed=0, **evals):
+    """evals: eval_fn and final_eval_fn, passed through to the loop."""
     clock = clock or FakeClock()
     model, optimizer, losses = StubModel(), StubOptimizer(), []
     tokens = np.random.default_rng(corpus_seed).integers(
@@ -121,6 +123,7 @@ def build(tmp_path: Path, cfg: TrainConfig, clock=None, corpus_seed=0):
         step_fn=make_step_fn(model, optimizer, clock, losses),
         meta={"train_fingerprint": cfg.fingerprint, "model_fingerprint": "stub"},
         clock=clock,
+        **evals,
     )
     return loop, model, optimizer, losses, clock
 
@@ -294,3 +297,132 @@ def test_a_step_that_reports_no_loss_fails_loudly(tmp_path):
     loop.step_fn = lambda batches, lr: {"ce": 0.5}
     with pytest.raises(KeyError, match="without a 'loss' key"):
         loop.run()
+
+
+# --------------------------------------------------------------------------- #
+# Held-out evals (M1 design 7.1)
+# --------------------------------------------------------------------------- #
+
+class Counter:
+    """Checkpointed state that counts steps, like the trainer's SkipCounter."""
+
+    def __init__(self):
+        self.count = 0
+
+    def state_dict(self):
+        return {"count": self.count}
+
+    def load_state_dict(self, state):
+        self.count = state["count"]
+
+
+def test_evals_move_neither_the_step_count_nor_the_data_position(tmp_path):
+    cfg = TrainConfig(**BUDGET)
+    every_step = dataclasses.replace(cfg, eval_every_tokens=cfg.global_batch_tokens)
+    plain, model_a, _, losses_a, _ = build(tmp_path / "plain", cfg)
+    plain.run()
+
+    calls = []
+    evaluated, model_b, _, losses_b, _ = build(
+        tmp_path / "evals", every_step,
+        eval_fn=lambda: calls.append(1) or {"subset_loss": 1.0})
+    records = []
+    evaluated.log_fn = records.append
+    evaluated.run()
+
+    assert losses_a == losses_b and np.array_equal(model_a.w, model_b.w)
+    assert len(calls) == cfg.total_steps
+    evals = [r for r in records if r["event"] == "eval"]
+    assert [r["step"] for r in evals] == list(range(1, cfg.total_steps + 1))
+    assert evals[0]["subset_loss"] == 1.0 and evals[0]["tokens_seen"] == cfg.global_batch_tokens
+
+
+def test_an_eval_due_with_a_checkpoint_runs_before_the_save(tmp_path):
+    # A kill during the eval then resumes from the previous checkpoint and
+    # reruns the eval, rather than resuming past it.
+    cfg = dataclasses.replace(TrainConfig(**BUDGET),
+                              eval_every_tokens=BUDGET["checkpoint_every_tokens"])
+    events = []
+    loop, *_ = build(tmp_path / "order", cfg,
+                     eval_fn=lambda: events.append(("eval", loop.step)) or {})
+    save = loop.checkpointer.save
+    loop.checkpointer.save = lambda step, *a: events.append(("save", step)) or save(step, *a)
+    loop.run()
+    assert events.index(("eval", 4)) < events.index(("save", 4))
+
+
+def test_the_final_eval_is_the_completion_marker(tmp_path):
+    cfg = TrainConfig(**BUDGET)
+    loop, *_ = build(tmp_path / "final", cfg, final_eval_fn=lambda: {"full_loss": 2.5})
+    outcome = loop.run()
+    assert outcome.complete and outcome.exit_code == 0
+    record = json.loads(loop.final_eval_path.read_text())
+    assert record == {"step": 20, "tokens_seen": 20 * cfg.global_batch_tokens,
+                      "full_loss": 2.5}
+    assert not list(loop.final_eval_path.parent.glob(".*.tmp"))
+
+
+def test_a_resume_with_the_budget_spent_runs_only_the_final_eval(tmp_path):
+    # Review focus: a session killed during the final eval. The checkpoint at
+    # total_steps exists; final_eval.json does not.
+    cfg = TrainConfig(**BUDGET)
+
+    def killed():
+        raise KeyboardInterrupt("Kaggle stopped the session")
+
+    first, *_ = build(tmp_path / "k", cfg, final_eval_fn=killed)
+    with pytest.raises(KeyboardInterrupt):
+        first.run()
+    assert not first.final_eval_path.exists()
+
+    calls = []
+    second, _, _, losses, _ = build(tmp_path / "k", cfg,
+                                    final_eval_fn=lambda: calls.append(1) or {})
+    outcome = second.run()
+    assert losses == [] and calls == [1]
+    assert outcome.complete and outcome.exit_code == 0
+
+
+def test_an_interrupted_run_runs_no_final_eval(tmp_path):
+    cfg = dataclasses.replace(TrainConfig(**BUDGET), deadline_minutes=10 / 60)
+    calls = []
+    loop, *_ = build(tmp_path / "i", cfg, final_eval_fn=lambda: calls.append(1) or {})
+    assert loop.run().exit_code == 2
+    assert calls == [] and not loop.final_eval_path.exists()
+
+
+def test_without_a_final_eval_the_spent_budget_completes_the_run(tmp_path):
+    # Synthetic data and the chain's smoke runs have no heldout.bin: they must
+    # still finish, or the chain would resume them forever.
+    loop, *_ = build(tmp_path / "s", TrainConfig(**BUDGET))
+    assert loop.run().exit_code == 0
+    assert not loop.final_eval_path.exists()
+
+
+def test_checkpointed_counts_are_not_recounted_after_a_kill(tmp_path):
+    # The fp16 skip count is checkpointed (deluge/train/monitors.py): steps
+    # replayed after a kill must not be counted twice.
+    cfg = TrainConfig(**BUDGET)
+
+    def make(directory, die_at=None):
+        counter, calls = Counter(), []
+        loop, *_ = build(directory, cfg)
+        loop.stateful["counter"] = counter
+        inner = loop.step_fn
+
+        def step_fn(batches, lr):
+            calls.append(1)
+            if len(calls) == die_at:
+                raise KeyboardInterrupt("killed mid-step")
+            counter.count += 1
+            return inner(batches, lr)
+
+        loop.step_fn = step_fn
+        return loop, counter
+
+    killed, _ = make(tmp_path / "c", die_at=10)      # checkpoints at 4 and 8
+    with pytest.raises(KeyboardInterrupt):
+        killed.run()
+    resumed, counter = make(tmp_path / "c")
+    resumed.run()
+    assert counter.count == cfg.total_steps
```

- [ ] **Step 2: Run them to see them fail**

Run: `$PY -m pytest tests/test_resume.py -q`
Expected: `6 failed, 12 passed`: `TypeError: TrainLoop.__init__() got an unexpected keyword argument 'eval_fn'`, or a missing `final_eval_path`. `test_checkpointed_counts_are_not_recounted_after_a_kill` already passes. It pins the restore behaviour that Task 10's skip counter relies on.

- [ ] **Step 3: Add the cadence and the final eval**

**Modify `deluge/train/loop.py`:**

```diff
--- a/deluge/train/loop.py
+++ b/deluge/train/loop.py
@@ -4,10 +4,17 @@ Deliberately knows nothing about torch. Everything specific to the model lives
 behind `step_fn`, which is handed the micro-batches for one optimizer step and
 returns a loss. What is left is the part that has to be exactly right for a run
 to survive being killed -- step accounting, data position, when to save, when to
-stop -- and it is testable, in full, on a machine with no GPU.
+evaluate, when to stop -- and it is testable, in full, on a machine with no GPU.
+
+Evaluation is injected the same way. eval_fn runs every eval_every_steps and is
+logged as an "eval" record; final_eval_fn runs once the budget is spent and is
+written to final_eval.json, the run's completion marker: with a final eval the
+run is complete only once that file exists, so a session killed during the
+final eval leaves a resumable run, and the next one runs only the eval.
 """
 
 import json
+import os
 import signal
 import time
 from dataclasses import dataclass
@@ -24,6 +31,10 @@ Batch = Tuple[np.ndarray, np.ndarray]
 # logging separately -- spec 7's objective is L_ce + 0.3 L_mtp + 0.01 L_mod_pred,
 # and a run that only records the sum cannot tell which term moved.
 StepFn = Callable[[List[Batch], float], Union[float, Dict[str, float]]]
+# An eval returns the fields of its record: losses, position buckets, monitors.
+EvalFn = Callable[[], Dict[str, Any]]
+
+FINAL_EVAL = "final_eval.json"
 
 
 class ResumeMismatch(RuntimeError):
@@ -40,7 +51,8 @@ class Outcome:
 
     @property
     def exit_code(self) -> int:
-        """0 when the budget is spent, 2 when the run is merely interrupted.
+        """0 when the run is complete -- the budget spent and, with a held-out
+        set, final_eval.json written -- and 2 when it is merely interrupted.
 
         A notebook reads this to decide whether to queue another session, so the
         two cases must not share an exit code.
@@ -59,6 +71,8 @@ class TrainLoop:
         meta: Optional[Dict[str, Any]] = None,
         clock: Callable[[], float] = time.monotonic,
         log_fn: Optional[Callable[[Dict[str, Any]], None]] = None,
+        eval_fn: Optional[EvalFn] = None,
+        final_eval_fn: Optional[EvalFn] = None,
     ):
         self.cfg = cfg
         self.stream = stream
@@ -68,11 +82,17 @@ class TrainLoop:
         self.meta = dict(meta or {})
         self.clock = clock
         self.log_fn = log_fn or (lambda record: None)
+        self.eval_fn = eval_fn
+        self.final_eval_fn = final_eval_fn
         self.step = 0
         self._stop_reason: Optional[str] = None
 
     # ---- accounting ------------------------------------------------------ #
 
+    @property
+    def final_eval_path(self) -> Path:
+        return self.checkpointer.out_dir / FINAL_EVAL
+
     @property
     def tokens_seen(self) -> int:
         """Derived from step, never stored: two counters would drift apart."""
@@ -180,6 +200,13 @@ class TrainLoop:
                     if last_step_seconds > 0 else None,
                 })
 
+                if (self.eval_fn is not None and cfg.eval_every_steps is not None
+                        and self.step % cfg.eval_every_steps == 0):
+                    # Before the save, not after: a kill during the eval then
+                    # resumes from the previous checkpoint and runs it again,
+                    # instead of resuming past this step and never logging it.
+                    self.log_fn({"event": "eval", "step": self.step,
+                                 "tokens_seen": self.tokens_seen, **self.eval_fn()})
                 if self.step % cfg.checkpoint_every_steps == 0:
                     self._save()
                     last_saved = self.step
@@ -189,7 +216,15 @@ class TrainLoop:
         # Always leave a checkpoint at the stopping point, or the session's
         # remaining work since the last cadence save is lost.
         path = self._save() if self.step != last_saved else self._latest_path()
-        complete = self.step >= cfg.total_steps
+        spent = self.step >= cfg.total_steps
+        if spent and self.final_eval_fn is not None and not self.final_eval_path.exists():
+            # After the save, so a kill here costs only the eval: the next
+            # session resumes at total_steps and comes straight back to it.
+            record = {"step": self.step, "tokens_seen": self.tokens_seen,
+                      **self.final_eval_fn()}
+            write_json_atomic(self.final_eval_path, record)
+            self.log_fn({"event": "final_eval", **record})
+        complete = spent and (self.final_eval_fn is None or self.final_eval_path.exists())
         outcome = Outcome(step=self.step, tokens_seen=self.tokens_seen,
                           complete=complete,
                           reason="complete" if complete else reason,
@@ -210,6 +245,14 @@ class TrainLoop:
         return found[0][1] if found else None
 
 
+def write_json_atomic(path: Path, record: Dict[str, Any]) -> None:
+    """Temp file, then os.replace: final_eval.json marks the run complete, so a
+    kill mid-write must leave no file rather than half of one."""
+    tmp = path.with_name(f".{path.name}.tmp")
+    tmp.write_text(json.dumps(record, indent=2) + "\n")
+    os.replace(tmp, path)
+
+
 def jsonl_logger(path: Path, echo: bool = True) -> Callable[[Dict[str, Any]], None]:
     """Append-mode run log. Appends, so a resumed session extends one file."""
     path.parent.mkdir(parents=True, exist_ok=True)
```

- [ ] **Step 4: Run them to see them pass**

Run: `$PY -m pytest tests/test_resume.py -q`
Expected: `18 passed`. Then `$PY -m pytest -q`: `417 passed, 1 skipped`.

- [ ] **Step 5: Commit**

```bash
git add deluge/train/loop.py tests/test_resume.py
git commit -F - <<'EOF'
train: in-run evals and final_eval.json as the completion marker

eval_fn runs every eval_every_steps, before a checkpoint due at the same
step. With a final_eval_fn the run completes only once final_eval.json
is written, atomically, so a session killed during the final eval
leaves a run whose next session runs only the eval.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_014aUsWk2mR3EEzk211iLJE2
EOF
```

---

