### Task 4: Train budgets: 4096 tokens, the eval cadence, three seeds, the rehearsal

Design §7.1 and §8.1. `eval_every_tokens` is a new required `TrainConfig` field. `_build` rejects missing keys, so `base.yaml` sets it to `null` and every fixture gains it. It stays out of the fingerprint, like `checkpoint_every_tokens`.

**Files:**
- Modify: `deluge/train/config.py`
- Modify: `configs/train/base.yaml`, `configs/train/screen.yaml`, `configs/train/dev.yaml`
- Create: `configs/train/screen_seed2.yaml`, `configs/train/dev_seed2.yaml`, `configs/train/dev_seed3.yaml`, `configs/train/rehearse.yaml`
- Test: `tests/test_train_config.py`; fixtures in `tests/test_torch_backend.py` and `tests/test_resume.py`

**Interfaces:**
- Consumes: nothing new.
- Produces:
  - `TrainConfig.eval_every_tokens: Optional[int]` (positive, or None).
  - `TrainConfig.eval_every_steps -> Optional[int]`: None when evals are off, else `max(1, eval_every_tokens // global_batch_tokens)`.
  - `base.yaml` sets `micro_batch: 4` provisionally; Task 17 measures the real value.

- [ ] **Step 1: Write the failing tests and fixtures**

**Modify `tests/test_train_config.py`:**

```diff
--- a/tests/test_train_config.py
+++ b/tests/test_train_config.py
@@ -30,6 +30,7 @@ SCREEN = dict(
     dtype="fp16",
     seed=1234,
     checkpoint_every_tokens=25_000_000,
+    eval_every_tokens=50_000_000,
     keep_last=2,
     deadline_minutes=660,
 )
@@ -133,7 +134,8 @@ def test_fingerprint_ignores_how_the_run_is_hosted():
     cfg = make()
     for field, value in [("micro_batch", 4), ("keep_last", 5),
                          ("deadline_minutes", 120),
-                         ("checkpoint_every_tokens", 1_000_000)]:
+                         ("checkpoint_every_tokens", 1_000_000),
+                         ("eval_every_tokens", None)]:
         assert dataclasses.replace(cfg, **{field: value}).fingerprint == cfg.fingerprint
 
 
@@ -149,7 +151,8 @@ def test_fingerprint_catches_a_changed_optimization(field, value):
 # ---- the shipped configs -------------------------------------------------- #
 
 def test_shipped_budgets_load():
-    for name in ("base", "screen", "dev"):
+    for name in ("base", "screen", "dev", "smoke", "rehearse", "screen_seed2",
+                 "dev_seed2", "dev_seed3"):
         assert load_train_config(REPO / f"configs/train/{name}.yaml").total_steps > 0
 
 
@@ -179,7 +182,8 @@ def test_screening_is_a_measurement_not_a_model():
 def test_screen_and_dev_differ_only_in_the_budget():
     screen = load_train_config(REPO / "configs/train/screen.yaml")
     dev = load_train_config(REPO / "configs/train/dev.yaml")
-    budget_fields = {"total_tokens", "warmup_tokens", "checkpoint_every_tokens"}
+    budget_fields = {"total_tokens", "warmup_tokens", "checkpoint_every_tokens",
+                     "eval_every_tokens"}
     for f in dataclasses.fields(TrainConfig):
         if f.name not in budget_fields:
             assert getattr(screen, f.name) == getattr(dev, f.name), (
@@ -187,6 +191,65 @@ def test_screen_and_dev_differ_only_in_the_budget():
                 f"arms trained under the two would not be comparable")
 
 
+# ---- M1: 4096-token sequences, held-out evals, seeds ------------------------ #
+
+def test_a_step_is_sixty_four_sequences_of_4096():
+    # M1 design D5 and 8.1: the step count and the LR schedule are unchanged
+    # from 1024, because a step is still 262,144 tokens.
+    cfg = load_train_config(REPO / "configs/train/base.yaml")
+    assert cfg.seq_len == 4096 and cfg.sequences_per_step == 64
+    # micro_batch splits over two T4s and must divide the step's 64 sequences:
+    # a power of two, not merely even.
+    assert cfg.micro_batch & (cfg.micro_batch - 1) == 0 and 64 % cfg.micro_batch == 0
+
+
+def test_rejects_a_non_positive_eval_cadence():
+    with pytest.raises(ConfigError, match="eval_every_tokens"):
+        make(eval_every_tokens=0)
+
+
+def test_no_eval_cadence_means_no_in_run_evals():
+    assert make(eval_every_tokens=None).eval_every_steps is None
+
+
+@pytest.mark.parametrize("name, every", [("screen", 190), ("dev", 381)])
+def test_evals_land_on_checkpoint_steps(name, every):
+    # When both are due the eval runs first, so a kill during it reruns the
+    # eval on resume rather than skipping past it (deluge/train/loop.py).
+    cfg = load_train_config(REPO / f"configs/train/{name}.yaml")
+    assert cfg.eval_every_steps == every
+    assert cfg.eval_every_steps % cfg.checkpoint_every_steps == 0
+
+
+def test_the_rehearsal_saves_evaluates_and_finishes():
+    # Batch 0 must exercise a save, an in-run eval and the final eval.
+    cfg = load_train_config(REPO / "configs/train/rehearse.yaml")
+    assert cfg.total_steps == 80
+    assert cfg.warmup_tokens == 10 * cfg.global_batch_tokens
+    assert cfg.checkpoint_every_steps == 20 and cfg.eval_every_steps == 40
+
+
+@pytest.mark.parametrize("seeded, budget, seed", [
+    ("screen_seed2", "screen", 4321), ("dev_seed2", "dev", 4321), ("dev_seed3", "dev", 7777),
+])
+def test_a_seed_config_changes_only_the_seed(seeded, budget, seed):
+    one = load_train_config(REPO / f"configs/train/{seeded}.yaml")
+    base = load_train_config(REPO / f"configs/train/{budget}.yaml")
+    assert one.seed == seed
+    assert dataclasses.replace(one, seed=base.seed) == base
+
+
+def test_the_three_seeds_share_no_epoch_ordering():
+    # TokenStream keys epoch e's order as seed + e. Seeds whose keys collide
+    # would see the same data order in some epoch, and their difference would
+    # understate the noise the verdicts are built on.
+    seeds = [load_train_config(REPO / f"configs/train/{name}.yaml").seed
+             for name in ("dev", "dev_seed2", "dev_seed3")]
+    assert seeds == [1234, 4321, 7777]
+    keys = [{seed + epoch for epoch in range(100)} for seed in seeds]
+    assert not (keys[0] & keys[1] or keys[0] & keys[2] or keys[1] & keys[2])
+
+
 # ---- auxiliary loss weights (spec 7) -------------------------------------- #
 
 @pytest.mark.parametrize("field", ["mtp_weight", "mtp_weight_final",
```

**Modify `tests/test_torch_backend.py`:**

```diff
--- a/tests/test_torch_backend.py
+++ b/tests/test_torch_backend.py
@@ -38,7 +38,7 @@ BUDGET = dict(
     mtp_weight=0.3, mtp_weight_final=0.1, mtp_anneal_from=0.6,
     mod_pred_weight=0.01, router_z_weight=1.0e-3,
     dtype="fp32", seed=5, checkpoint_every_tokens=256 * 4,
-    keep_last=2, deadline_minutes=None,
+    eval_every_tokens=None, keep_last=2, deadline_minutes=None,
 )
 
 
```

**Modify `tests/test_resume.py`:**

```diff
--- a/tests/test_resume.py
+++ b/tests/test_resume.py
@@ -45,6 +45,7 @@ BUDGET = dict(
     dtype="fp32",
     seed=99,
     checkpoint_every_tokens=128 * 4,
+    eval_every_tokens=None,
     keep_last=2,
     deadline_minutes=None,
 )
```

- [ ] **Step 2: Run them to see them fail**

Run: `$PY -m pytest tests/test_train_config.py tests/test_torch_backend.py tests/test_resume.py -q`
Expected: about 72 failures, nearly all `TypeError: TrainConfig.__init__() got an unexpected keyword argument 'eval_every_tokens'` from the fixtures, plus the new budget tests.

- [ ] **Step 3: Add the field and the budgets**

**Modify `deluge/train/config.py`:**

```diff
--- a/deluge/train/config.py
+++ b/deluge/train/config.py
@@ -41,6 +41,7 @@ class TrainConfig:
     dtype: str
     seed: int
     checkpoint_every_tokens: int
+    eval_every_tokens: Optional[int]
     keep_last: int
     deadline_minutes: Optional[float]
 
@@ -101,6 +102,11 @@ class TrainConfig:
                 "keep_last must be at least 1; rotation that deletes the only "
                 "checkpoint would make the run unresumable"
             )
+        if self.eval_every_tokens is not None and self.eval_every_tokens <= 0:
+            raise ConfigError(
+                f"eval_every_tokens ({self.eval_every_tokens}) must be positive, "
+                f"or null for no in-run evals"
+            )
         if self.deadline_minutes is not None and self.deadline_minutes <= 0:
             raise ConfigError(
                 f"deadline_minutes ({self.deadline_minutes}) must be positive, "
@@ -127,15 +133,24 @@ class TrainConfig:
     def checkpoint_every_steps(self) -> int:
         return max(1, self.checkpoint_every_tokens // self.global_batch_tokens)
 
+    @property
+    def eval_every_steps(self) -> Optional[int]:
+        """The in-run eval cadence, or None for none. The final eval does not
+        depend on it: it runs whenever there is a heldout.bin (loop.py)."""
+        if self.eval_every_tokens is None:
+            return None
+        return max(1, self.eval_every_tokens // self.global_batch_tokens)
+
     @property
     def fingerprint(self) -> str:
         """The fields a resume may not change.
 
-        micro_batch, keep_last, deadline_minutes and checkpoint_every_tokens are
-        absent on purpose: those are how a run fits its host, and a session that
-        moves from a T4 to a 4090 must be free to change them. Everything that
-        defines the optimization is here, so resuming a dev run under a
-        screening budget fails loudly instead of silently rescheduling the LR.
+        micro_batch, keep_last, deadline_minutes, checkpoint_every_tokens and
+        eval_every_tokens are absent on purpose: those are how a run fits its
+        host and what it records, and a session that moves from a T4 to a 4090
+        must be free to change them. Everything that defines the optimization
+        is here, so resuming a dev run under a screening budget fails loudly
+        instead of silently rescheduling the LR.
         """
         return repr((
             self.seq_len, self.global_batch_tokens, self.total_tokens,
```

**Modify `configs/train/base.yaml`:**

```diff
--- a/configs/train/base.yaml
+++ b/configs/train/base.yaml
@@ -5,14 +5,21 @@
 # environment, not hyperparameters, and differ between Kaggle and local. They
 # are CLI arguments so that a config file is portable between the two.
 
-seq_len: 1024
+# 4096 because A1's claim is about long-range state (M1 design D5): at 1024 the
+# stacked 512-token windows of blocks 4, 8 and 12 already span the sequence,
+# and A1 would test only local mixing. The data comes in pieces of
+# seq_len + 1 tokens, one document each (docs/kaggle.md, "Data").
+seq_len: 4096
 
 # Tokens consumed per optimizer step. This, not micro_batch, defines the
 # optimization: micro_batch only says how the step is chunked to fit in VRAM,
 # and grad_accum is derived from the two. Moving between a T4 and a 4090 should
 # change micro_batch and nothing else -- the loss curve must not notice.
-global_batch_tokens: 262144    # 256 sequences of 1024
-micro_batch: 8                 # sequences per forward; 32 accumulation steps
+global_batch_tokens: 262144    # 64 sequences of 4096
+# Sequences per forward, split over both T4s by --data-parallel, so twice the
+# per-GPU size. A power of two, so it divides the 64 sequences of a step; set
+# by the M1 local smoke (docs/kaggle.md, "Memory").
+micro_batch: 4                 # 16 accumulation steps
 
 total_tokens: 500_000_000
 
@@ -54,4 +61,10 @@ seed: 1234
 # cleanly before that rather than losing the partial step. null = no deadline.
 checkpoint_every_tokens: 25_000_000
 keep_last: 2
+
+# Held-out eval cadence in tokens, on the first ~2M tokens of heldout.bin. null
+# turns the in-run evals off; the final eval on the whole held-out set still
+# runs whenever heldout.bin sits next to the training data, and the run only
+# completes once it has (deluge/train/loop.py). The budgets set it.
+eval_every_tokens: null
 deadline_minutes: 660
```

**Modify `configs/train/screen.yaml`:**

```diff
--- a/configs/train/screen.yaml
+++ b/configs/train/screen.yaml
@@ -2,7 +2,7 @@
 #
 # A1 asks whether CfC beats a gated conv *within noise*. That is a matched
 # comparison, and comparisons separate long before either arm is trained out.
-# 500M tokens is 0.22 tokens/param against dev's 20 -- far under Chinchilla, and
+# 500M tokens is 4.5 tokens/param against dev's 20 -- far under Chinchilla, and
 # deliberately so: no arm here is a model, each is a measurement.
 #
 # On Kaggle's 2xT4 this is ~6 h per arm, so the A0-A5 ladder plus the B1/B3
@@ -13,3 +13,4 @@ extends: base.yaml
 total_tokens: 500_000_000
 warmup_tokens: 10_000_000
 checkpoint_every_tokens: 25_000_000
+eval_every_tokens: 50_000_000      # 190 steps: every second checkpoint
```

**Modify `configs/train/dev.yaml`:**

```diff
--- a/configs/train/dev.yaml
+++ b/configs/train/dev.yaml
@@ -10,3 +10,4 @@ extends: base.yaml
 total_tokens: 2_260_000_000
 warmup_tokens: 45_000_000
 checkpoint_every_tokens: 100_000_000
+eval_every_tokens: 100_000_000     # 381 steps: on every checkpoint
```

**Create `configs/train/screen_seed2.yaml`:**

```yaml
# The screening budget on a second seed (M1 design 8.1): m1-a0-cfc-s2, whose
# distance from m1-a0-cfc-s1 is A0's noise estimate.
#
# The seed sets both the data order and the init. 4321, not 1235: the stream
# keys each epoch's order as seed + epoch, so adjacent seeds would share
# orderings across epochs.
extends: screen.yaml

seed: 4321
```

**Create `configs/train/dev_seed2.yaml`:**

```yaml
# The dev budget on the second of the binding A1 verdict's three seeds (M1
# design 8.3). Why 4321: configs/train/screen_seed2.yaml.
extends: dev.yaml

seed: 4321
```

**Create `configs/train/dev_seed3.yaml`:**

```yaml
# The dev budget on the third of the binding A1 verdict's three seeds (M1
# design D4). 7777 shares no seed + epoch ordering key with 1234 or 4321
# within 100 epochs.
extends: dev.yaml

seed: 7777
```

**Create `configs/train/rehearse.yaml`:**

```yaml
# Batch 0 (M1 design D10): one short real-model run on Kaggle before batch 1,
# and the budget of the local smoke on the 5070 Ti that sets micro_batch.
#
# Long enough that a checkpoint, an in-run eval and the final eval all run;
# short enough to finish well inside an hour.
extends: screen.yaml

total_tokens: 20_971_520            # 80 steps of 262,144
warmup_tokens: 2_621_440            # 10 steps
checkpoint_every_tokens: 5_242_880  # every 20 steps
eval_every_tokens: 10_485_760       # every 40 steps
```

- [ ] **Step 4: Run them to see them pass**

Run: `$PY -m pytest tests/test_train_config.py tests/test_torch_backend.py tests/test_resume.py -q`
Expected: `76 passed, 1 skipped`. Then `$PY -m pytest -q`: `344 passed, 1 skipped`.

- [ ] **Step 5: Commit**

```bash
git add deluge/train/config.py configs/train tests/test_train_config.py tests/test_torch_backend.py tests/test_resume.py
git commit -F - <<'EOF'
train: 4096-token sequences, held-out eval cadence, three seeds, rehearsal

seq_len 4096 at the same 262,144 tokens a step (design D5).
eval_every_tokens is null in base and set by screen (50M) and dev (100M),
landing on checkpoint steps. Seeds 4321 and 7777 share no epoch ordering
with 1234. rehearse.yaml is batch 0: 80 steps with a save, an in-run
eval and the final eval.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_014aUsWk2mR3EEzk211iLJE2
EOF
```

---

