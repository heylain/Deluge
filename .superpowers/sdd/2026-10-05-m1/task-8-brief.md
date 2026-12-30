### Task 8: The model, `build()`, and the trainer's no-decay hook

Design §4.1 and §4.3. The model is the embedding, `n_units` × (C, C, C, A) blocks, a final RMSNorm, the tied unembedding, and fp32 cross-entropy. `reduction="none"` is the eval contract. The trainer leaves the parameters that `model.no_weight_decay()` names undecayed, and a factory without that method still works.

**Files:**
- Create: `deluge/model/ffn/__init__.py`, `deluge/model/ffn/dense.py`, `deluge/model/block.py`, `deluge/model/model.py`
- Modify: `deluge/model/__init__.py` (currently empty), `deluge/train/trainer.py` (the weight-decay groups and the `resolve_factory` messages)
- Test: `tests/test_model.py`; `tests/test_train_cli.py` and `tests/test_torch_backend.py` change

**Interfaces:**
- Consumes: `make_mixer` (Task 7), `init.STD` and `init.output_std` (Task 6), `ModelConfig` and `CFC_PER_UNIT` (`deluge/config.py`), `RMSNorm`.
- Produces:
  - `SwiGLU(d_model, cfg: DenseFFN, out_std=STD)`, with `W_gate`, `W_up` and `W_down`.
  - `Block(d_model, mixer, ffn)`, with `.recurrent` and `forward(x, stats=None)`. A stats dict of lists collects `decay_lambda [B,H]` and `state_rms [B]` per recurrent block.
  - `deluge.model.build(cfg) -> Model` and `deluge.model.Model`.
  - `Model.forward(inputs, targets, reduction="mean")` returns `(scalar loss, {})`. With `reduction="none"` it returns `(token_losses [B,T] fp32, stats)`, where stats is `{"decay_lambda": [B, L, H], "state_rms": [B, L]}`, or `{}` with no recurrent layer.
  - `Model.no_weight_decay() -> List[str]`: every parameter name ending in `conv_buf0`, `sink_k` or `sink_v`.
  - `Model(cfg)` raises `NotImplementedError` mentioning M2 for MoD, MTP or summaries.
  - `build_backend` puts the names from `no_weight_decay()` in the undecayed group. It raises `ValueError` for a name that is not a trainable parameter.

- [ ] **Step 1: Write the failing tests**

**Create `tests/test_model.py`:**

```python
"""The assembled model: its size, its starting loss, that it learns, and the
contracts the trainer and the evaluator call."""

import math
from pathlib import Path

import pytest
import torch

from deluge.config import ModelConfig, load_model_config
from deluge.model import build
from deluge.model.init import STD

REPO = Path(__file__).resolve().parents[1]
ARMS = ["A0_scan_only", "A1_conv_baseline", "A1_lru_baseline", "A0_transformer_baseline"]

TINY = dict(d_model=64, n_heads=4, n_kv_heads=2, head_dim=16, window=16, chunk=8,
            summary_sources=[], vocab_size=128, tie_embeddings=True, n_units=1,
            n_sink=2, ffn={"type": "dense", "d_ff": 128}, mod=None, mtp=None)
TINY_MIXERS = {
    "cfc": {"type": "cfc", "d_inner": 48, "n_decay_heads": 4, "conv_kernel": 4,
            "delta_aware": True, "a_min": 0.9, "a_max": 0.999},
    "lru": {"type": "lru", "d_inner": 48, "n_decay_heads": 4, "a_min": 0.9, "a_max": 0.999},
    "gated_conv": {"type": "gated_conv", "d_inner": 48, "conv_kernel": 3},
    "attention": {"type": "attention"},
}


def tiny(kind: str) -> ModelConfig:
    return ModelConfig.from_dict({**TINY, "mixer": TINY_MIXERS[kind]})


def arm(name: str) -> ModelConfig:
    return load_model_config(REPO / f"configs/ablations/{name}.yaml")


@pytest.mark.parametrize("name", ARMS)
def test_the_built_model_has_exactly_the_configured_parameters(name):
    # The M1 param match is made in config.py; it only holds if the modules
    # are what config.py costs. On the meta device: no memory, no init time.
    cfg = arm(name)
    with torch.device("meta"):
        model = build(cfg)
    assert sum(p.numel() for p in model.parameters()) == cfg.params().total


@pytest.mark.parametrize("name", ARMS)
def test_a_fresh_model_starts_near_the_uniform_loss(name):
    # ln V + sigma^2 / 2, with sigma = STD * sqrt(d_model) ~ 0.55 the logit SD a
    # tied std-0.02 embedding gives through a unit-RMS final norm: ~10.53 nats.
    # Far off it means an init bug -- a gate that starts closed, a residual
    # branch that starts too loud -- not bad luck.
    cfg = arm(name)
    torch.manual_seed(0)
    model = build(cfg)
    tokens = torch.randint(0, cfg.vocab_size, (2, 129), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        loss, _ = model(tokens[:, :-1], tokens[:, 1:])
    expected = math.log(cfg.vocab_size) + (STD * math.sqrt(cfg.d_model)) ** 2 / 2
    assert abs(loss.item() - expected) < 0.3, f"{loss.item():.3f} against {expected:.3f}"


@pytest.mark.parametrize("kind", TINY_MIXERS)
def test_a_tiny_model_overfits_one_batch(kind):
    torch.manual_seed(0)
    model = build(tiny(kind))
    tokens = torch.randint(0, 128, (2, 33), generator=torch.Generator().manual_seed(1))
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    losses = []
    for _ in range(150):
        loss, _ = model(tokens[:, :-1], tokens[:, 1:])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < 0.1 * losses[0], f"{losses[0]:.3f} -> {losses[-1]:.3f}"


def test_per_token_losses_average_to_the_training_loss():
    model = build(tiny("cfc"))
    tokens = torch.randint(0, 128, (3, 33))
    loss, metrics = model(tokens[:, :-1], tokens[:, 1:])
    losses, stats = model(tokens[:, :-1], tokens[:, 1:], reduction="none")
    assert loss.ndim == 0 and metrics == {}
    assert losses.shape == (3, 32)
    torch.testing.assert_close(losses.mean(), loss)
    # Leading batch dimension on everything, so DataParallel can gather it:
    # 3 recurrent layers (C, C, C, A) of 4 decay heads.
    assert stats["decay_lambda"].shape == (3, 3, 4)
    assert stats["state_rms"].shape == (3, 3)


def test_the_monitors_read_the_initial_decay_grid():
    # W_f = 0 at init, so the mean lambda is softplus(b_f) whatever the input.
    model = build(tiny("cfc"))
    tokens = torch.randint(0, 128, (2, 33))
    _, stats = model(tokens[:, :-1], tokens[:, 1:], reduction="none")
    expected = torch.nn.functional.softplus(model.blocks[0].mixer.W_f.bias.float())
    torch.testing.assert_close(stats["decay_lambda"][0, 0], expected)


@pytest.mark.parametrize("kind", ["gated_conv", "attention"])
def test_arms_without_recurrent_state_report_no_monitors(kind):
    model = build(tiny(kind))
    tokens = torch.randint(0, 128, (2, 17))
    _, stats = model(tokens[:, :-1], tokens[:, 1:], reduction="none")
    assert stats == {}


def test_rejects_an_unknown_reduction():
    model = build(tiny("cfc"))
    tokens = torch.randint(0, 128, (1, 9))
    with pytest.raises(ValueError, match="reduction"):
        model(tokens[:, :-1], tokens[:, 1:], reduction="sum")


def test_no_weight_decay_names_the_conv_buffers_and_the_sinks():
    names = build(tiny("cfc")).no_weight_decay()
    assert "blocks.0.mixer.conv_buf0" in names
    assert {"blocks.3.mixer.sink_k", "blocks.3.mixer.sink_v"} <= set(names)
    assert all(n.endswith(("conv_buf0", "sink_k", "sink_v")) for n in names)


def test_m2_features_are_refused_rather_than_ignored():
    # dev.yaml has chunk summaries on; building it would silently drop them.
    with pytest.raises(NotImplementedError, match="M2"):
        build(load_model_config(REPO / "configs/model/dev.yaml"))
```

**Modify `tests/test_train_cli.py`:**

```diff
--- a/tests/test_train_cli.py
+++ b/tests/test_train_cli.py
@@ -20,12 +20,15 @@ def test_rejects_a_spec_without_an_attribute():
         resolve_factory("deluge.model")
 
 
-def test_missing_model_module_points_at_m1():
-    # Until M1 lands there is no deluge.model:build (the package exists, the
-    # factory does not), and the error should say so rather than reading as a
-    # broken install.
-    with pytest.raises(ImportError, match="M1"):
-        resolve_factory("deluge.model:build")
+def test_the_default_factory_is_the_model():
+    pytest.importorskip("torch")
+    from deluge.model import build
+    assert resolve_factory("deluge.model:build") is build
+
+
+def test_a_missing_module_names_the_flag():
+    with pytest.raises(ImportError, match="--model-impl"):
+        resolve_factory("deluge.no_such_module:build")
 
 
 def test_missing_attribute_names_it():
```

**Modify `tests/test_torch_backend.py`:**

```diff
--- a/tests/test_torch_backend.py
+++ b/tests/test_torch_backend.py
@@ -245,3 +245,40 @@ def test_extra_loss_terms_reach_the_run_log(model_cfg):
     out = step_fn([(np.zeros((2, 32), dtype=np.int64),
                     np.zeros((2, 32), dtype=np.int64))], lr=1e-3)
     assert {"loss", "ce", "mtp", "grad_norm"} <= set(out)
+
+
+
+# --------------------------------------------------------------------------- #
+# M1: the model may name parameters to leave undecayed
+# --------------------------------------------------------------------------- #
+
+class WithState(nn.Module):
+    def __init__(self):
+        super().__init__()
+        self.weight = nn.Parameter(torch.ones(4, 4))
+        self.buffer = nn.Parameter(torch.zeros(3, 4))       # 2-D, but learned state
+
+    def no_weight_decay(self):
+        return ["buffer"]
+
+    def forward(self, inputs, targets):
+        return (self.weight ** 2).sum() + self.buffer.sum()
+
+
+def test_no_weight_decay_names_land_in_the_undecayed_group(model_cfg):
+    model = WithState()
+    _, stateful = build_backend(model_cfg, TrainConfig(**BUDGET), "cpu", False,
+                                lambda c: model)
+    decayed, undecayed = stateful["optimizer"].param_groups
+    assert any(p is model.buffer for p in undecayed["params"])
+    assert not any(p is model.buffer for p in decayed["params"])
+    assert any(p is model.weight for p in decayed["params"])
+
+
+def test_a_no_weight_decay_name_that_is_not_a_parameter_is_refused(model_cfg):
+    class Typo(WithState):
+        def no_weight_decay(self):
+            return ["bufer"]
+
+    with pytest.raises(ValueError, match="bufer"):
+        build_backend(model_cfg, TrainConfig(**BUDGET), "cpu", False, lambda c: Typo())
```

- [ ] **Step 2: Run them to see them fail**

Run: `$PY -m pytest tests/test_model.py tests/test_train_cli.py tests/test_torch_backend.py -q`
Expected: collection error, `ImportError: cannot import name 'build' from 'deluge.model'`.

- [ ] **Step 3: Write the model and the trainer hook**

**Create `deluge/model/ffn/__init__.py`:**

```python
"""FFN blocks, one per config `ffn.type`. MoE (spec 8) is M5."""

from .dense import SwiGLU

__all__ = ["SwiGLU"]
```

**Create `deluge/model/ffn/dense.py`:**

```python
"""Dense SwiGLU FFN (spec 8, v1): W_down(SiLU(W_gate x) * W_up x)."""

import torch.nn as nn
import torch.nn.functional as F

from ...config import DenseFFN
from ..init import STD, normal_


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, cfg: DenseFFN, out_std: float = STD):
        super().__init__()
        self.out_std = out_std
        self.W_gate = nn.Linear(d_model, cfg.d_ff, bias=False)
        self.W_up = nn.Linear(d_model, cfg.d_ff, bias=False)
        self.W_down = nn.Linear(cfg.d_ff, d_model, bias=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        normal_(self.W_gate, STD)
        normal_(self.W_up, STD)
        normal_(self.W_down, self.out_std)

    def forward(self, x):
        return self.W_down(F.silu(self.W_gate(x)) * self.W_up(x))
```

**Create `deluge/model/block.py`:**

```python
"""One block: a pre-norm residual mixer, then a pre-norm residual FFN (spec 2).

    x = x + mixer(norm1(x))
    x = x + ffn(norm2(x))

The two norms are what config.py counts as each mixer's and FFN's "pre-norm".
"""

from typing import Dict, List, Optional

import torch
import torch.nn as nn

from .norm import RMSNorm


class Block(nn.Module):
    def __init__(self, d_model: int, mixer: nn.Module, ffn: nn.Module):
        super().__init__()
        self.norm1, self.mixer = RMSNorm(d_model), mixer
        self.norm2, self.ffn = RMSNorm(d_model), ffn

    @property
    def recurrent(self) -> bool:
        return hasattr(self.mixer, "decay")

    def forward(self, x: torch.Tensor,
                stats: Optional[Dict[str, List[torch.Tensor]]] = None) -> torch.Tensor:
        """stats, when given, collects the monitors of a recurrent mixer:
        decay_lambda [batch, heads], the mean lambda over the sequence, and
        state_rms [batch], the RMS of h at the last position."""
        normed = self.norm1(x)
        y, state = self.mixer(normed)
        if stats is not None and self.recurrent:
            # decay() again rather than a side channel out of forward(): one
            # [d_model, heads] matmul, and only on the eval path.
            stats["decay_lambda"].append(self.mixer.decay(normed).mean(dim=1))
            stats["state_rms"].append(state.h.float().pow(2).mean(dim=-1).sqrt())
        x = x + y
        return x + self.ffn(self.norm2(x))
```

**Create `deluge/model/model.py`:**

```python
"""The model: embedding, n_units x (C, C, C, A) blocks, RMSNorm, tied unembedding.

build() is the factory deluge.train calls by default (the contract is in
deluge/train/trainer.py's docstring). C slots use cfg.mixer; A slots are always
attention. Imports torch only (docs/project-structure.md principle 1).
"""

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import CFC_PER_UNIT, ModelConfig
from .block import Block
from .ffn import SwiGLU
from .init import STD, output_std
from .mixers import make_mixer
from .norm import RMSNorm

# Learned state rather than weights (spec 15's baked-in prompt); 2-D or 3-D,
# so the trainer's ndim rule alone would decay them toward zero.
NO_DECAY_SUFFIXES = ("conv_buf0", "sink_k", "sink_v")


class Model(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        if cfg.mod is not None or cfg.mtp is not None or cfg.uses_summaries:
            raise NotImplementedError(
                "MoD, MTP and chunk summaries are M2. M1 builds the A0/A1 "
                "configs (configs/ablations/A0_*.yaml, A1_*.yaml): mod: null, "
                "mtp: null, summary_sources: []")
        if not cfg.tie_embeddings:
            raise NotImplementedError("untied embeddings: spec 2 ties them, and "
                                      "M1 builds only that")
        self.cfg = cfg
        out_std = output_std(cfg.n_blocks)
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        slots = ("C",) * CFC_PER_UNIT + ("A",)
        self.blocks = nn.ModuleList(
            Block(cfg.d_model, make_mixer(cfg, slot, out_std),
                  SwiGLU(cfg.d_model, cfg.ffn, out_std))
            for _ in range(cfg.n_units) for slot in slots)
        self.norm = RMSNorm(cfg.d_model)
        nn.init.normal_(self.embed.weight, std=STD)

    def no_weight_decay(self) -> List[str]:
        """Parameter names the trainer leaves undecayed on top of its 1-D rule."""
        return [name for name, _ in self.named_parameters()
                if name.endswith(NO_DECAY_SUFFIXES)]

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor,
                reduction: str = "mean"):
        """reduction="mean": (loss, metrics), the training contract.
        reduction="none": (token_losses [B, T], stats), the eval contract. stats
        has decay_lambda [B, n_recurrent, heads] and state_rms [B, n_recurrent],
        both absent when no layer is recurrent. A leading batch dimension on
        everything, so DataParallel's gather works."""
        if reduction not in ("mean", "none"):
            raise ValueError(f"reduction must be 'mean' or 'none', got {reduction!r}")
        stats: Dict[str, List[torch.Tensor]] = {"decay_lambda": [], "state_rms": []}
        x = self.embed(inputs)
        for block in self.blocks:
            x = block(x, stats if reduction == "none" else None)
        logits = F.linear(self.norm(x), self.embed.weight)
        # fp32 cross-entropy: an fp16 logsumexp over 32k logits loses the small
        # differences the loss is made of.
        losses = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(),
                                 reduction="none").view_as(targets)
        if reduction == "mean":
            return losses.mean(), {}
        if not stats["decay_lambda"]:
            return losses, {}
        return losses, {"decay_lambda": torch.stack(stats["decay_lambda"], dim=1),
                        "state_rms": torch.stack(stats["state_rms"], dim=1)}


def build(cfg: ModelConfig) -> Model:
    return Model(cfg)
```

**Modify `deluge/model/__init__.py`:**

```diff
--- a/deluge/model/__init__.py
+++ b/deluge/model/__init__.py
@@ -0,0 +1,6 @@
+"""The CfC-attention hybrid (spec 2-5): deluge.model:build is the factory
+deluge.train uses by default."""
+
+from .model import Model, build
+
+__all__ = ["Model", "build"]
```

**Modify `deluge/train/trainer.py`:**

```diff
--- a/deluge/train/trainer.py
+++ b/deluge/train/trainer.py
@@ -59,16 +59,13 @@ def resolve_factory(spec: str) -> Callable[[ModelConfig], "torch.nn.Module"]:
         module = importlib.import_module(module_name)
     except ImportError as error:
         raise ImportError(
-            f"cannot import {module_name!r} for --model-impl {spec!r}: {error}. "
-            f"The model is M1; until it lands, point --model-impl at a stub."
+            f"cannot import {module_name!r} for --model-impl {spec!r}: {error}"
         ) from error
     try:
         return getattr(module, attr)
     except AttributeError as error:
-        # deluge.model exists from M1's first commit, well before build() does.
         raise ImportError(
-            f"{module_name!r} has no attribute {attr!r}. "
-            f"The model is M1; until it lands, point --model-impl at a stub."
+            f"{module_name!r} has no attribute {attr!r}; check --model-impl {spec!r}"
         ) from error
 
 
@@ -102,8 +99,16 @@ def build_backend(model_cfg: ModelConfig, cfg: TrainConfig, device: str,
 
     # Weight decay on matrices only. Norm gains and biases are 1-D and decaying
     # them pulls the normalisers toward zero, which is not what decay is for.
-    decayed = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
-    undecayed = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
+    # The model may name more: learned state, like the conv buffers and the
+    # attention sinks, is 2-D or 3-D but no more a weight than a bias is.
+    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
+    no_decay = set(getattr(model, "no_weight_decay", lambda: ())())
+    unknown = sorted(no_decay - {n for n, _ in named})
+    if unknown:
+        raise ValueError(f"no_weight_decay() names {', '.join(unknown)}, which are "
+                         f"not trainable parameters of the model")
+    decayed = [p for n, p in named if p.ndim >= 2 and n not in no_decay]
+    undecayed = [p for n, p in named if p.ndim < 2 or n in no_decay]
     optimizer = torch.optim.AdamW(
         [{"params": decayed, "weight_decay": cfg.weight_decay},
          {"params": undecayed, "weight_decay": 0.0}],
```

- [ ] **Step 4: Run them to see them pass**

Run: `$PY -m pytest tests/test_model.py tests/test_train_cli.py tests/test_torch_backend.py -q`
Expected: `37 passed, 1 skipped` (about 7 s: four 110M models are built on CPU for the initial-loss test). Then `$PY -m pytest -q`: `410 passed, 1 skipped`.

If `test_a_fresh_model_starts_near_the_uniform_loss` fails, do not widen its tolerance. The replay measured 10.43, 10.52, 10.43 and 10.48 against 10.53. A miss means an init bug: check which arm, then that arm's output-projection std and gate.

- [ ] **Step 5: Commit**

```bash
git add deluge/model deluge/train/trainer.py tests/test_model.py tests/test_train_cli.py tests/test_torch_backend.py
git commit -F - <<'EOF'
model: assemble the hybrid; deluge.model:build exists

Embedding, (C, C, C, A) blocks, final norm, tied unembedding, fp32
cross-entropy. Every M1 arm has exactly its configured parameter count
and starts at the uniform loss. reduction="none" returns per-token losses
and the decay monitors. The trainer leaves the conv buffers and sinks
undecayed.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_014aUsWk2mR3EEzk211iLJE2
EOF
```

---

