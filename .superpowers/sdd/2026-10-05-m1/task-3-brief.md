### Task 3: Config: `b_g`, the final norm, the attention mixer, the M1 arms

Design §4.5 and §8.1. Three changes reach the instantiated model: the gate bias `b_g` (D7) is costed in CfC and the LRU, the final RMSNorm is costed, and `mixer.type: attention` exists for the transformer. The A1 arms are re-based on A0, so every M1 arm is window-only and matched to A0's 110.0M.

**Files:**
- Modify: `deluge/config.py`
- Modify: `configs/ablations/A0_scan_only.yaml`, `configs/ablations/A1_conv_baseline.yaml`, `configs/ablations/A1_lru_baseline.yaml`
- Create: `configs/ablations/A0_transformer_baseline.yaml`
- Test: `tests/test_config_invariants.py`. Two tests are replaced: `test_ablation_configs_differ_from_dev_only_in_the_mixer` and `test_a1_arms_are_parameter_matched_to_the_cfc_arm` compare against `dev.yaml` and would fail once the arms are re-based.

**Interfaces:**
- Consumes: nothing new.
- Produces:
  - `AttentionMixer`: a dataclass with no fields; `state_width == 0` and `uses_delta is False`; registered as `MIXER_TYPES["attention"]`.
  - `ParamCount.final_norm: int`, which both `total` and `active_total` include.
  - `ModelConfig._mixer_layer_params() -> int`, which costs one C-slot layer for `params()` and `_mtp_params()` alike.
  - `ModelConfig` raises `ConfigError` mentioning `summary_sources` for an attention mixer with non-empty `summary_sources`.

- [ ] **Step 1: Write the failing tests**

**Modify `tests/test_config_invariants.py`:**

```diff
--- a/tests/test_config_invariants.py
+++ b/tests/test_config_invariants.py
@@ -5,6 +5,7 @@ import pytest
 import yaml
 
 from deluge.config import (
+    AttentionMixer,
     CfCMixer,
     ConfigError,
     DenseFFN,
@@ -111,8 +112,8 @@ def test_trunk_params_scale_linearly_in_units():
     # terms accidentally counted per layer.
     p3 = make_config(n_units=3).params()
     p6 = make_config(n_units=6).params()
-    assert p3.embedding == p6.embedding
-    assert p6.total - p3.total == p3.total - p3.embedding
+    assert p3.embedding == p6.embedding and p3.final_norm == p6.final_norm
+    assert p6.total - p3.total == p3.total - p3.embedding - p3.final_norm
 
 
 def test_loads_a_model_config_from_yaml(tmp_path):
@@ -281,28 +282,87 @@ def test_baselines_without_delta_report_it():
     assert lru.mixer.uses_delta is False
 
 
+def ablation(name: str) -> ModelConfig:
+    return load_model_config(REPO / f"configs/ablations/{name}.yaml")
+
+
 @pytest.mark.parametrize("name", ["A1_conv_baseline", "A1_lru_baseline"])
-def test_ablation_configs_differ_from_dev_only_in_the_mixer(name):
+def test_a1_arms_differ_from_a0_only_in_the_mixer(name):
     # "Each step changes one thing" (spec 11). Asserted, not trusted: swap the
-    # mixer back and the config must be byte-identical to dev.
-    dev = load_model_config(REPO / "configs/model/dev.yaml")
-    ablation = load_model_config(REPO / f"configs/ablations/{name}.yaml")
+    # mixer back and the config must be identical to A0, the CfC arm of A1.
+    a0, arm = ablation("A0_scan_only"), ablation(name)
+    assert arm.mixer != a0.mixer, f"{name} does not change the mixer"
+    assert dataclasses.replace(arm, mixer=a0.mixer) == a0, (
+        f"{name} changes something besides the mixer")
 
-    assert ablation.mixer != dev.mixer, f"{name} does not change the mixer"
-    assert dataclasses.replace(ablation, mixer=dev.mixer) == dev, (
-        f"{name} changes something besides the mixer"
-    )
 
+def test_the_transformer_differs_from_a0_only_in_mixer_window_and_ffn():
+    # M1 design D3: our own stack with attention in every slot. The window
+    # makes every layer full causal at 4096; d_ff is the matching knob.
+    a0, xfmr = ablation("A0_scan_only"), ablation("A0_transformer_baseline")
+    assert isinstance(xfmr.mixer, AttentionMixer)
+    assert xfmr.window == 4096 and xfmr.ffn == DenseFFN(d_ff=2408)
+    assert dataclasses.replace(xfmr, mixer=a0.mixer, window=a0.window, ffn=a0.ffn) == a0
 
-@pytest.mark.parametrize("name", ["A1_conv_baseline", "A1_lru_baseline"])
-def test_a1_arms_are_parameter_matched_to_the_cfc_arm(name):
+
+@pytest.mark.parametrize("name", ["A1_conv_baseline", "A1_lru_baseline",
+                                  "A0_transformer_baseline"])
+def test_every_m1_arm_is_parameter_matched_to_a0(name):
     # Spec 10 matches B1 on active params; B3 and B4 follow the same convention.
-    # Without this, A1 compares architecture *and* size, and the size difference
-    # favours the baseline CfC has to beat.
-    cfc = load_model_config(REPO / "configs/model/dev.yaml").params().total
-    arm = load_model_config(REPO / f"configs/ablations/{name}.yaml").params().total
+    # Without this, A0 and A1 compare architecture *and* size.
+    cfc = ablation("A0_scan_only").params().total
+    arm = ablation(name).params().total
     drift = abs(arm - cfc) / cfc
-    assert drift < 0.005, f"{name} is {drift:.2%} off the CfC arm ({arm/1e6:.2f}M vs {cfc/1e6:.2f}M)"
+    assert drift < 0.005, f"{name} is {drift:.2%} off A0 ({arm/1e6:.2f}M vs {cfc/1e6:.2f}M)"
+
+
+@pytest.mark.parametrize("name, total", [
+    ("A0_scan_only", 110_017_644),
+    ("A1_conv_baseline", 110_091_336),
+    ("A1_lru_baseline", 109_945_068),
+    ("A0_transformer_baseline", 110_070_528),
+])
+def test_m1_arm_sizes_match_the_design_table(name, total):
+    # The table in the M1 design (section 4.5) is derived from config.py; this
+    # keeps it that way.
+    assert ablation(name).params().total == total
+
+
+def test_the_final_norm_is_counted_once():
+    p = make_config().params()
+    assert p.final_norm == 768
+    assert p.total == (p.embedding + p.final_norm + p.cfc + p.attention + p.ffn
+                       + p.mod + p.mtp)
+
+
+def test_the_recurrent_mixers_count_the_gate_bias():
+    # M1 design D7: b_g, one per channel, is what starts the gate near 1.
+    # Hand counts of spec 3's layer, term by term in config.py's order.
+    d, di, h = 768, 1152, 12
+    cfc = d*di + 4*di + d*h + h + (d*di + di) + di*d + di + 3*di + di + d
+    lru = d*di + d*h + h + (d*di + di) + di*d + di + di + d
+    assert make_config().mixer.params(d) == cfc
+    assert LRUMixer(d_inner=di, n_decay_heads=h, a_min=0.9, a_max=0.999).params(d) == lru
+
+
+def test_attention_c_slots_are_costed_as_attention_layers():
+    cfg = make_config(mixer={"type": "attention"}, summary_sources=[])
+    p = cfg.params()
+    assert p.cfc == cfg.n_cfc_layers * cfg._attention_layer_params()
+    assert p.cfc == 3 * p.attention          # three C slots per A slot
+
+
+def test_an_mtp_head_on_the_transformer_is_costed_as_an_attention_block():
+    # The MTP head's mixer is cfg.mixer; for the transformer that is attention,
+    # which has no params(d_model). One costing helper serves both paths.
+    cfg = make_config(mixer={"type": "attention"}, summary_sources=[], mtp=MTP)
+    block = cfg._attention_layer_params() + cfg.ffn.params(cfg.d_model)
+    assert cfg.params().mtp == block + 2 * 768 * 768 + 2 * 768
+
+
+def test_attention_in_the_c_slots_refuses_chunk_summaries():
+    with pytest.raises(ConfigError, match="summary_sources"):
+        make_config(mixer={"type": "attention"}, summary_sources=[-1])
 
 
 MOD = {"capacity": 0.5, "every_n_units": 2, "threshold": 0.5}
```

- [ ] **Step 2: Run them to see them fail**

Run: `$PY -m pytest tests/test_config_invariants.py -q`
Expected: collection error, `ImportError: cannot import name 'AttentionMixer' from 'deluge.config'`.

- [ ] **Step 3: Change the config and the arm configs**

**Modify `deluge/config.py`:**

```diff
--- a/deluge/config.py
+++ b/deluge/config.py
@@ -54,6 +54,12 @@ def _check_decay_range(a_min: float, a_max: float) -> None:
     This init is named in the spec as the single most important stability lever,
     which is exactly why it is a config value: a=1 is state blow-up and a=0 is
     amnesia, and the stability watch-list of spec 7 tracks drift toward both.
+
+    deluge/model/init.py reads "log-uniform" as a geometric grid of lambda over
+    heads, from -ln a_max to -ln a_min (M1 design D6). That is log-uniform in
+    the time constant: dev's 12 heads remember 999, 655, 429, ... 9 tokens, so
+    half of them reach past 100. Spacing lambda linearly instead would give
+    999, 95, 50, ... -- one long head.
     """
     if not 0 < a_min < 1:
         raise ConfigError(
@@ -104,7 +110,7 @@ class CfCMixer:
             d * di              # W_v
             + k * di            # depthwise conv
             + d * h + h         # W_f, b_f
-            + d * di            # W_g
+            + d * di + di       # W_g, b_g (M1 design D7: starts the gate near 1)
             + di * d            # W_out
             + di                # learned h0
             + (k - 1) * di      # learned initial conv buffer
@@ -169,7 +175,7 @@ class LRUMixer:
         return (
             d * di              # W_v
             + d * h + h         # W_f, b_f
-            + d * di            # W_g
+            + d * di + di       # W_g, b_g
             + di * d            # W_out
             + di                # learned h0
             + di                # RMSNorm over h
@@ -177,8 +183,28 @@ class LRUMixer:
         )
 
 
-MIXER_TYPES = {"cfc": CfCMixer, "gated_conv": GatedConvMixer, "lru": LRUMixer}
-MixerConfig = Union[CfCMixer, GatedConvMixer, LRUMixer]
+@dataclass(frozen=True)
+class AttentionMixer:
+    """Attention in the C slots: A0's matched transformer (M1 design D3).
+
+    No fields. The heads, window and sinks are the model's, shared with the A
+    slots, so an all-attention stack is one layer repeated. There is no
+    params(): a mixer is costed from d_model alone, and attention needs the
+    head config, so ModelConfig._mixer_layer_params costs it instead.
+    """
+
+    @property
+    def state_width(self) -> int:
+        return 0
+
+    @property
+    def uses_delta(self) -> bool:
+        return False
+
+
+MIXER_TYPES = {"cfc": CfCMixer, "gated_conv": GatedConvMixer, "lru": LRUMixer,
+               "attention": AttentionMixer}
+MixerConfig = Union[CfCMixer, GatedConvMixer, LRUMixer, AttentionMixer]
 
 
 def _build_mixer(data: Dict[str, Any]) -> MixerConfig:
@@ -338,7 +364,8 @@ class ParamCount:
     """Parameter counts derived from a config, never from the spec tables."""
 
     embedding: int
-    cfc: int
+    final_norm: int
+    cfc: int             # the C slots, whatever their mixer -- attention included
     attention: int
     ffn: int
     ffn_active: int
@@ -348,14 +375,14 @@ class ParamCount:
 
     @property
     def total(self) -> int:
-        return (self.embedding + self.cfc + self.attention + self.ffn
-                + self.mod + self.mtp)
+        return (self.embedding + self.final_norm + self.cfc + self.attention
+                + self.ffn + self.mod + self.mtp)
 
     @property
     def active_total(self) -> int:
         """Params read per token; differs from total only for MoE."""
-        return (self.embedding + self.cfc + self.attention + self.ffn_active
-                + self.mod + self.mtp_active)
+        return (self.embedding + self.final_norm + self.cfc + self.attention
+                + self.ffn_active + self.mod + self.mtp_active)
 
 
 
@@ -403,6 +430,13 @@ class ModelConfig:
                 f"relative to the attention layer: a state at offset >= 0 has not "
                 f"been computed yet"
             )
+        if isinstance(self.mixer, AttentionMixer) and self.summary_sources:
+            raise ConfigError(
+                f"mixer.type: attention takes no summary_sources (got "
+                f"{self.summary_sources}): the C-slot attention layers have no "
+                f"summary projections, and costing them as if they did would "
+                f"break the transformer's parameter match. Set summary_sources: []"
+            )
 
     @classmethod
     def from_dict(cls, data: Dict[str, Any]) -> "ModelConfig":
@@ -480,6 +514,16 @@ class ModelConfig:
             + d                                # pre-norm
         )
 
+    def _mixer_layer_params(self) -> int:
+        """One C-slot mixer layer, for params() and the MTP head alike.
+
+        mixer.params(d_model) cannot see the head config, so an attention mixer
+        is costed as an attention layer -- which it is.
+        """
+        if isinstance(self.mixer, AttentionMixer):
+            return self._attention_layer_params()
+        return self.mixer.params(self.d_model)
+
     def _mtp_params(self, ffn_params: int) -> int:
         """MTP head params against a trunk block costed with the given FFN.
 
@@ -489,7 +533,7 @@ class ModelConfig:
         """
         if self.mtp is None:
             return 0
-        block = self.mixer.params(self.d_model) + ffn_params
+        block = self._mixer_layer_params() + ffn_params
         return self.mtp.params(self.d_model, block)
 
     def params(self) -> ParamCount:
@@ -499,7 +543,8 @@ class ModelConfig:
             embedding *= 2
         return ParamCount(
             embedding=embedding,
-            cfc=self.n_cfc_layers * self.mixer.params(self.d_model),
+            final_norm=self.d_model,          # the RMSNorm before the unembedding
+            cfc=self.n_cfc_layers * self._mixer_layer_params(),
             attention=self.n_attention_layers * self._attention_layer_params(),
             ffn=self.n_blocks * self.ffn.params(self.d_model),
             ffn_active=self.n_blocks * self.ffn.active_params(self.d_model),
```

**Modify `configs/ablations/A0_scan_only.yaml`:**

```diff
--- a/configs/ablations/A0_scan_only.yaml
+++ b/configs/ablations/A0_scan_only.yaml
@@ -1,11 +1,17 @@
 # A0: the bottom of the ladder. Dev config, dense FFN, no MoD, window-only
-# attention. Answers "does the scan train stably at all?" and nothing else.
+# attention.
+#
+# M1 reads it three ways (docs/superpowers/specs/2026-10-01-m1-design.md):
+#   - the stability check: does the scan train at all?
+#   - the CfC side of A0's comparison with A0_transformer_baseline.yaml, a
+#     transformer matched to this config's parameters;
+#   - the CfC arm of A1. A1_conv_baseline.yaml and A1_lru_baseline.yaml extend
+#     this file and change only the mixer.
 #
 # summary_sources: [] is what makes it window-only -- an empty list means the
 # attention layer has no W_sk/W_sv at all, not a projection of width zero. That
-# is 2.95M fewer parameters than dev (110.0M against 113.0M), so A0 is not
-# parameter-matched to the later rungs and is not meant to be: it is the
-# stability check, not a quality comparison.
+# is 2.95M fewer parameters than dev (110.0M against 113.0M); every M1 arm is
+# matched to this config, not to dev.
 extends: ../model/dev.yaml
 
 summary_sources: []
```

**Create `configs/ablations/A0_transformer_baseline.yaml`:**

```yaml
# A0's matched transformer (M1 design D3): this stack with attention in every
# slot. Read against A0_scan_only.yaml; at M3 the same config becomes B1.
#
# Three things differ from A0, and the suite asserts nothing else does:
#   - mixer: attention, so all 12 layers are the hybrid's own attention layer
#     (GQA 12/4, RoPE theta 1M, 4 learned sinks) -- not a tuned transformer's;
#   - window: 4096, the whole training sequence, so every layer is full causal
#     attention. The hybrid's A slots keep W = 512;
#   - d_ff: 2408, the matching knob. Each of the nine C slots becomes a 1.58M
#     attention layer in place of a 2.68M CfC layer, 9.90M in all; widening
#     every FFN by 360 puts 9.95M back. The total is 110.07M, +0.048% against
#     A0's 110.02M -- the transformer is slightly the larger, so any mismatch
#     works against CfC. 2408 is a multiple of 8, for fp16 tensor cores.
extends: A0_scan_only.yaml

mixer:
  type: attention

window: 4096

ffn:
  type: dense
  d_ff: 2408
```

**Modify `configs/ablations/A1_conv_baseline.yaml`:**

```diff
--- a/configs/ablations/A1_conv_baseline.yaml
+++ b/configs/ablations/A1_conv_baseline.yaml
@@ -1,23 +1,20 @@
-# A1 / B3: this architecture with CfC-mix replaced by an LFM2-style double-gated
-# kernel-3 conv. Everything else is dev.yaml -- the suite asserts that.
+# A1 / B3: A0 with CfC-mix replaced by an LFM2-style double-gated kernel-3
+# conv. Everything else is A0_scan_only.yaml -- the suite asserts that.
 #
-# d_inner is 928, not 1152, so that total parameters match the CfC arm to within
-# 0.12%. At equal width the double-gated conv would carry 5.4% more (three input
-# projections against CfC's two plus a tiny W_f), and A1 would be comparing size
-# as much as architecture -- in the direction that favours the baseline.
+# d_inner is 872, not 1152, so that total parameters match the CfC arm to
+# within 0.07% (110.09M against 110.02M). At equal width the conv's three input
+# projections outweigh CfC's two plus a tiny W_f, and A1 would compare size as
+# much as architecture -- in the direction that favours the baseline. 872 is a
+# multiple of 8, for fp16 tensor cores, and leaves the conv arm slightly the
+# larger, so any mismatch works against CfC.
 #
-# The correction is larger than the mixer difference alone (which would give
-# ~869) because this mixer has no recurrent state: summaries fall back to the
-# residual stream, so W_sk/W_sv read 768 instead of 1920 and each attention
-# layer loses 0.59M. Matching totals therefore trades summary capacity for
-# mixer width. Two things follow:
-#   - re-derive this number once A2 makes chunk summaries a config flag, since
-#     with summaries off the attention term is identical in both arms;
-#   - say in the writeup that the arms differ in what a summary contains, not
-#     only in the mixer.
-extends: ../model/dev.yaml
+# Both arms are window-only (A0's summary_sources: []), so their attention
+# layers are identical and the match is mixer against mixer. Chunk summaries,
+# and the conv having no state for a summary to read, are A2's. The writeup
+# still says the arms' d_inner differs (872 against 1152).
+extends: A0_scan_only.yaml
 
 mixer:
   type: gated_conv
-  d_inner: 928
+  d_inner: 872
   conv_kernel: 3
```

**Modify `configs/ablations/A1_lru_baseline.yaml`:**

```diff
--- a/configs/ablations/A1_lru_baseline.yaml
+++ b/configs/ablations/A1_lru_baseline.yaml
@@ -1,6 +1,13 @@
-# A1 / B4: plain LRU -- decay and state, but no Delta argument and no conv.
-# Isolates what the Delta-aware decay and the short conv are each worth.
-extends: ../model/dev.yaml
+# A1 / B4: plain LRU -- CfC-mix without the short conv and without the Delta
+# argument. Everything else is A0_scan_only.yaml -- the suite asserts that.
+#
+# At A1 Delta is always 1 (no MoD), so CfC's Delta does nothing and this arm
+# measures the conv alone: CfC against LRU is what DWConv_k4 is worth. Whether
+# Delta does work is A3's question, asked with MoD on.
+#
+# Same d_inner as CfC: dropping the conv and its buffer leaves the arm 0.07%
+# smaller, inside the 0.5% match the suite asserts.
+extends: A0_scan_only.yaml
 
 mixer:
   type: lru
```

- [ ] **Step 4: Run them to see them pass, and check the table**

Run: `$PY -m pytest tests/test_config_invariants.py -q`
Expected: `67 passed`. Then `$PY -m pytest -q`: `334 passed, 1 skipped`.

Run:
```bash
$PY -c "
from deluge.config import load_model_config as load
for n in ('A0_scan_only', 'A1_conv_baseline', 'A1_lru_baseline', 'A0_transformer_baseline'):
    print(n, load(f'configs/ablations/{n}.yaml').params().total)"
```
Expected: `110017644`, `110091336`, `109945068` and `110070528`, the design's §4.5 table.

- [ ] **Step 5: Commit**

```bash
git add deluge/config.py configs/ablations tests/test_config_invariants.py
git commit -F - <<'EOF'
config: gate bias, final norm, attention mixer; M1 arms matched to A0

b_g is costed in CfC and the LRU (design D7), the final norm in
ParamCount, and mixer.type: attention builds A0's matched transformer.
The A1 arms extend A0 instead of dev, the conv at d_inner 872; every arm
is within 0.07% of A0's 110.02M.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_014aUsWk2mR3EEzk211iLJE2
EOF
```

---

