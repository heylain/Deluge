### Task 7: RoPE and attention

Design §4.2 and D3. GQA with RoPE θ = 1M, `n_sink` position-free sink K/V pairs, an explicit `[T, n_sink + T]` boolean mask, and SDPA pinned to the memory-efficient backend on CUDA. D3 rests on the brute-force test, so the reference shares no code with the module: it computes RoPE in complex form, expands KV heads by explicit indexing, and does the softmax one query at a time in float64.

**Files:**
- Create: `deluge/model/rope.py`, `deluge/model/mixers/attention.py`
- Modify: `deluge/model/mixers/__init__.py` (adds `Attention` and `make_mixer`)
- Test: `tests/test_attention.py`

**Interfaces:**
- Consumes: `ModelConfig` (`n_heads`, `n_kv_heads`, `head_dim`, `window`, `n_sink`, `d_model`); `init.STD` and `init.normal_` (Task 6).
- Produces:
  - `rope.THETA`, `rope_angles(positions, head_dim, theta=THETA) -> (cos, sin)`, each `[T, head_dim/2]` fp32, and `apply_rope(x [..., T, head_dim], cos, sin)`, which returns x's dtype.
  - `attention_mask(time, n_sink, window, device) -> bool [time, n_sink + time]`.
  - `Attention(cfg: ModelConfig, out_std=STD)`, with `W_q`, `W_k`, `W_v`, `W_o`, `sink_k` and `sink_v` (`[n_kv_heads, n_sink, head_dim]`), and `forward(x, state=None, delta=None) -> (y, None)`. It raises `ValueError` mentioning M4 on any state.
  - `mixers.make_mixer(cfg, slot: "C" | "A", out_std) -> nn.Module`.

- [ ] **Step 1: Write the failing tests**

**Create `tests/test_attention.py`:**

```python
"""Attention against a brute-force reference that shares no code with it.

M1 design D3 rests on this file: A0's transformer is our own Block stack with
attention in every slot, so its forward pass is only independent of the hybrid
if this test is. The reference therefore re-derives everything: RoPE in complex
form, KV heads expanded by explicit indexing, the mask as a list of visible
positions, and softmax(q k^T / sqrt(d)) v one query at a time, in float64.
"""

import math

import pytest
import torch

from deluge.config import ModelConfig
from deluge.model.mixers.attention import Attention, attention_mask
from deluge.model.rope import apply_rope, rope_angles

TIME = 24
TINY = dict(d_model=64, mixer={"type": "attention"}, n_heads=4, n_kv_heads=2,
            head_dim=16, window=8, chunk=8, summary_sources=[], vocab_size=97,
            tie_embeddings=True, n_units=1, n_sink=2,
            ffn={"type": "dense", "d_ff": 128}, mod=None, mtp=None)


def config(window: int) -> ModelConfig:
    return ModelConfig.from_dict({**TINY, "window": window})


def complex_rope(x: torch.Tensor, theta: float = 1e6) -> torch.Tensor:
    """RoPE as the paper writes it: channel pair j at position t is the complex
    number x_2j + i x_2j+1, multiplied by e^(i t theta^(-2j/d)). x: [T, d]."""
    time, d = x.shape
    freqs = theta ** (-torch.arange(0, d, 2, dtype=torch.float64) / d)
    turn = torch.polar(torch.ones(time, d // 2, dtype=torch.float64),
                       torch.arange(time, dtype=torch.float64)[:, None] * freqs)
    z = torch.view_as_complex(x.double().reshape(time, d // 2, 2).contiguous())
    return torch.view_as_real(z * turn).reshape(time, d)


def brute_force(module: Attention, x: torch.Tensor) -> torch.Tensor:
    batch, time, _ = x.shape
    heads, kv_heads, d = module.n_heads, module.n_kv_heads, module.head_dim
    q = (x.double() @ module.W_q.weight.double().T).reshape(batch, time, heads, d)
    k = (x.double() @ module.W_k.weight.double().T).reshape(batch, time, kv_heads, d)
    v = (x.double() @ module.W_v.weight.double().T).reshape(batch, time, kv_heads, d)
    out = torch.zeros(batch, time, heads, d, dtype=torch.float64)
    for b in range(batch):
        for h in range(heads):
            g = h // (heads // kv_heads)                 # this query head's KV head
            q_h, k_h = complex_rope(q[b, :, h]), complex_rope(k[b, :, g])
            keys = torch.cat([module.sink_k[g].double(), k_h])        # sinks: no RoPE
            values = torch.cat([module.sink_v[g].double(), v[b, :, g]])
            for t in range(time):
                visible = list(range(module.n_sink)) + [
                    module.n_sink + s for s in range(time) if t - module.window < s <= t]
                scores = keys[visible] @ q_h[t] / math.sqrt(d)
                out[b, t, h] = torch.softmax(scores, dim=0) @ values[visible]
    return out.reshape(batch, time, heads * d) @ module.W_o.weight.double().T


@pytest.mark.parametrize("window", [8, 16, 24, 32])
def test_matches_the_brute_force_reference(window):
    # 8 and 16 are windows inside the sequence, 24 is exactly T, 32 is past it.
    torch.manual_seed(0)
    module = Attention(config(window))
    with torch.no_grad():                    # zero sinks would hide a sink bug
        module.sink_k.normal_()
        module.sink_v.normal_()
    x = torch.randn(2, TIME, 64)
    y, state = module(x)
    assert state is None
    torch.testing.assert_close(y.double(), brute_force(module, x), rtol=1e-4, atol=1e-5)


def test_rope_matches_the_complex_form():
    x = torch.randn(4096, 64)
    cos, sin = rope_angles(torch.arange(4096), 64)
    torch.testing.assert_close(apply_rope(x, cos, sin).double(), complex_rope(x),
                               rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("t, s, shift", [(10, 3, 100), (4000, 3990, -3000), (7, 7, 2000)])
def test_rope_scores_depend_only_on_the_offset(t, s, shift):
    q, k = torch.randn(1, 64), torch.randn(1, 64)
    cos, sin = rope_angles(torch.arange(4096), 64)

    def score(t, s):
        return (apply_rope(q, cos[t:t + 1], sin[t:t + 1])
                @ apply_rope(k, cos[s:s + 1], sin[s:s + 1]).T)

    torch.testing.assert_close(score(t, s), score(t + shift, s + shift),
                               rtol=1e-4, atol=1e-4)


def test_the_mask_shows_the_sinks_always_and_the_window_band():
    mask = attention_mask(6, 2, 3, torch.device("cpu"))
    assert mask.shape == (6, 8) and mask[:, :2].all()
    assert mask[0, 2:].tolist() == [True, False, False, False, False, False]
    assert mask[5, 2:].tolist() == [False, False, False, True, True, True]


def test_attention_refuses_a_carried_state():
    module = Attention(config(8))
    _, state = module(torch.randn(1, 4, 64))
    with pytest.raises(ValueError, match="M4"):
        module(torch.randn(1, 4, 64), state=object())
```

- [ ] **Step 2: Run them to see them fail**

Run: `$PY -m pytest tests/test_attention.py -q`
Expected: collection error, `ModuleNotFoundError: No module named 'deluge.model.mixers.attention'`.

- [ ] **Step 3: Write RoPE, attention and the mixer factory**

**Create `deluge/model/rope.py`:**

```python
"""Rotary position embedding, theta = 1M (spec 5).

Channel pairs are adjacent, (2i, 2i + 1), as in the RoPE paper, and pair i
turns by angle t * theta^(-2i / head_dim) at position t. The angles are formed
in float64 and the rotation is done in fp32, then cast back: at t = 4095 an
fp16 angle would be off by whole radians. tests/test_attention.py checks this
against a complex-number form that shares no code with it.
"""

import torch

THETA = 1_000_000.0


def rope_angles(positions: torch.Tensor, head_dim: int,
                theta: float = THETA) -> tuple[torch.Tensor, torch.Tensor]:
    """(cos, sin), each [len(positions), head_dim // 2], fp32."""
    if head_dim % 2:
        raise ValueError(f"RoPE needs an even head_dim, got {head_dim}")
    exponents = torch.arange(0, head_dim, 2, dtype=torch.float64,
                             device=positions.device) / head_dim
    angles = positions.to(torch.float64)[:, None] * theta ** -exponents[None, :]
    return torch.cos(angles).float(), torch.sin(angles).float()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate x [..., time, head_dim] by the angles for its positions."""
    pairs = x.float().unflatten(-1, (-1, 2))
    even, odd = pairs[..., 0], pairs[..., 1]
    rotated = torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1)
    return rotated.flatten(-2).to(x.dtype)
```

**Create `deluge/model/mixers/attention.py`:**

```python
"""Attention for the A slots, and for every slot of A0's matched transformer.

Spec 5 without the chunk summaries, which are M2: GQA with RoPE (theta 1M) on
Q and K, a sliding window W, and n_sink learned, position-free K/V pairs per
KV head that every query sees.

The mask is explicit, [T, n_sink + T] booleans: the sinks always, plus the
window band t - W < s <= t. SDPA's is_causal cannot express it -- with the
sinks prepended its top-left alignment is off by n_sink -- and an explicit
mask gives up causal block-skipping, so every layer costs the full T^2 (the
M1 design's throughput guesses assume that).

On CUDA, SDPA is pinned to the memory-efficient backend. The math fallback
would materialise [T, n_sink + T] scores for every head and sequence; pinned,
an unsupported case fails loudly instead. The pin is the global backend switch,
set once, not the sdpa_kernel context manager: DataParallel runs its replicas
in threads, and one thread leaving the context would restore the default
backends under the other mid-call.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...config import ModelConfig
from ..init import STD, normal_
from ..rope import apply_rope, rope_angles

_pinned = False


def _pin_memory_efficient_backend() -> None:
    global _pinned
    if _pinned:
        return
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_math_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    _pinned = True
    print("[model] attention: SDPA pinned to the memory-efficient backend")


def attention_mask(time: int, n_sink: int, window: int,
                   device: torch.device) -> torch.Tensor:
    """[time, n_sink + time] booleans, True where query t may attend."""
    t = torch.arange(time, device=device)[:, None]
    s = torch.arange(time, device=device)[None, :]
    band = (s <= t) & (s > t - window)
    sinks = torch.ones(time, n_sink, dtype=torch.bool, device=device)
    return torch.cat([sinks, band], dim=1)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig, out_std: float = STD):
        super().__init__()
        self.out_std = out_std
        self.n_heads, self.n_kv_heads = cfg.n_heads, cfg.n_kv_heads
        self.head_dim, self.window, self.n_sink = cfg.head_dim, cfg.window, cfg.n_sink
        q, kv = cfg.n_heads * cfg.head_dim, cfg.n_kv_heads * cfg.head_dim
        self.W_q = nn.Linear(cfg.d_model, q, bias=False)
        self.W_k = nn.Linear(cfg.d_model, kv, bias=False)
        self.W_v = nn.Linear(cfg.d_model, kv, bias=False)
        self.W_o = nn.Linear(q, cfg.d_model, bias=False)
        self.sink_k = nn.Parameter(torch.zeros(cfg.n_kv_heads, cfg.n_sink, cfg.head_dim))
        self.sink_v = nn.Parameter(torch.zeros(cfg.n_kv_heads, cfg.n_sink, cfg.head_dim))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for linear in (self.W_q, self.W_k, self.W_v):
            normal_(linear, STD)
        normal_(self.W_o, self.out_std)
        with torch.no_grad():
            self.sink_k.zero_()
            self.sink_v.zero_()

    def forward(self, x, state=None, delta=None):
        if state is not None:
            raise ValueError("attention carries no state in M1: its KV cache is "
                             "the decode engine's (M4)")
        if delta is not None:
            raise ValueError("attention takes no Delta")
        batch, time, _ = x.shape
        q = self.W_q(x).view(batch, time, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.W_k(x).view(batch, time, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.W_v(x).view(batch, time, self.n_kv_heads, self.head_dim).transpose(1, 2)
        cos, sin = rope_angles(torch.arange(time, device=x.device), self.head_dim)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        # The sinks carry no RoPE: they are position-free (spec 5).
        k = torch.cat([self.sink_k.to(k.dtype).expand(batch, -1, -1, -1), k], dim=2)
        v = torch.cat([self.sink_v.to(v.dtype).expand(batch, -1, -1, -1), v], dim=2)
        group = self.n_heads // self.n_kv_heads
        k = k.repeat_interleave(group, dim=1)
        v = v.repeat_interleave(group, dim=1)
        if x.is_cuda:
            _pin_memory_efficient_backend()
        mask = attention_mask(time, self.n_sink, self.window, x.device)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.W_o(y.transpose(1, 2).reshape(batch, time, -1)), None
```

**Modify `deluge/model/mixers/__init__.py`:**

```diff
--- a/deluge/model/mixers/__init__.py
+++ b/deluge/model/mixers/__init__.py
@@ -1,7 +1,26 @@
 """Slot mixers, one per config `mixer.type` (deluge/config.py MIXER_TYPES)."""
 
+from torch import nn
+
+from ...config import (AttentionMixer, CfCMixer, GatedConvMixer, LRUMixer,
+                       ModelConfig)
+from .attention import Attention
 from .cfc import CfC
 from .gated_conv import GatedConv
 from .lru import LRU
 
-__all__ = ["CfC", "GatedConv", "LRU"]
+__all__ = ["Attention", "CfC", "GatedConv", "LRU", "make_mixer"]
+
+
+def make_mixer(cfg: ModelConfig, slot: str, out_std: float) -> nn.Module:
+    """The mixer for a "C" slot (cfg.mixer) or an "A" slot (always attention)."""
+    mixer = cfg.mixer if slot == "C" else AttentionMixer()
+    if isinstance(mixer, CfCMixer):
+        return CfC(cfg.d_model, mixer, out_std)
+    if isinstance(mixer, LRUMixer):
+        return LRU(cfg.d_model, mixer, out_std)
+    if isinstance(mixer, GatedConvMixer):
+        return GatedConv(cfg.d_model, mixer, out_std)
+    if isinstance(mixer, AttentionMixer):
+        return Attention(cfg, out_std)
+    raise TypeError(f"no module for mixer config {mixer!r}")
```

- [ ] **Step 4: Run them to see them pass**

Run: `$PY -m pytest tests/test_attention.py -q`
Expected: `10 passed`. Then `$PY -m pytest -q`: `388 passed, 1 skipped`.

- [ ] **Step 5: Commit**

```bash
git add deluge/model/rope.py deluge/model/mixers tests/test_attention.py
git commit -F - <<'EOF'
model: attention with sinks and an explicit window mask, and RoPE

GQA, RoPE theta 1M, position-free sink K/V and a [T, n_sink + T] mask;
SDPA pinned to the memory-efficient backend on CUDA. Held to a
brute-force float64 reference that shares no code with it (design D3).

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_014aUsWk2mR3EEzk211iLJE2
EOF
```

---

