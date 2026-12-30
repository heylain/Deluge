### Task 6: Init and the CfC, LRU and gated-conv mixers

Design §4.2 and §4.4. Each module initialises itself from `reset_parameters()`, using the helpers in `init.py`, so a mixer built on its own is exactly the mixer inside the model. The tests check each mixer against a token-by-token version of its equations. They also split a sequence in two and require the state to carry across the split exactly.

**Files:**
- Create: `deluge/model/init.py`, `deluge/model/mixers/base.py`, `deluge/model/mixers/cfc.py`, `deluge/model/mixers/lru.py`, `deluge/model/mixers/gated_conv.py`
- Modify: `deluge/model/mixers/__init__.py` (currently empty)
- Test: `tests/test_mixers.py`

**Interfaces:**
- Consumes:
  - `head_chunked_scan` (Task 2);
  - `CfCMixer`, `LRUMixer` and `GatedConvMixer` (config);
  - `input_scale` (`kernels/reference/scan.py`);
  - `RMSNorm` (`model/norm.py`) and `MixerState` (`model/state.py`).
- Produces:
  - `init.py`: `STD = 0.02`, `GATE_BIAS = 1.278`, `output_std(n_blocks)`, `decay_rates(a_min, a_max, n_heads)` (float64), `decay_bias(...)` (fp32 `b_f`), `normal_(linear, std)`, `identity_conv_(weight)`.
  - `mixers/base.py`: `causal_depthwise_conv(u [B,T,D], weight [D,1,k], buffer [B,k−1,D]) -> (out [B,T,D], new buffer)` and `no_gap(x)`.
  - `CfC(d_model, cfg: CfCMixer, out_std=STD)`, with parameters `W_v`, `conv`, `W_f` (bias is b_f), `W_g` (bias is b_g), `W_out`, `h0`, `conv_buf0` and `norm_h`, plus `.n_decay_heads` and `.decay(x) -> λ [B,T,H] fp32`.
  - `LRU(d_model, cfg: LRUMixer, out_std=STD)`: the same, without `conv` and `conv_buf0`.
  - `GatedConv(d_model, cfg: GatedConvMixer, out_std=STD)`, with `W_in`, `conv`, `W_out` and `conv_buf0`.
  - All three have `forward(x, state=None, delta=None) -> (y, MixerState)`. The LRU and the gated conv raise `ValueError` on any `delta`.
  - `cfc.SCAN_CHUNK = 64` and `cfc.gated_scan_readout(mixer, x, v, log_a, h0)`.

- [ ] **Step 1: Write the failing tests**

**Create `tests/test_mixers.py`:**

```python
"""The slot mixers: state continuity, the spec's equations, and the M1 init.

Each mixer is checked against a per-token implementation written straight from
its equations, so the scan (tested in test_head_scan.py) and the wiring around
it -- conv tap order, the b scaling, the gate -- are tested separately.
"""

import math

import pytest
import torch
import torch.nn.functional as F

from deluge.config import CfCMixer, GatedConvMixer, LRUMixer
from deluge.model.init import GATE_BIAS, decay_rates
from deluge.model.mixers import CfC, GatedConv, LRU
from deluge.model.mixers.base import causal_depthwise_conv
from deluge.model.state import MixerState

D = 16
TINY_CFC = CfCMixer(d_inner=24, n_decay_heads=3, conv_kernel=4, delta_aware=True,
                    a_min=0.9, a_max=0.999)
TINY_LRU = LRUMixer(d_inner=24, n_decay_heads=3, a_min=0.9, a_max=0.999)
TINY_CONV = GatedConvMixer(d_inner=24, conv_kernel=3)
DEV_CFC = CfCMixer(d_inner=1152, n_decay_heads=12, conv_kernel=4, delta_aware=True,
                   a_min=0.9, a_max=0.999)

MIXERS = {
    "cfc": lambda: CfC(D, TINY_CFC),
    "lru": lambda: LRU(D, TINY_LRU),
    "gated_conv": lambda: GatedConv(D, TINY_CONV),
}


def perturbed(make):
    """A mixer moved off its init, so zero h0, zero buffers and W_f = 0 cannot
    hide a state bug."""
    torch.manual_seed(0)
    module = make()
    with torch.no_grad():
        for p in module.parameters():
            p.add_(0.1 * torch.randn_like(p))
    return module


# ---- state ----------------------------------------------------------------- #

@pytest.mark.parametrize("kind", MIXERS)
@pytest.mark.parametrize("split", [1, 37, 64, 99])
def test_a_split_sequence_continues_exactly(kind, split):
    # 37 splits mid scan-chunk, 64 on a chunk edge.
    module = perturbed(MIXERS[kind])
    x = torch.randn(2, 100, D)
    whole, _ = module(x)
    first, state = module(x[:, :split])
    second, _ = module(x[:, split:], state)
    torch.testing.assert_close(torch.cat([first, second], dim=1), whole,
                               rtol=1e-5, atol=1e-5)


def test_a_fresh_sequence_starts_from_the_learned_state():
    # state=None means h0 and conv_buf0, broadcast over the batch -- not zeros.
    module = perturbed(MIXERS["cfc"])
    x = torch.randn(2, 5, D)
    explicit = MixerState(h=module.h0.detach().expand(2, -1).clone(),
                          conv_buf=module.conv_buf0.detach().expand(2, -1, -1).clone(),
                          gap=torch.zeros(2))
    torch.testing.assert_close(module(x)[0], module(x, explicit)[0])


def test_delta_of_one_is_the_default():
    module = perturbed(MIXERS["cfc"])
    x = torch.randn(2, 10, D)
    torch.testing.assert_close(module(x, delta=torch.ones(2, 10))[0], module(x)[0])


@pytest.mark.parametrize("kind", ["lru", "gated_conv"])
def test_the_baselines_refuse_a_delta(kind):
    with pytest.raises(ValueError, match="Delta"):
        MIXERS[kind]()(torch.randn(1, 4, D), delta=torch.ones(1, 4))


# ---- the equations --------------------------------------------------------- #

def cfc_by_hand(m, x, conv=True):
    """Spec 3, one token at a time, from the module's weights. conv=False is
    the LRU."""
    batch, time, _ = x.shape
    per_head = m.W_v.out_features // m.n_decay_heads
    u = x @ m.W_v.weight.T
    if conv:
        k = m.conv.shape[-1]
        padded = torch.cat([m.conv_buf0.expand(batch, -1, -1), u], dim=1)
    h, ys = m.h0.expand(batch, -1), []
    for t in range(time):
        if conv:
            window = padded[:, t:t + k]                       # oldest input first
            v = F.silu((window * m.conv[:, 0, :].T).sum(dim=1))
        else:
            v = F.silu(u[:, t])
        lam = F.softplus(x[:, t] @ m.W_f.weight.T + m.W_f.bias)
        a = torch.exp(-lam).repeat_interleave(per_head, dim=-1)
        h = a * h + torch.sqrt(1 - a ** 2) * v
        gate = F.silu(x[:, t] @ m.W_g.weight.T + m.W_g.bias)
        ys.append((m.norm_h(h) * gate) @ m.W_out.weight.T)
    return torch.stack(ys, dim=1)


def gated_conv_by_hand(m, x):
    batch, time, _ = x.shape
    b_gate, c_gate, candidate = (x @ m.W_in.weight.T).chunk(3, dim=-1)
    k = m.conv.shape[-1]
    padded = torch.cat([m.conv_buf0.expand(batch, -1, -1), b_gate * candidate], dim=1)
    ys = [(c_gate[:, t] * (padded[:, t:t + k] * m.conv[:, 0, :].T).sum(dim=1))
          @ m.W_out.weight.T for t in range(time)]
    return torch.stack(ys, dim=1)


@pytest.mark.parametrize("kind, by_hand", [
    ("cfc", cfc_by_hand),
    ("lru", lambda m, x: cfc_by_hand(m, x, conv=False)),
    ("gated_conv", gated_conv_by_hand),
])
def test_matches_its_equations_token_by_token(kind, by_hand):
    module = perturbed(MIXERS[kind])
    x = torch.randn(2, 70, D)
    with torch.no_grad():
        torch.testing.assert_close(module(x)[0], by_hand(module, x), rtol=1e-4, atol=1e-5)


# ---- init (M1 design 4.4) ---------------------------------------------------- #

def test_the_decay_init_is_the_geometric_grid_exactly():
    module = CfC(768, DEV_CFC)
    lam = F.softplus(module.W_f.bias.double())
    slow, fast = -math.log(0.999), -math.log(0.9)
    grid = [slow * (fast / slow) ** (i / 11) for i in range(12)]
    torch.testing.assert_close(torch.exp(-lam), torch.exp(-torch.tensor(grid, dtype=torch.float64)),
                               rtol=1e-6, atol=0.0)
    # Design D6: memories of 999 ... 9 tokens, half of them past 100.
    assert [round(1 / value) for value in decay_rates(0.9, 0.999, 12).tolist()] == [
        999, 655, 429, 281, 184, 120, 79, 52, 34, 22, 14, 9]
    assert torch.equal(module.W_f.weight, torch.zeros_like(module.W_f.weight))


def test_the_lru_starts_on_the_same_grid():
    lru = LRU(768, LRUMixer(d_inner=1152, n_decay_heads=12, a_min=0.9, a_max=0.999))
    assert torch.equal(lru.W_f.bias, CfC(768, DEV_CFC).W_f.bias)


@pytest.mark.parametrize("kind", ["cfc", "lru"])
def test_the_gate_starts_at_silu_of_its_bias(kind):
    module = MIXERS[kind]()
    gate = F.silu(module.W_g(torch.randn(3, 5, D)))
    torch.testing.assert_close(gate, torch.full_like(gate, F.silu(torch.tensor(GATE_BIAS)).item()))
    assert F.silu(torch.tensor(GATE_BIAS)).item() == pytest.approx(0.9995, abs=1e-4)


@pytest.mark.parametrize("kind", ["cfc", "gated_conv"])
def test_both_convs_start_as_the_identity(kind):
    module = MIXERS[kind]()
    taps = module.conv[:, 0, :]
    assert torch.equal(taps[:, -1], torch.ones(24))
    assert torch.equal(taps[:, :-1], torch.zeros(24, taps.shape[1] - 1))
    u = torch.randn(2, 7, 24)
    buffer = torch.zeros(2, taps.shape[1] - 1, 24)
    torch.testing.assert_close(causal_depthwise_conv(u, module.conv, buffer)[0], u)


def test_the_conv_buffer_carries_the_last_inputs():
    u = torch.arange(2 * 5 * 3, dtype=torch.float32).reshape(2, 5, 3)
    weight = torch.randn(3, 1, 4)
    _, buffer = causal_depthwise_conv(u, weight, torch.zeros(2, 3, 3))
    assert torch.equal(buffer, u[:, -3:])
```

- [ ] **Step 2: Run them to see them fail**

Run: `$PY -m pytest tests/test_mixers.py -q`
Expected: collection error, `ModuleNotFoundError: No module named 'deluge.model.init'`.

- [ ] **Step 3: Write init and the mixers**

**Create `deluge/model/init.py`:**

```python
"""Initialisation (spec 3, M1 design 4.4).

Every module calls these from its own reset_parameters, so a mixer built on
its own is initialised exactly as it is inside the model.

  b_f     softplus^-1 of a geometric grid of lambda over heads, from -ln a_max
          to -ln a_min (design D6): log-uniform in the time constant. Dev's 12
          heads remember 999, 655, 429, 281, 184, 120, 79, 52, 34, 22, 14 and
          9 tokens.
  W_f     zero, so the designed decays are exact at step 0. W_f still gets
          gradient through x.
  W_g     zero, with b_g = GATE_BIAS: the gate is SiLU(1.278) = 0.9995 at step
          0, with gradient 1.000 (design D7).
  convs   identity on the current-token tap, the spec's "centre tap" read
          causally. CfC's k4 and the gated conv's k3 alike, so A1 does not also
          compare init schemes.
  zero    h0, the initial conv buffers, and the attention sinks' K and V. A
          zero sink has logit 0 and contributes nothing, so attention starts as
          softmax with n_sink extra units in the denominator (the spec leaves
          sink init open; this is the M1 choice).
  normal  std STD for linears and the embedding; output projections (W_out,
          W_o, the FFN's W_down) std STD / sqrt(2 * n_blocks).
  ones    RMSNorm gains (RMSNorm's own init).
"""

import math

import torch
from torch import nn

STD = 0.02
GATE_BIAS = 1.278


def output_std(n_blocks: int) -> float:
    """Residual-branch output projections, scaled so the stream's variance does
    not grow with depth."""
    return STD / math.sqrt(2 * n_blocks)


def decay_rates(a_min: float, a_max: float, n_heads: int) -> torch.Tensor:
    """lambda per head, float64: a geometric grid from -ln a_max (the longest
    memory, head 0) to -ln a_min."""
    slow, fast = -math.log(a_max), -math.log(a_min)
    if n_heads == 1:
        return torch.tensor([slow], dtype=torch.float64)
    steps = torch.arange(n_heads, dtype=torch.float64) / (n_heads - 1)
    return slow * (fast / slow) ** steps


def decay_bias(a_min: float, a_max: float, n_heads: int) -> torch.Tensor:
    """b_f = softplus^-1(lambda) = log(expm1(lambda)), so softplus(b_f) is the
    grid. expm1, because lambda is as small as 0.001."""
    return torch.log(torch.expm1(decay_rates(a_min, a_max, n_heads))).float()


def normal_(linear: nn.Linear, std: float) -> None:
    nn.init.normal_(linear.weight, std=std)
    if linear.bias is not None:
        nn.init.zeros_(linear.bias)


def identity_conv_(weight: torch.Tensor) -> None:
    """Depthwise conv weight [channels, 1, k]: 1 on the last tap, which
    F.conv1d applies to the current token, and 0 on the k - 1 before it."""
    with torch.no_grad():
        weight.zero_()
        weight[..., -1] = 1.0
```

**Create `deluge/model/mixers/base.py`:**

```python
"""The mixer interface: docs/project-structure.md calls this file "the whole
ablation strategy".

Every slot mixer -- CfC, the gated conv, the LRU, attention -- is

    forward(x, state=None, delta=None) -> (y, state)

with x the pre-normed residual stream [batch, time, d_model].

  state=None  a fresh sequence: a recurrent mixer starts from its learned h0
              and conv buffer, broadcast over the batch. The returned state
              (a MixerState, deluge/model/state.py) continues the sequence
              exactly: tests/test_mixers.py splits a sequence in two to check.
  delta=None  Delta = 1, the only value M1 uses. MoD's gaps are M2.

Recurrent mixers also have decay(x) -> lambda [batch, time, heads], which the
model reads for spec 7's stability monitors.
"""

import torch
import torch.nn.functional as F


def causal_depthwise_conv(u: torch.Tensor, weight: torch.Tensor,
                          buffer: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A depthwise causal conv that carries its last k - 1 inputs.

    u [batch, time, channels]; weight [channels, 1, k]; buffer
    [batch, k - 1, channels], the inputs before u. Returns (the conv output
    [batch, time, channels], the new buffer).
    """
    k = weight.shape[-1]
    padded = torch.cat([buffer.to(u.dtype), u], dim=1)
    out = F.conv1d(padded.transpose(1, 2), weight, groups=u.shape[-1])
    return out.transpose(1, 2), padded[:, padded.shape[1] - (k - 1):]


def no_gap(x: torch.Tensor) -> torch.Tensor:
    """MixerState.gap for a sequence MoD never skips: zero tokens skipped."""
    return torch.zeros(x.shape[0], device=x.device)
```

**Create `deluge/model/mixers/cfc.py`:**

```python
"""CfC-mix (spec 3), the layer under test.

    v     = SiLU(DWConv_k4(W_v x))
    lam   = softplus(W_f x + b_f)              per head, broadcast over its channels
    log a = -Delta * lam,   b = sqrt(1 - a^2)
    h     = scan(log a, b * v) from h0
    y     = W_out(RMSNorm(h) * SiLU(W_g x + b_g))

lambda, b and the scan run in fp32 (spec 3's numerics); the projections run
in whatever autocast says. b_g is M1 design D7: on zero-mean pre-normed input
SiLU(W_g x) averages 0.07 whatever W_g is, so only a bias can start the gate
near 1.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...config import CfCMixer
from ...kernels.head_scan import head_chunked_scan
from ...kernels.reference.scan import input_scale
from ..init import GATE_BIAS, STD, decay_bias, identity_conv_, normal_
from ..norm import RMSNorm
from ..state import MixerState
from .base import causal_depthwise_conv, no_gap

# The scan's tile, not architecture: it is not cfg.chunk (the summary chunk),
# and changing it changes only float rounding, memory and speed (design 5).
SCAN_CHUNK = 64


def gated_scan_readout(mixer: nn.Module, x: torch.Tensor, v: torch.Tensor,
                       log_a: torch.Tensor, h0: torch.Tensor):
    """The part CfC and the LRU share: scan b * v from h0, then the gated
    readout. Returns (y, h after the last token)."""
    b = input_scale(log_a)                                        # [B, T, H] fp32
    per_head = v.shape[-1] // log_a.shape[-1]
    bv = b.repeat_interleave(per_head, dim=-1) * v.float()
    states, h_last = head_chunked_scan(log_a, bv, h0, SCAN_CHUNK)
    y = mixer.W_out(mixer.norm_h(states) * F.silu(mixer.W_g(x)))
    return y, h_last


class CfC(nn.Module):
    def __init__(self, d_model: int, cfg: CfCMixer, out_std: float = STD):
        super().__init__()
        self.cfg, self.out_std = cfg, out_std
        di, k = cfg.d_inner, cfg.conv_kernel
        self.n_decay_heads = cfg.n_decay_heads
        self.W_v = nn.Linear(d_model, di, bias=False)
        self.conv = nn.Parameter(torch.zeros(di, 1, k))          # depthwise
        self.W_f = nn.Linear(d_model, cfg.n_decay_heads)          # bias is b_f
        self.W_g = nn.Linear(d_model, di)                         # bias is b_g
        self.W_out = nn.Linear(di, d_model, bias=False)
        self.h0 = nn.Parameter(torch.zeros(di))
        self.conv_buf0 = nn.Parameter(torch.zeros(k - 1, di))
        self.norm_h = RMSNorm(di)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        normal_(self.W_v, STD)
        normal_(self.W_out, self.out_std)
        identity_conv_(self.conv)
        with torch.no_grad():
            self.W_f.weight.zero_()
            self.W_f.bias.copy_(decay_bias(self.cfg.a_min, self.cfg.a_max,
                                           self.cfg.n_decay_heads))
            self.W_g.weight.zero_()
            self.W_g.bias.fill_(GATE_BIAS)
            self.h0.zero_()
            self.conv_buf0.zero_()

    def decay(self, x: torch.Tensor) -> torch.Tensor:
        """lambda [batch, time, heads], fp32."""
        return F.softplus(self.W_f(x).float())

    def forward(self, x, state=None, delta=None):
        batch = x.shape[0]
        if state is None:
            h0 = self.h0.expand(batch, -1)
            buffer = self.conv_buf0.expand(batch, -1, -1)
        else:
            h0, buffer = state.h, state.conv_buf
        conv, buffer = causal_depthwise_conv(self.W_v(x), self.conv, buffer)
        lam = self.decay(x)
        log_a = -lam if delta is None else -delta.unsqueeze(-1).float() * lam
        y, h_last = gated_scan_readout(self, x, F.silu(conv), log_a, h0)
        return y, MixerState(h=h_last, conv_buf=buffer, gap=no_gap(x))
```

**Create `deluge/model/mixers/lru.py`:**

```python
"""B4: plain LRU -- CfC-mix without the short conv and without Delta.

    v = SiLU(W_v x), then CfC's decay, scan and gated readout, b_g included.

At A1 Delta is always 1, so CfC minus this arm is what the conv is worth
(M1 design 4.2); Delta's worth is A3's question.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...config import LRUMixer
from ..init import GATE_BIAS, STD, decay_bias, normal_
from ..norm import RMSNorm
from ..state import MixerState
from .base import no_gap
from .cfc import gated_scan_readout


class LRU(nn.Module):
    def __init__(self, d_model: int, cfg: LRUMixer, out_std: float = STD):
        super().__init__()
        self.cfg, self.out_std = cfg, out_std
        di = cfg.d_inner
        self.n_decay_heads = cfg.n_decay_heads
        self.W_v = nn.Linear(d_model, di, bias=False)
        self.W_f = nn.Linear(d_model, cfg.n_decay_heads)
        self.W_g = nn.Linear(d_model, di)
        self.W_out = nn.Linear(di, d_model, bias=False)
        self.h0 = nn.Parameter(torch.zeros(di))
        self.norm_h = RMSNorm(di)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        normal_(self.W_v, STD)
        normal_(self.W_out, self.out_std)
        with torch.no_grad():
            self.W_f.weight.zero_()
            self.W_f.bias.copy_(decay_bias(self.cfg.a_min, self.cfg.a_max,
                                           self.cfg.n_decay_heads))
            self.W_g.weight.zero_()
            self.W_g.bias.fill_(GATE_BIAS)
            self.h0.zero_()

    def decay(self, x: torch.Tensor) -> torch.Tensor:
        return F.softplus(self.W_f(x).float())

    def forward(self, x, state=None, delta=None):
        if delta is not None:
            raise ValueError("the LRU baseline takes no Delta (spec 10, B4)")
        h0 = self.h0.expand(x.shape[0], -1) if state is None else state.h
        y, h_last = gated_scan_readout(self, x, F.silu(self.W_v(x)),
                                       -self.decay(x), h0)
        return y, MixerState(h=h_last, conv_buf=None, gap=no_gap(x))
```

**Create `deluge/model/mixers/gated_conv.py`:**

```python
"""B3: the LFM2-style double-gated short conv.

    B, C, x~ = W_in x                    three projections
    y        = W_out(C * DWConv_k3(B * x~))

It has a learned initial conv buffer and no recurrent state, so there is
nothing for a chunk summary to read (that asymmetry is A2's, not A1's).
"""

import torch
import torch.nn as nn

from ...config import GatedConvMixer
from ..init import STD, identity_conv_, normal_
from ..state import MixerState
from .base import causal_depthwise_conv, no_gap


class GatedConv(nn.Module):
    def __init__(self, d_model: int, cfg: GatedConvMixer, out_std: float = STD):
        super().__init__()
        self.out_std = out_std
        di, k = cfg.d_inner, cfg.conv_kernel
        self.W_in = nn.Linear(d_model, 3 * di, bias=False)
        self.conv = nn.Parameter(torch.zeros(di, 1, k))
        self.W_out = nn.Linear(di, d_model, bias=False)
        self.conv_buf0 = nn.Parameter(torch.zeros(k - 1, di))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        normal_(self.W_in, STD)
        normal_(self.W_out, self.out_std)
        identity_conv_(self.conv)
        with torch.no_grad():
            self.conv_buf0.zero_()

    def forward(self, x, state=None, delta=None):
        if delta is not None:
            raise ValueError("the gated conv baseline takes no Delta (spec 10, B3)")
        if state is None:
            buffer = self.conv_buf0.expand(x.shape[0], -1, -1)
        else:
            buffer = state.conv_buf
        b_gate, c_gate, candidate = self.W_in(x).chunk(3, dim=-1)
        conv, buffer = causal_depthwise_conv(b_gate * candidate, self.conv, buffer)
        return self.W_out(c_gate * conv), MixerState(h=None, conv_buf=buffer, gap=no_gap(x))
```

**Modify `deluge/model/mixers/__init__.py`:**

```diff
--- a/deluge/model/mixers/__init__.py
+++ b/deluge/model/mixers/__init__.py
@@ -0,0 +1,7 @@
+"""Slot mixers, one per config `mixer.type` (deluge/config.py MIXER_TYPES)."""
+
+from .cfc import CfC
+from .gated_conv import GatedConv
+from .lru import LRU
+
+__all__ = ["CfC", "GatedConv", "LRU"]
```

- [ ] **Step 4: Run them to see them pass**

Run: `$PY -m pytest tests/test_mixers.py -q`
Expected: `26 passed`. Then `$PY -m pytest -q`: `378 passed, 1 skipped`.

- [ ] **Step 5: Commit**

```bash
git add deluge/model/init.py deluge/model/mixers tests/test_mixers.py
git commit -F - <<'EOF'
model: CfC, LRU and gated-conv mixers, with the M1 init

Each mixer is held to a token-by-token version of its equations and
continues a split sequence exactly. The init is design 4.4: the
geometric lambda grid, W_f = W_g = 0 with b_g = 1.278, identity convs on
the current-token tap, zero h0 and buffers.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_014aUsWk2mR3EEzk211iLJE2
EOF
```

---

