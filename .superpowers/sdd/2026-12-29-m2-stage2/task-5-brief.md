### Task 5: `CfCV3` and `CfCDelta` mixers, `Block`/`Model` wiring, and model tests

**Files:**
- Create: `deluge/model/mixers/cfc_v3.py`
- Create: `deluge/model/mixers/cfc_delta.py`
- Modify: `deluge/model/mixers/__init__.py`
- Modify: `deluge/model/block.py:66-73`
- Modify: `deluge/model/model.py:31`
- Test: `tests/test_mixers.py`, `tests/test_model.py`, `tests/test_checkpoint.py`

**Interfaces:**
- Consumes: `CfCV3Mixer`, `CfCDeltaMixer` (Task 1); `HeadRMSNorm`, `write_bias`, `oscillator_frequencies` (Task 2); `head_oscillator_scan` (Task 3); `head_delta_scan` (Task 4).
- Produces:
  - `ContinuousGatesBase(d_model, cfg, n_osc_pairs, out_std)` and `CfCV3(d_model, cfg: CfCV3Mixer, out_std=STD)` in `deluge/model/mixers/cfc_v3.py`: exposes `decay(x) -> [B, T, H]`, `write_gate(x) -> [B, T, H]`, `velocity(x) -> [B, T, H]`, `gates(x, delta=None) -> (log_a, beta, omega)`, and `forward(x, state=None, delta=None) -> (y, MixerState)`.
  - `CfCDelta(d_model, cfg: CfCDeltaMixer, out_std=STD)` in `deluge/model/mixers/cfc_delta.py`: subclasses `ContinuousGatesBase`, exposes identical `decay`, `write_gate`, `velocity`, `gates`, and `forward(x, state=None, delta=None) -> (y, MixerState)` with `state.h` `[B, H, P, d_state]` and `state.conv_buf` `[B, k−1, conv_width]`.
  - `make_mixer` dispatches `CfCV3Mixer -> CfCV3` and `CfCDeltaMixer -> CfCDelta`.
  - `Block._finish` reduces `state_rms` via `state.h.float().flatten(1).pow(2).mean(dim=-1).sqrt()`.
  - `NO_DECAY_SUFFIXES = ("conv_buf0", "sink_k", "sink_v", "S0")` in `deluge/model/model.py`.

- [ ] **Step 1: Write the failing mixer, model, and checkpoint tests**

In `tests/test_mixers.py`:
- Import `CfCDeltaMixer, CfCV3Mixer` from `deluge.config`, `CfCDelta, CfCV3` from `deluge.model.mixers`, `rotate_2d` from `deluge.kernels.reference.oscillator_scan`, and `write_bias` from `deluge.model.init`.
- Add `TINY_CFC_V3` and `TINY_CFC_DELTA` to `MIXERS` so `test_a_split_sequence_continues_exactly` (`split ∈ [1, 37, 64, 99]`) automatically runs on all 5 mixers:
```python
TINY_CFC_V3 = CfCV3Mixer(d_inner=24, n_decay_heads=3, conv_kernel=4, delta_aware=True,
                         a_min=0.9, a_max=0.999, period_max=4096.0)
TINY_CFC_DELTA = CfCDeltaMixer(d_inner=24, n_decay_heads=3, d_state=6, conv_kernel=4,
                               delta_aware=True, a_min=0.9, a_max=0.999, period_max=4096.0)
```
and in `MIXERS`:
```python
    "cfc_v3": lambda: CfCV3(D, TINY_CFC_V3),
    "cfc_delta": lambda: CfCDelta(D, TINY_CFC_DELTA),
```
- Add `cfc_v3_by_hand`, `cfc_delta_by_hand` to `test_matches_its_equations_token_by_token`, plus ADR-0001 perturbed autograd check, `delta_aware=False` test, and step-0 init/gradient checks at the bottom of `tests/test_mixers.py`:

```python
def cfc_v3_by_hand(m, x):
    batch, time, _ = x.shape
    heads = m.n_decay_heads
    per_head = m.W_v.out_features // heads
    u = x @ m.W_v.weight.T
    k = m.conv.shape[-1]
    padded = torch.cat([m.conv_buf0.expand(batch, -1, -1), u], dim=1)
    h = m.h0.expand(batch, -1).reshape(batch, heads, per_head)
    ys = []
    for t in range(time):
        v = F.silu((padded[:, t:t + k] * m.conv[:, 0, :].T).sum(dim=1)).reshape(batch, heads, per_head)
        lam = F.softplus(x[:, t] @ m.W_f.weight.T + m.W_f.bias)
        beta = torch.sigmoid(x[:, t] @ m.W_beta.weight.T + m.W_beta.bias)
        gamma = torch.tanh(x[:, t] @ m.W_omega.weight.T + m.W_omega.bias)
        omega = gamma.unsqueeze(-1) * m.theta
        h = torch.exp(-lam).unsqueeze(-1) * rotate_2d(h, omega) + beta.unsqueeze(-1) * v
        gate = F.silu(x[:, t] @ m.W_g.weight.T + m.W_g.bias)
        ys.append((m.norm_h(h.reshape(batch, -1)) * gate) @ m.W_out.weight.T)
    return torch.stack(ys, dim=1)


def cfc_delta_by_hand(m, x):
    batch, time, _ = x.shape
    heads, dk = m.n_decay_heads, m.cfg.d_state
    di = m.cfg.d_inner
    per_head = di // heads
    qk = heads * dk
    raw = torch.cat([x @ m.W_v.weight.T, x @ m.W_q.weight.T, x @ m.W_k.weight.T], dim=-1)
    k_conv = m.conv.shape[-1]
    padded = torch.cat([m.conv_buf0.expand(batch, -1, -1), raw], dim=1)
    s = m.S0.expand(batch, -1, -1, -1)
    ys = []
    for t in range(time):
        act = F.silu((padded[:, t:t + k_conv] * m.conv[:, 0, :].T).sum(dim=1))
        vt, qt, kt = act.split((di, qk, qk), dim=-1)
        vt = vt.reshape(batch, heads, per_head)
        qt = F.normalize(qt.float().reshape(batch, heads, dk), p=2, dim=-1, eps=1e-6)
        kt = F.normalize(kt.float().reshape(batch, heads, dk), p=2, dim=-1, eps=1e-6)
        lam = F.softplus(x[:, t] @ m.W_f.weight.T + m.W_f.bias)
        beta = torch.sigmoid(x[:, t] @ m.W_beta.weight.T + m.W_beta.bias)
        gamma = torch.tanh(x[:, t] @ m.W_omega.weight.T + m.W_omega.bias)
        omega = gamma.unsqueeze(-1) * m.theta
        s_p = torch.exp(-lam)[..., None, None] * rotate_2d(s, omega.unsqueeze(-2))
        proj = (s_p * kt.unsqueeze(-2)).sum(-1)
        s = s_p + (beta.unsqueeze(-1) * (vt - proj)).unsqueeze(-1) * kt.unsqueeze(-2)
        ut = (s * qt.unsqueeze(-2)).sum(-1).reshape(batch, di)
        gate = F.silu(x[:, t] @ m.W_g.weight.T + m.W_g.bias)
        ys.append((m.norm_h(ut) * gate) @ m.W_out.weight.T)
    return torch.stack(ys, dim=1)


@pytest.mark.parametrize("kind", ["cfc_v3", "cfc_delta"])
def test_v3_gates_are_strictly_input_only_adr_0001(kind):
    # Perturbed so W_f, W_beta, W_omega are non-zero: gates at token t must have
    # non-zero Jacobian w.r.t. x_t and exact zero Jacobian w.r.t. x_{s != t} and state.h.
    module = perturbed(MIXERS[kind])
    x = torch.randn(1, 6, D, requires_grad=True)
    _, init_state = module(torch.randn(1, 3, D))
    h_prev = init_state.h.detach().clone().requires_grad_(True)
    state = MixerState(h=h_prev, conv_buf=init_state.conv_buf.detach(), gap=init_state.gap)
    _ = module(x, state=state)
    for gate_fn in (module.decay, module.write_gate, module.velocity):
        g_t = gate_fn(x)[:, 4].sum()
        gx, gh = torch.autograd.grad(g_t, (x, h_prev), retain_graph=True, allow_unused=True)
        assert gh is None or torch.equal(gh, torch.zeros_like(gh))
        assert gx[:, 4].abs().sum() > 0
        for s in (0, 1, 2, 3, 5):
            assert torch.equal(gx[:, s], torch.zeros_like(gx[:, s]))


@pytest.mark.parametrize("cls, cfg", [(CfCV3, TINY_CFC_V3), (CfCDelta, TINY_CFC_DELTA)])
def test_delta_aware_false_pins_delta_to_one(cls, cfg):
    import dataclasses
    m_on = perturbed(lambda: cls(D, cfg))
    m_off = cls(D, dataclasses.replace(cfg, delta_aware=False))
    m_off.load_state_dict(m_on.state_dict())
    x = torch.randn(2, 12, D)
    gaps = torch.full((2, 12), 4.0)
    torch.testing.assert_close(m_off(x, delta=gaps)[0], m_off(x)[0])
    assert not torch.allclose(m_on(x, delta=gaps)[0], m_on(x)[0])


@pytest.mark.parametrize("kind", ["cfc_v3", "cfc_delta"])
def test_v3_step_zero_init_and_gradient_flow(kind):
    module = MIXERS[kind]()
    assert torch.equal(module.W_f.weight, torch.zeros_like(module.W_f.weight))
    assert torch.equal(module.W_beta.weight, torch.zeros_like(module.W_beta.weight))
    assert torch.equal(module.W_omega.weight, torch.zeros_like(module.W_omega.weight))
    assert torch.equal(module.W_omega.bias, torch.zeros_like(module.W_omega.bias))
    torch.testing.assert_close(module.W_beta.bias, write_bias(0.9, 0.999, 3))
    x = torch.randn(2, 17, D)
    y, _ = module(x)
    (y * torch.randn_like(y)).sum().backward()
    for name, p in module.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    for active in ("W_f.weight", "W_beta.weight", "W_omega.weight", "W_omega.bias",
                   "W_v.weight", "W_out.weight"):
        p = dict(module.named_parameters())[active]
        assert p.grad.abs().sum() > 0, active
```
(Also add `("cfc_v3", cfc_v3_by_hand)` and `("cfc_delta", cfc_delta_by_hand)` to `test_matches_its_equations_token_by_token`'s `@pytest.mark.parametrize` list!)

In `tests/test_model.py`:
- Add `"S2_cfc_v3"` and `"S2_cfc_delta"` to `ARMS`.
- Add `"cfc_v3"` and `"cfc_delta"` entries to `TINY_MIXERS`:
```python
    "cfc_v3": {"type": "cfc_v3", "d_inner": 48, "n_decay_heads": 4, "conv_kernel": 4,
               "delta_aware": True, "a_min": 0.9, "a_max": 0.999, "period_max": 4096.0},
    "cfc_delta": {"type": "cfc_delta", "d_inner": 48, "n_decay_heads": 4, "d_state": 8,
                  "conv_kernel": 4, "delta_aware": True, "a_min": 0.9, "a_max": 0.999,
                  "period_max": 4096.0},
```
- Add tests at the bottom of `tests/test_model.py`:
```python
def test_cfc_delta_places_s0_in_no_weight_decay_and_reports_4d_state_rms():
    model = build(tiny("cfc_delta"))
    names = model.no_weight_decay()
    assert "blocks.0.mixer.S0" in names
    assert "blocks.0.mixer.conv_buf0" in names
    inputs, targets = batch()
    losses, stats = model(inputs, targets, "none")
    assert losses.shape == (2, 32)
    assert stats["decay_lambda"].shape == (2, 3, 4)
    assert stats["state_rms"].shape == (2, 3) and torch.isfinite(stats["state_rms"]).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("kind", ["cfc_v3", "cfc_delta"])
def test_s2_mixers_train_a_step_under_fp16_autocast(kind):
    with sdpa_backends_restored():
        torch.manual_seed(0)
        model = build(tiny(kind)).cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        scaler = torch.amp.GradScaler("cuda")
        inputs, targets = (t.cuda() for t in batch())
        with torch.autocast("cuda", dtype=torch.float16):
            loss, _ = model(inputs, targets)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        assert torch.isfinite(loss)
        for name, p in model.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"{kind}: {name}"
        scaler.step(optimizer)
        scaler.update()
```

In `tests/test_checkpoint.py`, append:
```python
@pytest.mark.parametrize("mixer", [
    {"type": "cfc_v3", "d_inner": 48, "n_decay_heads": 4, "conv_kernel": 4,
     "delta_aware": True, "a_min": 0.9, "a_max": 0.999, "period_max": 4096.0},
    {"type": "cfc_delta", "d_inner": 48, "n_decay_heads": 4, "d_state": 8,
     "conv_kernel": 4, "delta_aware": True, "a_min": 0.9, "a_max": 0.999,
     "period_max": 4096.0},
])
def test_s2_checkpoint_round_trips(tmp_path, mixer):
    torch = pytest.importorskip("torch")
    from deluge.config import ModelConfig
    from deluge.model import build

    cfg = ModelConfig.from_dict({**TINY_A2, "summary_sources": [], "global_layers": [1],
                                 "mixer": mixer})
    torch.manual_seed(0)
    model = build(cfg)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))
    torch.manual_seed(1)
    fresh = build(cfg)
    Checkpointer(tmp_path).save(1, {"model": model}, {})
    Checkpointer(tmp_path).load_latest({"model": fresh})
    tokens = torch.randint(0, 128, (2, 33), generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        expected, _ = model(tokens[:, :-1], tokens[:, 1:], "none")
        got, _ = fresh(tokens[:, :-1], tokens[:, 1:], "none")
    assert torch.equal(got, expected)
    assert torch.equal(fresh.blocks[0].mixer.theta, model.blocks[0].mixer.theta)
```

- [ ] **Step 2: Run pytest to verify failure**

Run: `.venv/bin/python -m pytest -q tests/test_mixers.py tests/test_model.py tests/test_checkpoint.py`
Expected: FAIL with `ImportError: cannot import name 'CfCDelta' from 'deluge.model.mixers'`.

- [ ] **Step 3: Implement `cfc_v3.py`, `cfc_delta.py`, and model/block wiring**

Create `deluge/model/mixers/cfc_v3.py`:
```python
"""v0.3 vector-state CfC mixer (M2 stage 2 design §5.1–§5.2).

Decouples per-head decay rate lambda_t and selective write gate beta_t, and
rotates 2D state pairs through a Nyquist-bounded geometric frequency bank.
All gates depend on x_t alone (ADR-0001).
"""

from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...config import CfCDeltaMixer, CfCV3Mixer
from ...kernels.oscillator_scan import head_oscillator_scan
from ..init import (GATE_BIAS, STD, decay_bias, identity_conv_, normal_,
                    oscillator_frequencies, write_bias)
from ..norm import HeadRMSNorm
from ..state import MixerState
from .base import causal_depthwise_conv, no_gap
from .cfc import SCAN_CHUNK


class ContinuousGatesBase(nn.Module):
    """Shared input-only continuous-time head gates and readout for CfCV3 and CfCDelta."""

    def __init__(
        self,
        d_model: int,
        cfg: Union[CfCV3Mixer, CfCDeltaMixer],
        n_osc_pairs: int,
        out_std: float,
    ):
        super().__init__()
        self.cfg, self.out_std = cfg, out_std
        di, h = cfg.d_inner, cfg.n_decay_heads
        self.n_decay_heads = h
        self.per_head = di // h
        self.W_v = nn.Linear(d_model, di, bias=False)
        self.W_f = nn.Linear(d_model, h)
        self.W_beta = nn.Linear(d_model, h)
        self.W_omega = nn.Linear(d_model, h)
        self.W_g = nn.Linear(d_model, di)
        self.W_out = nn.Linear(di, d_model, bias=False)
        self.norm_h = HeadRMSNorm(h, self.per_head)
        self.register_buffer("theta", oscillator_frequencies(cfg.period_max, n_osc_pairs))

    def _reset_base_parameters(self) -> None:
        normal_(self.W_v, STD)
        normal_(self.W_out, self.out_std)
        with torch.no_grad():
            self.W_f.weight.zero_()
            self.W_f.bias.copy_(decay_bias(self.cfg.a_min, self.cfg.a_max, self.n_decay_heads))
            self.W_beta.weight.zero_()
            self.W_beta.bias.copy_(write_bias(self.cfg.a_min, self.cfg.a_max, self.n_decay_heads))
            self.W_omega.weight.zero_()
            self.W_omega.bias.zero_()
            self.W_g.weight.zero_()
            self.W_g.bias.fill_(GATE_BIAS)
            self.norm_h.weight.fill_(1.0)
            self.theta.copy_(oscillator_frequencies(self.cfg.period_max, self.theta.numel()))

    def decay(self, x: torch.Tensor) -> torch.Tensor:
        """lambda [B, T, H] in fp32 (read by Block._finish stability monitor)."""
        return F.softplus(self.W_f(x).float())

    def write_gate(self, x: torch.Tensor) -> torch.Tensor:
        """beta [B, T, H] in (0, 1), fp32."""
        return torch.sigmoid(self.W_beta(x).float())

    def velocity(self, x: torch.Tensor) -> torch.Tensor:
        """gamma [B, T, H] in (-1, 1), fp32."""
        return torch.tanh(self.W_omega(x).float())

    def gates(
        self, x: torch.Tensor, delta: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(log_a [B,T,H], beta [B,T,H], omega [B,T,H,M]) in fp32."""
        lam = self.decay(x)
        beta = self.write_gate(x)
        gamma = self.velocity(x)
        if delta is not None and self.cfg.uses_delta:
            dt = delta.unsqueeze(-1).float()
            log_a = -dt * lam
            omega = (dt * gamma).unsqueeze(-1) * self.theta
        else:
            log_a = -lam
            omega = gamma.unsqueeze(-1) * self.theta
        return log_a, beta, omega

    def readout(self, x: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        return self.W_out(self.norm_h(states) * F.silu(self.W_g(x)))


class CfCV3(ContinuousGatesBase):
    """Arm V: vector-state CfC with decoupled beta_t and 2D damped-oscillator channels."""

    def __init__(self, d_model: int, cfg: CfCV3Mixer, out_std: float = STD):
        super().__init__(d_model, cfg, (cfg.d_inner // cfg.n_decay_heads) // 2, out_std)
        di, k = cfg.d_inner, cfg.conv_kernel
        self.h0 = nn.Parameter(torch.zeros(di))
        self.conv = nn.Parameter(torch.zeros(di, 1, k))
        self.conv_buf0 = nn.Parameter(torch.zeros(k - 1, di))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        self._reset_base_parameters()
        identity_conv_(self.conv)
        with torch.no_grad():
            self.h0.zero_()
            self.conv_buf0.zero_()

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[MixerState] = None,
        delta: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, MixerState]:
        batch = x.shape[0]
        if state is None:
            h0 = self.h0.expand(batch, -1)
            buffer = self.conv_buf0.expand(batch, -1, -1)
        else:
            h0, buffer = state.h, state.conv_buf
        conv_out, buffer = causal_depthwise_conv(self.W_v(x), self.conv, buffer)
        v = F.silu(conv_out).float()
        log_a, beta, omega = self.gates(x, delta)
        bv = beta.repeat_interleave(self.per_head, dim=-1) * v
        states, h_last = head_oscillator_scan(log_a, omega, bv, h0, SCAN_CHUNK)
        y = self.readout(x, states)
        return y, MixerState(h=h_last, conv_buf=buffer, gap=no_gap(x))
```

Create `deluge/model/mixers/cfc_delta.py`:
```python
"""v0.3 associative matrix-state CfC mixer (M2 stage 2 design §5.1, §5.3).

Continuous-time Householder error-correcting DeltaRule update on an L2-resident
matrix state S_t in R^{H x P x d_state}, with 2D damped-oscillator rotation on
L2-normalised keys and queries. All gates depend on x_t alone (ADR-0001).
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...config import CfCDeltaMixer
from ...kernels.delta_scan import head_delta_scan
from ..init import STD, identity_conv_, normal_
from ..state import MixerState
from .base import causal_depthwise_conv, no_gap
from .cfc import SCAN_CHUNK
from .cfc_v3 import ContinuousGatesBase


class CfCDelta(ContinuousGatesBase):
    """Arm M: associative matrix-state CfC via continuous-time DeltaRule."""

    def __init__(self, d_model: int, cfg: CfCDeltaMixer, out_std: float = STD):
        super().__init__(d_model, cfg, cfg.d_state // 2, out_std)
        h, dk, k = cfg.n_decay_heads, cfg.d_state, cfg.conv_kernel
        self.d_state = dk
        self.qk_dim = h * dk
        cw = cfg.conv_width
        self.W_q = nn.Linear(d_model, self.qk_dim, bias=False)
        self.W_k = nn.Linear(d_model, self.qk_dim, bias=False)
        self.S0 = nn.Parameter(torch.zeros(h, self.per_head, dk))
        self.conv = nn.Parameter(torch.zeros(cw, 1, k))
        self.conv_buf0 = nn.Parameter(torch.zeros(k - 1, cw))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        self._reset_base_parameters()
        normal_(self.W_q, STD)
        normal_(self.W_k, STD)
        identity_conv_(self.conv)
        with torch.no_grad():
            self.S0.zero_()
            self.conv_buf0.zero_()

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[MixerState] = None,
        delta: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, MixerState]:
        batch, time, _ = x.shape
        if state is None:
            s0 = self.S0.expand(batch, -1, -1, -1)
            buffer = self.conv_buf0.expand(batch, -1, -1)
        else:
            s0, buffer = state.h, state.conv_buf
        raw = torch.cat((self.W_v(x), self.W_q(x), self.W_k(x)), dim=-1)
        conv_out, buffer = causal_depthwise_conv(raw, self.conv, buffer)
        v_raw, q_raw, k_raw = F.silu(conv_out).split(
            (self.cfg.d_inner, self.qk_dim, self.qk_dim), dim=-1
        )
        v = v_raw.float().reshape(batch, time, self.n_decay_heads, self.per_head)
        q = F.normalize(
            q_raw.float().reshape(batch, time, self.n_decay_heads, self.d_state),
            p=2, dim=-1, eps=1e-6,
        )
        k = F.normalize(
            k_raw.float().reshape(batch, time, self.n_decay_heads, self.d_state),
            p=2, dim=-1, eps=1e-6,
        )
        log_a, beta, omega = self.gates(x, delta)
        outs, s_last = head_delta_scan(log_a, beta, omega, q, k, v, s0, SCAN_CHUNK)
        y = self.readout(x, outs)
        return y, MixerState(h=s_last, conv_buf=buffer, gap=no_gap(x))
```

Modify `deluge/model/mixers/__init__.py`:
```python
"""Slot mixers, one per config `mixer.type` (deluge/config.py MIXER_TYPES)."""

from torch import nn

from ...config import (AttentionMixer, CfCDeltaMixer, CfCMixer, CfCV3Mixer,
                       GatedConvMixer, LRUMixer, ModelConfig)
from .attention import Attention
from .cfc import CfC
from .cfc_delta import CfCDelta
from .cfc_v3 import CfCV3
from .gated_conv import GatedConv
from .lru import LRU

__all__ = ["Attention", "CfC", "CfCDelta", "CfCV3", "GatedConv", "LRU", "make_mixer"]


def make_mixer(cfg: ModelConfig, slot: str, out_std: float,
               full: bool = False) -> nn.Module:
    """The mixer for a "C" slot (cfg.mixer) or an "A" slot (always attention)."""
    mixer = cfg.mixer if slot == "C" else AttentionMixer()
    if full and not isinstance(mixer, AttentionMixer):
        raise ValueError(f"full applies to attention only, not to {mixer!r}")
    if isinstance(mixer, CfCMixer):
        return CfC(cfg.d_model, mixer, out_std)
    if isinstance(mixer, CfCV3Mixer):
        return CfCV3(cfg.d_model, mixer, out_std)
    if isinstance(mixer, CfCDeltaMixer):
        return CfCDelta(cfg.d_model, mixer, out_std)
    if isinstance(mixer, LRUMixer):
        return LRU(cfg.d_model, mixer, out_std)
    if isinstance(mixer, GatedConvMixer):
        return GatedConv(cfg.d_model, mixer, out_std)
    if isinstance(mixer, AttentionMixer):
        return Attention(cfg, out_std, full)
    raise TypeError(f"no module for mixer config {mixer!r}")
```

In `deluge/model/block.py` line 71, change:
```python
            stats["state_rms"].append(state.h.float().flatten(1).pow(2).mean(dim=-1).sqrt())
```

In `deluge/model/model.py` line 31, change:
```python
NO_DECAY_SUFFIXES = ("conv_buf0", "sink_k", "sink_v", "S0")
```

- [ ] **Step 4: Run both test suites (including `test_a0_identity.py`)**

Run:
```bash
.venv/bin/python -m pytest -q
.venv-cuda/bin/python -m pytest -q
```
Expected: PASS on both suites; `tests/test_a0_identity.py` bit-identical on CPU and CUDA.

- [ ] **Step 5: Commit**

```bash
git add deluge/model/mixers/cfc_v3.py deluge/model/mixers/cfc_delta.py deluge/model/mixers/__init__.py deluge/model/block.py deluge/model/model.py tests/test_mixers.py tests/test_model.py tests/test_checkpoint.py
git commit -m "m2: CfCV3 and CfCDelta mixers with ADR-0001 and fp16 autocast checks"
```

---

