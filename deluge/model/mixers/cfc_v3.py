"""v0.3 vector-state CfC (`cfc_v3`, arm V of M2 stage 2, design §5.1–§5.2).

    v      = SiLU(DWConv_k4(W_v x))                       [B, T, H*P]
    lam    = softplus(W_f x + b_f)                         per head
    beta   = sigmoid(W_beta x + b_beta)                    per head, the write
    gamma  = tanh(W_omega x + b_omega)                     per head, the velocity
    log a  = -Delta * lam,   omega_m = Delta * gamma * theta_m
    h      = a * rot(h, omega) + beta * v                  head_oscillator_scan, from h0
    y      = W_out(HeadRMSNorm(h) * SiLU(W_g x + b_g))

What changes from v0.2's cfc.py, and why (design §1):
  - the write beta is its own gate, not sqrt(1 - a^2), so a long-memory head can
    still write a salient token strongly (R8);
  - each adjacent channel pair of a head rotates by gamma * theta_m per step, a
    damped oscillator, with theta a fixed geometric bank from pi down to
    2 pi / period_max and |gamma| < 1, so no step aliases past Nyquist (R7);
  - the readout norm is per head, so a slow head with large writes cannot drown
    a fast one (R8).
Every gate reads x_t alone (ADR-0001, R6). At step 0, W_beta = W_omega = 0 and
b_omega = 0: beta = sqrt(1 - a_0^2) per head and no rotation, so the layer
starts on v0.2's input scale with pure decay.

ContinuousGatesBase holds what CfCV3 and CfCDelta (cfc_delta.py) share, defined
once so arm M differs from arm V only in its state, as R6 asks. lam, beta,
omega, the scan and the norm run in fp32; the projections run in whatever
autocast says.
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
    """The v0.3 head gates and readout CfCV3 and CfCDelta share: W_v, W_f (bias
    b_f), W_beta (bias b_beta), W_omega (bias b_omega), W_g (bias b_g), W_out,
    the per-head norm_h, the oscillator bank theta, their init, and decay(),
    write_gate(), velocity(), gates() and readout().

    decay() is what Block.recurrent and the stability monitors look for. It has
    no forward and is not built on its own: a subclass creates its state and
    conv parameters, then ends its __init__ with self.reset_parameters(), which
    calls _reset_base_parameters().
    """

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
        # In this order: each nn.Linear draws from the seeded generator as it is
        # built, so the order is part of what a seed reproduces.
        self.W_v = nn.Linear(d_model, di, bias=False)
        self.W_f = nn.Linear(d_model, h)          # bias is b_f
        self.W_beta = nn.Linear(d_model, h)       # bias is b_beta
        self.W_omega = nn.Linear(d_model, h)      # bias is b_omega
        self.W_g = nn.Linear(d_model, di)         # bias is b_g
        self.W_out = nn.Linear(di, d_model, bias=False)
        self.norm_h = HeadRMSNorm(h, self.per_head)
        # Fixed, not trained: a buffer, so it checkpoints with the model but
        # takes no gradient and no weight decay.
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
        """lambda [batch, time, heads], fp32."""
        return F.softplus(self.W_f(x).float())

    def write_gate(self, x: torch.Tensor) -> torch.Tensor:
        """beta [batch, time, heads] in (0, 1), fp32."""
        return torch.sigmoid(self.W_beta(x).float())

    def velocity(self, x: torch.Tensor) -> torch.Tensor:
        """gamma [batch, time, heads] in (-1, 1), fp32."""
        return torch.tanh(self.W_omega(x).float())

    def gates(
        self, x: torch.Tensor, delta: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(log_a [B, T, H], beta [B, T, H], omega [B, T, H, n_osc_pairs]), fp32.

        delta [B, T] stretches decay and rotation alike; None, or a config with
        delta_aware false, is Delta = 1. The write beta is per token, not per
        unit time, so Delta does not scale it.
        """
        lam, beta, gamma = self.decay(x), self.write_gate(x), self.velocity(x)
        if delta is not None and self.cfg.uses_delta:
            dt = delta.unsqueeze(-1).float()
            lam, gamma = dt * lam, dt * gamma
        return -lam, beta, gamma.unsqueeze(-1) * self.theta

    def readout(self, x: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        """y = W_out(norm_h(states) * SiLU(W_g x + b_g)), states [B, T, H*P]."""
        return self.W_out(self.norm_h(states) * F.silu(self.W_g(x)))


class CfCV3(ContinuousGatesBase):
    """Arm V: an O(d_inner) vector state, one rotation angle per channel pair."""

    def __init__(self, d_model: int, cfg: CfCV3Mixer, out_std: float = STD):
        super().__init__(d_model, cfg, cfg.channels_per_decay_head // 2, out_std)
        di, k = cfg.d_inner, cfg.conv_kernel
        self.h0 = nn.Parameter(torch.zeros(di))
        self.conv = nn.Parameter(torch.zeros(di, 1, k))          # depthwise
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
        v = F.silu(conv_out).float().unflatten(-1, (self.n_decay_heads, self.per_head))
        log_a, beta, omega = self.gates(x, delta)
        # Broadcast beta over its head's channels rather than repeat_interleave
        # it: autograd keeps the multiplication's operands, and a [B, T, H] beta
        # is d_inner / H times smaller to keep than a [B, T, d_inner] copy.
        bv = (beta.unsqueeze(-1) * v).flatten(2)
        states, h_last = head_oscillator_scan(log_a, omega, bv, h0, SCAN_CHUNK)
        return self.readout(x, states), MixerState(h=h_last, conv_buf=buffer, gap=no_gap(x))
