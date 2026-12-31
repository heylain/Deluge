"""v0.3 associative matrix-state CfC (`cfc_delta`, arm M of M2 stage 2, design §5.3).

    [v, q, k] = SiLU(DWConv_k4([W_v x, W_q x, W_k x]))      one fused depthwise conv
    k^, q^    = L2-normalised per head, fp32, eps 1e-6     [B, T, H, d_state]
    S'        = a * rot(S, omega)                           rot along d_state
    S         = S' + beta (v - S' k^) k^T                   per head, S [P, d_state]
    u         = S q^
    y         = W_out(HeadRMSNorm(u) * SiLU(W_g x + b_g))

with a, beta and omega exactly arm V's gates (cfc_v3.ContinuousGatesBase), one
oscillator pair per two key dimensions. The delta-rule write replaces the value
stored along k^ rather than adding to it, so the state can overwrite a key
instead of superposing every write (design §1, R2). head_delta_scan runs it in
fp32 from the learned S0 [H, P, d_state], zero at init; MixerState.h carries S
as [B, H, P, d_state] and conv_buf the conv's last k - 1 [v, q, k] inputs.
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

# L2 normalisation floor for q and k (design §5.3): a zero key writes nothing.
QK_EPS = 1e-6


class CfCDelta(ContinuousGatesBase):
    """Arm M: an [H, P, d_state] matrix state written by a continuous-time DeltaRule."""

    def __init__(self, d_model: int, cfg: CfCDeltaMixer, out_std: float = STD):
        super().__init__(d_model, cfg, cfg.d_state // 2, out_std)
        h, dk, k = cfg.n_decay_heads, cfg.d_state, cfg.conv_kernel
        self.d_state = dk
        self.qk_dim = h * dk
        cw = cfg.conv_width
        self.W_q = nn.Linear(d_model, self.qk_dim, bias=False)
        self.W_k = nn.Linear(d_model, self.qk_dim, bias=False)
        self.S0 = nn.Parameter(torch.zeros(h, self.per_head, dk))
        self.conv = nn.Parameter(torch.zeros(cw, 1, k))          # depthwise over [v, q, k]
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
        batch = x.shape[0]
        if state is None:
            s0 = self.S0.expand(batch, -1, -1, -1)
            buffer = self.conv_buf0.expand(batch, -1, -1)
        else:
            s0, buffer = state.h, state.conv_buf
        raw = torch.cat((self.W_v(x), self.W_q(x), self.W_k(x)), dim=-1)
        conv_out, buffer = causal_depthwise_conv(raw, self.conv, buffer)
        v, q, k = F.silu(conv_out).float().split(
            (self.cfg.d_inner, self.qk_dim, self.qk_dim), dim=-1)
        v = v.unflatten(-1, (self.n_decay_heads, self.per_head))
        q = F.normalize(q.unflatten(-1, (self.n_decay_heads, self.d_state)),
                        p=2, dim=-1, eps=QK_EPS)
        k = F.normalize(k.unflatten(-1, (self.n_decay_heads, self.d_state)),
                        p=2, dim=-1, eps=QK_EPS)
        log_a, beta, omega = self.gates(x, delta)
        outs, s_last = head_delta_scan(log_a, beta, omega, q, k, v, s0, SCAN_CHUNK)
        return self.readout(x, outs), MixerState(h=s_last, conv_buf=buffer, gap=no_gap(x))
