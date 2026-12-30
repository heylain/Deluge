"""Reference continuous-time DeltaRule matrix-state scan (M2 stage 2 §5.3).

Lab-frame token-by-token transition per head h, with S [P, d_k]:

    S'_{t,h} = exp(log_a_{t,h}) * rot(S_{t-1,h}, +omega_{t,h})     (rot along d_k)
    S_{t,h}  = S'_{t,h} + beta_{t,h} * (v_{t,h} - S'_{t,h} k_{t,h}) k_{t,h}^T
    u_{t,h}  = S_{t,h} q_{t,h}

Decay and rotation first, then the delta-rule write: the old value S' k is
erased along k (a Householder-style rank-1 correction when ||k|| = 1) and v
written in its place, by the fraction beta. The mixer L2-normalises q and k;
this loop does not assume it.

sequential_delta_scan is the ground truth kernels/delta_scan.py is held to.
It runs in fp32, or float64 when handed float64, so the stress tests can measure
the fp32 chunked scan against a float64 run of the same recurrence.
"""

import torch

from .oscillator_scan import rotate_2d

__all__ = ["sequential_delta_scan"]


def sequential_delta_scan(
    log_a: torch.Tensor,
    beta: torch.Tensor,
    omega: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    s0: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The recurrence, one token at a time.

    log_a, beta: [B, T, H], log_a <= 0. omega: [B, T, H, d_k/2]. q, k:
    [B, T, H, d_k]. v: [B, T, H, P]. s0: [B, H, P, d_k]. Returns (u for every
    t, head-major [B, T, H*P], S after the last t [B, H, P, d_k]), in fp32 --
    or float64 when log_a is float64.
    """
    _check_delta_inputs(log_a, beta, omega, q, k, v, s0)
    work = torch.float64 if log_a.dtype == torch.float64 else torch.float32
    a = torch.exp(log_a.to(work))
    be = beta.to(work)
    om = omega.to(work)
    qf, kf, vf = q.to(work), k.to(work), v.to(work)
    state = s0.to(work)

    batch, time, heads, per_head = vf.shape
    outs = []
    for t in range(time):
        s_prime = a[:, t][..., None, None] * rotate_2d(state, om[:, t].unsqueeze(-2))
        kt = kf[:, t]                                                    # [B, H, dk]
        proj = (s_prime * kt.unsqueeze(-2)).sum(dim=-1)                  # [B, H, P]
        delta_v = be[:, t].unsqueeze(-1) * (vf[:, t] - proj)             # [B, H, P]
        state = s_prime + delta_v.unsqueeze(-1) * kt.unsqueeze(-2)
        ut = (state * qf[:, t].unsqueeze(-2)).sum(dim=-1)                # [B, H, P]
        outs.append(ut.reshape(batch, heads * per_head))
    return torch.stack(outs, dim=1), state


def _check_delta_inputs(
    log_a: torch.Tensor,
    beta: torch.Tensor,
    omega: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    s0: torch.Tensor,
) -> None:
    if log_a.ndim != 3 or beta.shape != log_a.shape:
        raise ValueError(
            f"expected log_a and beta with matching [B,T,H], got "
            f"{tuple(log_a.shape)} and {tuple(beta.shape)}"
        )
    batch, time, heads = log_a.shape
    if q.ndim != 4 or k.shape != q.shape or q.shape[:3] != (batch, time, heads):
        raise ValueError(
            f"expected q and k [B,T,H,d_state] matching (B,T,H)={(batch, time, heads)}, "
            f"got {tuple(q.shape)} and {tuple(k.shape)}"
        )
    dk = q.shape[-1]
    if dk < 2 or dk % 2:
        raise ValueError(f"d_state ({dk}) must be even and >= 2")
    if omega.shape != (batch, time, heads, dk // 2):
        raise ValueError(
            f"omega {tuple(omega.shape)} must match {(batch, time, heads, dk // 2)}"
        )
    if v.ndim != 4 or v.shape[:3] != (batch, time, heads):
        raise ValueError(f"v {tuple(v.shape)} must match [B,T,H,P]")
    per_head = v.shape[-1]
    if s0.shape != (batch, heads, per_head, dk):
        raise ValueError(
            f"s0 {tuple(s0.shape)} must match [B,H,P,d_state]={(batch, heads, per_head, dk)}"
        )
