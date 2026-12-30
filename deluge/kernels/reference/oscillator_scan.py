"""Reference 2D damped-oscillator scan (M2 stage 2 design §5.1–§5.2).

    h_{t,h} = exp(log_a_{t,h}) * rot(h_{t-1,h}, omega_{t,h}) + bv_{t,h}

Pure PyTorch token-by-token ground truth in fp32.
"""

import torch

__all__ = ["rotate_2d", "sequential_oscillator_scan"]


def rotate_2d(x: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Apply 2x2 planar rotation R(angle) to adjacent pairs along x's last dim."""
    if x.shape[-1] % 2:
        raise ValueError(f"rotate_2d needs an even trailing dim, got {tuple(x.shape)}")
    pairs = x.reshape(*x.shape[:-1], x.shape[-1] // 2, 2)
    c, s = torch.cos(angle), torch.sin(angle)
    x0, x1 = pairs[..., 0], pairs[..., 1]
    y0 = x0 * c - x1 * s
    y1 = x0 * s + x1 * c
    return torch.stack((y0, y1), dim=-1).reshape_as(x)


def sequential_oscillator_scan(
    log_a: torch.Tensor,
    omega: torch.Tensor,
    bv: torch.Tensor,
    h0: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Token-by-token 2D damped-oscillator recurrence in fp32."""
    _check_oscillator_inputs(log_a, omega, bv, h0)
    batch, time, heads = log_a.shape
    per_head = bv.shape[-1] // heads
    a = torch.exp(log_a.float())
    om = omega.float()
    u = bv.float().reshape(batch, time, heads, per_head)
    h = h0.float().reshape(batch, heads, per_head)

    states = []
    for t in range(time):
        h = a[:, t].unsqueeze(-1) * rotate_2d(h, om[:, t]) + u[:, t]
        states.append(h.reshape(batch, heads * per_head))
    out = torch.stack(states, dim=1)
    return out, out[:, -1]


def _check_oscillator_inputs(
    log_a: torch.Tensor, omega: torch.Tensor, bv: torch.Tensor, h0: torch.Tensor
) -> None:
    if log_a.ndim != 3 or bv.ndim != 3 or omega.ndim != 4:
        raise ValueError(
            f"expected log_a [B,T,H], omega [B,T,H,P/2], bv [B,T,H*P]; got "
            f"{tuple(log_a.shape)}, {tuple(omega.shape)}, {tuple(bv.shape)}"
        )
    batch, time, heads = log_a.shape
    width = bv.shape[-1]
    if bv.shape[:2] != (batch, time):
        raise ValueError(f"log_a {tuple(log_a.shape)} and bv {tuple(bv.shape)} disagree on (B,T)")
    if width % heads:
        raise ValueError(f"bv width ({width}) must be divisible by heads ({heads})")
    per_head = width // heads
    if per_head < 2 or per_head % 2:
        raise ValueError(f"channels per head ({per_head}) must be even and >= 2")
    if omega.shape != (batch, time, heads, per_head // 2):
        raise ValueError(
            f"omega {tuple(omega.shape)} must match (B, T, H, P/2) = "
            f"{(batch, time, heads, per_head // 2)}"
        )
    if h0.shape != (batch, width):
        raise ValueError(f"h0 {tuple(h0.shape)} must be {(batch, width)}")
