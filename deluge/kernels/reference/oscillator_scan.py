"""Reference 2D damped-oscillator scan (M2 stage 2 design §5.1–§5.2).

    h_{t,h} = exp(log_a_{t,h}) * rot(h_{t-1,h}, omega_{t,h}) + bv_{t,h}

One scalar decay per head, and one rotation angle per adjacent channel pair
(2m, 2m + 1) of that head. bv and h are laid out head-major like
kernels/head_scan.py: head j owns channels j*P .. (j+1)*P - 1, so pair m of
head j is channels j*P + 2m and j*P + 2m + 1.

sequential_oscillator_scan is the loop over time that kernels/oscillator_scan.py
is held to forwards and backwards, and rotate_2d is the one rotation both scans
(and the DeltaRule scans of §5.3) share. Like kernels/reference/scan.py it is
deliberately plain: fp32, or float64 when handed float64, so a test can measure
the fp32 scans against a float64 ground truth.
"""

import torch

__all__ = ["rotate_2d", "sequential_oscillator_scan"]


def rotate_2d(x: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """rot(x, angle): a 2x2 rotation of each adjacent pair along x's last dim.

    x: [..., 2M]. angle: [..., M], broadcast against x's pairs
    [..., M, 2] (a [B, H, 1, M] angle rotates every row of a [B, H, P, 2M]
    matrix state). Pair m becomes
    (x_2m cos a_m - x_2m+1 sin a_m, x_2m sin a_m + x_2m+1 cos a_m).
    Returns x's shape.
    """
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
    """The recurrence, one token at a time.

    log_a: [B, T, H], <= 0. omega: [B, T, H, P/2]. bv: [B, T, H*P].
    h0: [B, H*P]. Returns (h for every t [B, T, H*P], h after the last t
    [B, H*P]), in fp32 -- or float64 when log_a is float64.
    """
    _check_oscillator_inputs(log_a, omega, bv, h0)
    work = torch.float64 if log_a.dtype == torch.float64 else torch.float32
    batch, time, heads = log_a.shape
    per_head = bv.shape[-1] // heads
    a = torch.exp(log_a.to(work))
    om = omega.to(work)
    u = bv.to(work).reshape(batch, time, heads, per_head)
    h = h0.to(work).reshape(batch, heads, per_head)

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
