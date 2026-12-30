"""Head-batched chunked 2D damped-oscillator scan in real fp32 (M2 stage 2 §5.2).

Because 2x2 rotations commute with scalar per-head decay a_t = exp(log_a_t),
transforming each chunk into its chunk-local co-rotating frame (cumulative
phase Phi_t resetting to 0 at every chunk boundary) reduces the intra-chunk
work to one real batched [C, C] @ [C, P] matmul per head, with zero complex
tensors and zero cumulative phase drift across long sequences.
"""

import torch
import torch.nn.functional as F

from .reference.oscillator_scan import _check_oscillator_inputs, rotate_2d

__all__ = ["head_oscillator_scan"]


def head_oscillator_scan(
    log_a: torch.Tensor,
    omega: torch.Tensor,
    bv: torch.Tensor,
    h0: torch.Tensor,
    chunk: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunk-parallel 2D damped-oscillator scan in fp32."""
    _check_oscillator_inputs(log_a, omega, bv, h0)
    if chunk < 1:
        raise ValueError(f"chunk must be at least 1, got {chunk}")
    batch, time, heads = log_a.shape
    width = bv.shape[-1]
    per_head = width // heads
    n_pairs = per_head // 2

    with torch.autocast(device_type=log_a.device.type, enabled=False):
        log_a, omega, bv, h = log_a.float(), omega.float(), bv.float(), h0.float()
        pad = (-time) % chunk
        if pad:
            log_a = F.pad(log_a, (0, 0, 0, pad))
            omega = F.pad(omega, (0, 0, 0, 0, 0, pad))
            bv = F.pad(bv, (0, 0, 0, pad))
        n = (time + pad) // chunk

        la = log_a.reshape(batch, n, chunk, heads).permute(0, 3, 1, 2)                 # [B,H,N,C]
        om = omega.reshape(batch, n, chunk, heads, n_pairs).permute(0, 3, 1, 2, 4)     # [B,H,N,C,M]
        x = bv.reshape(batch, n, chunk, heads, per_head).permute(0, 3, 1, 2, 4)        # [B,H,N,C,P]

        phi = torch.cumsum(om, dim=3)                                                  # [B,H,N,C,M]
        x_rot = rotate_2d(x, -phi)
        cumulative = torch.cumsum(la, dim=-1)                                          # [B,H,N,C]
        exponent = cumulative.unsqueeze(-1) - cumulative.unsqueeze(-2)                 # [B,H,N,C,C]
        causal = torch.tril(torch.ones(chunk, chunk, dtype=torch.bool, device=la.device))
        decay = torch.exp(exponent.masked_fill(~causal, float("-inf")))
        within = rotate_2d(decay @ x_rot, phi)                                         # [B,H,N,C,P]

        carry = torch.exp(cumulative[..., -1]).unbind(-1)                              # N x [B,H]
        phi_ends = phi[:, :, :, -1].unbind(2)                                          # N x [B,H,M]
        ends = within[:, :, :, -1].unbind(2)                                           # N x [B,H,P]
        state = h.reshape(batch, heads, per_head)
        starts = []
        for j in range(n):
            starts.append(state)
            state = carry[j].unsqueeze(-1) * rotate_2d(state, phi_ends[j]) + ends[j]
        start = torch.stack(starts, dim=2)                                             # [B,H,N,P]

        carried = torch.exp(cumulative).unsqueeze(-1) * rotate_2d(
            start.unsqueeze(3).expand(-1, -1, -1, chunk, -1), phi
        )
        states = within + carried
        states = states.permute(0, 2, 3, 1, 4).reshape(batch, n * chunk, width)[:, :time]
    return states, states[:, -1]
