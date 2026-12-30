"""Head-batched chunked 2D damped-oscillator scan in real fp32 (M2 stage 2 §5.2).

    h_{t,h} = exp(log_a_{t,h}) * rot(h_{t-1,h}, omega_{t,h}) + bv_{t,h}

kernels/head_scan.py's SSD-style chunked scan, plus rotations. A 2x2 rotation
commutes with a scalar head decay, so inside a chunk with chunk-local
cumulative phase Phi_t = omega_0 + ... + omega_t,

    h_t = exp(L_t) rot(h_start, Phi_t) + rot(sum_{s<=t} exp(L_t - L_s) rot(bv_s, -Phi_s), Phi_t)

and in the co-rotating frame (rot by -Phi) the intra-chunk work is again one
real [C, C] decay matrix per head applied to all P channels by one batched
matmul (design R9):

  1. intra-chunk, every chunk at once: pre-rotate x~ = rot(bv, -Phi), take
     within = rot(decay @ x~, +Phi) with decay[t, s] = exp(L_t - L_s), s <= t
  2. inter-chunk: a loop over the N chunks carries
     state = exp(L_end) rot(state, Phi_end) + within_end
  3. combine: states = within + exp(L_t) rot(h_start, Phi_t)

Phi restarts at 0 in every chunk, so the angles fed to sin/cos stay within
C * max|omega| and no phase drifts across a 4096-token sequence, with no complex
tensors and no phase field in MixerState. Same numerics as head_scan.py: fp32
with autocast off, decay formed as a difference of logs. tests/test_oscillator_scan.py
holds it to sequential_oscillator_scan forwards and backwards.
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
    """The oscillator recurrence, parallel within chunks.

    log_a: [B, T, H], <= 0. omega: [B, T, H, P/2], one angle per channel pair.
    bv: [B, T, H*P], head-major. h0: [B, H*P]. Returns (states [B, T, H*P],
    h after the last t [B, H*P]), both fp32.

    log_a <= 0 is the caller's invariant (log_a = -Delta * softplus(...)) and
    is not checked here: the check is a GPU sync per layer per step.
    """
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
            # log a = 0, omega = 0 and bv = 0 leave the state where it is, so
            # padding the ragged final chunk cannot move any real position.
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
        # -inf before the exp, never a mask after it: above the diagonal the
        # exponent is positive and overflows.
        decay = torch.exp(exponent.masked_fill(~causal, float("-inf")))
        within = rotate_2d(decay @ x_rot, phi)                                         # [B,H,N,C,P]

        # Slice the chunk ends before the loop: indexing inside allocates a
        # full-size zero gradient for each select, making the loop's backward O(N·|within|).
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
