"""Chunked decayed-WY DeltaRule scan in co-rotating real fp32 (M2 stage 2 §5.3).

The recurrence of kernels/reference/delta_scan.py, per head, S [P, d_k]:

    S_t = a_t rot(S_{t-1}, omega_t) (I - beta_t k_t k_t^T) + beta_t v_t k_t^T,   u_t = S_t q_t

Co-rotating frame (design R9). Inside a chunk, with chunk-local phase
Phi_t = omega_0 + ... + omega_t, write S_t = rot(S~_t, Phi_t) along d_k and
rotate keys and queries the other way, k~_t = rot(k_t, -Phi_t), q~_t likewise.
Rotations are orthogonal and commute with the scalar decay, so

    S~_t = a_t S~_{t-1} (I - beta_t k~_t k~_t^T) + beta_t v_t k~_t^T,   u_t = S~_t q~_t

-- a plain decayed DeltaRule with no rotation left in it, and S~ = S at the
chunk start because Phi restarts there.

Decayed WY form. With L_t the within-chunk cumulative log decay, unrolling gives
S~_t = exp(L_t) S_0 + sum_{i<=t} exp(L_t - L_i) e_i k~_i^T for the per-token
write errors e_t = beta_t (v_t - a_t S~_{t-1} k~_t). Substituting S~_{t-1} into
e_t makes the errors of a chunk one unit lower-triangular system,

    (I + Gamma) E = beta V - (beta exp(L)) K~ S_0^T,   Gamma[t, i] = beta_t exp(L_t - L_i) k~_t . k~_i  (i < t)

so E = U - W S_0^T with (I + Gamma) [U | W] = [beta V | beta exp(L) K~], solved for
every chunk at once by one batched solve_triangular (design R10). U and W do not
depend on S_0, so only a loop over chunk-end states remains:

  1. every chunk at once: U, W; K-bar = exp(L_end - L) K~; the chunk's drive
     B = U^T K-bar [P, d_k] and transition A = W^T K-bar [d_k, d_k]
  2. inter-chunk: a loop over the N chunks,
     S = rot(exp(L_end) S - S A + B, Phi_end), back to the lab frame
  3. readout, every chunk at once: Z = U - W S_start^T and
     Y = (exp(L) Q~) S_start^T + (D_causal * Q~ K~^T) Z

Every exponent is L_t - L_s with s <= t, or L_t itself, so every exp is <= 1.
Same numerics as head_scan.py: fp32 with autocast off (the solve, too, under
fp16 autocast), decay formed as a difference of logs, masked to -inf before the
exp. tests/test_delta_scan.py holds it to sequential_delta_scan forwards and
backwards, and to a float64 run on adversarial repeated keys.
"""

import torch
import torch.nn.functional as F

from .reference.delta_scan import _check_delta_inputs
from .reference.oscillator_scan import rotate_2d

__all__ = ["head_delta_scan"]


def head_delta_scan(
    log_a: torch.Tensor,
    beta: torch.Tensor,
    omega: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    s0: torch.Tensor,
    chunk: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The DeltaRule recurrence, parallel within chunks.

    log_a, beta: [B, T, H]. omega: [B, T, H, d_k/2]. q, k: [B, T, H, d_k].
    v: [B, T, H, P]. s0: [B, H, P, d_k]. Returns (u for every t, head-major
    [B, T, H*P], S after the last t [B, H, P, d_k]), both fp32.

    log_a <= 0 and beta in [0, 1] are the caller's invariants (a softplus and a
    sigmoid) and are not checked here: the check is a GPU sync per layer per step.
    """
    _check_delta_inputs(log_a, beta, omega, q, k, v, s0)
    if chunk < 1:
        raise ValueError(f"chunk must be at least 1, got {chunk}")
    batch, time, heads, dk = q.shape
    per_head = v.shape[-1]
    n_pairs = dk // 2

    with torch.autocast(device_type=log_a.device.type, enabled=False):
        la, be, om = log_a.float(), beta.float(), omega.float()
        qf, kf, vf, state = q.float(), k.float(), v.float(), s0.float()
        pad = (-time) % chunk
        if pad:
            # beta = 0, log a = 0 and omega = 0 leave S where it is (and k = q = v
            # = 0 besides), so the final state is the state after the last real token.
            la = F.pad(la, (0, 0, 0, pad))
            be = F.pad(be, (0, 0, 0, pad))
            om = F.pad(om, (0, 0, 0, 0, 0, pad))
            qf = F.pad(qf, (0, 0, 0, 0, 0, pad))
            kf = F.pad(kf, (0, 0, 0, 0, 0, pad))
            vf = F.pad(vf, (0, 0, 0, 0, 0, pad))
        n = (time + pad) // chunk

        la = la.reshape(batch, n, chunk, heads).permute(0, 3, 1, 2)               # [B,H,N,C]
        be = be.reshape(batch, n, chunk, heads).permute(0, 3, 1, 2)               # [B,H,N,C]
        om = om.reshape(batch, n, chunk, heads, n_pairs).permute(0, 3, 1, 2, 4)   # [B,H,N,C,M]
        qf = qf.reshape(batch, n, chunk, heads, dk).permute(0, 3, 1, 2, 4)        # [B,H,N,C,dk]
        kf = kf.reshape(batch, n, chunk, heads, dk).permute(0, 3, 1, 2, 4)        # [B,H,N,C,dk]
        vf = vf.reshape(batch, n, chunk, heads, per_head).permute(0, 3, 1, 2, 4)  # [B,H,N,C,P]

        phi = torch.cumsum(om, dim=3)                                             # [B,H,N,C,M]
        kt = rotate_2d(kf, -phi)                                                  # K~
        qt = rotate_2d(qf, -phi)                                                  # Q~

        cumulative = torch.cumsum(la, dim=-1)                                     # L [B,H,N,C]
        diff = cumulative.unsqueeze(-1) - cumulative.unsqueeze(-2)                # [B,H,N,C,C]
        causal = torch.tril(torch.ones(chunk, chunk, dtype=torch.bool, device=la.device))
        # -inf before the exp, never a mask after it: above the diagonal the
        # exponent is positive and overflows.
        d_causal = torch.exp(diff.masked_fill(~causal, float("-inf")))           # s <= t
        d_strict = d_causal.tril(-1)                                              # s < t

        gamma = be.unsqueeze(-1) * d_strict * (kt @ kt.transpose(-1, -2))         # [B,H,N,C,C]
        eye = torch.eye(chunk, dtype=torch.float32, device=la.device)
        exp_l = torch.exp(cumulative)                                             # [B,H,N,C]
        rhs = torch.cat((be.unsqueeze(-1) * vf, (be * exp_l).unsqueeze(-1) * kt), dim=-1)
        sol = torch.linalg.solve_triangular(eye + gamma, rhs, upper=False, unitriangular=True)
        u_wy, w_wy = sol.split((per_head, dk), dim=-1)                            # U, W

        end_decay = torch.exp(cumulative[..., -1:] - cumulative)                  # [B,H,N,C] <= 1
        k_bar = end_decay.unsqueeze(-1) * kt                                      # [B,H,N,C,dk]
        # Unbound before the loop, as in head_scan.py: indexing inside it would
        # allocate a full-size zero gradient per select in the backward.
        b_chunk = (u_wy.transpose(-1, -2) @ k_bar).unbind(2)                      # N x [B,H,P,dk]
        a_chunk = (w_wy.transpose(-1, -2) @ k_bar).unbind(2)                      # N x [B,H,dk,dk]
        carry = exp_l[..., -1].unbind(-1)                                         # N x [B,H]
        phi_ends = phi[:, :, :, -1].unbind(2)                                     # N x [B,H,M]

        starts = []
        for j in range(n):
            starts.append(state)
            s_tilde_end = carry[j][..., None, None] * state - state @ a_chunk[j] + b_chunk[j]
            state = rotate_2d(s_tilde_end, phi_ends[j].unsqueeze(-2))
        s_starts_t = torch.stack(starts, dim=2).transpose(-1, -2)                 # [B,H,N,dk,P]

        z = u_wy - w_wy @ s_starts_t                                              # E [B,H,N,C,P]
        m_qk = d_causal * (qt @ kt.transpose(-1, -2))                             # [B,H,N,C,C]
        y = (exp_l.unsqueeze(-1) * qt) @ s_starts_t + m_qk @ z                    # [B,H,N,C,P]
        outs = y.permute(0, 2, 3, 1, 4).reshape(batch, n * chunk, heads * per_head)[:, :time]
    return outs, state
