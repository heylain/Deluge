### Task 4: `Δ`-DeltaRule reference `sequential_delta_scan` and chunked WY `head_delta_scan`

**Files:**
- Create: `deluge/kernels/reference/delta_scan.py`
- Create: `deluge/kernels/delta_scan.py`
- Create: `tests/test_delta_scan.py`

**Interfaces:**
- Consumes: `rotate_2d` from `deluge/kernels/reference/oscillator_scan.py`.
- Produces:
  - `sequential_delta_scan(log_a, beta, omega, q, k, v, s0) -> tuple[torch.Tensor, torch.Tensor]` in `deluge/kernels/reference/delta_scan.py`: `log_a [B,T,H]`, `beta [B,T,H]`, `omega [B,T,H,d_k//2]`, `q [B,T,H,d_k]`, `k [B,T,H,d_k]`, `v [B,T,H,P]`, `s0 [B,H,P,d_k]` -> `(outs [B,T,H*P], s_last [B,H,P,d_k])`, `fp32`.
  - `head_delta_scan(log_a, beta, omega, q, k, v, s0, chunk) -> tuple[torch.Tensor, torch.Tensor]` in `deluge/kernels/delta_scan.py`: co-rotating chunk frame + decayed WY `torch.linalg.solve_triangular(..., upper=False, unitriangular=True)` scan in `fp32`.

- [ ] **Step 1: Write the failing tests in `tests/test_delta_scan.py`**

Create `tests/test_delta_scan.py`:
```python
"""Chunked WY DeltaRule scan parity against its sequential lab-frame twin (M2 stage 2 §5.3)."""

import math

import pytest
import torch
import torch.nn.functional as F

from deluge.kernels.delta_scan import head_delta_scan
from deluge.kernels.reference.delta_scan import sequential_delta_scan

HEADS, PER_HEAD, D_STATE = 3, 8, 6


def make(batch=2, time=100, seed=0, log_a_min=-0.10536, log_a_max=-0.0001,
         omega_scale=math.pi, requires_grad=False):
    gen = torch.Generator().manual_seed(seed)
    log_a = log_a_min + (log_a_max - log_a_min) * torch.rand(batch, time, HEADS, generator=gen)
    beta = torch.sigmoid(torch.randn(batch, time, HEADS, generator=gen))
    omega = omega_scale * (2.0 * torch.rand(batch, time, HEADS, D_STATE // 2, generator=gen) - 1.0)
    q = F.normalize(torch.randn(batch, time, HEADS, D_STATE, generator=gen), p=2, dim=-1, eps=1e-6)
    k = F.normalize(torch.randn(batch, time, HEADS, D_STATE, generator=gen), p=2, dim=-1, eps=1e-6)
    v = torch.randn(batch, time, HEADS, PER_HEAD, generator=gen)
    s0 = torch.randn(batch, HEADS, PER_HEAD, D_STATE, generator=gen) * 0.2
    if requires_grad:
        for t in (log_a, beta, omega, q, k, v, s0):
            t.requires_grad_(True)
    return log_a, beta, omega, q, k, v, s0


@pytest.mark.parametrize("chunk", [1, 16, 64])
@pytest.mark.parametrize("time", [1, 63, 64, 100, 137])
def test_matches_sequential_delta_scan(chunk, time):
    args = make(time=time)
    expected, expected_s = sequential_delta_scan(*args)
    got, got_s = head_delta_scan(*args, chunk=chunk)
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(got_s, expected_s, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("chunk", [16, 64])
def test_gradients_match_sequential_delta_scan(chunk):
    def grads(fn, **kwargs):
        args = make(time=90, requires_grad=True)
        outs, s_last = fn(*args, **kwargs)
        w = torch.linspace(0.5, 1.5, outs.shape[1])[None, :, None]
        ((outs * w).sum() + 0.7 * s_last.sum()).backward()
        return tuple(t.grad for t in args)

    for exp_g, got_g in zip(grads(sequential_delta_scan), grads(head_delta_scan, chunk=chunk)):
        assert torch.isfinite(got_g).all()
        torch.testing.assert_close(got_g, exp_g, rtol=1e-4, atol=1e-4)


def test_fast_decay_and_repeated_collinear_keys_stay_accurate_and_finite():
    # Two stress regimes in one suite:
    # 1) log_a = -5 across chunk 64 (above-diagonal exp overflow guard)
    # 2) 128 identical keys at beta = 0.99, a = 0.9999, omega = 0 (WY conditioning guard)
    for fast in (True, False):
        if fast:
            args = make(time=130, log_a_min=-5.0, log_a_max=-5.0, requires_grad=True)
        else:
            b, t = 2, 128
            log_a = torch.full((b, t, HEADS), math.log(0.9999), requires_grad=True)
            beta = torch.full((b, t, HEADS), 0.99, requires_grad=True)
            omega = torch.zeros(b, t, HEADS, D_STATE // 2, requires_grad=True)
            k0 = F.normalize(torch.ones(b, 1, HEADS, D_STATE), p=2, dim=-1)
            k = k0.expand(b, t, HEADS, D_STATE).clone().requires_grad_(True)
            q = k0.expand(b, t, HEADS, D_STATE).clone().requires_grad_(True)
            v = torch.randn(b, t, HEADS, PER_HEAD, generator=torch.Generator().manual_seed(3),
                            requires_grad=True)
            s0 = torch.zeros(b, HEADS, PER_HEAD, D_STATE, requires_grad=True)
            args = (log_a, beta, omega, q, k, v, s0)

        ref_args = tuple(x.detach().double().requires_grad_(True) for x in args)
        ref_out, ref_s = sequential_delta_scan(*ref_args)
        (ref_out.sum() + ref_s.sum()).backward()

        got_out, got_s = head_delta_scan(*args, chunk=64)
        (got_out.sum() + got_s.sum()).backward()

        assert torch.isfinite(got_out).all() and torch.isfinite(got_s).all()
        torch.testing.assert_close(got_out, ref_out.float(), rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(got_s, ref_s.float(), rtol=1e-4, atol=1e-5)
        for t_arg, r_arg in zip(args, ref_args):
            assert torch.isfinite(t_arg.grad).all()
            torch.testing.assert_close(t_arg.grad, r_arg.grad.float(), rtol=2e-3, atol=1e-4)


def test_runs_in_fp32_under_autocast_and_validates_shapes():
    args = make(time=50)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        got, got_s = head_delta_scan(*(x.bfloat16() for x in args), chunk=16)
    assert got.dtype == torch.float32 and got_s.dtype == torch.float32
    with pytest.raises(ValueError, match="chunk"):
        head_delta_scan(*args, chunk=0)
    with pytest.raises(ValueError, match="s0"):
        head_delta_scan(*args[:-1], args[-1][..., :2], chunk=16)
```

- [ ] **Step 2: Run pytest to verify failure**

Run: `.venv/bin/python -m pytest -q tests/test_delta_scan.py`
Expected: FAIL with `ModuleNotFoundError: No module named 'deluge.kernels.delta_scan'`.

- [ ] **Step 3: Implement `deluge/kernels/reference/delta_scan.py` and `deluge/kernels/delta_scan.py`**

Create `deluge/kernels/reference/delta_scan.py`:
```python
"""Reference continuous-time DeltaRule matrix-state scan (M2 stage 2 §5.3).

Lab-frame token-by-token transition per head h:
    S'_{t,h} = exp(log_a_{t,h}) * rot(S_{t-1,h}, +omega_{t,h})
    S_{t,h}  = S'_{t,h} + beta_{t,h} * (v_{t,h} - S'_{t,h} @ k_{t,h}) @ k_{t,h}^T
    u_{t,h}  = S_{t,h} @ q_{t,h}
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
    """Token-by-token lab-frame DeltaRule scan in fp32 (preserves float64 in tests)."""
    _check_delta_inputs(log_a, beta, omega, q, k, v, s0)
    work_dtype = torch.float64 if log_a.dtype == torch.float64 else torch.float32
    a = torch.exp(log_a.to(work_dtype))
    be = beta.to(work_dtype)
    om = omega.to(work_dtype)
    qf, kf, vf = q.to(work_dtype), k.to(work_dtype), v.to(work_dtype)
    state = s0.to(work_dtype)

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
```

Create `deluge/kernels/delta_scan.py`:
```python
"""Chunked decayed-WY DeltaRule scan in co-rotating real fp32 (M2 stage 2 §5.3)."""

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
    """Chunk-parallel continuous-time DeltaRule scan in fp32."""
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

        phi = torch.cumsum(om, dim=3)
        kt = rotate_2d(kf, -phi)
        qt = rotate_2d(qf, -phi)

        cumulative = torch.cumsum(la, dim=-1)                                     # [B,H,N,C]
        diff = cumulative.unsqueeze(-1) - cumulative.unsqueeze(-2)                # [B,H,N,C,C]
        strict_tril = torch.tril(torch.ones(chunk, chunk, dtype=torch.bool, device=la.device),
                                 diagonal=-1)
        causal = torch.tril(torch.ones(chunk, chunk, dtype=torch.bool, device=la.device))
        d_strict = torch.exp(diff.masked_fill(~strict_tril, float("-inf")))
        d_causal = torch.exp(diff.masked_fill(~causal, float("-inf")))

        kk = kt @ kt.transpose(-1, -2)                                            # [B,H,N,C,C]
        gamma = be.unsqueeze(-1) * d_strict * kk
        eye = torch.eye(chunk, dtype=torch.float32, device=la.device)
        exp_l = torch.exp(cumulative)                                             # [B,H,N,C]
        rhs = torch.cat((be.unsqueeze(-1) * vf, (be * exp_l).unsqueeze(-1) * kt), dim=-1)
        sol = torch.linalg.solve_triangular(eye + gamma, rhs, upper=False, unitriangular=True)
        u_wy, w_wy = sol.split((per_head, dk), dim=-1)

        end_decay = torch.exp(cumulative[..., -1:] - cumulative)                  # [B,H,N,C] <= 1
        k_bar = end_decay.unsqueeze(-1) * kt                                      # [B,H,N,C,dk]
        b_chunk = (u_wy.transpose(-1, -2) @ k_bar).unbind(2)                      # N x [B,H,P,dk]
        a_chunk = (w_wy.transpose(-1, -2) @ k_bar).unbind(2)                      # N x [B,H,dk,dk]
        carry = exp_l[..., -1].unbind(-1)                                         # N x [B,H]
        phi_ends = phi[:, :, :, -1].unbind(2)                                     # N x [B,H,M]

        starts = []
        for j in range(n):
            starts.append(state)
            s_tilde_end = carry[j][..., None, None] * state - state @ a_chunk[j] + b_chunk[j]
            state = rotate_2d(s_tilde_end, phi_ends[j].unsqueeze(-2))
        s_starts = torch.stack(starts, dim=2)                                     # [B,H,N,P,dk]
        s_starts_t = s_starts.transpose(-1, -2)                                   # [B,H,N,dk,P]

        z = u_wy - w_wy @ s_starts_t                                              # [B,H,N,C,P]
        m_qk = d_causal * (qt @ kt.transpose(-1, -2))                             # [B,H,N,C,C]
        y = (exp_l.unsqueeze(-1) * qt) @ s_starts_t + m_qk @ z                    # [B,H,N,C,P]
        outs = y.permute(0, 2, 3, 1, 4).reshape(batch, n * chunk, heads * per_head)[:, :time]
    return outs, state
```

- [ ] **Step 4: Run both test suites**

Run:
```bash
.venv/bin/python -m pytest -q
.venv-cuda/bin/python -m pytest -q
```
Expected: PASS on both suites.

- [ ] **Step 5: Commit**

```bash
git add deluge/kernels/reference/delta_scan.py deluge/kernels/delta_scan.py tests/test_delta_scan.py
git commit -m "m2: DeltaRule reference loop and chunked decayed-WY scan"
```

---

