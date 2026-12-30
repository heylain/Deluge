### Task 3: 2D oscillator rotation, `sequential_oscillator_scan`, and `head_oscillator_scan`

**Files:**
- Create: `deluge/kernels/reference/oscillator_scan.py`
- Create: `deluge/kernels/oscillator_scan.py`
- Create: `tests/test_oscillator_scan.py`

**Interfaces:**
- Produces:
  - `rotate_2d(x: torch.Tensor, angle: torch.Tensor) -> torch.Tensor` in `deluge/kernels/reference/oscillator_scan.py`: splits `x`'s trailing dimension (`2 * M`) into adjacent pairs `(x0, x1)` and applies `(x0 cos φ − x1 sin φ, x0 sin φ + x1 cos φ)`, broadcasting `angle` (`[..., M]`) cleanly against `x.reshape(*x.shape[:-1], M, 2)`.
  - `sequential_oscillator_scan(log_a: torch.Tensor, omega: torch.Tensor, bv: torch.Tensor, h0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]` in `deluge/kernels/reference/oscillator_scan.py`: `log_a [B, T, H]`, `omega [B, T, H, P//2]`, `bv [B, T, H*P]`, `h0 [B, H*P]` -> `(states [B, T, H*P], h_last [B, H*P])`, `fp32`.
  - `head_oscillator_scan(log_a: torch.Tensor, omega: torch.Tensor, bv: torch.Tensor, h0: torch.Tensor, chunk: int) -> tuple[torch.Tensor, torch.Tensor]` in `deluge/kernels/oscillator_scan.py`: chunk-local co-rotating `fp32` scan matching `sequential_oscillator_scan` forwards and backwards.

- [ ] **Step 1: Write the failing tests in `tests/test_oscillator_scan.py`**

Create `tests/test_oscillator_scan.py`:
```python
"""Chunked 2D damped-oscillator scan parity against its sequential twin (M2 stage 2 §5.2)."""

import math

import pytest
import torch

from deluge.kernels.oscillator_scan import head_oscillator_scan
from deluge.kernels.reference.oscillator_scan import rotate_2d, sequential_oscillator_scan

LOG_A_MIN, LOG_A_MAX = -0.10536, -0.0001
HEADS, PER_HEAD = 3, 6


def make(batch=2, time=100, seed=0, log_a_min=LOG_A_MIN, log_a_max=LOG_A_MAX,
         omega_scale=math.pi, requires_grad=False, dtype=torch.float32):
    gen = torch.Generator().manual_seed(seed)
    span = log_a_max - log_a_min
    log_a = log_a_min + span * torch.rand(batch, time, HEADS, generator=gen, dtype=dtype)
    omega = omega_scale * (2.0 * torch.rand(batch, time, HEADS, PER_HEAD // 2,
                                            generator=gen, dtype=dtype) - 1.0)
    bv = torch.randn(batch, time, HEADS * PER_HEAD, generator=gen, dtype=dtype)
    h0 = torch.randn(batch, HEADS * PER_HEAD, generator=gen, dtype=dtype)
    if requires_grad:
        for t in (log_a, omega, bv, h0):
            t.requires_grad_(True)
    return log_a, omega, bv, h0


def test_rotate_2d_is_orthogonal_abelian_and_flips_at_pi():
    x = torch.randn(2, 4, 8)
    a1 = torch.randn(2, 4, 4)
    a2 = torch.randn(2, 4, 4)
    torch.testing.assert_close(rotate_2d(rotate_2d(x, a1), -a1), x, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(rotate_2d(rotate_2d(x, a1), a2), rotate_2d(x, a1 + a2),
                               rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(rotate_2d(x, torch.full((2, 4, 4), math.pi)), -x,
                               rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("chunk", [1, 16, 64])
@pytest.mark.parametrize("time", [1, 63, 64, 100, 129])
def test_matches_sequential_oscillator_scan(chunk, time):
    log_a, omega, bv, h0 = make(time=time)
    expected, expected_last = sequential_oscillator_scan(log_a, omega, bv, h0)
    got, got_last = head_oscillator_scan(log_a, omega, bv, h0, chunk)
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(got_last, expected_last, rtol=1e-5, atol=1e-5)
    assert torch.equal(got[:, -1], got_last)


@pytest.mark.parametrize("chunk", [16, 64])
def test_gradients_match_sequential_oscillator_scan(chunk):
    def grads(fn, **kwargs):
        log_a, omega, bv, h0 = make(time=100, requires_grad=True)
        states, last = fn(log_a, omega, bv, h0, **kwargs)
        weights = torch.linspace(0.5, 2.0, states.shape[1])[None, :, None]
        ((states * weights).sum() + 1.7 * last.sum()).backward()
        return log_a.grad, omega.grad, bv.grad, h0.grad

    for exp_g, got_g in zip(grads(sequential_oscillator_scan),
                            grads(head_oscillator_scan, chunk=chunk)):
        assert torch.isfinite(got_g).all()
        torch.testing.assert_close(got_g, exp_g, rtol=1e-4, atol=1e-4)


def test_fast_decay_and_nyquist_rotation_stay_finite_forwards_and_backwards():
    # log_a = -5 across a 64-token chunk would overflow above-diagonal exp(315)
    # unless masked to -inf before exp.
    def run(fn, **kwargs):
        log_a, omega, bv, h0 = make(time=130, log_a_min=-5.0, log_a_max=-5.0,
                                    omega_scale=math.pi, requires_grad=True)
        states, last = fn(log_a, omega, bv, h0, **kwargs)
        (states.sum() + last.sum()).backward()
        return states.detach(), log_a.grad, omega.grad, bv.grad, h0.grad

    for exp_t, got_t in zip(run(sequential_oscillator_scan),
                            run(head_oscillator_scan, chunk=64)):
        assert torch.isfinite(got_t).all()
        torch.testing.assert_close(got_t, exp_t, rtol=1e-4, atol=1e-4)


def test_runs_in_fp32_under_autocast():
    log_a, omega, bv, h0 = make(time=70)
    expected, _ = head_oscillator_scan(log_a, omega, bv, h0, 32)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        got, _ = head_oscillator_scan(log_a.bfloat16(), omega.bfloat16(),
                                      bv.bfloat16(), h0.bfloat16(), 32)
    assert got.dtype == torch.float32
    # Inputs were quantised to bf16, so compare against fp32 run on those bf16-cast inputs.
    ref_bf16, _ = head_oscillator_scan(log_a.bfloat16().float(), omega.bfloat16().float(),
                                       bv.bfloat16().float(), h0.bfloat16().float(), 32)
    torch.testing.assert_close(got, ref_bf16)


def test_rejects_bad_shapes_or_chunk():
    log_a, omega, bv, h0 = make(time=16)
    with pytest.raises(ValueError, match="even"):
        head_oscillator_scan(log_a, omega[..., :1], bv[..., :HEADS * 3], h0[..., :HEADS * 3], 8)
    with pytest.raises(ValueError, match="omega"):
        head_oscillator_scan(log_a, omega[..., :1], bv, h0, 8)
    with pytest.raises(ValueError, match="chunk"):
        head_oscillator_scan(log_a, omega, bv, h0, 0)
```

- [ ] **Step 2: Run pytest to verify failure**

Run: `.venv/bin/python -m pytest -q tests/test_oscillator_scan.py`
Expected: FAIL with `ModuleNotFoundError: No module named 'deluge.kernels.oscillator_scan'`.

- [ ] **Step 3: Implement `deluge/kernels/reference/oscillator_scan.py` and `deluge/kernels/oscillator_scan.py`**

Create `deluge/kernels/reference/oscillator_scan.py`:
```python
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
```

Create `deluge/kernels/oscillator_scan.py`:
```python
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
git add deluge/kernels/reference/oscillator_scan.py deluge/kernels/oscillator_scan.py tests/test_oscillator_scan.py
git commit -m "m2: 2D damped-oscillator reference and chunked co-rotating scan"
```

---

