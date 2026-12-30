### Task 2: `HeadRMSNorm` and continuous-time write / oscillator initialisers

**Files:**
- Modify: `deluge/model/norm.py`
- Modify: `deluge/model/init.py`
- Create: `tests/test_norm_and_init.py`

**Interfaces:**
- Produces:
  - `HeadRMSNorm(n_heads: int, head_dim: int, eps: float = 1e-6)` in `deluge/model/norm.py`: `self.weight` is 1-D `nn.Parameter(torch.ones(n_heads * head_dim))`; `forward(x: torch.Tensor) -> torch.Tensor` accepts `x` of shape `[..., n_heads * head_dim]`, normalises each head's `head_dim` slice in `fp32`, multiplies by `self.weight.float()`, and returns `x.dtype` of identical shape `[..., n_heads * head_dim]`. Raises `ValueError` if `x.shape[-1] != n_heads * head_dim`.
  - `write_bias(a_min: float, a_max: float, n_heads: int) -> torch.Tensor` in `deluge/model/init.py`: returns `float32` `[n_heads]` equal to `logit(sqrt(1 − a_0²))` computed in `float64` via `b0 = sqrt(-expm1(-2 * decay_rates(a_min, a_max, n_heads)))` and `log(b0) - log1p(-b0)`, so `sigmoid(write_bias(...))` matches `sqrt(1 − a_0²)` to `fp32` precision even at `a_0 = 0.999`.
  - `oscillator_frequencies(period_max: float, n_pairs: int) -> torch.Tensor` in `deluge/model/init.py`: returns `float32` `[n_pairs]` geometric grid from `π` down to `2π / period_max` (`[π]` when `n_pairs == 1`).

- [ ] **Step 1: Write the failing tests in `tests/test_norm_and_init.py`**

Create `tests/test_norm_and_init.py`:
```python
"""Head-grouped RMSNorm and v0.3 write/oscillator initialisers (M2 stage 2 §5.1)."""

import math

import pytest
import torch

from deluge.model.init import decay_rates, oscillator_frequencies, write_bias
from deluge.model.norm import HeadRMSNorm, RMSNorm


def test_head_rmsnorm_normalises_each_head_independently_and_preserves_shape():
    norm = HeadRMSNorm(n_heads=3, head_dim=4)
    assert norm.weight.shape == (12,) and norm.weight.ndim == 1
    with torch.no_grad():
        norm.weight.copy_(torch.arange(1, 13, dtype=torch.float32))
    # Head 0 has scale 100, head 1 scale 0.01, head 2 zero: slow/loud head 0
    # cannot drown head 1, and zero head 2 stays finite (0).
    x = torch.cat([
        100.0 * torch.ones(2, 5, 4),
        0.01 * torch.tensor([1.0, -1.0, 1.0, -1.0]).expand(2, 5, 4),
        torch.zeros(2, 5, 4),
    ], dim=-1)
    y = norm(x)
    assert y.shape == (2, 5, 12) and y.dtype == torch.float32
    head_norms = [RMSNorm(4) for _ in range(3)]
    for h, sub in enumerate(head_norms):
        with torch.no_grad():
            sub.weight.copy_(norm.weight[4 * h:4 * (h + 1)])
    expected = torch.cat([sub(x[..., 4 * h:4 * (h + 1)]) for h, sub in enumerate(head_norms)],
                         dim=-1)
    torch.testing.assert_close(y, expected, rtol=1e-6, atol=1e-6)


def test_head_rmsnorm_has_no_rank_collision_at_single_head_and_single_token():
    # Reviewer check: [B=2, T=1, H*P=8] with H=1 must stay [2, 1, 8].
    norm = HeadRMSNorm(n_heads=1, head_dim=8)
    x = torch.randn(2, 1, 8)
    y = norm(x)
    assert y.shape == (2, 1, 8)
    ref = RMSNorm(8)
    torch.testing.assert_close(y, ref(x))
    with pytest.raises(ValueError, match="last dimension"):
        norm(torch.randn(2, 1, 6))


def test_head_rmsnorm_reduces_in_fp32_under_half_precision():
    norm = HeadRMSNorm(n_heads=2, head_dim=4)
    x = torch.full((1, 2, 8), 300.0, dtype=torch.float16)  # 300^2 = 90000 overflows fp16
    y = norm(x)
    assert y.dtype == torch.float16 and torch.isfinite(y).all()
    torch.testing.assert_close(y.float(), torch.ones(1, 2, 8), rtol=1e-3, atol=1e-3)


def test_write_bias_reproduces_griffin_input_scale_at_step_zero():
    bias = write_bias(0.9, 0.999, 12)
    assert bias.dtype == torch.float32 and bias.shape == (12,)
    lam = decay_rates(0.9, 0.999, 12)
    expected = torch.sqrt(-torch.expm1(-2.0 * lam)).float()
    got = torch.sigmoid(bias)
    torch.testing.assert_close(got, expected, rtol=1e-6, atol=1e-7)


def test_oscillator_frequencies_span_nyquist_to_period_max():
    theta = oscillator_frequencies(4096.0, 16)
    assert theta.dtype == torch.float32 and theta.shape == (16,)
    assert theta[0].item() == pytest.approx(math.pi, rel=1e-6)
    assert theta[-1].item() == pytest.approx(2.0 * math.pi / 4096.0, rel=1e-6)
    # Strictly decreasing geometric ratios.
    ratios = theta[1:].double() / theta[:-1].double()
    torch.testing.assert_close(ratios, ratios[0].expand_as(ratios), rtol=1e-5, atol=1e-6)
    single = oscillator_frequencies(4096.0, 1)
    assert single.shape == (1,) and single[0].item() == pytest.approx(math.pi, rel=1e-6)
```

- [ ] **Step 2: Run pytest to verify failure**

Run: `.venv/bin/python -m pytest -q tests/test_norm_and_init.py`
Expected: FAIL with `ImportError`.

- [ ] **Step 3: Implement `HeadRMSNorm`, `write_bias`, and `oscillator_frequencies`**

Append to `deluge/model/norm.py`:
```python
class HeadRMSNorm(nn.Module):
    """Per-head RMSNorm over flattened [..., n_heads * head_dim] tensors.

    Keeps a 1-D weight [n_heads * head_dim] so trainer.py's ndim < 2 rule leaves
    it undecayed, and accepts only flattened [..., width] inputs so H = 1 cannot
    collide with T = 1.
    """

    def __init__(self, n_heads: int, head_dim: int, eps: float = 1e-6):
        super().__init__()
        if n_heads < 1 or head_dim < 1:
            raise ValueError(f"n_heads ({n_heads}) and head_dim ({head_dim}) must be >= 1")
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.width = n_heads * head_dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(self.width))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.width:
            raise ValueError(
                f"expected last dimension {self.width} ({self.n_heads} x {self.head_dim}), "
                f"got {tuple(x.shape)}"
            )
        dtype = x.dtype
        grouped = x.float().reshape(*x.shape[:-1], self.n_heads, self.head_dim)
        normed = grouped * torch.rsqrt(grouped.pow(2).mean(-1, keepdim=True) + self.eps)
        flat = normed.reshape_as(x)
        return (flat * self.weight.float()).to(dtype)

    def extra_repr(self) -> str:
        return f"n_heads={self.n_heads}, head_dim={self.head_dim}, eps={self.eps}"
```

Append to `deluge/model/init.py`:
```python
def write_bias(a_min: float, a_max: float, n_heads: int) -> torch.Tensor:
    """b_beta = logit(sqrt(1 - a_0^2)), so sigmoid(b_beta) starts at Griffin's
    per-head input scale while W_beta decouples selective writes during training."""
    lam = decay_rates(a_min, a_max, n_heads)
    b0 = torch.sqrt(-torch.expm1(-2.0 * lam))
    return (torch.log(b0) - torch.log1p(-b0)).float()


def oscillator_frequencies(period_max: float, n_pairs: int) -> torch.Tensor:
    """Geometric base frequencies [n_pairs] from pi (Nyquist) to 2*pi / period_max."""
    if n_pairs < 1:
        raise ValueError(f"n_pairs must be >= 1, got {n_pairs}")
    fast = math.pi
    slow = 2.0 * math.pi / period_max
    if n_pairs == 1:
        return torch.tensor([fast], dtype=torch.float32)
    steps = torch.arange(n_pairs, dtype=torch.float64) / (n_pairs - 1)
    return (fast * (slow / fast) ** steps).float()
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
git add deluge/model/norm.py deluge/model/init.py tests/test_norm_and_init.py
git commit -m "m2: HeadRMSNorm and v0.3 write/oscillator initialisers"
```

---

