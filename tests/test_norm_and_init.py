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
    assert (ratios < 1).all()
    torch.testing.assert_close(ratios, ratios[0].expand_as(ratios), rtol=1e-5, atol=1e-6)
    single = oscillator_frequencies(4096.0, 1)
    assert single.shape == (1,) and single[0].item() == pytest.approx(math.pi, rel=1e-6)
