"""Chunked WY DeltaRule scan parity against its sequential lab-frame twin (M2 stage 2 §5.3)."""

import math

import pytest
import torch
import torch.nn.functional as F

from deluge.kernels.delta_scan import head_delta_scan
from deluge.kernels.reference.delta_scan import sequential_delta_scan

HEADS, PER_HEAD, D_STATE = 3, 8, 6
NAMES = ("log_a", "beta", "omega", "q", "k", "v", "s0")


def make(batch=2, time=100, seed=0, log_a_min=-0.10536, log_a_max=-0.0001,
         omega_scale=math.pi, requires_grad=False, heads=HEADS, per_head=PER_HEAD,
         d_state=D_STATE):
    gen = torch.Generator().manual_seed(seed)
    log_a = log_a_min + (log_a_max - log_a_min) * torch.rand(batch, time, heads, generator=gen)
    beta = torch.sigmoid(torch.randn(batch, time, heads, generator=gen))
    omega = omega_scale * (2.0 * torch.rand(batch, time, heads, d_state // 2, generator=gen) - 1.0)
    q = F.normalize(torch.randn(batch, time, heads, d_state, generator=gen), p=2, dim=-1, eps=1e-6)
    k = F.normalize(torch.randn(batch, time, heads, d_state, generator=gen), p=2, dim=-1, eps=1e-6)
    v = torch.randn(batch, time, heads, per_head, generator=gen)
    s0 = torch.randn(batch, heads, per_head, d_state, generator=gen) * 0.2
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


@pytest.mark.parametrize("batch, heads, per_head, d_state", [(1, 1, 3, 2), (3, 2, 5, 4)])
def test_matches_sequential_delta_scan_across_head_shapes(batch, heads, per_head, d_state):
    # One key pair, a single head and an odd P; then more heads: the [B, H, P, d_k]
    # state, the per-pair angles and the head-major output must line up in both scans.
    args = make(batch=batch, time=77, heads=heads, per_head=per_head, d_state=d_state)
    expected, expected_s = sequential_delta_scan(*args)
    got, got_s = head_delta_scan(*args, chunk=16)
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
        for name, t_arg, r_arg in zip(NAMES, args, ref_args):
            assert torch.isfinite(t_arg.grad).all()
            # d/dlog_a sums the chunk's C^2 large, cancelling pair terms of the WY
            # form: on 128 identical keys at beta 0.99 its fp32 error reaches ~2e-4
            # (0.1% in norm, ~300x the sequential loop's; random keys stay ~5e-7).
            atol = 5e-4 if name == "log_a" else 1e-4
            torch.testing.assert_close(t_arg.grad, r_arg.grad.float(), rtol=2e-3, atol=atol,
                                       msg=lambda m, name=name: f"{name}: {m}")


def test_runs_in_fp32_under_autocast_and_validates_shapes():
    args = make(time=50)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        got, got_s = head_delta_scan(*(x.bfloat16() for x in args), chunk=16)
    assert got.dtype == torch.float32 and got_s.dtype == torch.float32
    with pytest.raises(ValueError, match="chunk"):
        head_delta_scan(*args, chunk=0)
    with pytest.raises(ValueError, match="s0"):
        head_delta_scan(*args[:-1], args[-1][..., :2], chunk=16)
