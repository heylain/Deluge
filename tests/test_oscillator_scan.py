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
