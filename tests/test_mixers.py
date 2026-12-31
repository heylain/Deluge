"""The slot mixers: state continuity, the spec's equations, and the M1 init.

Each mixer is checked against a per-token implementation written straight from
its equations, so the scan (tested in test_head_scan.py) and the wiring around
it -- conv tap order, the b scaling, the gate -- are tested separately.
"""

import math

import pytest
import torch
import torch.nn.functional as F

from deluge.config import CfCDeltaMixer, CfCMixer, CfCV3Mixer, GatedConvMixer, LRUMixer
from deluge.kernels.reference.oscillator_scan import rotate_2d
from deluge.model.init import GATE_BIAS, decay_rates, oscillator_frequencies, write_bias
from deluge.model.mixers import CfC, CfCDelta, CfCV3, GatedConv, LRU
from deluge.model.mixers.base import causal_depthwise_conv
from deluge.model.state import MixerState

D = 16
TINY_CFC = CfCMixer(d_inner=24, n_decay_heads=3, conv_kernel=4, delta_aware=True,
                    a_min=0.9, a_max=0.999)
TINY_LRU = LRUMixer(d_inner=24, n_decay_heads=3, a_min=0.9, a_max=0.999)
TINY_CONV = GatedConvMixer(d_inner=24, conv_kernel=3)
TINY_CFC_V3 = CfCV3Mixer(d_inner=24, n_decay_heads=3, conv_kernel=4, delta_aware=True,
                         a_min=0.9, a_max=0.999, period_max=4096.0)
TINY_CFC_DELTA = CfCDeltaMixer(d_inner=24, n_decay_heads=3, d_state=6, conv_kernel=4,
                               delta_aware=True, a_min=0.9, a_max=0.999, period_max=4096.0)
DEV_CFC = CfCMixer(d_inner=1152, n_decay_heads=12, conv_kernel=4, delta_aware=True,
                   a_min=0.9, a_max=0.999)

MIXERS = {
    "cfc": lambda: CfC(D, TINY_CFC),
    "lru": lambda: LRU(D, TINY_LRU),
    "gated_conv": lambda: GatedConv(D, TINY_CONV),
    "cfc_v3": lambda: CfCV3(D, TINY_CFC_V3),
    "cfc_delta": lambda: CfCDelta(D, TINY_CFC_DELTA),
}


def perturbed(make):
    """A mixer moved off its init, so zero h0, zero buffers and W_f = 0 cannot
    hide a state bug."""
    torch.manual_seed(0)
    module = make()
    with torch.no_grad():
        for p in module.parameters():
            p.add_(0.1 * torch.randn_like(p))
    return module


# ---- state ----------------------------------------------------------------- #

@pytest.mark.parametrize("kind", MIXERS)
@pytest.mark.parametrize("split", [1, 37, 64, 99])
def test_a_split_sequence_continues_exactly(kind, split):
    # 37 splits mid scan-chunk, 64 on a chunk edge.
    module = perturbed(MIXERS[kind])
    x = torch.randn(2, 100, D)
    whole, _ = module(x)
    first, state = module(x[:, :split])
    second, _ = module(x[:, split:], state)
    torch.testing.assert_close(torch.cat([first, second], dim=1), whole,
                               rtol=1e-5, atol=1e-5)


def test_a_fresh_sequence_starts_from_the_learned_state():
    # state=None means h0 and conv_buf0, broadcast over the batch -- not zeros.
    module = perturbed(MIXERS["cfc"])
    x = torch.randn(2, 5, D)
    explicit = MixerState(h=module.h0.detach().expand(2, -1).clone(),
                          conv_buf=module.conv_buf0.detach().expand(2, -1, -1).clone(),
                          gap=torch.zeros(2))
    torch.testing.assert_close(module(x)[0], module(x, explicit)[0])


@pytest.mark.parametrize("kind", ["cfc", "cfc_v3", "cfc_delta"])
def test_delta_of_one_is_the_default(kind):
    module = perturbed(MIXERS[kind])
    x = torch.randn(2, 10, D)
    torch.testing.assert_close(module(x, delta=torch.ones(2, 10))[0], module(x)[0])


@pytest.mark.parametrize("kind", ["lru", "gated_conv"])
def test_the_baselines_refuse_a_delta(kind):
    with pytest.raises(ValueError, match="Delta"):
        MIXERS[kind]()(torch.randn(1, 4, D), delta=torch.ones(1, 4))


# ---- the equations --------------------------------------------------------- #

def cfc_by_hand(m, x, conv=True):
    """Spec 3, one token at a time, from the module's weights. conv=False is
    the LRU."""
    batch, time, _ = x.shape
    per_head = m.W_v.out_features // m.n_decay_heads
    u = x @ m.W_v.weight.T
    if conv:
        k = m.conv.shape[-1]
        padded = torch.cat([m.conv_buf0.expand(batch, -1, -1), u], dim=1)
    h, ys = m.h0.expand(batch, -1), []
    for t in range(time):
        if conv:
            window = padded[:, t:t + k]                       # oldest input first
            v = F.silu((window * m.conv[:, 0, :].T).sum(dim=1))
        else:
            v = F.silu(u[:, t])
        lam = F.softplus(x[:, t] @ m.W_f.weight.T + m.W_f.bias)
        a = torch.exp(-lam).repeat_interleave(per_head, dim=-1)
        h = a * h + torch.sqrt(1 - a ** 2) * v
        gate = F.silu(x[:, t] @ m.W_g.weight.T + m.W_g.bias)
        ys.append((m.norm_h(h) * gate) @ m.W_out.weight.T)
    return torch.stack(ys, dim=1)


def gated_conv_by_hand(m, x):
    batch, time, _ = x.shape
    b_gate, c_gate, candidate = (x @ m.W_in.weight.T).chunk(3, dim=-1)
    k = m.conv.shape[-1]
    padded = torch.cat([m.conv_buf0.expand(batch, -1, -1), b_gate * candidate], dim=1)
    ys = [(c_gate[:, t] * (padded[:, t:t + k] * m.conv[:, 0, :].T).sum(dim=1))
          @ m.W_out.weight.T for t in range(time)]
    return torch.stack(ys, dim=1)


def cfc_v3_by_hand(m, x):
    batch, time, _ = x.shape
    heads = m.n_decay_heads
    per_head = m.W_v.out_features // heads
    u = x @ m.W_v.weight.T
    k = m.conv.shape[-1]
    padded = torch.cat([m.conv_buf0.expand(batch, -1, -1), u], dim=1)
    h = m.h0.expand(batch, -1).reshape(batch, heads, per_head)
    ys = []
    for t in range(time):
        v = F.silu((padded[:, t:t + k] * m.conv[:, 0, :].T).sum(dim=1)).reshape(batch, heads, per_head)
        lam = F.softplus(x[:, t] @ m.W_f.weight.T + m.W_f.bias)
        beta = torch.sigmoid(x[:, t] @ m.W_beta.weight.T + m.W_beta.bias)
        gamma = torch.tanh(x[:, t] @ m.W_omega.weight.T + m.W_omega.bias)
        omega = gamma.unsqueeze(-1) * m.theta
        h = torch.exp(-lam).unsqueeze(-1) * rotate_2d(h, omega) + beta.unsqueeze(-1) * v
        gate = F.silu(x[:, t] @ m.W_g.weight.T + m.W_g.bias)
        ys.append((m.norm_h(h.reshape(batch, -1)) * gate) @ m.W_out.weight.T)
    return torch.stack(ys, dim=1)


def cfc_delta_by_hand(m, x):
    batch, time, _ = x.shape
    heads, dk = m.n_decay_heads, m.cfg.d_state
    di = m.cfg.d_inner
    per_head = di // heads
    qk = heads * dk
    raw = torch.cat([x @ m.W_v.weight.T, x @ m.W_q.weight.T, x @ m.W_k.weight.T], dim=-1)
    k_conv = m.conv.shape[-1]
    padded = torch.cat([m.conv_buf0.expand(batch, -1, -1), raw], dim=1)
    s = m.S0.expand(batch, -1, -1, -1)
    ys = []
    for t in range(time):
        act = F.silu((padded[:, t:t + k_conv] * m.conv[:, 0, :].T).sum(dim=1))
        vt, qt, kt = act.split((di, qk, qk), dim=-1)
        vt = vt.reshape(batch, heads, per_head)
        qt = F.normalize(qt.float().reshape(batch, heads, dk), p=2, dim=-1, eps=1e-6)
        kt = F.normalize(kt.float().reshape(batch, heads, dk), p=2, dim=-1, eps=1e-6)
        lam = F.softplus(x[:, t] @ m.W_f.weight.T + m.W_f.bias)
        beta = torch.sigmoid(x[:, t] @ m.W_beta.weight.T + m.W_beta.bias)
        gamma = torch.tanh(x[:, t] @ m.W_omega.weight.T + m.W_omega.bias)
        omega = gamma.unsqueeze(-1) * m.theta
        s_p = torch.exp(-lam)[..., None, None] * rotate_2d(s, omega.unsqueeze(-2))
        proj = (s_p * kt.unsqueeze(-2)).sum(-1)
        s = s_p + (beta.unsqueeze(-1) * (vt - proj)).unsqueeze(-1) * kt.unsqueeze(-2)
        ut = (s * qt.unsqueeze(-2)).sum(-1).reshape(batch, di)
        gate = F.silu(x[:, t] @ m.W_g.weight.T + m.W_g.bias)
        ys.append((m.norm_h(ut) * gate) @ m.W_out.weight.T)
    return torch.stack(ys, dim=1)


@pytest.mark.parametrize("kind, by_hand", [
    ("cfc", cfc_by_hand),
    ("lru", lambda m, x: cfc_by_hand(m, x, conv=False)),
    ("gated_conv", gated_conv_by_hand),
    ("cfc_v3", cfc_v3_by_hand),
    ("cfc_delta", cfc_delta_by_hand),
])
def test_matches_its_equations_token_by_token(kind, by_hand):
    module = perturbed(MIXERS[kind])
    x = torch.randn(2, 70, D)
    with torch.no_grad():
        torch.testing.assert_close(module(x)[0], by_hand(module, x), rtol=1e-4, atol=1e-5)


# ---- init (M1 design 4.4) ---------------------------------------------------- #

def test_the_decay_init_is_the_geometric_grid_exactly():
    module = CfC(768, DEV_CFC)
    lam = F.softplus(module.W_f.bias.double())
    slow, fast = -math.log(0.999), -math.log(0.9)
    grid = [slow * (fast / slow) ** (i / 11) for i in range(12)]
    torch.testing.assert_close(torch.exp(-lam), torch.exp(-torch.tensor(grid, dtype=torch.float64)),
                               rtol=1e-6, atol=0.0)
    # Design D6: memories of 999 ... 9 tokens, half of them past 100.
    assert [round(1 / value) for value in decay_rates(0.9, 0.999, 12).tolist()] == [
        999, 655, 429, 281, 184, 120, 79, 52, 34, 22, 14, 9]
    assert torch.equal(module.W_f.weight, torch.zeros_like(module.W_f.weight))


def test_the_lru_starts_on_the_same_grid():
    lru = LRU(768, LRUMixer(d_inner=1152, n_decay_heads=12, a_min=0.9, a_max=0.999))
    assert torch.equal(lru.W_f.bias, CfC(768, DEV_CFC).W_f.bias)


@pytest.mark.parametrize("kind", ["cfc", "lru"])
def test_the_gate_starts_at_silu_of_its_bias(kind):
    module = MIXERS[kind]()
    gate = F.silu(module.W_g(torch.randn(3, 5, D)))
    torch.testing.assert_close(gate, torch.full_like(gate, F.silu(torch.tensor(GATE_BIAS)).item()))
    assert F.silu(torch.tensor(GATE_BIAS)).item() == pytest.approx(0.9995, abs=1e-4)


@pytest.mark.parametrize("kind", ["cfc", "lru"])
def test_both_arms_start_with_w_f_w_g_and_h0_at_zero(kind):
    # The designed decays are exact at step 0 only if W_f = 0, the gate is
    # SiLU(b_g) only if W_g = 0, and the state starts empty only if h0 = 0. A1
    # reads CfC - LRU as the conv's worth, so the arms may not differ in these.
    module = MIXERS[kind]()
    for name, tensor in [("W_f.weight", module.W_f.weight),
                         ("W_g.weight", module.W_g.weight), ("h0", module.h0)]:
        assert torch.equal(tensor, torch.zeros_like(tensor)), f"{kind}.{name} is not zero"


@pytest.mark.parametrize("kind", ["cfc", "gated_conv"])
def test_both_convs_start_as_the_identity(kind):
    module = MIXERS[kind]()
    taps = module.conv[:, 0, :]
    assert torch.equal(taps[:, -1], torch.ones(24))
    assert torch.equal(taps[:, :-1], torch.zeros(24, taps.shape[1] - 1))
    u = torch.randn(2, 7, 24)
    buffer = torch.zeros(2, taps.shape[1] - 1, 24)
    torch.testing.assert_close(causal_depthwise_conv(u, module.conv, buffer)[0], u)


def test_the_conv_buffer_carries_the_last_inputs():
    u = torch.arange(2 * 5 * 3, dtype=torch.float32).reshape(2, 5, 3)
    weight = torch.randn(3, 1, 4)
    _, buffer = causal_depthwise_conv(u, weight, torch.zeros(2, 3, 3))
    assert torch.equal(buffer, u[:, -3:])


# ---- chunk summaries (M2 design 5.1) ---------------------------------------- #

@pytest.mark.parametrize("kind", ["cfc", "lru"])
def test_forward_with_summaries_matches_forward_and_reads_the_state_at_chunk_ends(kind):
    # Perturbed, so a zero h0 or W_f cannot hide a wrong index. T = 100 has a
    # ragged tail (12 whole chunks of 8, 4 tokens over) and crosses a scan tile.
    module = perturbed(MIXERS[kind])
    x = torch.randn(2, 100, D)
    every = 8
    with torch.no_grad():
        y, state = module(x)
        y_s, state_s, ends = module.forward_with_summaries(x, every)
        assert torch.equal(y_s, y)
        assert torch.equal(state_s.h, state.h)
        assert ends.shape == (2, 12, 24)
        for j in range(12):
            p_j = (j + 1) * every - 1
            torch.testing.assert_close(ends[:, j], module.norm_h(module(x[:, :p_j + 1])[1].h))


# ---- v0.3 mixers (M2 stage 2) ---------------------------------------------- #

@pytest.mark.parametrize("kind", ["cfc_v3", "cfc_delta"])
def test_v3_gates_are_strictly_input_only_adr_0001(kind):
    # Perturbed so W_f, W_beta, W_omega are non-zero: gates at token t must have
    # non-zero Jacobian w.r.t. x_t and exact zero Jacobian w.r.t. x_{s != t} and state.h.
    module = perturbed(MIXERS[kind])
    x = torch.randn(1, 6, D, requires_grad=True)
    _, init_state = module(torch.randn(1, 3, D))
    h_prev = init_state.h.detach().clone().requires_grad_(True)
    state = MixerState(h=h_prev, conv_buf=init_state.conv_buf.detach(), gap=init_state.gap)
    _ = module(x, state=state)
    for gate_fn in (module.decay, module.write_gate, module.velocity):
        g_t = gate_fn(x)[:, 4].sum()
        gx, gh = torch.autograd.grad(g_t, (x, h_prev), retain_graph=True, allow_unused=True)
        assert gh is None or torch.equal(gh, torch.zeros_like(gh))
        assert gx[:, 4].abs().sum() > 0
        for s in (0, 1, 2, 3, 5):
            assert torch.equal(gx[:, s], torch.zeros_like(gx[:, s]))


@pytest.mark.parametrize("cls, cfg", [(CfCV3, TINY_CFC_V3), (CfCDelta, TINY_CFC_DELTA)])
def test_delta_aware_false_pins_delta_to_one(cls, cfg):
    import dataclasses
    m_on = perturbed(lambda: cls(D, cfg))
    m_off = cls(D, dataclasses.replace(cfg, delta_aware=False))
    m_off.load_state_dict(m_on.state_dict())
    x = torch.randn(2, 12, D)
    gaps = torch.full((2, 12), 4.0)
    torch.testing.assert_close(m_off(x, delta=gaps)[0], m_off(x)[0])
    assert not torch.allclose(m_on(x, delta=gaps)[0], m_on(x)[0])


@pytest.mark.parametrize("kind", ["cfc_v3", "cfc_delta"])
def test_v3_step_zero_init_and_gradient_flow(kind):
    module = MIXERS[kind]()
    assert torch.equal(module.W_f.weight, torch.zeros_like(module.W_f.weight))
    assert torch.equal(module.W_beta.weight, torch.zeros_like(module.W_beta.weight))
    assert torch.equal(module.W_omega.weight, torch.zeros_like(module.W_omega.weight))
    assert torch.equal(module.W_omega.bias, torch.zeros_like(module.W_omega.bias))
    torch.testing.assert_close(module.W_beta.bias, write_bias(0.9, 0.999, 3))
    # Design 5.1-5.3: the gate, state, conv and norm start as v0.2's do.
    assert torch.equal(module.W_g.weight, torch.zeros_like(module.W_g.weight))
    assert torch.equal(module.W_g.bias, torch.full_like(module.W_g.bias, GATE_BIAS))
    start = module.S0 if kind == "cfc_delta" else module.h0
    assert torch.equal(start, torch.zeros_like(start))
    assert torch.equal(module.conv_buf0, torch.zeros_like(module.conv_buf0))
    taps = module.conv[:, 0, :]
    assert torch.equal(taps[:, -1], torch.ones_like(taps[:, -1]))
    assert torch.equal(taps[:, :-1], torch.zeros_like(taps[:, :-1]))
    assert torch.equal(module.norm_h.weight, torch.ones_like(module.norm_h.weight))
    n_pairs = module.d_state // 2 if kind == "cfc_delta" else module.per_head // 2
    assert torch.equal(module.theta, oscillator_frequencies(4096.0, n_pairs))
    # Whatever the input: beta_0 = sqrt(1 - a_0^2) on the head's own decay, and
    # gamma_0 = 0, so the first step is pure decay (R7, R8).
    x0 = torch.randn(2, 5, D)
    a0 = torch.exp(-module.decay(x0))
    torch.testing.assert_close(module.write_gate(x0), torch.sqrt(1 - a0 ** 2))
    assert torch.equal(module.velocity(x0), torch.zeros(2, 5, 3))
    x = torch.randn(2, 17, D)
    y, _ = module(x)
    (y * torch.randn_like(y)).sum().backward()
    for name, p in module.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    for active in ("W_f.weight", "W_beta.weight", "W_omega.weight", "W_omega.bias",
                   "W_v.weight", "W_out.weight"):
        p = dict(module.named_parameters())[active]
        assert p.grad.abs().sum() > 0, active
