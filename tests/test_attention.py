"""Attention against a brute-force reference that shares no code with it.

M1 design D3 rests on this file: A0's transformer is our own Block stack with
attention in every slot, so its forward pass is only independent of the hybrid
if this test is. The reference therefore re-derives everything: RoPE in complex
form, KV heads expanded by explicit indexing, the mask as a list of visible
positions, and softmax(q k^T / sqrt(d)) v one query at a time, in float64.
The chunk summaries (M2 stage 1) get the same treatment: their keys are rotated
one at a time, and which ones a query sees is decided from the rule in words,
not from the module's mask.
"""

import math

import pytest
import torch

from deluge.config import ModelConfig
from deluge.model.mixers.attention import Attention, attention_mask, summary_mask
from deluge.model.rope import apply_rope, rope_angles

TIME = 24
TINY = dict(d_model=64, mixer={"type": "attention"}, n_heads=4, n_kv_heads=2,
            head_dim=16, window=8, chunk=8, summary_sources=[], global_layers=[], vocab_size=97,
            tie_embeddings=True, n_units=1, n_sink=2,
            ffn={"type": "dense", "d_ff": 128}, mod=None, mtp=None)


# A2's attention: summaries from one CfC source (d_inner 32), so W_sk and W_sv
# read 64 + 32 channels. The mixer is cfc because the config refuses summaries
# on an all-attention model.
SUMMARY_TINY = {**TINY, "mixer": {"type": "cfc", "d_inner": 32, "n_decay_heads": 2,
                                  "conv_kernel": 4, "delta_aware": True,
                                  "a_min": 0.9, "a_max": 0.999},
                "summary_sources": [-1], "chunk": 8, "global_layers": []}


def config(window: int) -> ModelConfig:
    return ModelConfig.from_dict({**TINY, "window": window})


def summary_config(window: int) -> ModelConfig:
    return ModelConfig.from_dict({**SUMMARY_TINY, "window": window})


def complex_rope(x: torch.Tensor, theta: float = 1e6) -> torch.Tensor:
    """RoPE as the paper writes it: channel pair j at position t is the complex
    number x_2j + i x_2j+1, multiplied by e^(i t theta^(-2j/d)). x: [T, d]."""
    time, d = x.shape
    freqs = theta ** (-torch.arange(0, d, 2, dtype=torch.float64) / d)
    turn = torch.polar(torch.ones(time, d // 2, dtype=torch.float64),
                       torch.arange(time, dtype=torch.float64)[:, None] * freqs)
    z = torch.view_as_complex(x.double().reshape(time, d // 2, 2).contiguous())
    return torch.view_as_real(z * turn).reshape(time, d)


def brute_force(module: Attention, x: torch.Tensor, window: int) -> torch.Tensor:
    """Only the learned weights come from module. The shapes are this test's
    own (TINY and window): taken from the module, a module that stored the
    wrong window would agree with its own reference."""
    batch, time, _ = x.shape
    heads, kv_heads, d = TINY["n_heads"], TINY["n_kv_heads"], TINY["head_dim"]
    n_sink = TINY["n_sink"]
    q = (x.double() @ module.W_q.weight.double().T).reshape(batch, time, heads, d)
    k = (x.double() @ module.W_k.weight.double().T).reshape(batch, time, kv_heads, d)
    v = (x.double() @ module.W_v.weight.double().T).reshape(batch, time, kv_heads, d)
    out = torch.zeros(batch, time, heads, d, dtype=torch.float64)
    for b in range(batch):
        for h in range(heads):
            g = h // (heads // kv_heads)                 # this query head's KV head
            q_h, k_h = complex_rope(q[b, :, h]), complex_rope(k[b, :, g])
            keys = torch.cat([module.sink_k[g].double(), k_h])        # sinks: no RoPE
            values = torch.cat([module.sink_v[g].double(), v[b, :, g]])
            for t in range(time):
                visible = list(range(n_sink)) + [
                    n_sink + s for s in range(time) if t - window < s <= t]
                scores = keys[visible] @ q_h[t] / math.sqrt(d)
                out[b, t, h] = torch.softmax(scores, dim=0) @ values[visible]
    return out.reshape(batch, time, heads * d) @ module.W_o.weight.double().T


def brute_force_with_summaries(module: Attention, x: torch.Tensor, states: torch.Tensor,
                               window: int, chunk: int) -> torch.Tensor:
    """brute_force plus one summary key and value per complete chunk j, made
    from cat(x[:, p_j], states[:, j]) at p_j = (j+1) chunk - 1. Each summary
    key is rotated to p_j on its own; values carry no RoPE. A query sees
    summary j iff every token of chunk j is at or before t - window."""
    batch, time, _ = x.shape
    heads, kv_heads, d = TINY["n_heads"], TINY["n_kv_heads"], TINY["head_dim"]
    n_sink, n = TINY["n_sink"], time // chunk
    ends = [(j + 1) * chunk - 1 for j in range(n)]
    q = (x.double() @ module.W_q.weight.double().T).reshape(batch, time, heads, d)
    k = (x.double() @ module.W_k.weight.double().T).reshape(batch, time, kv_heads, d)
    v = (x.double() @ module.W_v.weight.double().T).reshape(batch, time, kv_heads, d)
    u = torch.cat([x.double()[:, ends], states.double()], dim=-1)
    sk = (u @ module.W_sk.weight.double().T).reshape(batch, n, kv_heads, d)
    sv = (u @ module.W_sv.weight.double().T).reshape(batch, n, kv_heads, d)
    out = torch.zeros(batch, time, heads, d, dtype=torch.float64)
    for b in range(batch):
        for h in range(heads):
            g = h // (heads // kv_heads)
            q_h, k_h = complex_rope(q[b, :, h]), complex_rope(k[b, :, g])
            # One row at position p: rotate p + 1 copies and keep the last.
            sk_h = torch.stack([complex_rope(sk[b, j, g].expand(p + 1, d))[-1]
                                for j, p in enumerate(ends)])
            keys = torch.cat([module.sink_k[g].double(), sk_h, k_h])
            values = torch.cat([module.sink_v[g].double(), sv[b, :, g], v[b, :, g]])
            for t in range(time):
                visible = list(range(n_sink))
                visible += [n_sink + j for j in range(n)
                            if all(s <= t - window for s in range(j * chunk, (j + 1) * chunk))]
                visible += [n_sink + n + s for s in range(time) if t - window < s <= t]
                scores = keys[visible] @ q_h[t] / math.sqrt(d)
                out[b, t, h] = torch.softmax(scores, dim=0) @ values[visible]
    return out.reshape(batch, time, heads * d) @ module.W_o.weight.double().T


def summary_module(window: int) -> Attention:
    """A2's attention with sinks and summary projections drawn at std 1:
    zero sinks would hide a sink bug, and STD-sized summaries would barely
    move the output."""
    module = Attention(summary_config(window))
    with torch.no_grad():
        for p in (module.sink_k, module.sink_v, module.W_sk.weight, module.W_sv.weight):
            p.normal_()
    return module


@pytest.mark.parametrize("window", [8, 16, 24, 32])
def test_matches_the_brute_force_reference(window):
    # 8 and 16 are windows inside the sequence, 24 is exactly T, 32 is past it.
    torch.manual_seed(0)
    module = Attention(config(window))
    with torch.no_grad():                    # zero sinks would hide a sink bug
        module.sink_k.normal_()
        module.sink_v.normal_()
    x = torch.randn(2, TIME, 64)
    y, state = module(x)
    assert state is None
    torch.testing.assert_close(y.double(), brute_force(module, x, window), rtol=1e-4, atol=1e-5)


def test_rope_matches_the_complex_form():
    x = torch.randn(4096, 64)
    cos, sin = rope_angles(torch.arange(4096), 64)
    torch.testing.assert_close(apply_rope(x, cos, sin).double(), complex_rope(x),
                               rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("t, s, shift", [(10, 3, 100), (4000, 3990, -3000), (7, 7, 2000)])
def test_rope_scores_depend_only_on_the_offset(t, s, shift):
    q, k = torch.randn(1, 64), torch.randn(1, 64)
    cos, sin = rope_angles(torch.arange(4096), 64)

    def score(t, s):
        return (apply_rope(q, cos[t:t + 1], sin[t:t + 1])
                @ apply_rope(k, cos[s:s + 1], sin[s:s + 1]).T)

    torch.testing.assert_close(score(t, s), score(t + shift, s + shift),
                               rtol=1e-4, atol=1e-4)


def test_the_mask_shows_the_sinks_always_and_the_window_band():
    mask = attention_mask(6, 2, 3, torch.device("cpu"))
    assert mask.shape == (6, 8) and mask[:, :2].all()
    assert mask[0, 2:].tolist() == [True, False, False, False, False, False]
    assert mask[5, 2:].tolist() == [False, False, False, True, True, True]


def test_attention_refuses_a_carried_state():
    module = Attention(config(8))
    _, state = module(torch.randn(1, 4, 64))
    with pytest.raises(ValueError, match="M4"):
        module(torch.randn(1, 4, 64), state=object())


@pytest.mark.parametrize("window", [8, 16])
def test_summaries_match_the_brute_force_reference(window):
    torch.manual_seed(0)
    module = summary_module(window)
    x, states = torch.randn(2, 40, 64), torch.randn(2, 40 // 8, 32)
    y, state = module(x, summary_states=[states])
    assert state is None
    reference = brute_force_with_summaries(module, x, states, window, 8)
    torch.testing.assert_close(y.double(), reference, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("time", [5, 16])
def test_summaries_out_of_sight_change_nothing(time):
    # T <= W, so every chunk is still inside the window and no summary is
    # visible; T = 5 has no complete chunk, so no summary columns at all.
    torch.manual_seed(0)
    a2 = summary_module(16)
    window_only = Attention(config(16))
    shared = ("W_q.weight", "W_k.weight", "W_v.weight", "W_o.weight", "sink_k", "sink_v")
    window_only.load_state_dict({name: a2.state_dict()[name] for name in shared})
    x, states = torch.randn(2, time, 64), torch.randn(2, time // 8, 32)
    torch.testing.assert_close(a2(x, summary_states=[states])[0], window_only(x)[0])


def test_a_full_layer_sees_the_whole_sequence():
    torch.manual_seed(0)
    module = Attention(config(8), full=True)
    assert module.window is None
    with torch.no_grad():
        module.sink_k.normal_()
        module.sink_v.normal_()
    x = torch.randn(2, TIME, 64)
    y, _ = module(x)
    torch.testing.assert_close(y.double(), brute_force(module, x, TIME), rtol=1e-4, atol=1e-5)


def test_a_full_layer_refuses_summaries():
    with pytest.raises(ValueError, match="full"):
        Attention(summary_config(8), full=True)


def test_summary_states_are_required_when_summaries_are_on_and_refused_when_off():
    x = torch.randn(1, 16, 64)
    with pytest.raises(ValueError, match="summary_states"):
        Attention(summary_config(8))(x)
    with pytest.raises(ValueError, match="summary_states"):
        Attention(config(8))(x, summary_states=[torch.randn(1, 2, 32)])


def test_attention_probs_rows_sum_to_one_and_respect_the_mask():
    torch.manual_seed(0)
    module = summary_module(16)
    x, states = torch.randn(2, 40, 64), torch.randn(2, 5, 32)
    probs = module.attention_probs(x, [states])
    assert probs.shape == (2, 4, 40, 2 + 5 + 40) and probs.dtype == torch.float32
    torch.testing.assert_close(probs.sum(dim=-1), torch.ones(2, 4, 40), rtol=0, atol=1e-5)
    mask = summary_mask(40, 2, 16, 8, torch.device("cpu"))
    assert (probs[:, :, ~mask] == 0).all()
    torch.testing.assert_close(module.attention_probs(x, [states], slice(24, 40)),
                               probs[:, :, 24:40])


def test_attention_probs_are_the_weights_forward_uses():
    # Rows that sum to one under the right mask could still have the wrong
    # scale. Weighting the values by attention_probs must give forward's
    # output, whose softmax is SDPA's own.
    torch.manual_seed(0)
    module = summary_module(16)
    x, states = torch.randn(2, 40, 64), torch.randn(2, 5, 32)
    probs = module.attention_probs(x, [states]).double()
    u = torch.cat([x[:, 7::8], states], dim=-1)
    values = torch.cat([module.sink_v.double().expand(2, -1, -1, -1),
                        module.W_sv(u).double().view(2, 5, 2, 16).transpose(1, 2),
                        module.W_v(x).double().view(2, 40, 2, 16).transpose(1, 2)], dim=2)
    mixed = probs @ values.repeat_interleave(2, dim=1)            # [B, heads, T, d]
    expected = mixed.transpose(1, 2).reshape(2, 40, 64) @ module.W_o.weight.double().T
    torch.testing.assert_close(module(x, summary_states=[states])[0].double(), expected,
                               rtol=1e-4, atol=1e-5)


def test_a0_attention_creates_no_summary_projection():
    module = Attention(config(8))
    assert not hasattr(module, "W_sk") and not hasattr(module, "W_sv")
