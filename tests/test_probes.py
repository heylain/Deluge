"""The reported measures' probes (M2 stage 1 design 8, 11): the passkey
layout and scorer, the context curve on lengths that are not whole chunks, and
the attention-mass split.

The passkey scorer is checked against stub models whose answer is known: one
that copies any token it has seen more than five positions back gains ln 10
nats per digit from the key (a uniform guess over ten digits costs ln 10), one
that cannot copy gains exactly nothing.
"""

import math

import numpy as np
import pytest
import torch
import torch.nn as nn

from deluge.config import ModelConfig
from deluge.eval.probes import (answer_logprob, attention_mass, clamped_attention_windows,
                                context_losses, gate_telemetry, overwrite_gains,
                                overwrite_trial, passkey_gain, passkey_trial)
from deluge.model import build

TINY = dict(d_model=64, n_heads=4, n_kv_heads=2, head_dim=16, window=16, chunk=8,
            summary_sources=[], global_layers=[], vocab_size=128, tie_embeddings=True,
            n_units=2, n_sink=2, ffn={"type": "dense", "d_ff": 128}, mod=None, mtp=None,
            mixer={"type": "cfc", "d_inner": 48, "n_decay_heads": 4, "conv_kernel": 4,
                   "delta_aware": True, "a_min": 0.9, "a_max": 0.999})


def tiny_a2() -> ModelConfig:
    return ModelConfig.from_dict({**TINY, "summary_sources": [-1]})


def tiny_g() -> ModelConfig:
    """Attention layer 1 (block 7) full, layer 0 (block 3) windowed."""
    return ModelConfig.from_dict({**TINY, "global_layers": [1]})


# Synthetic ids for the layout tests: every role its own range.
DIGITS = [10, 11, 12, 13, 14]
PREFIX, SUFFIX, QUERY = [20, 21], [22], [30, 31, 32]
LENGTH = 64


def haystack(n: int = LENGTH + 1) -> np.ndarray:
    return np.arange(1000, 1000 + n)


def test_the_key_sits_distance_tokens_before_the_answer():
    distance = 20
    inputs, targets, answer = passkey_trial(haystack(), DIGITS, PREFIX, SUFFIX, QUERY,
                                            distance, with_key=True, length=LENGTH)
    assert inputs.shape == targets.shape == (LENGTH,)
    assert answer.tolist() == list(range(LENGTH - 5, LENGTH))
    assert targets[answer].tolist() == DIGITS
    assert targets[:-1].tolist() == inputs[1:].tolist()
    assert inputs[answer[0] + 1 - distance] == DIGITS[0]
    start = answer[0] + 1 - distance - len(PREFIX)
    block = PREFIX + DIGITS + SUFFIX
    assert inputs[start:start + len(block)].tolist() == block
    # The query ends where the answer starts: its last token predicts digit 0.
    assert inputs[answer[0] + 1 - len(QUERY):answer[0] + 1].tolist() == QUERY
    # The haystack in order, from its start, around the key.
    end, query_start = start + len(block), answer[0] + 1 - len(QUERY)
    assert inputs[:start].tolist() == haystack()[:start].tolist()
    assert inputs[end:query_start].tolist() == haystack()[start:start + query_start - end].tolist()


def test_without_the_key_only_haystack_precedes_the_query():
    distance = 20
    inputs, targets, answer = passkey_trial(haystack(), DIGITS, PREFIX, SUFFIX, QUERY,
                                            distance, with_key=False, length=LENGTH)
    query_start = answer[0] + 1 - len(QUERY)
    assert inputs[:query_start].tolist() == haystack()[:query_start].tolist()
    assert inputs[query_start:answer[0] + 1].tolist() == QUERY
    assert targets[answer].tolist() == DIGITS
    # The same haystack gives the same tokens before the key block either way.
    with_key, _, _ = passkey_trial(haystack(), DIGITS, PREFIX, SUFFIX, QUERY, distance,
                                   with_key=True, length=LENGTH)
    start = answer[0] + 1 - distance - len(PREFIX)
    assert inputs[:start].tolist() == with_key[:start].tolist()


def test_a_key_that_does_not_fit_is_refused():
    # Nearest: the block ends right at the query. Farthest: the prefix starts
    # at position 0. One token either way does not fit.
    nearest = len(SUFFIX) + len(QUERY) + 5
    farthest = LENGTH - 4 - len(PREFIX)
    for distance in (nearest, farthest):
        passkey_trial(haystack(), DIGITS, PREFIX, SUFFIX, QUERY, distance, True, LENGTH)
    for distance in (nearest - 1, farthest + 1):
        with pytest.raises(ValueError, match="does not fit"):
            passkey_trial(haystack(), DIGITS, PREFIX, SUFFIX, QUERY, distance, True, LENGTH)
    # The haystack fills every position but the query, the answer and the key.
    needed = LENGTH + 1 - len(QUERY) - 5
    for with_key, n in ((False, needed), (True, needed - len(PREFIX + DIGITS + SUFFIX))):
        passkey_trial(haystack(n), DIGITS, PREFIX, SUFFIX, QUERY, 20, with_key, LENGTH)
        with pytest.raises(ValueError, match="haystack"):
            passkey_trial(haystack(n - 1), DIGITS, PREFIX, SUFFIX, QUERY, 20, with_key, LENGTH)


def test_answer_logprob_is_minus_the_summed_losses():
    torch.manual_seed(0)
    model = build(tiny_a2()).eval()
    tokens = torch.randint(0, 128, (2, 33), generator=torch.Generator().manual_seed(1))
    inputs, targets = tokens[:, :-1], tokens[:, 1:]
    answer = torch.tensor([3, 7, 8, 20, 31])
    with torch.no_grad():
        losses, _ = model(inputs, targets, "none")
    got = answer_logprob(model, inputs, targets, answer)
    assert got.shape == (2,) and not got.requires_grad
    torch.testing.assert_close(got, -losses[:, [3, 7, 8, 20, 31]].sum(1))


class Copier(nn.Module):
    """Per position i, loss 0 if targets[b, i] occurs in inputs[b, j] for some
    i - reach <= j < i - 5, else ln 10: a model that copies a token it saw
    more than five positions back (so never the query's own digits), up to
    reach tokens back."""

    def __init__(self, reach: float = math.inf):
        super().__init__()
        self.reach = reach

    def forward(self, inputs, targets, reduction):
        assert reduction == "none"
        i = torch.arange(inputs.shape[1])[:, None]
        j = torch.arange(inputs.shape[1])[None, :]
        allowed = (j < i - 5) & (j >= i - self.reach)
        seen = ((inputs[:, None, :] == targets[:, :, None]) & allowed).any(-1)
        return torch.where(seen, 0.0, math.log(10)), {}


class Blind(nn.Module):
    def forward(self, inputs, targets, reduction):
        return torch.full(targets.shape, math.log(10)), {}


def test_the_gain_is_log_ten_for_a_model_that_copies_and_zero_for_one_that_cannot():
    # Design 11. The haystack's ids (100 up) are disjoint from the ten digit
    # ids (0-9), so only the key can show the digits. Three trials in batches
    # of two: a ragged last batch.
    rng = np.random.default_rng(0)
    haystacks = rng.integers(100, 1000, size=(3, 4097))
    digits = rng.integers(0, 10, size=(3, 5))

    def gain(model, distance):
        return passkey_gain(model, haystacks, digits, [50, 51], [52], [60, 61, 62],
                            distance, batch=2, device=torch.device("cpu"))

    assert gain(Copier(), 1024) == pytest.approx(math.log(10), rel=1e-6)
    assert gain(Blind(), 1024) == 0.0
    # A copier that reaches 512 tokens back finds a key 256 back, not 1024.
    assert gain(Copier(reach=512), 256) == pytest.approx(math.log(10), rel=1e-6)
    assert gain(Copier(reach=512), 1024) == 0.0


def test_context_losses_accept_any_length():
    # Pieces of 41, losses on [24, 40): windows of K + 16 inputs, 16, 21, 32
    # and 40 tokens, so K = 5 ends in a ragged 5-token chunk. Three pieces in
    # batches of two.
    torch.manual_seed(0)
    model = build(tiny_a2()).eval()
    pieces = np.random.default_rng(1).integers(0, 128, size=(3, 41))
    got = context_losses(model, pieces, (0, 5, 16, 24), target_start=24, batch=2)
    assert list(got) == [0, 5, 16, 24]
    assert all(math.isfinite(loss) for loss in got.values())
    # K = 24 is the whole piece, K = 0 the target span alone.
    tokens = torch.from_numpy(pieces)
    with torch.no_grad():
        whole, _ = model(tokens[:, :-1], tokens[:, 1:], "none")
        alone, _ = model(tokens[:, 24:-1], tokens[:, 25:], "none")
    assert got[24] == pytest.approx(whole[:, 24:].mean().item(), rel=1e-6)
    assert got[0] == pytest.approx(alone.mean().item(), rel=1e-6)
    with pytest.raises(ValueError):
        context_losses(model, pieces, (25,), target_start=24)


def test_attention_mass_adds_up():
    torch.manual_seed(0)
    inputs = torch.randint(0, 128, (2, 48), generator=torch.Generator().manual_seed(1))
    a2 = attention_mass(build(tiny_a2()).eval(), inputs, slice(16, None))
    g = attention_mass(build(tiny_g()).eval(), inputs, slice(16, None))
    assert len(a2) == len(g) == 2
    for layer in a2 + g:
        assert set(layer) == {"sinks", "summaries", "window", "far"}
        assert sum(layer.values()) == pytest.approx(1, abs=1e-5)
    for layer in a2:
        assert layer["far"] == 0 and layer["summaries"] > 0
    assert g[0]["far"] == 0 and g[0]["summaries"] == 0          # windowed
    assert g[1]["far"] > 0 and g[1]["summaries"] == 0           # full


def uniform_mass(queries: slice, time: int, cfg: ModelConfig, full: bool):
    """Each fraction, mean over the query rows, if every key a query may see
    gets the same weight: counted from the rule in words (sinks always; token
    s iff s <= t, and t - W < s unless the layer is full; summary j iff every
    token of chunk j is at or before t - W)."""
    rows = []
    for t in range(time)[queries]:
        raw = [s for s in range(t + 1) if full or s > t - cfg.window]
        far = sum(1 for s in raw if s <= t - cfg.window)
        summaries = 0 if not cfg.summary_sources else sum(
            1 for j in range(time // cfg.chunk)
            if all(s <= t - cfg.window for s in range(j * cfg.chunk, (j + 1) * cfg.chunk)))
        n = cfg.n_sink + summaries + len(raw)
        rows.append({"sinks": cfg.n_sink / n, "summaries": summaries / n,
                     "window": (len(raw) - far) / n, "far": far / n})
    return {key: sum(row[key] for row in rows) / len(rows) for key in rows[0]}


@pytest.mark.parametrize("make", [tiny_a2, tiny_g])
def test_attention_mass_counts_the_keys_under_uniform_attention(make):
    # With W_q zeroed every score is 0, so each query spreads its weight evenly
    # over the keys its mask shows: the fractions are key counts, and a key
    # put in the wrong class (sink, summary, window, far) moves them.
    cfg = make()
    torch.manual_seed(0)
    model = build(cfg).eval()
    layers = [block.mixer for block in model.blocks if hasattr(block.mixer, "attention_probs")]
    with torch.no_grad():
        for layer in layers:
            layer.W_q.weight.zero_()
    inputs = torch.randint(0, 128, (2, 48), generator=torch.Generator().manual_seed(1))
    queries = slice(20, 45)
    got = attention_mass(model, inputs, queries)
    for layer, mass in zip(layers, got):
        expected = uniform_mass(queries, 48, cfg, full=layer.window is None)
        assert mass == pytest.approx(expected, abs=1e-6)


# ---- M2 stage 2 (design 8) ---------------------------------------------------- #

class LastWriteCopier(nn.Module):
    """Copies only the MOST RECENT 5-digit block (preceded by marker token 99),
    erasing any older 5-digit block after marker 99 -- mimicking targeted erasure."""

    def forward(self, inputs, targets, reduction):
        assert reduction == "none"
        b, t = inputs.shape
        out = torch.full(targets.shape, math.log(10))
        for row in range(b):
            seq = inputs[row].tolist()
            markers = [idx for idx, tok in enumerate(seq[:-6]) if tok == 99]
            if markers:
                last = markers[-1]
                active = set(seq[last + 1:last + 6])
                for pos in range(t - 5, t):
                    if int(targets[row, pos]) in active:
                        out[row, pos] = 0.0
        return out, {}


def test_overwrite_trial_layout_and_overlap_guard():
    stale, updated = [10, 11, 12, 13, 14], [15, 16, 17, 18, 19]
    p1, s1 = [20, 99], [22]
    p2, s2 = [23, 24, 99], [25]
    q = [30, 31, 99]
    inp, tgt, ans = overwrite_trial(haystack(128), stale, updated, p1, s1, p2, s2, q,
                                    d_first=50, d_update=20, with_keys=True,
                                    answer_ids=updated, length=80)
    assert inp.shape == (80,) and tgt[ans].tolist() == updated
    assert inp[ans[0] + 1 - 50:ans[0] + 1 - 45].tolist() == stale
    assert inp[ans[0] + 1 - 20:ans[0] + 1 - 15].tolist() == updated
    # Overlapping blocks (d_first too close to d_update) raise ValueError.
    with pytest.raises(ValueError, match="overlap|fit"):
        overwrite_trial(haystack(128), stale, updated, p1, s1, p2, s2, q,
                        d_first=24, d_update=20, with_keys=True,
                        answer_ids=updated, length=80)


def test_overwrite_gains_distinguish_superposition_erasure_and_amnesia():
    rng = np.random.default_rng(0)
    hay = rng.integers(100, 1000, size=(4, 4097))
    # Disjoint 5-digit keys per trial so Copier vs LastWriteCopier separate cleanly.
    stale = np.array([[0, 1, 2, 3, 4]] * 4)
    updated = np.array([[5, 6, 7, 8, 9]] * 4)
    p1, s1 = [50, 99], [52]
    p2, s2 = [53, 99], [54]
    q = [60, 61]

    # Blind -> amnesia (0, 0, 0)
    assert overwrite_gains(Blind(), hay, stale, updated, p1, s1, p2, s2, q,
                           384, 128, 2, torch.device("cpu")) == (0.0, 0.0, 0.0)
    # Copier -> linear superposition (+ln 10, +ln 10, 0)
    g_u, g_s, diff = overwrite_gains(Copier(), hay, stale, updated, p1, s1, p2, s2, q,
                                     384, 128, 2, torch.device("cpu"))
    assert g_u == pytest.approx(math.log(10)) and g_s == pytest.approx(math.log(10))
    assert diff == pytest.approx(0.0, abs=1e-6)
    # LastWriteCopier -> targeted erasure (+ln 10, 0, +ln 10)
    g_u2, g_s2, diff2 = overwrite_gains(LastWriteCopier(), hay, stale, updated, p1, s1, p2, s2, q,
                                        384, 128, 2, torch.device("cpu"))
    assert g_u2 == pytest.approx(math.log(10)) and g_s2 == pytest.approx(0.0, abs=1e-6)
    assert diff2 == pytest.approx(math.log(10))


def test_clamped_attention_windows_restores_global_layers_and_gate_telemetry_reads_v3():
    g_model = build(tiny_g()).eval()
    assert g_model.blocks[7].mixer.window is None
    with clamped_attention_windows(g_model, 16):
        assert all(g_model.blocks[i].mixer.window == 16 for i in (3, 7))
    assert g_model.blocks[7].mixer.window is None and g_model.blocks[3].mixer.window == 16

    v3_cfg = ModelConfig.from_dict({
        **TINY, "global_layers": [1],
        "mixer": {"type": "cfc_delta", "d_inner": 48, "n_decay_heads": 4, "d_state": 8,
                  "conv_kernel": 4, "delta_aware": True, "a_min": 0.9, "a_max": 0.999,
                  "period_max": 4096.0},
    })
    v3_model = build(v3_cfg).eval()
    inputs = torch.randint(0, 128, (2, 24), generator=torch.Generator().manual_seed(0))
    g_tel = gate_telemetry(g_model, inputs)
    m_tel = gate_telemetry(v3_model, inputs)
    assert len(g_tel) == len(m_tel) == 6
    assert g_tel[0]["beta_mean"] is None and g_tel[0]["a_mean"] > 0.9
    assert 0.0 < m_tel[0]["beta_mean"] < 1.0 and m_tel[0]["gamma_abs_mean"] == 0.0


def test_without_keys_the_overwrite_control_is_haystack_then_query():
    stale, updated = [10, 11, 12, 13, 14], [15, 16, 17, 18, 19]
    q = [30, 31, 99]
    inp, tgt, ans = overwrite_trial(haystack(128), stale, updated, [20, 99], [22],
                                    [23, 24, 99], [25], q, d_first=50, d_update=20,
                                    with_keys=False, answer_ids=stale, length=80)
    query_start = ans[0] + 1 - len(q)
    assert inp[:query_start].tolist() == haystack(128)[:query_start].tolist()
    assert inp[query_start:ans[0] + 1].tolist() == q and tgt[ans].tolist() == stale
    # The control exists only where its keyed trial fits.
    with pytest.raises(ValueError, match="overlap|fit"):
        overwrite_trial(haystack(128), stale, updated, [20, 99], [22], [23, 24, 99], [25],
                        q, d_first=24, d_update=20, with_keys=False,
                        answer_ids=stale, length=80)
    with pytest.raises(ValueError, match="exceed"):
        overwrite_trial(haystack(128), stale, updated, [20, 99], [22], [23, 24, 99], [25],
                        q, d_first=20, d_update=20, with_keys=True,
                        answer_ids=stale, length=80)


def test_gate_telemetry_in_batches_equals_one_pass():
    # p95 and correlations do not average over batches: batched telemetry must
    # pool every token first, and come out as one pass over all of them does.
    cfg = ModelConfig.from_dict({
        **TINY, "global_layers": [1],
        "mixer": {"type": "cfc_v3", "d_inner": 48, "n_decay_heads": 4, "conv_kernel": 4,
                  "delta_aware": True, "a_min": 0.9, "a_max": 0.999, "period_max": 4096.0},
    })
    torch.manual_seed(0)
    model = build(cfg).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))
    inputs = torch.randint(0, 128, (5, 24), generator=torch.Generator().manual_seed(1))
    whole = gate_telemetry(model, inputs)
    batched = gate_telemetry(model, inputs, batch=2)
    assert len(whole) == len(batched) == 6
    for w, b in zip(whole, batched):
        assert w.keys() == b.keys()
        for key in w:
            assert b[key] == pytest.approx(w[key], rel=1e-5, abs=1e-6), key
    # Perturbed gates move per token: a nonzero velocity and within-head correlation.
    assert whole[0]["gamma_abs_mean"] > 0 and -1 <= whole[0]["corr_beta_a_head"] <= 1
