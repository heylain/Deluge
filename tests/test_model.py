"""The assembled model: its size, its starting loss, that it learns, and the
contracts the trainer and the evaluator call."""

import math
from contextlib import contextmanager
from pathlib import Path

import pytest
import torch

from deluge.config import ConfigError, ModelConfig, load_model_config
from deluge.model import build
from deluge.model.init import STD
from deluge.model.mixers import attention

REPO = Path(__file__).resolve().parents[1]
ARMS = ["A0_scan_only", "A1_conv_baseline", "A1_lru_baseline", "A0_transformer_baseline",
        "A2_chunk_summary", "A2_global_layer", "S2_cfc_v3", "S2_cfc_delta"]

TINY = dict(d_model=64, n_heads=4, n_kv_heads=2, head_dim=16, window=16, chunk=8,
            summary_sources=[], global_layers=[], vocab_size=128, tie_embeddings=True, n_units=1,
            n_sink=2, ffn={"type": "dense", "d_ff": 128}, mod=None, mtp=None)
TINY_MIXERS = {
    "cfc": {"type": "cfc", "d_inner": 48, "n_decay_heads": 4, "conv_kernel": 4,
            "delta_aware": True, "a_min": 0.9, "a_max": 0.999},
    "lru": {"type": "lru", "d_inner": 48, "n_decay_heads": 4, "a_min": 0.9, "a_max": 0.999},
    "gated_conv": {"type": "gated_conv", "d_inner": 48, "conv_kernel": 3},
    "attention": {"type": "attention"},
    "cfc_v3": {"type": "cfc_v3", "d_inner": 48, "n_decay_heads": 4, "conv_kernel": 4,
               "delta_aware": True, "a_min": 0.9, "a_max": 0.999, "period_max": 4096.0},
    "cfc_delta": {"type": "cfc_delta", "d_inner": 48, "n_decay_heads": 4, "d_state": 8,
                  "conv_kernel": 4, "delta_aware": True, "a_min": 0.9, "a_max": 0.999,
                  "period_max": 4096.0},
}


def tiny(kind: str) -> ModelConfig:
    return ModelConfig.from_dict({**TINY, "mixer": TINY_MIXERS[kind]})


def tiny_a2(kind: str = "cfc", **overrides) -> ModelConfig:
    """Chunk summaries from the C slot before each attention block. Window 8
    and chunk 4 over T = 32, so most queries see summaries; two units, so the
    second unit runs on a stream the first unit's summaries have changed."""
    return ModelConfig.from_dict({**TINY, "mixer": TINY_MIXERS[kind], "window": 8,
                                  "chunk": 4, "n_units": 2, "summary_sources": [-1],
                                  **overrides})


def batch(seed: int = 1, time: int = 32):
    tokens = torch.randint(0, 128, (2, time + 1), generator=torch.Generator().manual_seed(seed))
    return tokens[:, :-1], tokens[:, 1:]


def arm(name: str) -> ModelConfig:
    return load_model_config(REPO / f"configs/ablations/{name}.yaml")


@pytest.mark.parametrize("name", ARMS)
def test_the_built_model_has_exactly_the_configured_parameters(name):
    # The M1 param match is made in config.py; it only holds if the modules
    # are what config.py costs. On the meta device: no memory, no init time.
    cfg = arm(name)
    with torch.device("meta"):
        model = build(cfg)
    assert sum(p.numel() for p in model.parameters()) == cfg.params().total


@pytest.mark.parametrize("name", ARMS)
def test_a_fresh_model_starts_near_the_uniform_loss(name):
    # ln V + sigma^2 / 2, with sigma = STD * sqrt(d_model) ~ 0.55 the logit SD a
    # tied std-0.02 embedding gives through a unit-RMS final norm: ~10.53 nats.
    # It sees only a stream dominated by the input embedding (output projections
    # near zero: 15.3 nats), a logit scale off by more than ~2x, and non-finite
    # values. The final norm hides the residual stream's scale, so it does not see
    # a gate that starts closed (the mixer-level gate test pins that) or a residual
    # branch that starts too loud (the depth-std check below pins that).
    cfg = arm(name)
    torch.manual_seed(0)
    model = build(cfg)
    tokens = torch.randint(0, cfg.vocab_size, (2, 129), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        loss, _ = model(tokens[:, :-1], tokens[:, 1:])
    expected = math.log(cfg.vocab_size) + (STD * math.sqrt(cfg.d_model)) ** 2 / 2
    assert abs(loss.item() - expected) < 0.3, f"{loss.item():.3f} against {expected:.3f}"

    # Spec §4.4: residual-branch output projections have std = STD / sqrt(2 * n_blocks).
    # Every model has exactly 2 * n_blocks output projections (mixer.W_out/W_o + ffn.W_down).
    # Without this check, breaking the depth scaling (e.g., using STD instead) passes
    # the suite: the final RMS norm fixes the logit SD whatever the residual stream is.
    target_std = STD / math.sqrt(2 * cfg.n_blocks)
    tolerance = 0.03  # within 3% relative
    output_projections = []
    for i, block in enumerate(model.blocks):
        # Mixer: W_out (CfC, LRU, gated conv) or W_o (attention)
        if hasattr(block.mixer, "W_out"):
            output_projections.append((i, "mixer", block.mixer.W_out.weight))
        elif hasattr(block.mixer, "W_o"):
            output_projections.append((i, "mixer", block.mixer.W_o.weight))
        # FFN: W_down
        output_projections.append((i, "ffn", block.ffn.W_down.weight))

    assert len(output_projections) == 2 * cfg.n_blocks, \
        f"Expected {2 * cfg.n_blocks} output projections, got {len(output_projections)}"
    for block_idx, component, proj in output_projections:
        actual_std = proj.float().std().item()
        error = abs(actual_std - target_std) / target_std
        assert error < tolerance, \
            f"Block {block_idx} {component}: std {actual_std:.6f} deviates {100*error:.1f}% from target {target_std:.6f}"


@pytest.mark.parametrize("kind", TINY_MIXERS)
def test_a_tiny_model_overfits_one_batch(kind):
    torch.manual_seed(0)
    model = build(tiny(kind))
    tokens = torch.randint(0, 128, (2, 33), generator=torch.Generator().manual_seed(1))
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    losses = []
    for _ in range(150):
        loss, _ = model(tokens[:, :-1], tokens[:, 1:])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < 0.1 * losses[0], f"{losses[0]:.3f} -> {losses[-1]:.3f}"


def test_per_token_losses_average_to_the_training_loss():
    model = build(tiny("cfc"))
    tokens = torch.randint(0, 128, (3, 33))
    loss, metrics = model(tokens[:, :-1], tokens[:, 1:])
    losses, stats = model(tokens[:, :-1], tokens[:, 1:], reduction="none")
    assert loss.ndim == 0 and metrics == {}
    assert losses.shape == (3, 32)
    torch.testing.assert_close(losses.mean(), loss)
    # Leading batch dimension on everything, so DataParallel can gather it:
    # 3 recurrent layers (C, C, C, A) of 4 decay heads.
    assert stats["decay_lambda"].shape == (3, 3, 4)
    assert stats["state_rms"].shape == (3, 3)


def test_the_monitors_read_the_initial_decay_grid():
    # W_f = 0 at init, so the mean lambda is softplus(b_f) whatever the input.
    model = build(tiny("cfc"))
    tokens = torch.randint(0, 128, (2, 33))
    _, stats = model(tokens[:, :-1], tokens[:, 1:], reduction="none")
    expected = torch.nn.functional.softplus(model.blocks[0].mixer.W_f.bias.float())
    torch.testing.assert_close(stats["decay_lambda"][0, 0], expected)


@pytest.mark.parametrize("kind", ["gated_conv", "attention"])
def test_arms_without_recurrent_state_report_no_monitors(kind):
    model = build(tiny(kind))
    tokens = torch.randint(0, 128, (2, 17))
    _, stats = model(tokens[:, :-1], tokens[:, 1:], reduction="none")
    assert stats == {}


def test_rejects_an_unknown_reduction():
    model = build(tiny("cfc"))
    tokens = torch.randint(0, 128, (1, 9))
    with pytest.raises(ValueError, match="reduction"):
        model(tokens[:, :-1], tokens[:, 1:], reduction="sum")


def test_no_weight_decay_names_the_conv_buffers_and_the_sinks():
    names = build(tiny("cfc")).no_weight_decay()
    assert "blocks.0.mixer.conv_buf0" in names
    assert {"blocks.3.mixer.sink_k", "blocks.3.mixer.sink_v"} <= set(names)
    assert all(n.endswith(("conv_buf0", "sink_k", "sink_v")) for n in names)


@pytest.mark.parametrize("name", ["A3_mod_delta_gap", "A4_mtp"])
def test_m2_stages_2_and_3_are_still_refused(name):
    # Built, they would silently drop MoD or the MTP head.
    with pytest.raises(NotImplementedError, match="MoD|MTP"):
        build(arm(name))


# ---- chunk summaries and the global layer (M2 stage 1) ---------------------- #

def test_the_summary_path_receives_gradient():
    torch.manual_seed(0)
    model = build(tiny_a2())
    assert model.summary_plan == {3: (2,), 7: (6,)}
    loss, _ = model(*batch())
    loss.backward()
    for i in (3, 7):
        mixer = model.blocks[i].mixer
        assert mixer.W_sk.weight.grad.abs().sum() > 0, i
        assert mixer.W_sv.weight.grad.abs().sum() > 0, i


def test_a2_reports_stats_for_every_recurrent_layer():
    # Every CfC layer, source or not: the stability rule reads them per layer,
    # and a source block that dropped its stats would go unjudged.
    torch.manual_seed(0)
    model = build(tiny_a2())
    inputs, targets = batch()
    with torch.no_grad():
        _, stats = model(inputs, targets, "none")
    assert stats["decay_lambda"].shape == (2, 3 * 2, 4)
    assert stats["state_rms"].shape == (2, 3 * 2)

    torch.manual_seed(1)
    a0 = build(tiny_a2(summary_sources=[]))
    missing, unexpected = model.load_state_dict(a0.state_dict(), strict=False)
    assert unexpected == []
    assert sorted(missing) == sorted(f"blocks.{i}.mixer.{name}.weight"
                                     for i in (3, 7) for name in ("W_sk", "W_sv"))
    with torch.no_grad():
        _, a2_stats = model(inputs, targets, "none")
        _, a0_stats = a0(inputs, targets, "none")
    # Unit 0's layers (block 2 the source) run before any summary is read, so
    # the source path must leave them exactly as A0's; later units differ
    # legitimately, as summaries change the residual stream.
    for key in ("decay_lambda", "state_rms"):
        assert torch.equal(a2_stats[key][:, :3], a0_stats[key][:, :3]), key


def test_no_position_sees_its_future_through_summaries():
    torch.manual_seed(0)
    model = build(tiny_a2())
    t0 = 20
    tokens = torch.randint(0, 128, (2, 33), generator=torch.Generator().manual_seed(1))
    changed = tokens.clone()
    changed[:, t0:] = (tokens[:, t0:] + 1) % 128    # inputs[:, t0:], targets[:, t0 - 1:]
    with torch.no_grad():
        before, _ = model(tokens[:, :-1], tokens[:, 1:], "none")
        after, _ = model(changed[:, :-1], changed[:, 1:], "none")
    torch.testing.assert_close(after[:, :t0 - 1], before[:, :t0 - 1])
    assert not torch.equal(after[:, t0 - 1:], before[:, t0 - 1:])


def test_only_the_named_attention_layer_is_global():
    with torch.device("meta"):
        model = build(arm("A2_global_layer"))
    assert model.blocks[7].mixer.window is None
    assert model.blocks[3].mixer.window == 512
    assert model.blocks[11].mixer.window == 512
    assert model.summary_plan == {}


@pytest.mark.parametrize("offset, why", [(-4, "attention block"), (-5, "before block 0")])
def test_a_summary_source_must_be_a_c_slot(offset, why):
    # -4 names the attention block of the unit before; -5 reaches past block 0
    # from the first unit's attention block (3).
    with pytest.raises(ConfigError, match=why):
        build(tiny_a2(summary_sources=[offset]))


def test_a_gated_conv_model_summarises_the_residual_stream_alone():
    # The gated conv has no state (config.py costs its summaries at d_model):
    # no source block, and each attention block reads x-hat alone.
    torch.manual_seed(0)
    model = build(tiny_a2("gated_conv"))
    assert model.summary_plan == {3: (), 7: ()}
    assert model.blocks[3].mixer.W_sk.in_features == 64
    loss, _ = model(*batch())
    assert torch.isfinite(loss)


@contextmanager
def sdpa_backends_restored():
    """The first CUDA attention call pins SDPA to one backend for the process
    (attention.py); put the flags back, as a0_cuda_digest does, so CPU
    attention tests that run after this one keep the math backend."""
    be = torch.backends.cuda
    flags = (be.flash_sdp_enabled(), be.math_sdp_enabled(),
             be.cudnn_sdp_enabled(), be.mem_efficient_sdp_enabled())
    pinned = attention._pinned
    try:
        yield
    finally:
        be.enable_flash_sdp(flags[0])
        be.enable_math_sdp(flags[1])
        be.enable_cudnn_sdp(flags[2])
        be.enable_mem_efficient_sdp(flags[3])
        attention._pinned = pinned


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_a2_trains_a_step_under_fp16_autocast():
    # norm_h returns fp32, x-hat is fp32 and W_sk runs in fp16: a dtype
    # mismatch in the summary concat or the key concat would crash only here.
    with sdpa_backends_restored():
        torch.manual_seed(0)
        model = build(tiny_a2()).cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        scaler = torch.amp.GradScaler("cuda")
        inputs, targets = (t.cuda() for t in batch())
        with torch.autocast("cuda", dtype=torch.float16):
            loss, _ = model(inputs, targets)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        assert torch.isfinite(loss)
        for name, p in model.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
        scaler.step(optimizer)
        scaler.update()


def test_cfc_delta_places_s0_in_no_weight_decay_and_reports_4d_state_rms():
    model = build(tiny("cfc_delta"))
    names = model.no_weight_decay()
    assert "blocks.0.mixer.S0" in names
    assert "blocks.0.mixer.conv_buf0" in names
    inputs, targets = batch()
    losses, stats = model(inputs, targets, "none")
    assert losses.shape == (2, 32)
    assert stats["decay_lambda"].shape == (2, 3, 4)
    assert stats["state_rms"].shape == (2, 3) and torch.isfinite(stats["state_rms"]).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("kind", ["cfc_v3", "cfc_delta"])
def test_s2_mixers_train_a_step_under_fp16_autocast(kind):
    with sdpa_backends_restored():
        torch.manual_seed(0)
        model = build(tiny(kind)).cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        scaler = torch.amp.GradScaler("cuda")
        inputs, targets = (t.cuda() for t in batch())
        with torch.autocast("cuda", dtype=torch.float16):
            loss, _ = model(inputs, targets)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        assert torch.isfinite(loss)
        for name, p in model.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"{kind}: {name}"
        scaler.step(optimizer)
        scaler.update()
