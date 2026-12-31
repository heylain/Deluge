"""Checkpoint durability: the host will kill this process without warning."""

import numpy as np
import pytest

from deluge.train.checkpoint import Checkpointer, TMP_PREFIX


class Box:
    def __init__(self, value=0.0):
        self.value = value

    def state_dict(self):
        return {"value": self.value}

    def load_state_dict(self, state):
        self.value = state["value"]


def test_round_trips_state(tmp_path):
    ckpt = Checkpointer(tmp_path)
    ckpt.save(7, {"box": Box(3.5)}, {"note": "hello"})

    restored = Box()
    payload = ckpt.load_latest({"box": restored})
    assert restored.value == 3.5
    assert payload["step"] == 7
    assert payload["meta"]["note"] == "hello"


def test_leaves_no_temporary_files_behind(tmp_path):
    ckpt = Checkpointer(tmp_path)
    ckpt.save(1, {"box": Box(1.0)})
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(TMP_PREFIX)]


def test_rotation_keeps_only_the_newest(tmp_path):
    ckpt = Checkpointer(tmp_path, keep_last=2)
    for step in range(5):
        ckpt.save(step, {"box": Box(float(step))})
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "step-000000003.pt", "step-000000004.pt"]


def test_rotation_never_deletes_the_last_checkpoint(tmp_path):
    ckpt = Checkpointer(tmp_path, keep_last=1)
    for step in range(3):
        ckpt.save(step, {"box": Box(float(step))})
    assert len(list(tmp_path.iterdir())) == 1
    assert ckpt.load_latest({"box": Box()})["step"] == 2


def test_rejects_keep_last_below_one(tmp_path):
    with pytest.raises(ValueError, match="keep_last"):
        Checkpointer(tmp_path, keep_last=0)


def test_a_corrupt_newest_checkpoint_falls_back_to_the_one_before(tmp_path):
    # 11 h of training is worth more than the last few minutes of it.
    ckpt = Checkpointer(tmp_path, keep_last=3)
    ckpt.save(1, {"box": Box(1.0)})
    ckpt.save(2, {"box": Box(2.0)})
    (tmp_path / "step-000000002.pt").write_bytes(b"truncated garbage")

    restored = Box()
    payload = ckpt.load_latest({"box": restored})
    assert payload["step"] == 1
    assert restored.value == 1.0


def test_a_checkpoint_missing_expected_state_is_skipped(tmp_path):
    ckpt = Checkpointer(tmp_path, keep_last=3)
    ckpt.save(1, {"box": Box(1.0), "opt": Box(9.0)})
    ckpt.save(2, {"box": Box(2.0)})          # written without the optimizer

    box, opt = Box(), Box()
    payload = ckpt.load_latest({"box": box, "opt": opt})
    assert payload["step"] == 1
    assert (box.value, opt.value) == (1.0, 9.0)


def test_returns_none_when_there_is_nothing_to_resume(tmp_path):
    assert Checkpointer(tmp_path).load_latest({"box": Box()}) is None


def test_resumes_from_a_read_only_seed_directory(tmp_path):
    # The Kaggle shape: the previous session's output is mounted as input.
    seed_dir = tmp_path / "input"
    Checkpointer(seed_dir).save(4, {"box": Box(4.0)})

    out = tmp_path / "working"
    restored = Box()
    payload = Checkpointer(out).load_latest({"box": restored}, search_dirs=[seed_dir])
    assert payload["step"] == 4 and restored.value == 4.0


def test_the_sessions_own_output_wins_over_the_seed_snapshot(tmp_path):
    seed_dir = tmp_path / "input"
    out = tmp_path / "working"
    Checkpointer(seed_dir).save(4, {"box": Box(40.0)})
    ckpt = Checkpointer(out)
    ckpt.save(4, {"box": Box(4.0)})

    restored = Box()
    ckpt.load_latest({"box": restored}, search_dirs=[seed_dir])
    assert restored.value == 4.0


def test_rng_state_is_restored(tmp_path):
    ckpt = Checkpointer(tmp_path)
    np.random.seed(0)
    ckpt.save(1, {"box": Box()})
    expected = np.random.randn(4)

    np.random.seed(12345)                    # drift the generator away
    ckpt.load_latest({"box": Box()})
    assert np.array_equal(np.random.randn(4), expected)
def test_newest_readable_skips_a_corrupt_newest(tmp_path):
    ckpt = Checkpointer(tmp_path, keep_last=3)
    ckpt.save(1, {"box": Box(1.0)})
    newest = ckpt.save(2, {"box": Box(2.0)})
    newest.write_bytes(b"not a checkpoint")
    step, path = ckpt.newest_readable()
    assert step == 1 and path.name == "step-000000001.pt"


def test_newest_readable_searches_seed_dirs(tmp_path):
    seed = Checkpointer(tmp_path / "seed")
    seed.save(5, {"box": Box(5.0)})
    step, _ = Checkpointer(tmp_path / "out").newest_readable([tmp_path / "seed"])
    assert step == 5


def test_newest_readable_is_none_when_nothing_loads(tmp_path):
    assert Checkpointer(tmp_path).newest_readable() is None


TINY_A2 = dict(d_model=64, n_heads=4, n_kv_heads=2, head_dim=16, window=8, chunk=4,
               summary_sources=[-1], global_layers=[], vocab_size=128,
               tie_embeddings=True, n_units=2, n_sink=2,
               ffn={"type": "dense", "d_ff": 128}, mod=None, mtp=None,
               mixer={"type": "cfc", "d_inner": 48, "n_decay_heads": 4, "conv_kernel": 4,
                      "delta_aware": True, "a_min": 0.9, "a_max": 0.999})


def test_a2_checkpoint_round_trips(tmp_path):
    # The batch stops and resumes every night: the summary projections must
    # come back with the rest of the model.
    torch = pytest.importorskip("torch")
    from deluge.config import ModelConfig
    from deluge.model import build

    cfg = ModelConfig.from_dict(TINY_A2)
    torch.manual_seed(0)
    model = build(cfg)
    torch.manual_seed(1)
    fresh = build(cfg)
    Checkpointer(tmp_path).save(1, {"model": model}, {})
    Checkpointer(tmp_path).load_latest({"model": fresh})

    for i in (3, 7):
        for name in ("W_sk", "W_sv"):
            assert torch.equal(getattr(fresh.blocks[i].mixer, name).weight,
                               getattr(model.blocks[i].mixer, name).weight), (i, name)
    tokens = torch.randint(0, 128, (2, 33), generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        expected, _ = model(tokens[:, :-1], tokens[:, 1:], "none")
        got, _ = fresh(tokens[:, :-1], tokens[:, 1:], "none")
    assert torch.equal(got, expected)


@pytest.mark.parametrize("mixer", [
    {"type": "cfc_v3", "d_inner": 48, "n_decay_heads": 4, "conv_kernel": 4,
     "delta_aware": True, "a_min": 0.9, "a_max": 0.999, "period_max": 4096.0},
    {"type": "cfc_delta", "d_inner": 48, "n_decay_heads": 4, "d_state": 8,
     "conv_kernel": 4, "delta_aware": True, "a_min": 0.9, "a_max": 0.999,
     "period_max": 4096.0},
])
def test_s2_checkpoint_round_trips(tmp_path, mixer):
    torch = pytest.importorskip("torch")
    from deluge.config import ModelConfig
    from deluge.model import build

    cfg = ModelConfig.from_dict({**TINY_A2, "summary_sources": [], "global_layers": [1],
                                 "mixer": mixer})
    torch.manual_seed(0)
    model = build(cfg)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))
    torch.manual_seed(1)
    fresh = build(cfg)
    Checkpointer(tmp_path).save(1, {"model": model}, {})
    Checkpointer(tmp_path).load_latest({"model": fresh})
    tokens = torch.randint(0, 128, (2, 33), generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        expected, _ = model(tokens[:, :-1], tokens[:, 1:], "none")
        got, _ = fresh(tokens[:, :-1], tokens[:, 1:], "none")
    assert torch.equal(got, expected)
    assert torch.equal(fresh.blocks[0].mixer.theta, model.blocks[0].mixer.theta)
