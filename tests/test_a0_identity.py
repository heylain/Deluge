"""A0 computes bit for bit what it did in M1.

M2 stage 1 reuses M1's CfC dev runs (m1-a1d-cfc-s1..3) as the A0 arm
(design S3, section 5.4). That is only sound while A0 -- window-only attention,
no summaries, no global layers -- computes exactly what it did then. The
fixtures store a sha256 of the loss and of every gradient (the dev model's
gradients are 440 MB, too big to commit; identity needs equality, not values),
made before stage 1 changed any model code. Do not regenerate them to make
this test pass.
"""

import hashlib
import json
from pathlib import Path
from typing import Any, Dict

import pytest
import torch

from deluge.config import load_model_config
from deluge.model import build
from deluge.model.mixers import attention

REPO = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).resolve().parent / "fixtures"
A0 = REPO / "configs/ablations/A0_scan_only.yaml"
VOCAB = 32_000

_NO_FIXTURE = ("no fixture for torch {v}: a torch upgrade breaks the identity premise "
               "itself, not just the fixture (A0 trained on 2.14.0+cu130), so do not "
               "just regenerate it")


def digest(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def a0_cpu_digest() -> Dict[str, Any]:
    old = torch.get_num_threads()
    torch.set_num_threads(4)  # CPU float results can depend on the thread count
    try:
        torch.manual_seed(1234)
        model = build(load_model_config(A0))
        x = torch.randint(0, VOCAB, (1, 1101), generator=torch.Generator().manual_seed(7))
        inputs, targets = x[:, :-1], x[:, 1:]
        loss, _ = model(inputs, targets)
        loss.backward()
        with torch.no_grad():
            losses, stats = model(inputs, targets, "none")
        return {
            "mean": float(loss.detach()),
            "loss": digest(loss),
            "grads": {n: digest(p.grad) for n, p in model.named_parameters()},
            "losses": digest(losses),
            "stats": {k: digest(v) for k, v in stats.items()},
        }
    finally:
        torch.set_num_threads(old)


def a0_cuda_digest() -> Dict[str, Any]:
    # The first CUDA attention call pins SDPA to one backend for the process
    # (attention.py); put the flags back so tests that run after this one on
    # the CPU keep the math backend.
    be = torch.backends.cuda
    flags = (be.flash_sdp_enabled(), be.math_sdp_enabled(),
             be.cudnn_sdp_enabled(), be.mem_efficient_sdp_enabled())
    pinned = attention._pinned
    try:
        torch.manual_seed(1234)
        model = build(load_model_config(A0)).cuda().eval()
        x = torch.randint(0, VOCAB, (1, 4097), generator=torch.Generator().manual_seed(7)).cuda()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            losses, _ = model(x[:, :-1], x[:, 1:], "none")
        return {"mean": float(losses.float().mean()), "losses": digest(losses.float())}
    finally:
        be.enable_flash_sdp(flags[0])
        be.enable_math_sdp(flags[1])
        be.enable_cudnn_sdp(flags[2])
        be.enable_mem_efficient_sdp(flags[3])
        attention._pinned = pinned


def test_a0_computes_exactly_what_it_did_in_m1():
    fixture = json.loads((FIXTURES / "a0_identity_cpu.json").read_text())
    assert torch.__version__ in fixture, _NO_FIXTURE.format(v=torch.__version__)
    expected, got = fixture[torch.__version__], a0_cpu_digest()
    assert got["loss"] == expected["loss"], (got["mean"], expected["mean"])
    assert got["grads"].keys() == expected["grads"].keys()
    for name, sha in expected["grads"].items():
        assert got["grads"][name] == sha, name
    assert got["losses"] == expected["losses"]
    assert got["stats"] == expected["stats"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_a0_dev_forward_on_cuda_is_bit_identical():
    path = FIXTURES / "a0_identity_cuda.json"
    if not path.exists():
        pytest.skip("no CUDA fixture: generation was not deterministic (ledger)")
    fixture = json.loads(path.read_text())
    assert torch.__version__ in fixture, _NO_FIXTURE.format(v=torch.__version__)
    assert a0_cuda_digest() == fixture[torch.__version__]
