"""A0's diagnosis (M1 design 8.3): is a stable-but-behind CfC a bug or a property?

An experiment script, run once by hand on a local GPU after batch 1; its
results and their reading are in docs/results/m1.md, "A0 diagnosis". It reads
the exported checkpoints (docs/results/runs/<run>/export.json names them on
Hugging Face) and the dataset's heldout.bin, and writes nothing to the repo.

    python scripts/m1_a0_diagnosis.py --heldout data/heldout.bin all

Every mode evaluates the first SUBSET_PIECES held-out pieces (the in-run eval
subset) in eval mode, without grad, under the fp16 autocast the runs trained
with:

  scan      head_chunked_scan against a float64 token-by-token loop: on the
            real activations of every CfC layer of m1-a0-cfc-s1 at T = 4096,
            and on synthetic trained-like decays, forwards and backwards
  context   loss on positions [3584, 4096) given K tokens before 3584, for
            each A0 run: how far back each model draws on its context
  position  CfC s1 minus the transformer by 512-token block, and the same by
            position within the scan's 64-token tile (a broken carry between
            tiles would show there)
  heads     per CfC layer and decay head of m1-a0-cfc-s1: the memory
            1 / (1 - a) at the geometric-mean a, and the mean |gate|

hf_xet hung on these checkpoints on the owner's machine; HF_HUB_DISABLE_XET=1
downloads them over plain HTTP.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deluge.config import load_model_config  # noqa: E402
from deluge.kernels.head_scan import head_chunked_scan  # noqa: E402
from deluge.model import build  # noqa: E402
from deluge.model.mixers import cfc as cfc_module  # noqa: E402
from deluge.train.monitors import SUBSET_PIECES  # noqa: E402

PIECE_LEN = 4097
RUNS = ("m1-a0-cfc-s1", "m1-a0-cfc-s2", "m1-a0-xfmr")
CONFIG = {"cfc": "configs/ablations/A0_scan_only.yaml",
          "attention": "configs/ablations/A0_transformer_baseline.yaml"}
CONTEXTS = (0, 128, 256, 512, 768, 1024, 1536, 2048, 3072, 3584)
TARGET = 3584                     # the last 512 positions of a 4096 sequence


def load_run(run: str):
    """(model on cuda in eval mode, mixer) for an exported A0 run."""
    from huggingface_hub import hf_hub_download
    results = ROOT / "docs/results/runs" / run
    mixer = json.loads((results / "final_eval.json").read_text())["mixer"]
    export = json.loads((results / "export.json").read_text())
    path = hf_hub_download(export["hf_repo"], export["path"])
    model = build(load_model_config(ROOT / CONFIG[mixer]))
    # weights_only, with numpy's array rebuild allowed: the checkpoint's RNG
    # state holds numpy arrays, and nothing else may unpickle.
    import numpy._core.multiarray as multiarray
    allowed = [multiarray._reconstruct, np.ndarray, np.dtype, np.dtypes.UInt32DType]
    with torch.serialization.safe_globals(allowed):
        payload = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict({k.removeprefix("module."): v
                           for k, v in payload["state"]["model"].items()})
    return model.cuda().eval(), mixer


def pieces(heldout: Path, n: int) -> np.ndarray:
    tokens = np.memmap(heldout, dtype=np.uint16, mode="r")
    return np.asarray(tokens[:n * PIECE_LEN], dtype=np.int64).reshape(n, PIECE_LEN)


def token_losses(model, window: np.ndarray) -> torch.Tensor:
    """Per-token loss [batch, len - 1] for windows of tokens [batch, len]."""
    x = torch.from_numpy(window[:, :-1]).cuda()
    y = torch.from_numpy(window[:, 1:]).cuda()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        losses, _ = model(x, y, "none")
    return losses.float()


def mean_by_position(model, data: np.ndarray, batch: int) -> np.ndarray:
    total = torch.zeros(PIECE_LEN - 1, dtype=torch.float64, device="cuda")
    for i in range(0, len(data), batch):
        total += token_losses(model, data[i:i + batch]).double().sum(0)
    return (total / len(data)).cpu().numpy()


def sequential64(log_a, bv, h0):
    """The recurrence token by token in float64, per-head log_a broadcast."""
    a = log_a.double().exp().repeat_interleave(bv.shape[-1] // log_a.shape[-1], dim=-1)
    h, out = h0.double(), torch.empty(bv.shape, dtype=torch.float64, device=bv.device)
    for t in range(bv.shape[1]):
        h = a[:, t] * h + bv[:, t].double()
        out[:, t] = h
    return out


def mode_scan(heldout: Path) -> None:
    print("scan: real activations of m1-a0-cfc-s1, 2 pieces, T = 4096")
    model, _ = load_run("m1-a0-cfc-s1")
    original, rows = cfc_module.head_chunked_scan, []

    def checked(log_a, bv, h0, chunk):
        states, last = original(log_a, bv, h0, chunk)
        reference = sequential64(log_a, bv, h0)
        error = (states.double() - reference).abs()
        by_tile = error.amax(dim=(0, 2)).view(-1, chunk).amax(1)
        relative = (error.max() / reference.pow(2).mean().sqrt()).item()
        rows.append((relative, by_tile[0].item(), by_tile[-1].item()))
        return states, last

    cfc_module.head_chunked_scan = checked
    try:
        token_losses(model, pieces(heldout, 2))
    finally:
        cfc_module.head_chunked_scan = original
    for layer, (relative, first, last) in enumerate(rows):
        print(f"  layer {layer}: max error / state RMS {relative:.1e}; "
              f"max error in tile 0 {first:.1e}, tile 63 {last:.1e}")

    print("scan: synthetic decays, memories 1.1 to 60k tokens, T = 4096")
    generator = torch.Generator().manual_seed(0)
    batch, time, heads, per_head = 2, 4096, 12, 96
    memory = torch.tensor([1.1, 1.5, 2, 3, 5, 8, 20, 100, 500, 3000, 20000, 60000],
                          dtype=torch.float64)
    jitter = torch.exp(0.3 * torch.randn(batch, time, heads, generator=generator,
                                         dtype=torch.float64))
    log_a = (torch.log1p(-1 / memory) * jitter).cuda()
    scale = torch.sqrt(-torch.expm1(2 * log_a)).repeat_interleave(per_head, -1)
    bv = torch.randn(batch, time, heads * per_head, generator=generator,
                     dtype=torch.float64).cuda() * scale
    h0 = torch.randn(batch, heads * per_head, generator=generator, dtype=torch.float64).cuda()
    reference = sequential64(log_a, bv, h0)
    la, v = log_a.float().requires_grad_(True), bv.float().requires_grad_(True)
    states, _ = head_chunked_scan(la, v, h0.float(), cfc_module.SCAN_CHUNK)
    rms = reference.view(batch, time, heads, per_head).pow(2).mean((0, 1, 3)).sqrt()
    error = (states.double() - reference).abs().view(batch, time, heads, per_head).amax((0, 1, 3))
    print(f"  forward: max error / state RMS {(error / rms).max().item():.1e} (worst head)")
    states[:, -1].sum().backward()
    got = v.grad[:, 0].view(batch, heads, per_head).mean(-1)[0].double()
    analytic = torch.exp(log_a[0, 1:].sum(0))
    print("  d h[4095] / d bv[0], per head, got vs analytic (exp of the summed log a):")
    for g, a in zip(got.tolist(), analytic.tolist()):
        if a > 1e-30:
            print(f"    {g:.4e}  {a:.4e}")


def mode_context(heldout: Path, batch: int) -> None:
    data = pieces(heldout, SUBSET_PIECES)
    print(f"context: loss on positions [{TARGET}, 4096) given K tokens before "
          f"{TARGET}; {SUBSET_PIECES} pieces")
    table = {}
    for run in RUNS:
        model, _ = load_run(run)
        table[run] = []
        for k in CONTEXTS:
            total = 0.0
            for i in range(0, len(data), batch):
                window = data[i:i + batch, TARGET - k:]
                total += token_losses(model, window)[:, -(4096 - TARGET):].double().sum().item()
            table[run].append(total / (len(data) * (4096 - TARGET)))
        del model
        torch.cuda.empty_cache()
    print("  K     " + "  ".join(f"{run:>13}" for run in RUNS))
    for i, k in enumerate(CONTEXTS):
        print(f"  {k:<5} " + "  ".join(f"{table[run][i]:13.4f}" for run in RUNS))
    for run in RUNS:
        gain = table[run][CONTEXTS.index(512)] - table[run][-1]
        print(f"  {run}: K 512 -> {CONTEXTS[-1]} gains {gain:.4f} nats")


def mode_position(heldout: Path, batch: int) -> None:
    data = pieces(heldout, SUBSET_PIECES)
    curves = {}
    for run in ("m1-a0-cfc-s1", "m1-a0-xfmr"):
        model, _ = load_run(run)
        curves[run] = mean_by_position(model, data, batch)
        del model
        torch.cuda.empty_cache()
    cfc, xfmr = curves["m1-a0-cfc-s1"], curves["m1-a0-xfmr"]
    print(f"position: m1-a0-cfc-s1 minus m1-a0-xfmr, {SUBSET_PIECES} pieces")
    for first in range(0, 4096, 512):
        block = slice(first, first + 512)
        print(f"  [{first:4d}, {first + 512:4d})  cfc {cfc[block].mean():.4f}  "
              f"xfmr {xfmr[block].mean():.4f}  gap {cfc[block].mean() - xfmr[block].mean():+.4f}")
    tile = cfc_module.SCAN_CHUNK
    profile = (cfc[512:] - xfmr[512:]).reshape(-1, tile).mean(0)
    print(f"  gap by position within the {tile}-token tile, positions >= 512: "
          f"mean {profile.mean():+.4f}, SD {profile.std():.4f}, "
          f"tile start (0-3) {profile[:4].mean():+.4f}, tile end (60-63) {profile[-4:].mean():+.4f}")


def mode_heads(heldout: Path, batch: int, n: int = 64) -> None:
    model, _ = load_run("m1-a0-cfc-s1")
    layers = [block.mixer for block in model.blocks if hasattr(block.mixer, "decay")]
    sums = [{"log_a": 0.0, "gate": 0.0, "tokens": 0} for _ in layers]

    def hook_for(i, mixer):
        def hook(module, args, output):
            x = args[0]
            heads = mixer.n_decay_heads
            gate = F.silu(mixer.W_g(x).float())
            sums[i]["log_a"] += (-mixer.decay(x)).double().sum((0, 1))
            sums[i]["gate"] += gate.abs().view(*gate.shape[:2], heads, -1).mean(-1).double().sum((0, 1))
            sums[i]["tokens"] += x.shape[0] * x.shape[1]
        return hook

    hooks = [m.register_forward_hook(hook_for(i, m)) for i, m in enumerate(layers)]
    try:
        data = pieces(heldout, n)
        for i in range(0, n, batch):
            token_losses(model, data[i:i + batch])
    finally:
        for hook in hooks:
            hook.remove()
    print(f"heads: m1-a0-cfc-s1, {n} pieces; memory = 1 / (1 - a) at the geometric-mean a")
    for i, s in enumerate(sums):
        memory = 1 / (1 - torch.exp(s["log_a"] / s["tokens"]))
        gate = s["gate"] / s["tokens"]
        print(f"  layer {i} memory " + " ".join(f"{m:7.1f}" for m in memory.tolist()))
        print(f"          |gate| " + " ".join(f"{g:7.3f}" for g in gate.tolist()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("mode", choices=["scan", "context", "position", "heads", "all"])
    parser.add_argument("--heldout", type=Path, required=True,
                        help="the dataset's heldout.bin (HeyLain/deluge-long4k)")
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args()
    modes = ["scan", "context", "position", "heads"] if args.mode == "all" else [args.mode]
    for mode in modes:
        if mode == "scan":
            mode_scan(args.heldout)
        elif mode == "context":
            mode_context(args.heldout, args.batch)
        elif mode == "position":
            mode_position(args.heldout, args.batch)
        else:
            mode_heads(args.heldout, args.batch)


if __name__ == "__main__":
    main()
