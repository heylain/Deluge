"""A0 diagnosis (design 8.3): is the CfC hybrid's long-range gap a bug or a property?

Modes (all on heldout.bin pieces, eval mode, no grad, fp16 autocast as trained):
  scanparity CKPT        head_chunked_scan vs a float64 sequential loop, on the
                         real activations of every CfC layer at T = 4096
  positions  CKPT OUT    mean loss per position [4096] -> OUT.npy
  context    CKPT        loss on positions [3584, 4096) given K tokens of
                         context before 3584, K in KS
  heads      CKPT        per layer, per decay head: a, gate, readout weight
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/home/LAIN/dev/Deluge")
sys.path.insert(0, str(ROOT))

from deluge.config import load_model_config  # noqa: E402
from deluge.model import build  # noqa: E402
from deluge.model.mixers import cfc as cfc_mod  # noqa: E402
from deluge.kernels.reference.scan import input_scale  # noqa: E402

HELDOUT = ROOT / "data/smoke/heldout.bin"
PIECE = 4097
CONFIGS = {"cfc": ROOT / "configs/ablations/A0_scan_only.yaml",
           "attention": ROOT / "configs/ablations/A0_transformer_baseline.yaml"}
KS = [0, 128, 256, 512, 768, 1024, 1536, 2048, 3072, 3584]


def load(ckpt: str, kind: str):
    model = build(load_model_config(CONFIGS[kind]))
    # weights_only, with numpy's array rebuild allowed: the checkpoint's RNG
    # state holds numpy arrays; nothing else may unpickle.
    import numpy._core.multiarray as nm
    allowed = [nm._reconstruct, np.ndarray, np.dtype, np.dtypes.UInt32DType]
    with torch.serialization.safe_globals(allowed):
        payload = torch.load(ckpt, map_location="cpu", weights_only=True)
    state = payload["state"]["model"]
    state = {k.removeprefix("module."): v for k, v in state.items()}
    model.load_state_dict(state)
    return model.cuda().eval(), payload["step"]


def pieces(n: int, first: int = 0) -> np.ndarray:
    tokens = np.memmap(HELDOUT, dtype=np.uint16, mode="r")
    return np.asarray(tokens[first * PIECE:(first + n) * PIECE], dtype=np.int64).reshape(n, PIECE)


def losses(model, window: np.ndarray) -> torch.Tensor:
    x = torch.from_numpy(window[:, :-1]).cuda()
    y = torch.from_numpy(window[:, 1:]).cuda()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        out, _ = model(x, y, "none")
    return out.float()


def mode_positions(model, n, batch, out):
    data = pieces(n)
    total = torch.zeros(4096, dtype=torch.float64, device="cuda")
    for i in range(0, n, batch):
        total += losses(model, data[i:i + batch]).double().sum(0)
    arr = (total / n).cpu().numpy()
    np.save(out, arr)
    print(json.dumps({"n": n, "mean": float(arr.mean()),
                      "buckets": {"0-512": float(arr[:512].mean()),
                                  "512-1536": float(arr[512:1536].mean()),
                                  "1536-4096": float(arr[1536:].mean())}}))


def mode_context(model, n, batch):
    data = pieces(n)
    target = slice(3584, 4096)
    result = {}
    for k in KS:
        start = 3584 - k
        acc = 0.0
        for i in range(0, n, batch):
            window = data[i:i + batch, start:]
            acc += losses(model, window)[:, -512:].double().sum().item()
        result[k] = acc / (n * 512)
        print(f"K={k:5d}  loss[3584:4096] = {result[k]:.5f}", flush=True)
    print(json.dumps(result))


def mode_scanparity(model, n):
    data = pieces(n)
    original = cfc_mod.head_chunked_scan
    report = []

    def checked(log_a, bv, h0, chunk):
        states, last = original(log_a, bv, h0, chunk)
        la = log_a.double().repeat_interleave(bv.shape[-1] // log_a.shape[-1], dim=-1)
        a, v, h = la.exp(), bv.double(), h0.double()
        ref = torch.empty_like(v)
        for t in range(v.shape[1]):
            h = a[:, t] * h + v[:, t]
            ref[:, t] = h
        err = (states.double() - ref).abs()
        scale = ref.pow(2).mean().sqrt()
        # error by position within the 64-token tile and by tile index
        by_tile = err.amax(dim=(0, 2)).view(-1, 64).amax(1)
        report.append({"max_abs": err.max().item(), "rms_ref": scale.item(),
                       "max_rel_to_rms": (err.max() / scale).item(),
                       "worst_tile": int(by_tile.argmax()),
                       "tile0_max": by_tile[0].item(), "last_tile_max": by_tile[-1].item()})
        return states, last

    cfc_mod.head_chunked_scan = checked
    try:
        losses(model, data)
    finally:
        cfc_mod.head_chunked_scan = original
    for i, r in enumerate(report):
        print(f"layer {i}: " + json.dumps({k: (round(v, 8) if isinstance(v, float) else v)
                                           for k, v in r.items()}))


def mode_heads(model, n, batch):
    data = pieces(n)
    stats = {}
    hooks = []
    cfc_layers = [b.mixer for b in model.blocks if hasattr(b.mixer, "decay")]
    acc = [dict(a_sum=0, a2=0, la_sum=0, count=0, gate=0, ro=0, a_lo=0)
           for _ in cfc_layers]

    def hook_for(i, mixer):
        def hook(module, args, output):
            x = args[0]
            heads = mixer.n_decay_heads
            lam = mixer.decay(x)                                  # [B,T,H]
            a = torch.exp(-lam)
            gate = torch.nn.functional.silu(mixer.W_g(x).float())  # [B,T,D]
            per = gate.shape[-1] // heads
            g = gate.view(*gate.shape[:2], heads, per)
            s = acc[i]
            s["a_sum"] = s["a_sum"] + a.double().sum((0, 1))
            s["la_sum"] = s["la_sum"] + (-lam).double().sum((0, 1))
            s["a_lo"] = s["a_lo"] + (a < 0.5).double().sum((0, 1))
            s["gate"] = s["gate"] + g.abs().double().mean(-1).sum((0, 1))
            s["count"] += a.shape[0] * a.shape[1]
        return hook

    for i, m in enumerate(cfc_layers):
        hooks.append(m.register_forward_hook(hook_for(i, m)))
    try:
        for j in range(0, n, batch):
            losses(model, data[j:j + batch])
    finally:
        for h in hooks:
            h.remove()
    for i, m in enumerate(cfc_layers):
        s = acc[i]
        heads = m.n_decay_heads
        per = m.W_out.weight.shape[1] // heads
        w = m.W_out.weight.float().view(-1, heads, per).pow(2).sum((0, 2)).sqrt()
        a_geo = torch.exp(s["la_sum"] / s["count"])
        mem = 1 / (1 - a_geo)
        print(f"layer {i}:")
        print("  geo-mean a      ", " ".join(f"{v:.4f}" for v in a_geo.tolist()))
        print("  memory (tokens) ", " ".join(f"{v:7.1f}" for v in mem.tolist()))
        print("  frac a<0.5      ", " ".join(f"{v:.3f}" for v in (s["a_lo"] / s["count"]).tolist()))
        print("  mean |gate|     ", " ".join(f"{v:.3f}" for v in (s["gate"] / s["count"]).tolist()))
        print("  ||W_out|| head  ", " ".join(f"{v:.3f}" for v in w.tolist()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["scanparity", "positions", "context", "heads"])
    p.add_argument("ckpt")
    p.add_argument("--kind", choices=list(CONFIGS), default="cfc")
    p.add_argument("--n", type=int, default=488)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--out")
    a = p.parse_args()
    model, step = load(a.ckpt, a.kind)
    print(f"[diag] {a.mode} {a.kind} step {step} n={a.n}", flush=True)
    if a.mode == "positions":
        mode_positions(model, a.n, a.batch, a.out)
    elif a.mode == "context":
        mode_context(model, a.n, a.batch)
    elif a.mode == "scanparity":
        mode_scanparity(model, a.n)
    else:
        mode_heads(model, a.n, a.batch)


if __name__ == "__main__":
    main()
