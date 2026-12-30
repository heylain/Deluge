### Task 7: Stage 2 diagnostic probes and `scripts/m2_s2_analysis.py`

**Files:**
- Modify: `deluge/eval/probes.py`
- Modify: `tests/test_probes.py`
- Create: `scripts/m2_s2_analysis.py`
- Create: `tests/test_m2_s2_analysis.py`

**Interfaces:**
- Produces in `deluge/eval/probes.py`:
  - `clamped_attention_windows(model, window: int)`: `@contextmanager` setting `layer.window = window` on any attention mixer whose `layer.window is None` (global layer), restoring every original `window` in `finally`.
  - `overwrite_trial(haystack, stale_ids, updated_ids, first_prefix, first_suffix, update_prefix, update_suffix, query, d_first, d_update, with_keys, answer_ids, length=4096) -> Tuple[np.ndarray, np.ndarray, np.ndarray]`:
    - `with_keys: bool`; `d_first > d_update`; `answer_ids` is the 5-digit sequence placed at the answer positions (either `updated_ids` when scoring `log p(updated)` or `stale_ids` when scoring `log p(stale)`).
    - When `with_keys` is `True`, places `first_block` (`first_prefix + stale_ids + first_suffix`) so its first digit sits `d_first` tokens before the answer's first digit, and `update_block` (`update_prefix + updated_ids + update_suffix`) so its first digit sits `d_update` tokens before the answer's first digit (raising `ValueError` whether `with_keys` is `True` or `False` if blocks overlap or fall out of `[0, query_start)` or haystack is too short).
  - `overwrite_gains(model, haystacks, stale_digits, updated_digits, first_prefix, first_suffix, update_prefix, update_suffix, query, d_first, d_update, batch, device) -> Tuple[float, float, float]`: returns `(gain_updated, gain_stale, gain_updated − gain_stale)` in nats/digit (`(log p_both − log p_none) / 5` for `updated` and for `stale`).
  - `gate_telemetry(model, inputs: torch.Tensor) -> List[Dict[str, Optional[float]]]`: per recurrent layer in block order, captures pre-normed input `x`, computes `a = exp(−mixer.decay(x))` (`[B, T, H]`), and when `hasattr(mixer, "write_gate")` also computes `beta = mixer.write_gate(x)` (`beta_mean`, `beta_p95`, `corr_beta_a` Pearson correlation across flattened `(B·T·H)` tokens/heads, `0.0` if variance `< 1e-12`) and `gamma = mixer.velocity(x).abs()` (`gamma_abs_mean`, `gamma_abs_p95`, `omega_bias_abs = tanh(mixer.W_omega.bias.float()).abs().mean()`); returns `None` for v0.3-only fields on v0.2 `CfC` (`G`).
- Produces `scripts/m2_s2_analysis.py` with modes: `trajectory`, `decays`, `context` (runs both full and `--clamped` / prints both full and block-8-clamped-to-512 tables), `passkey`, `overwrite` (distances `((384, 128), (1536, 256), (3072, 1024), (3584, 2048))`, full and clamped), and `gates`.

- [ ] **Step 1: Write the failing probe and analysis script tests**

Append to `tests/test_probes.py`:
```python
from deluge.eval.probes import (clamped_attention_windows, gate_telemetry,
                                overwrite_gains, overwrite_trial)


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
```

Create `tests/test_m2_s2_analysis.py` testing `scripts/m2_s2_analysis.py`'s CLI parsing, `run_config` mixer validation (`cfc` vs `cfc_v3` vs `cfc_delta`), and no-GPU `trajectory` / `decays` modes against exported runs:
```python
"""CLI, config guard, and no-GPU mode tests for scripts/m2_s2_analysis.py."""

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import m2_s2_analysis  # noqa: E402


def test_no_gpu_modes_print_reused_g_and_name_missing_v_and_m(capsys):
    m2_s2_analysis.main(["trajectory"])
    out = capsys.readouterr().out
    assert "G x3" in out and "m2-s2-vec-s1" in out
    m2_s2_analysis.main(["decays"])
    out2 = capsys.readouterr().out
    assert "G median" in out2 and "m2-s2-mat-s1" in out2


def test_run_config_refuses_mismatched_mixer(tmp_path, monkeypatch):
    results = tmp_path / "runs"
    (results / "m2-s2-vec-s1").mkdir(parents=True)
    (results / "m2-s2-vec-s1/final_eval.json").write_text(json.dumps({
        "mixer": "cfc_delta", "summary_sources": [], "global_layers": [1],
    }))
    monkeypatch.setattr(m2_s2_analysis, "RESULTS", results)
    queue = {"m2-s2-vec-s1": {"model": "configs/ablations/S2_cfc_v3.yaml"}}
    with pytest.raises(ValueError, match="mixer"):
        m2_s2_analysis.run_config("m2-s2-vec-s1", queue)
```

- [ ] **Step 2: Run pytest to verify failure**

Run: `.venv/bin/python -m pytest -q tests/test_probes.py tests/test_m2_s2_analysis.py`
Expected: FAIL (`ImportError`).

- [ ] **Step 3: Implement the new probes in `deluge/eval/probes.py` and `scripts/m2_s2_analysis.py`**

Append `clamped_attention_windows`, `overwrite_trial`, `overwrite_gains`, and `gate_telemetry` to `deluge/eval/probes.py`:
```python
from contextlib import contextmanager
from typing import Any, Optional


@contextmanager
def clamped_attention_windows(model, window: int):
    """Temporarily restrict every global attention layer (window is None) to window."""
    layers = [m for m in model.modules() if hasattr(m, "attention_probs")]
    saved = [layer.window for layer in layers]
    try:
        for layer in layers:
            if layer.window is None:
                layer.window = window
        yield
    finally:
        for layer, orig in zip(layers, saved):
            layer.window = orig


def overwrite_trial(
    haystack: np.ndarray,
    stale_ids: Sequence[int],
    updated_ids: Sequence[int],
    first_prefix: Sequence[int],
    first_suffix: Sequence[int],
    update_prefix: Sequence[int],
    update_suffix: Sequence[int],
    query: Sequence[int],
    d_first: int,
    d_update: int,
    with_keys: bool,
    answer_ids: Sequence[int],
    length: int = 4096,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two-write key-overwrite trial: stale key at d_first, updated key at d_update < d_first."""
    stale_ids, updated_ids, answer_ids, query = (
        list(stale_ids), list(updated_ids), list(answer_ids), list(query)
    )
    if any(len(x) != DIGITS for x in (stale_ids, updated_ids, answer_ids)):
        raise ValueError(f"keys and answer must each have {DIGITS} digits")
    if d_first <= d_update:
        raise ValueError(f"d_first ({d_first}) must exceed d_update ({d_update})")
    block1 = [*first_prefix, *stale_ids, *first_suffix]
    block2 = [*update_prefix, *updated_ids, *update_suffix]
    tail = query + answer_ids
    query_start = length + 1 - len(tail)
    ans_first = length + 1 - DIGITS
    start1 = ans_first - d_first - len(first_prefix)
    start2 = ans_first - d_update - len(update_prefix)
    if start1 < 0 or start1 + len(block1) > start2 or start2 + len(block2) > query_start:
        raise ValueError(
            f"blocks at d_first={d_first} ([{start1}, {start1 + len(block1)})) and "
            f"d_update={d_update} ([{start2}, {start2 + len(block2)})) overlap or do not fit "
            f"before query_start={query_start}"
        )
    fill = query_start - (len(block1) + len(block2) if with_keys else 0)
    if len(haystack) < fill:
        raise ValueError(f"the haystack has {len(haystack)} tokens; this trial needs {fill}")
    hay = np.asarray(haystack[:fill], dtype=np.int64)
    if with_keys:
        gap = start2 - (start1 + len(block1))
        body = np.concatenate([hay[:start1], block1, hay[start1:start1 + gap],
                               block2, hay[start1 + gap:]])
    else:
        body = hay
    sequence = np.concatenate([body, tail]).astype(np.int64)
    return sequence[:-1], sequence[1:], np.arange(length - DIGITS, length)


def overwrite_gains(
    model,
    haystacks: np.ndarray,
    stale_digits: np.ndarray,
    updated_digits: np.ndarray,
    first_prefix: Sequence[int],
    first_suffix: Sequence[int],
    update_prefix: Sequence[int],
    update_suffix: Sequence[int],
    query: Sequence[int],
    d_first: int,
    d_update: int,
    batch: int,
    device,
) -> Tuple[float, float, float]:
    """(gain_updated, gain_stale, gain_updated - gain_stale) in nats/digit."""
    n = len(haystacks)
    if len(stale_digits) != n or len(updated_digits) != n:
        raise ValueError("haystacks, stale_digits and updated_digits must have equal length")
    totals = {"updated": 0.0, "stale": 0.0}
    for first in range(0, n, batch):
        sl = slice(first, first + batch)
        for label, ans_rows in (("updated", updated_digits[sl]), ("stale", stale_digits[sl])):
            logp = {}
            for with_keys in (True, False):
                trials = [
                    overwrite_trial(h, s, u, first_prefix, first_suffix, update_prefix,
                                    update_suffix, query, d_first, d_update, with_keys, a)
                    for h, s, u, a in zip(haystacks[sl], stale_digits[sl],
                                          updated_digits[sl], ans_rows)
                ]
                inp, tgt, ans = (torch.from_numpy(np.stack(p)).to(device) for p in zip(*trials))
                logp[with_keys] = answer_logprob(model, inp, tgt, ans)
            totals[label] += (logp[True] - logp[False]).double().sum().item()
    g_u = totals["updated"] / (DIGITS * n)
    g_s = totals["stale"] / (DIGITS * n)
    return g_u, g_s, g_u - g_s


def gate_telemetry(model, inputs: torch.Tensor) -> List[Dict[str, Optional[float]]]:
    """Per recurrent layer: mean/p95 of a_t, beta_t, |gamma_t|, corr(beta_t, a_t), |tanh(b_omega)|."""
    layers = [m for m in model.modules() if hasattr(m, "decay")]
    captured: List[Tuple[Any, torch.Tensor]] = []

    def capture(module, args):
        captured.append((module, args[0].detach()))

    hooks = [layer.register_forward_pre_hook(capture) for layer in layers]
    try:
        with torch.no_grad():
            model(inputs, torch.zeros_like(inputs), "none")
    finally:
        for hook in hooks:
            hook.remove()

    out: List[Dict[str, Optional[float]]] = []
    with torch.no_grad():
        for module, x in captured:
            a = torch.exp(-module.decay(x)).flatten()
            entry: Dict[str, Optional[float]] = {
                "a_mean": a.mean().item(),
                "beta_mean": None,
                "beta_p95": None,
                "corr_beta_a": None,
                "gamma_abs_mean": None,
                "gamma_abs_p95": None,
                "omega_bias_abs": None,
            }
            if hasattr(module, "write_gate"):
                beta = module.write_gate(x).flatten()
                gamma_abs = module.velocity(x).abs().flatten()
                ba = beta - beta.mean()
                aa = a - a.mean()
                denom = (ba.pow(2).sum() * aa.pow(2).sum()).sqrt().item()
                entry.update({
                    "beta_mean": beta.mean().item(),
                    "beta_p95": torch.quantile(beta, 0.95).item(),
                    "corr_beta_a": (ba * aa).sum().item() / denom if denom > 1e-12 else 0.0,
                    "gamma_abs_mean": gamma_abs.mean().item(),
                    "gamma_abs_p95": torch.quantile(gamma_abs, 0.95).item(),
                    "omega_bias_abs": torch.tanh(module.W_omega.bias.float()).abs().mean().item(),
                })
            out.append(entry)
    return out
```

Create `scripts/m2_s2_analysis.py`:

```python
#!/usr/bin/env python
"""M2 stage 2's reported measures (design §8): read beside the S2 verdict, not part of it."""

import os

os.environ["HF_HUB_DISABLE_XET"] = "1"

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402
from contextlib import contextmanager  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Dict, List, Sequence, Tuple  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deluge.config import MIXER_TYPES, load_model_config  # noqa: E402
from deluge.eval import probes  # noqa: E402
from deluge.eval.m1 import repeated_runs  # noqa: E402
from deluge.eval.m2_s2 import S2_GLOB, S2_MAT, S2_VEC  # noqa: E402
from deluge.local.queue import load_queue  # noqa: E402
from deluge.model import build  # noqa: E402
from deluge.train.monitors import SUBSET_PIECES  # noqa: E402

RESULTS = ROOT / "docs/results/runs"
QUEUE = ROOT / "configs/local/runs.yaml"
HELDOUT = Path("~/.local/share/deluge-local/data/heldout.bin").expanduser()
ARMS = {"G": S2_GLOB, "V": S2_VEC, "M": S2_MAT}
EXTRA = "?"
DEVICE = "cuda"
PIECE_LEN = 4097
TARGET = 3584
CONTEXTS = (0, 256, 512, 1024, 2048, 3584)
DISTANCES = (256, 1024, 2048, 3584)
OVERWRITE_PAIRS = ((384, 128), (1536, 256), (3072, 1024), (3584, 2048))
GATE_PIECES = 16
METRICS = {"subset_loss": "subset", "loss_0_512": "[0, 512)",
           "loss_512_1536": "[512, 1536)", "loss_1536_4096": "[1536, 4096)"}

KEY = " The pass key is 00000. Remember it."
UPDATE_KEY = " Update: the pass key is now 00000. Remember it."
QUERY = " What is the pass key? The pass key is 00000"
TOKENIZER = "mistralai/Mistral-7B-v0.1"
TOKENIZER_REVISION = "27d67f1b5f57dc0953326b2601d68371d40ea8da"


def available(runs: Sequence[str], files: Sequence[str], queue=None) -> List[str]:
    found, missing = [], []
    for run in runs:
        absent = [name for name in files if not (RESULTS / run / name).exists()]
        if absent:
            missing.append(f"{run} (no {', '.join(absent)})")
        elif queue is not None and run not in queue:
            missing.append(f"{run} (not in {QUEUE.relative_to(ROOT)})")
        else:
            found.append(run)
    if missing:
        print("  missing, skipped: " + "; ".join(missing))
    return found


def cell(value, width: int = 10) -> str:
    return f"{'-':>{width}}" if value is None else f"{value:{width}.4f}"


def read_evals(run: str) -> Dict[int, Dict[str, float]]:
    with open(RESULTS / run / "evals.csv", newline="") as handle:
        return {int(row["step"]): {m: float(row[m]) if row[m] else math.nan for m in METRICS}
                for row in csv.DictReader(handle)}


def mode_trajectory(arms: Dict[str, Tuple[str, ...]]) -> None:
    print(f"trajectory: in-run evals (evals.csv, first {SUBSET_PIECES} pieces), mean over seeds")
    means, seeds = {}, {}
    for arm, runs in arms.items():
        found = available(runs, ("evals.csv",))
        if found:
            evals = [read_evals(run) for run in found]
            steps = sorted(set.intersection(*(set(e) for e in evals)))
            means[arm] = {step: {m: statistics.fmean(e[step][m] for e in evals)
                                 for m in METRICS} for step in steps}
            seeds[arm] = len(found)
    if not means:
        return
    gaps = [arm for arm in ("V", "M") if arm in means and "G" in means]
    steps = sorted(set().union(*means.values()))
    for metric, label in METRICS.items():
        print(f"  {label}")
        print("    step " + "".join(f"{f'{arm} x{seeds[arm]}':>10}" for arm in means)
              + "".join(f"{'G - ' + arm:>10}" for arm in gaps))
        for step in steps:
            values = {arm: means[arm][step][metric] for arm in means if step in means[arm]}
            gap = [values["G"] - values[arm] if "G" in values and arm in values else None
                   for arm in gaps]
            print(f"    {step:<5}" + "".join(cell(values.get(arm)) for arm in means)
                  + "".join(cell(g) for g in gap))


def mode_decays(arms: Dict[str, Tuple[str, ...]]) -> None:
    print("decays: memory 1 / (1 - a) per recurrent layer (final_eval.json), mean over seeds")
    memory = {}
    for arm, runs in arms.items():
        found = available(runs, ("final_eval.json",))
        if found:
            decays = [json.loads((RESULTS / run / "final_eval.json").read_text())["decay"]
                      for run in found]
            memory[arm] = {which: [statistics.fmean(1 / (1 - d[which][layer]) for d in decays)
                                   for layer in range(len(decays[0][which]))]
                           for which in ("median", "max")}
    if not memory:
        return
    print("    layer" + "".join(f"{arm + ' median':>12}{arm + ' longest':>12}" for arm in memory))
    for layer in range(max(len(m["median"]) for m in memory.values())):
        print(f"    {layer:<5}" + "".join(
            f"{m['median'][layer]:12.1f}{m['max'][layer]:12.1f}" if layer < len(m["median"])
            else f"{'-':>12}{'-':>12}" for m in memory.values()))


def local_queue() -> Dict[str, dict]:
    return {entry["name"]: entry for entry in load_queue(QUEUE)}


def run_config(run: str, queue: Dict[str, dict]):
    cfg = load_model_config(ROOT / queue[run]["model"])
    cfg_mixer = next(kind for kind, cls in MIXER_TYPES.items() if type(cfg.mixer) is cls)
    final = json.loads((RESULTS / run / "final_eval.json").read_text())
    recorded = (final.get("mixer"), tuple(final.get("summary_sources", [])),
                tuple(final.get("global_layers", [])))
    expected = (cfg_mixer, cfg.summary_sources, cfg.global_layers)
    if recorded != expected:
        raise ValueError(
            f"{queue[run]['model']} has mixer/summaries/global {expected}, "
            f"but the run recorded {recorded}"
        )
    return cfg


def load_run(run: str, cfg):
    from huggingface_hub import hf_hub_download
    export = json.loads((RESULTS / run / "export.json").read_text())
    path = hf_hub_download(export["hf_repo"], export["path"])
    model = build(cfg)
    import numpy._core.multiarray as multiarray
    allowed = [multiarray._reconstruct, np.ndarray, np.dtype, np.dtypes.UInt32DType]
    with torch.serialization.safe_globals(allowed):
        payload = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict({k.removeprefix("module."): v
                           for k, v in payload["state"]["model"].items()})
    return model.to(DEVICE).eval()


def gpu_runs(arms: Dict[str, Tuple[str, ...]]):
    queue = local_queue()
    found = [(arm, run) for arm, runs in arms.items()
             for run in available(runs, ("export.json", "final_eval.json"), queue)]
    checked, problems = [], []
    for arm, run in found:
        try:
            checked.append((arm, run, run_config(run, queue)))
        except ValueError as error:
            problems.append(f"{run}: {error}")
    if problems:
        sys.exit("refused before any download:" + "".join(f"\n  - {p}" for p in problems))
    return checked


@contextmanager
def evaluating():
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        yield


def pieces(heldout: Path, n: int) -> np.ndarray:
    tokens = np.memmap(heldout, dtype=np.uint16, mode="r")
    return np.asarray(tokens[:n * PIECE_LEN], dtype=np.int64).reshape(n, PIECE_LEN)


def print_header(columns: Sequence, unit: str) -> None:
    print(f"    {'run':<16}" + "".join(f"{c:>12}" for c in columns) + f"   ({unit})")


def print_row(run: str, values: Sequence) -> None:
    print(f"    {run:<16}" + "".join(cell(v, 12) for v in values), flush=True)


def print_means(table: Dict[str, Dict[str, list]]) -> None:
    for arm, runs in table.items():
        if arm in ARMS and runs:
            mean = [statistics.fmean(col) for col in zip(*runs.values())]
            print(f"    {f'{arm} mean of {len(runs)}':<16}" + "".join(cell(v, 12) for v in mean))


def tokenize_template(tokenizer, template: str, digits_rows: np.ndarray, by_digit: List[int]):
    def ids(text: str) -> List[int]:
        return tokenizer.encode(text, add_special_tokens=False).ids

    zeros = [by_digit[0]] * 5
    toks = ids(template)
    cut = next((i for i in range(len(toks) - 4) if toks[i:i + 5] == zeros), None)
    if cut is None:
        sys.exit(f"template does not tokenize with five single 0 tokens: {template!r}")
    prefix, suffix = toks[:cut], toks[cut + 5:]
    digit_ids = np.array(by_digit)[digits_rows]
    for row, expected in zip(digits_rows, digit_ids.tolist()):
        text = "".join(str(d) for d in row)
        if ids(template.replace("00000", text)) != prefix + expected + suffix:
            sys.exit(f"digits {text} did not tokenize cleanly inside {template!r}")
    return digit_ids, prefix, suffix


def load_tokenizer():
    try:
        from tokenizers import Tokenizer
    except ImportError:
        sys.exit("passkey/overwrite needs tokenizers: .venv-cuda/bin/pip install tokenizers==0.23.2")
    tokenizer = Tokenizer.from_pretrained(TOKENIZER, revision=TOKENIZER_REVISION)
    by_digit = [tokenizer.token_to_id(str(d)) for d in range(10)]
    if None in by_digit:
        sys.exit(f"{TOKENIZER} lacks single-token digits: {by_digit}")
    return tokenizer, by_digit


def mode_context(arms: Dict[str, Tuple[str, ...]], heldout: Path, batch: int) -> None:
    runs = gpu_runs(arms)
    if not runs:
        return
    data = pieces(heldout, SUBSET_PIECES)
    for clamp in (False, True):
        tag = "clamped block 8 to W=512 (recurrent carry)" if clamp else "as trained (block 8 global)"
        print(f"context ({tag}): loss on [{TARGET}, 4096), first {SUBSET_PIECES} pieces")
        print_header([f"K {k}" for k in CONTEXTS] + [f"512->{CONTEXTS[-1]}"], "nats")
        table: Dict[str, Dict[str, list]] = {}
        for arm, run, cfg in runs:
            model = load_run(run, cfg)
            ctx_mgr = probes.clamped_attention_windows(model, cfg.window) if clamp else contextmanager(lambda: (yield))()
            with ctx_mgr, evaluating():
                losses = probes.context_losses(model, data, CONTEXTS, TARGET, batch)
            del model
            torch.cuda.empty_cache()
            row = [losses[k] for k in CONTEXTS] + [losses[512] - losses[CONTEXTS[-1]]]
            table.setdefault(arm, {})[run] = row
            print_row(run, row)
        print_means(table)


def mode_passkey(arms: Dict[str, Tuple[str, ...]], heldout: Path, batch: int) -> None:
    runs = gpu_runs(arms)
    if not runs:
        return
    data = pieces(heldout, SUBSET_PIECES)
    digits = np.random.default_rng(0).integers(0, 10, size=(SUBSET_PIECES, 5))
    tok, by_digit = load_tokenizer()
    digit_ids, prefix, suffix = tokenize_template(tok, KEY, digits, by_digit)
    _, query, q_suf = tokenize_template(tok, QUERY, digits, by_digit)
    assert q_suf == []
    print(f"passkey: first {SUBSET_PIECES} pieces")
    print_header([f"d {d}" for d in DISTANCES], "nats/digit")
    table: Dict[str, Dict[str, list]] = {}
    for arm, run, cfg in runs:
        model = load_run(run, cfg)
        with evaluating():
            row = [probes.passkey_gain(model, data, digit_ids, prefix, suffix, query, d, batch, DEVICE)
                   for d in DISTANCES]
        del model
        torch.cuda.empty_cache()
        table.setdefault(arm, {})[run] = row
        print_row(run, row)
    print_means(table)


def distinct_key_pairs(n: int, seed: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    stale, updated = [], []
    while len(stale) < n:
        s = rng.integers(0, 10, size=5)
        u = rng.integers(0, 10, size=5)
        if not np.array_equal(s, u):
            stale.append(s)
            updated.append(u)
    return np.stack(stale), np.stack(updated)


def mode_overwrite(arms: Dict[str, Tuple[str, ...]], heldout: Path, batch: int) -> None:
    runs = gpu_runs(arms)
    if not runs:
        return
    data = pieces(heldout, SUBSET_PIECES)
    stale_d, updated_d = distinct_key_pairs(SUBSET_PIECES)
    tok, by_digit = load_tokenizer()
    stale_ids, p1, s1 = tokenize_template(tok, KEY, stale_d, by_digit)
    updated_ids, p2, s2 = tokenize_template(tok, UPDATE_KEY, updated_d, by_digit)
    _, query, _ = tokenize_template(tok, QUERY, updated_d, by_digit)
    cols = [f"{d1}/{d2}:{k}" for d1, d2 in OVERWRITE_PAIRS for k in ("upd", "stl", "dif")]
    for clamp in (False, True):
        tag = "clamped W=512" if clamp else "as trained"
        print(f"overwrite ({tag}): (gain_updated, gain_stale, diff), {SUBSET_PIECES} pieces")
        print_header(cols, "nats/digit")
        table: Dict[str, Dict[str, list]] = {}
        for arm, run, cfg in runs:
            model = load_run(run, cfg)
            ctx_mgr = probes.clamped_attention_windows(model, cfg.window) if clamp else contextmanager(lambda: (yield))()
            row: List[float] = []
            with ctx_mgr, evaluating():
                for d1, d2 in OVERWRITE_PAIRS:
                    row.extend(probes.overwrite_gains(
                        model, data, stale_ids, updated_ids, p1, s1, p2, s2,
                        query, d1, d2, batch, DEVICE))
            del model
            torch.cuda.empty_cache()
            table.setdefault(arm, {})[run] = row
            print_row(run, row)
        print_means(table)


def mode_gates(arms: Dict[str, Tuple[str, ...]], heldout: Path, batch: int) -> None:
    runs = gpu_runs(arms)
    if not runs:
        return
    data = pieces(heldout, GATE_PIECES)
    keys = ("a_mean", "beta_mean", "beta_p95", "corr_beta_a",
            "gamma_abs_mean", "gamma_abs_p95", "omega_bias_abs")
    print(f"gates: per recurrent layer (0..8), first {GATE_PIECES} pieces")
    print(f"    {'run':<16}{'layer':>6}" + "".join(f"{k:>15}" for k in keys))
    for _, run, cfg in runs:
        model = load_run(run, cfg)
        acc = None
        for first in range(0, GATE_PIECES, batch):
            inp = torch.from_numpy(data[first:first + batch, :-1]).to(DEVICE)
            with evaluating():
                layers = probes.gate_telemetry(model, inp)
            w = len(inp)
            if acc is None:
                acc = [{k: (0.0 if layer[k] is not None else None) for k in keys}
                       for layer in layers]
            for total, layer in zip(acc, layers):
                for k in keys:
                    if layer[k] is not None and total[k] is not None:
                        total[k] += layer[k] * w
        del model
        torch.cuda.empty_cache()
        for idx, layer in enumerate(acc):
            vals = "".join(cell(None if layer[k] is None else layer[k] / GATE_PIECES, 15)
                           for k in keys)
            print(f"    {run:<16}{idx:>6}{vals}", flush=True)


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("mode", choices=["trajectory", "decays", "context",
                                         "passkey", "overwrite", "gates"])
    parser.add_argument("--heldout", type=Path, default=HELDOUT)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--run", action="append", default=[], metavar="ROLE=RUN")
    parser.add_argument("--extra", action="append", default=[], metavar="NAME")
    args = parser.parse_args(argv)

    roles = [role for runs in ARMS.values() for role in runs]
    reruns = dict(item.partition("=")[::2] for item in args.run)
    for role, name in reruns.items():
        if role not in roles:
            parser.error(f"--run {role}={name}: {role} is not one of {', '.join(roles)}")
        if not name.startswith("m2-"):
            parser.error(f"--run {role}={name}: a rerun must be an m2-* run")
    resolved = {role: reruns.get(role, role) for role in roles}
    repeated = repeated_runs(resolved)
    if repeated:
        parser.error("; ".join(repeated))
    read = {name: role for role, name in resolved.items()}
    for i, name in enumerate(args.extra):
        if name in read:
            parser.error(f"--extra {name}: already read for {read[name]}")
        if name in args.extra[:i]:
            parser.error(f"--extra {name}: given twice")
    arms = {arm: tuple(resolved[role] for role in runs) for arm, runs in ARMS.items()}
    arms.update({f"{EXTRA}{i}": (name,) for i, name in enumerate(args.extra, 1)})
    return args, arms


def main(argv=None) -> None:
    args, arms = parse(argv)
    for arm, runs in arms.items():
        if arm not in ARMS:
            print(f"reading {arm} = {runs[0]} (--extra: in no arm, never averaged)")
        elif runs != ARMS[arm]:
            print(f"reading {arm} = {', '.join(runs)} (--run)")
    if args.mode == "trajectory":
        mode_trajectory(arms)
    elif args.mode == "decays":
        mode_decays(arms)
    elif args.mode == "context":
        mode_context(arms, args.heldout, args.batch)
    elif args.mode == "passkey":
        mode_passkey(arms, args.heldout, args.batch)
    elif args.mode == "overwrite":
        mode_overwrite(arms, args.heldout, args.batch)
    else:
        mode_gates(arms, args.heldout, args.batch)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run both test suites and smoke the no-GPU modes**

Run:
```bash
.venv/bin/python -m pytest -q
.venv-cuda/bin/python -m pytest -q
.venv/bin/python scripts/m2_s2_analysis.py trajectory
.venv/bin/python scripts/m2_s2_analysis.py decays
```
Expected: PASS on both suites; `trajectory` and `decays` print `G`'s 3-seed tables and name `m2-s2-vec-*` / `m2-s2-mat-*` as missing.

- [ ] **Step 5: Commit**

```bash
git add deluge/eval/probes.py scripts/m2_s2_analysis.py tests/test_probes.py tests/test_m2_s2_analysis.py
git commit -m "m2: stage 2 overwrite, clamped-window, and gate telemetry probes"
```

---

