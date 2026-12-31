#!/usr/bin/env python
"""M2 stage 2's reported measures (design 8): read beside the S2 verdict, not part of it.

    python scripts/m2_s2_analysis.py trajectory     # no GPU
    python scripts/m2_s2_analysis.py decays         # no GPU
    python scripts/m2_s2_analysis.py context   [--heldout PATH] [--batch N]
    python scripts/m2_s2_analysis.py passkey   [--heldout PATH] [--batch N]
    python scripts/m2_s2_analysis.py overwrite [--heldout PATH] [--batch N]
    python scripts/m2_s2_analysis.py gates     [--heldout PATH] [--batch N]
    python scripts/m2_s2_analysis.py MODE --run m2-s2-vec-s2=m2-s2-vec-s2-b
    python scripts/m2_s2_analysis.py MODE --extra rehearse-m2-vec

Run by hand once the batch has exported; its numbers are for the prose in
docs/results/m2.md, and it writes nothing. The arms are deluge/eval/m2_s2.py's:
G = m2-a2-glob-s1..3 (stage 1's, reused), V = m2-s2-vec-s1..3 (cfc_v3),
M = m2-s2-mat-s1..3 (cfc_delta). A run not exported yet -- or, for the GPU
modes, not in configs/local/runs.yaml -- is named as missing and skipped.

--run ROLE=RUN reads RUN in place of the run a role names, inside its arm, as
scripts/m2_verdict.py s2 does, so the measures come from the runs the verdict
judged: pass the verdict's --run flags here too. The rerun must be an m2-* run,
and no run stands in for two roles. --extra NAME also reads NAME, any exported
run (the GPU modes: listed in configs/local/runs.yaml), e.g. a rehearsal, as
?1, ?2, ...: in no arm, never averaged with anything. Both are repeatable, and
each mode starts by naming the runs they changed.

  trajectory  per in-run eval (evals.csv): each arm's subset loss and position
              buckets, mean over its seeds, and the gaps G - V and G - M
  decays      per recurrent layer (final_eval.json): the memory 1 / (1 - a) of
              the median and of the longest head, mean over seeds
  context     every run: the loss on positions [3584, 4096) given only the K
              tokens before 3584, on the first SUBSET_PIECES held-out pieces,
              as trained and with block 8 clamped to the model's window (512),
              so far context reaches it through the recurrent state alone
  passkey     every run: stage 1's probe, unchanged -- the nats per digit a
              5-digit key buys d tokens before the query, digits from
              default_rng(0)
  overwrite   every run: a key written d1 tokens before the query, then
              rewritten d2 < d1 before it, as trained and clamped; per (d1, d2)
              the gain on the updated value, on the stale one, and their
              difference: amnesia (0, 0), superposition (+c, +c), targeted
              erasure (+c, 0). Each trial's two values differ in every digit.
  gates       every run, per recurrent layer, on GATE_PIECES pieces: mean decay
              a; for V and M the write gate beta (mean, p95, correlation with a
              pooled over heads and within heads), |gamma| (mean, p95) and
              |tanh(b_omega)|; G has none of those

The GPU modes build each model from its run's `model:` config in
configs/local/runs.yaml and load the checkpoint export.json names on the Hub
(HF_HUB_DISABLE_XET=1: hf_xet hung on this machine), each run once, in eval
mode, without grad, under the fp16 autocast the runs trained with. Every run's
config is checked against the mixer and arm it recorded before anything is
downloaded, and each run's rows print as soon as it is measured, so a failed
download loses no run already measured.

passkey and overwrite tokenize their sentences with the dataset's tokenizer
(provenance.json), which needs the tokenizers package; .venv-cuda lacks it:
    .venv-cuda/bin/pip install tokenizers==0.23.2
"""

import os

os.environ["HF_HUB_DISABLE_XET"] = "1"    # read when huggingface_hub is imported; an
                                           # inherited 0 or empty would bring xet back

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402
from contextlib import contextmanager, nullcontext  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Callable, Dict, List, Optional, Sequence, Tuple  # noqa: E402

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
EXTRA = "?"                       # --extra runs are ?1, ?2, ...: in no arm
DEVICE = "cuda"
PIECE_LEN = 4097
TARGET = 3584                     # the last 512 positions of a 4096 sequence
CONTEXTS = (0, 256, 512, 1024, 2048, 3584)
DISTANCES = (256, 1024, 2048, 3584)
# (d1, d2): the first write d1 tokens before the answer, the update d2. The
# last pair puts both writes beyond the 3 x 512 stacked-window cone (design 8).
OVERWRITE_PAIRS = ((384, 128), (1536, 256), (3072, 1024), (3584, 2048))
GATE_PIECES = 16
# evals.csv columns and how the tables name them.
METRICS = {"subset_loss": "subset", "loss_0_512": "[0, 512)",
           "loss_512_1536": "[512, 1536)", "loss_1536_4096": "[1536, 4096)"}

# The probe texts, fixed before the batch (design 13). Each "00000" is where a
# trial's digits go. KEY and QUERY are stage 1's passkey sentences, unchanged.
KEY = " The pass key is 00000. Remember it."
UPDATE_KEY = " Update: the pass key is now 00000. Remember it."
QUERY = " What is the pass key? The pass key is 00000"
TOKENIZER = "mistralai/Mistral-7B-v0.1"
TOKENIZER_REVISION = "27d67f1b5f57dc0953326b2601d68371d40ea8da"


def available(runs: Sequence[str], files: Sequence[str], queue=None) -> List[str]:
    """The runs with every one of files in docs/results/runs/<run>/ (and, given
    the local queue, an entry there); prints the others as missing."""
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
    """step -> METRICS, from the run's evals.csv; an empty cell reads as NaN."""
    with open(RESULTS / run / "evals.csv", newline="") as handle:
        return {int(row["step"]): {m: float(row[m]) if row[m] else math.nan for m in METRICS}
                for row in csv.DictReader(handle)}


def mode_trajectory(arms: Dict[str, Tuple[str, ...]]) -> None:
    print(f"trajectory: in-run evals (evals.csv, the first {SUBSET_PIECES} held-out "
          f"pieces), mean over each arm's seeds")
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
    print("decays: memory 1 / (1 - a) per recurrent layer, a the median and the longest "
          "head's (final_eval.json), mean over seeds")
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
    """The run's model config, from its configs/local/runs.yaml entry. Raises
    ValueError unless the config's mixer, summaries and global layers are the
    ones the run recorded: G, V and M differ in the mixer, and a checkpoint
    loaded into another arm's model would fail late or, where shapes agree,
    not at all."""
    cfg = load_model_config(ROOT / queue[run]["model"])
    mixer = next(kind for kind, cls in MIXER_TYPES.items() if type(cfg.mixer) is cls)
    final = json.loads((RESULTS / run / "final_eval.json").read_text())
    recorded = (final.get("mixer"), tuple(final.get("summary_sources", [])),
                tuple(final.get("global_layers", [])))
    expected = (mixer, cfg.summary_sources, cfg.global_layers)
    if recorded != expected:
        raise ValueError(f"{queue[run]['model']} has (mixer, summary_sources, "
                         f"global_layers) {expected}, but the run recorded {recorded}")
    return cfg


def load_run(run: str, cfg):
    """The exported run's model on DEVICE in eval mode, built from cfg
    (run_config), the checkpoint loaded as scripts/m2_a2_analysis.py loads it."""
    from huggingface_hub import hf_hub_download
    export = json.loads((RESULTS / run / "export.json").read_text())
    path = hf_hub_download(export["hf_repo"], export["path"])
    model = build(cfg)
    # weights_only, with numpy's array rebuild allowed: the checkpoint's RNG
    # state holds numpy arrays, and nothing else may unpickle.
    import numpy._core.multiarray as multiarray
    allowed = [multiarray._reconstruct, np.ndarray, np.dtype, np.dtypes.UInt32DType]
    with torch.serialization.safe_globals(allowed):
        payload = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict({k.removeprefix("module."): v
                           for k, v in payload["state"]["model"].items()})
    return model.to(DEVICE).eval()


def gpu_runs(arms: Dict[str, Tuple[str, ...]]):
    """(arm, run, config) for each run of arms that can be loaded; names the
    rest. Every run's config is checked before anything is downloaded, so a
    wrong one costs no measured run: exits naming each."""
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


def each_model(runs, measure: Callable) -> None:
    """measure(arm, run, cfg, model) for each run, its model loaded once and
    freed before the next."""
    for arm, run, cfg in runs:
        model = load_run(run, cfg)
        measure(arm, run, cfg, model)
        del model
        torch.cuda.empty_cache()


@contextmanager
def evaluating():
    """No grad, fp16 autocast: as the runs trained and m1_a0_diagnosis.py evaluates."""
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        yield


def framed(model, cfg, clamp: bool):
    """Block 8 as trained, or clamped to the model's own window."""
    return probes.clamped_attention_windows(model, cfg.window) if clamp else nullcontext()


FRAMES = ((False, ""), (True, " W512"))        # (clamp, row-label suffix)


def pieces(heldout: Path, n: int) -> np.ndarray:
    tokens = np.memmap(heldout, dtype=np.uint16, mode="r")
    return np.asarray(tokens[:n * PIECE_LEN], dtype=np.int64).reshape(n, PIECE_LEN)


def print_header(columns: Sequence, unit: str, width: int = 12) -> None:
    print(f"    {'run':<20}" + "".join(f"{c:>{width}}" for c in columns) + f"   ({unit})")


def print_row(label: str, values: Sequence, width: int = 12) -> None:
    """One row, as soon as it is measured: a later run that fails loses
    nothing already printed."""
    print(f"    {label:<20}" + "".join(cell(v, width) for v in values), flush=True)


def print_means(table: Dict[str, Dict[str, list]], suffix: str = "", width: int = 12) -> None:
    """Each arm's mean over the runs it has (table: arm -> run -> one value per
    column); never the --extra runs', which share no arm."""
    for arm, runs in table.items():
        if arm in ARMS and runs:
            mean = [statistics.fmean(column) for column in zip(*runs.values())]
            print_row(f"{arm} mean of {len(runs)}{suffix}", mean, width)


def load_tokenizer():
    """(tokenizer, the ids of the single-token digits 0-9). Exits if the
    tokenizers package is missing or a digit is not one token."""
    try:
        from tokenizers import Tokenizer
    except ImportError:
        sys.exit("passkey and overwrite need tokenizers: "
                 ".venv-cuda/bin/pip install tokenizers==0.23.2")
    tokenizer = Tokenizer.from_pretrained(TOKENIZER, revision=TOKENIZER_REVISION)
    by_digit = [tokenizer.token_to_id(str(d)) for d in range(10)]
    if None in by_digit:
        sys.exit(f"{TOKENIZER} has no single-token digit for each of 0-9: {by_digit}")
    return tokenizer, by_digit


def template_tokens(tokenizer, by_digit: List[int], template: str, digits: np.ndarray):
    """(digit ids [n, 5], prefix, suffix): template's ids cut around its five
    "0" tokens. Exits unless every row of digits, written into the template in
    place of 00000, comes out as exactly prefix + its five digit ids + suffix --
    for QUERY, suffix is empty and prefix is the query."""
    def ids(text: str) -> List[int]:
        return tokenizer.encode(text, add_special_tokens=False).ids

    zeros, toks = [by_digit[0]] * 5, ids(template)
    cut = next((i for i in range(len(toks) - 4) if toks[i:i + 5] == zeros), None)
    if cut is None:
        sys.exit(f"{template!r} does not tokenize with five single 0 tokens: {toks}")
    prefix, suffix = toks[:cut], toks[cut + 5:]
    digit_ids = np.array(by_digit)[digits]
    for row, expected in zip(digits, digit_ids.tolist()):
        text = "".join(str(d) for d in row)
        if ids(template.replace("00000", text)) != prefix + expected + suffix:
            sys.exit(f"the key {text} does not tokenize as five single digits in place "
                     f"of 00000 in {template!r}")
    return digit_ids, prefix, suffix


def query_tokens(tokenizer, by_digit: List[int], digits: np.ndarray) -> List[int]:
    _, query, suffix = template_tokens(tokenizer, by_digit, QUERY, digits)
    if suffix:
        sys.exit(f"{QUERY!r} must end on its digits, but {suffix} follow them")
    return query


def mode_context(arms: Dict[str, Tuple[str, ...]], heldout: Path, batch: int) -> None:
    print(f"context: loss on positions [{TARGET}, 4096) given only the K tokens before "
          f"{TARGET}; the first {SUBSET_PIECES} pieces; 'W512' rows with block 8 clamped "
          f"to the window")
    runs = gpu_runs(arms)
    if not runs:
        return
    data = pieces(heldout, SUBSET_PIECES)
    print_header([f"K {k}" for k in CONTEXTS] + [f"512->{CONTEXTS[-1]}"],
                 "nats; the last column is the gain from K 512 to the whole piece")
    tables: Dict[str, Dict[str, Dict[str, list]]] = {suffix: {} for _, suffix in FRAMES}

    def measure(arm, run, cfg, model):
        for clamp, suffix in FRAMES:
            with framed(model, cfg, clamp), evaluating():
                losses = probes.context_losses(model, data, CONTEXTS, TARGET, batch)
            row = [losses[k] for k in CONTEXTS] + [losses[512] - losses[CONTEXTS[-1]]]
            tables[suffix].setdefault(arm, {})[run] = row
            print_row(run + suffix, row)

    each_model(runs, measure)
    for suffix, table in tables.items():
        print_means(table, suffix)


def mode_passkey(arms: Dict[str, Tuple[str, ...]], heldout: Path, batch: int) -> None:
    print(f"passkey: (log p of the 5 digits with the key - without) / 5, the key's first "
          f"digit d tokens before the answer's; {SUBSET_PIECES} trials, one per piece")
    runs = gpu_runs(arms)
    if not runs:
        return
    data = pieces(heldout, SUBSET_PIECES)
    digits = np.random.default_rng(0).integers(0, 10, size=(SUBSET_PIECES, 5))
    tokenizer, by_digit = load_tokenizer()
    digit_ids, prefix, suffix = template_tokens(tokenizer, by_digit, KEY, digits)
    query = query_tokens(tokenizer, by_digit, digits)
    print_header([f"d {d}" for d in DISTANCES], "nats per digit")
    table: Dict[str, Dict[str, list]] = {}

    def measure(arm, run, cfg, model):
        with evaluating():
            row = [probes.passkey_gain(model, data, digit_ids, prefix, suffix, query, d,
                                       batch, DEVICE) for d in DISTANCES]
        table.setdefault(arm, {})[run] = row
        print_row(run, row)

    each_model(runs, measure)
    print_means(table)


def distinct_key_pairs(n: int, seed: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """(stale [n, 5], updated [n, 5]) digits from default_rng(seed), the two
    keys of a trial different in every one of the five places: a digit they
    shared would score for the stale value under perfect erasure."""
    rng = np.random.default_rng(seed)
    stale = rng.integers(0, 10, size=(n, 5))
    # A nonzero shift mod 10, per digit, so no place keeps its digit.
    updated = (stale + rng.integers(1, 10, size=(n, 5))) % 10
    return stale, updated


def mode_overwrite(arms: Dict[str, Tuple[str, ...]], heldout: Path, batch: int) -> None:
    print(f"overwrite: a key written d1 tokens before the answer, rewritten d2 before it; "
          f"(log p with both writes - without) / 5 for the updated digits (upd), the "
          f"stale ones (stl), and upd - stl (dif); {SUBSET_PIECES} trials, one per piece; "
          f"'W512' rows with block 8 clamped to the window")
    runs = gpu_runs(arms)
    if not runs:
        return
    data = pieces(heldout, SUBSET_PIECES)
    stale, updated = distinct_key_pairs(SUBSET_PIECES)
    tokenizer, by_digit = load_tokenizer()
    stale_ids, p1, s1 = template_tokens(tokenizer, by_digit, KEY, stale)
    updated_ids, p2, s2 = template_tokens(tokenizer, by_digit, UPDATE_KEY, updated)
    query = query_tokens(tokenizer, by_digit, np.concatenate([stale, updated]))
    width = 15                     # fits "3584/2048 upd"
    print_header([f"{d1}/{d2} {k}" for d1, d2 in OVERWRITE_PAIRS
                  for k in ("upd", "stl", "dif")], "nats per digit", width)
    tables: Dict[str, Dict[str, Dict[str, list]]] = {suffix: {} for _, suffix in FRAMES}

    def measure(arm, run, cfg, model):
        for clamp, suffix in FRAMES:
            row: List[float] = []
            with framed(model, cfg, clamp), evaluating():
                for d1, d2 in OVERWRITE_PAIRS:
                    row.extend(probes.overwrite_gains(model, data, stale_ids, updated_ids,
                                                      p1, s1, p2, s2, query, d1, d2, batch,
                                                      DEVICE))
            tables[suffix].setdefault(arm, {})[run] = row
            print_row(run + suffix, row, width)

    each_model(runs, measure)
    for suffix, table in tables.items():
        print_means(table, suffix, width)


def mode_gates(arms: Dict[str, Tuple[str, ...]], heldout: Path, batch: int) -> None:
    print(f"gates: per recurrent layer (0..8), every token and head of the first "
          f"{GATE_PIECES} pieces; '-' where the mixer has no such gate (G)")
    runs = gpu_runs(arms)
    if not runs:
        return
    inputs = torch.from_numpy(pieces(heldout, GATE_PIECES)[:, :-1])
    keys = probes.GATE_KEYS
    print(f"    {'run':<20}{'layer':>6}" + "".join(f"{k:>17}" for k in keys))
    table: Dict[str, Dict[str, List[Dict[str, Optional[float]]]]] = {}

    def measure(arm, run, cfg, model):
        with evaluating():
            layers = probes.gate_telemetry(model, inputs.to(DEVICE), batch)
        table.setdefault(arm, {})[run] = layers
        for i, layer in enumerate(layers):
            print(f"    {run:<20}{i:>6}" + "".join(cell(layer[k], 17) for k in keys),
                  flush=True)

    each_model(runs, measure)
    for arm, by_run in table.items():
        if arm not in ARMS:
            continue
        for i, layer in enumerate(zip(*by_run.values())):
            means = [None if any(seed[k] is None for seed in layer)
                     else statistics.fmean(seed[k] for seed in layer) for k in keys]
            print(f"    {f'{arm} mean of {len(by_run)}':<20}{i:>6}"
                  + "".join(cell(v, 17) for v in means))


def parse(argv=None):
    """(args, arms): arms is arm -> its runs, deluge/eval/m2_s2.py's roles with
    each --run substituted in place, then each --extra run alone as ?1, ?2, ...
    Exits with a usage error, naming it, for a run that cannot be read as asked."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("mode", choices=["trajectory", "decays", "context", "passkey",
                                         "overwrite", "gates"])
    parser.add_argument("--heldout", type=Path, default=HELDOUT,
                        help=f"the dataset's heldout.bin (default {HELDOUT})")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--run", action="append", default=[], metavar="ROLE=RUN",
                        help="read RUN in place of ROLE's run, inside its arm, e.g. "
                             "m2-s2-vec-s1=m2-s2-vec-s1-b; repeatable")
    parser.add_argument("--extra", action="append", default=[], metavar="NAME",
                        help="also read NAME, in no arm (?1, ?2, ...), e.g. "
                             "rehearse-m2-vec; repeatable")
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


def describe(arms: Dict[str, Tuple[str, ...]]) -> None:
    """Name the runs --run and --extra changed, so the numbers say what they are."""
    for arm, runs in arms.items():
        if arm not in ARMS:
            print(f"reading {arm} = {runs[0]} (--extra: in no arm, never averaged)")
        elif runs != ARMS[arm]:
            print(f"reading {arm} = {', '.join(runs)} (--run)")


MODES = {"context": mode_context, "passkey": mode_passkey,
         "overwrite": mode_overwrite, "gates": mode_gates}


def main(argv=None) -> None:
    args, arms = parse(argv)
    describe(arms)
    if args.mode == "trajectory":
        mode_trajectory(arms)
    elif args.mode == "decays":
        mode_decays(arms)
    else:
        MODES[args.mode](arms, args.heldout, args.batch)


if __name__ == "__main__":
    main()
