#!/usr/bin/env python
"""M2 stage 1's reported measures (design 8): read beside the A2 verdict, not part of it.

    python scripts/m2_a2_analysis.py trajectory     # no GPU
    python scripts/m2_a2_analysis.py decays         # no GPU
    python scripts/m2_a2_analysis.py context [--heldout PATH] [--batch N]
    python scripts/m2_a2_analysis.py passkey [--heldout PATH] [--batch N]
    python scripts/m2_a2_analysis.py mass    [--heldout PATH] [--batch N]
    python scripts/m2_a2_analysis.py MODE --run m2-a2-sum-s2=m2-a2-sum-s2-b
    python scripts/m2_a2_analysis.py MODE --extra rehearse-m2-sum

Run by hand once the batch has exported; its numbers are for the prose in
docs/results/m2.md, and it writes nothing. The arms are deluge/eval/m2.py's:
A0 = m1-a1d-cfc-s1..3 (M1's, reused), S = m2-a2-sum-s1..3 (chunk summaries),
G = m2-a2-glob-s1..3 (attention layer 1, block 8 of 12, global). A run not
exported yet -- or, for the GPU modes, not in configs/local/runs.yaml -- is
named as missing and skipped.

--run ROLE=RUN reads RUN in place of the run a role names, inside its arm, as
scripts/m2_verdict.py does, so the measures come from the runs the verdict
judged: pass the verdict's --run flags here too. The rerun must be an m2-* run,
and no run stands in for two roles. --extra NAME also reads NAME, any exported
run (the GPU modes: listed in configs/local/runs.yaml), e.g. a rehearsal, as
?1, ?2, ...: in no arm, never averaged with anything. Both are repeatable, and
each mode starts by naming the runs they changed.

  trajectory  per in-run eval (evals.csv): each arm's subset loss and position
              buckets, mean over its seeds, and the gaps A0 - S and A0 - G
  decays      per recurrent layer (final_eval.json): the memory 1 / (1 - a) of
              the median and of the longest head, mean over seeds
  context     every run: the loss on positions [3584, 4096) given only the K
              tokens before 3584, on the first SUBSET_PIECES held-out pieces
  passkey     every run: the nats per digit a 5-digit key buys when it sits d
              tokens before the query that asks for it, one trial per piece
              of the first SUBSET_PIECES, digits from default_rng(0)
  mass        the S and G runs, and any --extra: per attention layer, the
              attention probability on sinks, summaries, window tokens and far
              tokens (beyond the window: G's full layer only), queries
              [3584, 4096), 16 pieces

The GPU modes build each model from its run's `model:` config in
configs/local/runs.yaml and load the checkpoint export.json names on the Hub
(HF_HUB_DISABLE_XET=1: hf_xet hung on this machine). They evaluate in eval
mode, without grad, under the fp16 autocast the runs trained with, as
scripts/m1_a0_diagnosis.py does. Every run's config is checked against the arm
it recorded before anything is downloaded, and each run's row prints as soon as
it is measured, so a failed download loses no run already measured.

passkey tokenizes its sentences with the dataset's tokenizer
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
from contextlib import contextmanager  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Dict, List, Sequence, Tuple  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deluge.config import load_model_config  # noqa: E402
from deluge.eval import probes  # noqa: E402
from deluge.eval.m1 import repeated_runs  # noqa: E402
from deluge.eval.m2 import A2_A0, A2_GLOB, A2_SUM  # noqa: E402
from deluge.local.queue import load_queue  # noqa: E402
from deluge.model import build  # noqa: E402
from deluge.train.monitors import SUBSET_PIECES  # noqa: E402

RESULTS = ROOT / "docs/results/runs"
QUEUE = ROOT / "configs/local/runs.yaml"
HELDOUT = Path("~/.local/share/deluge-local/data/heldout.bin").expanduser()
ARMS = {"A0": A2_A0, "S": A2_SUM, "G": A2_GLOB}
EXTRA = "?"                       # --extra runs are ?1, ?2, ...: in no arm
DEVICE = "cuda"
PIECE_LEN = 4097
TARGET = 3584                     # the last 512 positions of a 4096 sequence
CONTEXTS = (0, 256, 512, 1024, 2048, 3584)
DISTANCES = (256, 1024, 2048, 3584)
MASS_PIECES = 16
# evals.csv columns and how the tables name them.
METRICS = {"subset_loss": "subset", "loss_0_512": "[0, 512)",
           "loss_512_1536": "[512, 1536)", "loss_1536_4096": "[1536, 4096)"}

# The passkey text (design 13), fixed before the batch. Its "00000" is where
# each trial's digits go.
KEY = " The pass key is 00000. Remember it."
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
    gaps = [arm for arm in ("S", "G") if arm in means and "A0" in means]
    steps = sorted(set().union(*means.values()))
    for metric, label in METRICS.items():
        print(f"  {label}")
        print("    step " + "".join(f"{f'{arm} x{seeds[arm]}':>10}" for arm in means)
              + "".join(f"{'A0 - ' + arm:>10}" for arm in gaps))
        for step in steps:
            values = {arm: means[arm][step][metric] for arm in means if step in means[arm]}
            gap = [values["A0"] - values[arm] if "A0" in values and arm in values else None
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
    """The run's model config, from its configs/local/runs.yaml entry. A0 and G
    have the same weights, so a wrong config would load silently: raises
    ValueError unless the config's arm is the one the run recorded (M1's files
    predate the fields, and missing reads as window-only, as deluge/eval/m1.py
    reads it)."""
    cfg = load_model_config(ROOT / queue[run]["model"])
    final = json.loads((RESULTS / run / "final_eval.json").read_text())
    recorded = (tuple(final.get("summary_sources", [])), tuple(final.get("global_layers", [])))
    if recorded != (cfg.summary_sources, cfg.global_layers):
        raise ValueError(f"{queue[run]['model']} has summary_sources {cfg.summary_sources} "
                         f"and global_layers {cfg.global_layers}, but the run recorded "
                         f"{recorded}")
    return cfg


def load_run(run: str, cfg):
    """The exported run's model on DEVICE in eval mode, built from cfg
    (run_config), the checkpoint loaded as scripts/m1_a0_diagnosis.py loads it."""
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


@contextmanager
def evaluating():
    """No grad, fp16 autocast: as the runs trained and m1_a0_diagnosis.py evaluates."""
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        yield


def pieces(heldout: Path, n: int) -> np.ndarray:
    tokens = np.memmap(heldout, dtype=np.uint16, mode="r")
    return np.asarray(tokens[:n * PIECE_LEN], dtype=np.int64).reshape(n, PIECE_LEN)


def print_header(columns: Sequence, unit: str) -> None:
    print(f"    {'run':<16}" + "".join(f"{c:>10}" for c in columns) + f"   ({unit})")


def print_row(run: str, values: Sequence) -> None:
    """One run's row, as soon as it is measured: a later run that fails loses
    nothing already printed."""
    print(f"    {run:<16}" + "".join(cell(v) for v in values), flush=True)


def print_means(table: Dict[str, Dict[str, list]]) -> None:
    """Each arm's mean over the runs it has (table: arm -> run -> one value per
    column); never the --extra runs', which share no arm."""
    for arm, runs in table.items():
        if arm in ARMS:
            mean = [statistics.fmean(column) for column in zip(*runs.values())]
            print(f"    {f'{arm} mean of {len(runs)}':<16}" + "".join(cell(v) for v in mean))


def mode_context(arms: Dict[str, Tuple[str, ...]], heldout: Path, batch: int) -> None:
    print(f"context: loss on positions [{TARGET}, 4096) given only the K tokens before "
          f"{TARGET}; the first {SUBSET_PIECES} pieces")
    runs = gpu_runs(arms)
    if not runs:
        return
    data = pieces(heldout, SUBSET_PIECES)
    print_header([f"K {k}" for k in CONTEXTS] + [f"512->{CONTEXTS[-1]}"],
                 "nats; the last column is the gain from K 512 to the whole piece")
    table: Dict[str, Dict[str, list]] = {}
    for arm, run, cfg in runs:
        model = load_run(run, cfg)
        with evaluating():
            losses = probes.context_losses(model, data, CONTEXTS, TARGET, batch)
        del model
        torch.cuda.empty_cache()
        table.setdefault(arm, {})[run] = [losses[k] for k in CONTEXTS] + [
            losses[512] - losses[CONTEXTS[-1]]]
        print_row(run, table[arm][run])
    print_means(table)


def passkey_tokens(digits: np.ndarray):
    """(digit ids [n, 5], key prefix, key suffix, query): KEY and QUERY's ids cut
    around their five "0" tokens. Exits unless every row of digits, written into
    KEY and QUERY, comes out as exactly the cut ids around five single-digit
    tokens."""
    try:
        from tokenizers import Tokenizer
    except ImportError:
        sys.exit("passkey needs tokenizers: .venv-cuda/bin/pip install tokenizers==0.23.2")
    tokenizer = Tokenizer.from_pretrained(TOKENIZER, revision=TOKENIZER_REVISION)

    def ids(text: str) -> List[int]:
        return tokenizer.encode(text, add_special_tokens=False).ids

    by_digit = [tokenizer.token_to_id(str(d)) for d in range(10)]
    if None in by_digit:
        sys.exit(f"{TOKENIZER} has no single-token digit for each of 0-9: {by_digit}")
    zeros, key, query = [by_digit[0]] * 5, ids(KEY), ids(QUERY)
    cut = next((i for i in range(len(key) - 4) if key[i:i + 5] == zeros), None)
    if cut is None or query[-5:] != zeros:
        sys.exit(f"the passkey sentences do not tokenize with five single 0 tokens: "
                 f"{key} / {query}")
    prefix, suffix, query = key[:cut], key[cut + 5:], query[:-5]
    digit_ids = np.array(by_digit)[digits]
    for row, expected in zip(digits, digit_ids.tolist()):
        text = "".join(str(d) for d in row)
        if (ids(KEY.replace("00000", text)) != prefix + expected + suffix
                or ids(QUERY.replace("00000", text)) != query + expected):
            sys.exit(f"the key {text} does not tokenize as five single digits in place "
                     f"of 00000")
    return digit_ids, prefix, suffix, query


def mode_passkey(arms: Dict[str, Tuple[str, ...]], heldout: Path, batch: int) -> None:
    print(f"passkey: (log p of the 5 digits with the key - without) / 5, the key's first "
          f"digit d tokens before the answer's; {SUBSET_PIECES} trials, one per piece")
    runs = gpu_runs(arms)
    if not runs:
        return
    data = pieces(heldout, SUBSET_PIECES)
    digits = np.random.default_rng(0).integers(0, 10, size=(SUBSET_PIECES, 5))
    digit_ids, prefix, suffix, query = passkey_tokens(digits)
    print_header([f"d {d}" for d in DISTANCES], "nats per digit")
    table: Dict[str, Dict[str, list]] = {}
    for arm, run, cfg in runs:
        model = load_run(run, cfg)
        with evaluating():
            table.setdefault(arm, {})[run] = [
                probes.passkey_gain(model, data, digit_ids, prefix, suffix, query, d, batch,
                                    DEVICE) for d in DISTANCES]
        del model
        torch.cuda.empty_cache()
        print_row(run, table[arm][run])
    print_means(table)


def mode_mass(arms: Dict[str, Tuple[str, ...]], heldout: Path, batch: int) -> None:
    print(f"mass: attention probability per attention layer (blocks 4, 8, 12 of 12), "
          f"queries [{TARGET}, 4096), the first {MASS_PIECES} pieces; S, G and --extra runs")
    runs = gpu_runs({arm: names for arm, names in arms.items() if arm != "A0"})
    if not runs:
        return
    data = pieces(heldout, MASS_PIECES)
    queries = slice(TARGET, PIECE_LEN - 1)
    keys = ("sinks", "summaries", "window", "far")
    print(f"    {'run':<16}{'layer':>6}" + "".join(f"{k:>10}" for k in keys))
    table: Dict[str, Dict[str, List[Dict[str, float]]]] = {}
    for arm, run, cfg in runs:
        model = load_run(run, cfg)
        sums = None
        for first in range(0, MASS_PIECES, batch):
            inputs = torch.from_numpy(data[first:first + batch, :-1]).to(DEVICE)
            with evaluating():
                layers = probes.attention_mass(model, inputs, queries)
            sums = sums or [dict.fromkeys(keys, 0.0) for _ in layers]
            for total, layer in zip(sums, layers):
                for key in keys:
                    total[key] += layer[key] * len(inputs)
        del model
        torch.cuda.empty_cache()
        table.setdefault(arm, {})[run] = [{k: v / MASS_PIECES for k, v in layer.items()}
                                          for layer in sums]
        for i, layer in enumerate(table[arm][run]):
            print(f"    {run:<16}{i:>6}" + "".join(cell(layer[k]) for k in keys), flush=True)
    for arm, runs in table.items():
        if arm not in ARMS:
            continue
        for i, layer in enumerate(zip(*runs.values())):
            print(f"    {f'{arm} mean of {len(runs)}':<16}{i:>6}"
                  + "".join(cell(statistics.fmean(seed[k] for seed in layer)) for k in keys))


def parse(argv=None):
    """(args, arms): arms is arm -> its runs, deluge/eval/m2.py's roles with
    each --run substituted in place, then each --extra run alone as ?1, ?2, ...
    Exits with a usage error, naming it, for a run that cannot be read as asked."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("mode", choices=["trajectory", "decays", "context", "passkey", "mass"])
    parser.add_argument("--heldout", type=Path, default=HELDOUT,
                        help=f"the dataset's heldout.bin (default {HELDOUT})")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--run", action="append", default=[], metavar="ROLE=RUN",
                        help="read RUN in place of ROLE's run, inside its arm, e.g. "
                             "m2-a2-sum-s1=m2-a2-sum-s1-b; repeatable")
    parser.add_argument("--extra", action="append", default=[], metavar="NAME",
                        help="also read NAME, in no arm (?1, ?2, ...), e.g. "
                             "rehearse-m2-sum; repeatable")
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


def main(argv=None) -> None:
    args, arms = parse(argv)
    describe(arms)
    if args.mode == "trajectory":
        mode_trajectory(arms)
    elif args.mode == "decays":
        mode_decays(arms)
    elif args.mode == "context":
        mode_context(arms, args.heldout, args.batch)
    elif args.mode == "passkey":
        mode_passkey(arms, args.heldout, args.batch)
    else:
        mode_mass(arms, args.heldout, args.batch)


if __name__ == "__main__":
    main()
