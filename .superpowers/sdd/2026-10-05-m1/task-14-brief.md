### Task 14: The verdict rules, the script, and the results page

Design §7.3, §8.3 and §8.4. The rules are pure functions over `Run` records:
- stability is judged first, with fixed thresholds only;
- noise is then computed from stable runs only;
- every boundary carries `EPS`, so a value exactly on it lands on the side the rule names.

The script reads only `docs/results/runs/` and writes only between the marker comments in `docs/results/m1.md`. A rerun under a new name can stand in for its role (`--run ROLE=RUN`), and the binding A1 verdict does not wait on the early runs. The page's caveats are known now, so they are written now.

**Files:**
- Create: `deluge/eval/__init__.py`, `deluge/eval/m1.py`, `scripts/m1_verdict.py`, `docs/results/m1.md`
- Test: `tests/test_m1_verdict.py`

**Interfaces:**
- Consumes: the files Task 13 writes (it uses `export.eval_row` and `write_csv` to build test fixtures).
- Produces:
  - `m1.Run(name, full_loss, subset_loss, best_in_run_subset, decay_min, decay_max, steps, skipped_steps, buckets)` and `load_run(directory)`.
  - `stability(run) -> List[str]`, empty when the run is stable.
  - `a0_verdict(cfc_s1, cfc_s2, transformer) -> A0Verdict(outcome: "pass" | "behind" | "unstable", noise0, gap, unstable)`, with `.bar`.
  - `early_read(cfc_s1, other, noise0) -> float`.
  - `a1_verdict(cfc[3], conv[3]) -> A1Verdict(outcome: "GO" | "NO-GO" | "no verdict", noise, gap, bar, unstable)`.
  - `render_a0`, `render_early`, `render_a1` and `replace_block(text, key, body)`.
  - The run-name tuples `A0_RUNS`, `EARLY_RUNS`, `A1_CFC` and `A1_CONV`.
  - `scripts/m1_verdict.py`: `main(argv, root, page)`, with `a0`, `a1`, `--dry-run RUN` and `--run ROLE=RUN` (repeatable; RUN must be an `m1-*` run).

- [ ] **Step 1: Write the failing tests**

**Create `tests/test_m1_verdict.py`:**

```python
"""The pre-registered M1 rules (design 7.3 and 8.3), at their boundaries."""

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from deluge.chain.export import eval_row, write_csv
from deluge.eval.m1 import (A0_RUNS, A1_CFC, A1_CONV, EARLY_RUNS, Run, a0_verdict,
                            a1_verdict, early_read, load_run, replace_block, stability)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import m1_verdict  # noqa: E402


def run(name="r", loss=3.0, subset=None, best=None, low=(0.9,), high=(0.999,),
        steps=1000, skipped=0):
    return Run(name=name, full_loss=loss, subset_loss=loss if subset is None else subset,
               best_in_run_subset=best, decay_min=list(low), decay_max=list(high),
               steps=steps, skipped_steps=skipped)


# ---- stability (7.3) ------------------------------------------------------------ #

def test_a_healthy_run_is_stable():
    assert stability(run(best=3.0)) == []


@pytest.mark.parametrize("loss", [math.nan, math.inf])
def test_a_non_finite_loss_is_unstable(loss):
    assert stability(run(loss=loss))


def test_late_divergence_is_judged_at_exactly_two_hundredths():
    assert stability(run(subset=3.02, best=3.0)) == []
    assert stability(run(subset=3.0201, best=3.0))


def test_late_divergence_needs_in_run_evals():
    assert stability(run(subset=9.0, best=None)) == []


def test_a_layer_with_every_head_forgetting_is_unstable():
    assert stability(run(low=(0.9, 0.1), high=(0.999, 0.49)))


def test_a_layer_with_every_head_frozen_is_unstable():
    assert stability(run(low=(0.99991,), high=(0.99999,)))


def test_a_layer_with_heads_on_both_sides_is_stable():
    assert stability(run(low=(0.4,), high=(0.99995,))) == []


def test_one_percent_of_skipped_steps_is_the_limit():
    assert stability(run(steps=1000, skipped=10)) == []
    assert stability(run(steps=1000, skipped=11))


# ---- A0 ------------------------------------------------------------------------- #

def test_the_noise_floor_binds_for_a_lucky_close_pair():
    verdict = a0_verdict(run("s1", 3.0), run("s2", 3.001), run("x", 3.0))
    assert verdict.noise0 == 0.01


def test_a0_passes_at_exactly_twice_noise0():
    # noise0 = 0.01 (the floor), bar 0.02: 3.0 - 2.98 rounds to 0.020000000000000018.
    assert a0_verdict(run("s1", 3.0), run("s2", 3.0), run("x", 2.98)).outcome == "pass"
    assert a0_verdict(run("s1", 3.0), run("s2", 3.0), run("x", 2.98 - 1e-6)).outcome == "behind"


def test_noise0_is_the_seed_gap_when_it_beats_the_floor():
    verdict = a0_verdict(run("s1", 3.00), run("s2", 3.05), run("x", 2.91))
    assert verdict.noise0 == pytest.approx(0.05) and verdict.outcome == "pass"


def test_stable_but_behind_is_not_a_failure():
    verdict = a0_verdict(run("s1", 3.1), run("s2", 3.1), run("x", 3.0))
    assert verdict.outcome == "behind" and verdict.gap == pytest.approx(0.1)


def test_an_unstable_a0_run_settles_the_outcome_before_any_noise():
    verdict = a0_verdict(run("s1", 3.0), run("s2", math.nan), run("x", 3.0))
    assert verdict.outcome == "unstable" and verdict.noise0 is None
    assert list(verdict.unstable) == ["s2"]


def test_the_early_read_is_in_units_of_noise0():
    assert early_read(run(loss=3.0), run(loss=3.03), 0.01) == pytest.approx(3.0)


# ---- A1 ------------------------------------------------------------------------- #

def arms(cfc, conv):
    return ([run(f"cfc{i}", v) for i, v in enumerate(cfc)],
            [run(f"conv{i}", v) for i, v in enumerate(conv)])


def test_go_at_exactly_two_estimated_standard_errors():
    bar = 2 * 0.01 / math.sqrt(3)                       # floor-bound noise
    assert a1_verdict(*arms([3.0] * 3, [3.0 + bar] * 3)).outcome == "GO"
    assert a1_verdict(*arms([3.0] * 3, [3.0 + bar - 1e-6] * 3)).outcome == "NO-GO"


def test_the_noise_uses_the_n_minus_one_sample_sd():
    verdict = a1_verdict(*arms([3.00, 3.02, 3.04], [3.1] * 3))
    # stdev([3.00, 3.02, 3.04]) = 0.02 (n - 1); pstdev would give 0.0163.
    assert verdict.noise == pytest.approx(math.sqrt(2) * 0.02)
    assert verdict.gap == pytest.approx(0.08)
    assert verdict.bar == pytest.approx(2 * verdict.noise / math.sqrt(3))


def test_the_a1_floor_binds_when_the_seeds_agree():
    assert a1_verdict(*arms([3.0, 3.001, 3.002], [3.1] * 3)).noise == 0.01


def test_an_unstable_binding_run_is_no_verdict_not_a_no_go():
    cfc, conv = arms([3.0] * 3, [3.5] * 3)
    conv[2] = run("conv2", 3.5, skipped=500)
    verdict = a1_verdict(cfc, conv)
    assert verdict.outcome == "no verdict" and verdict.noise is None


def test_the_binding_verdict_needs_three_seeds():
    with pytest.raises(ValueError, match="three seeds"):
        a1_verdict(*arms([3.0] * 2, [3.1] * 2))


# ---- reading exports and writing m1.md --------------------------------------------- #

def export(root, name, loss, in_run=(3.5, 3.4)):
    """Write a run the way deluge/chain/export.py does."""
    out = root / name
    out.mkdir(parents=True)
    (out / "final_eval.json").write_text(json.dumps({
        "step": 1907, "full_loss": loss, "subset_loss": loss, "skipped_steps": 0,
        "buckets": {"0-512": loss + 0.2, "512-1536": loss, "1536-4096": loss - 0.1},
        "decay": {"min": [0.9], "median": [0.95], "max": [0.999]}, "state_rms": [1.0]}))
    write_csv(out / "evals.csv", [eval_row({"step": 190 * (i + 1), "subset_loss": v})
                                  for i, v in enumerate(in_run)])


def test_a_run_is_read_back_from_what_the_exporter_writes(tmp_path):
    export(tmp_path, "m1-a0-cfc-s1", 3.3)
    loaded = load_run(tmp_path / "m1-a0-cfc-s1")
    assert loaded.full_loss == 3.3 and loaded.best_in_run_subset == 3.4
    assert loaded.decay_max == [0.999] and loaded.steps == 1907
    assert loaded.buckets["1536-4096"] == pytest.approx(3.2)


def test_replace_block_writes_only_between_the_markers():
    text = "intro\n<!-- m1_verdict:a0 -->\nold\n<!-- /m1_verdict:a0 -->\noutro\n"
    assert replace_block(text, "a0", "new") == (
        "intro\n<!-- m1_verdict:a0 -->\nnew\n<!-- /m1_verdict:a0 -->\noutro\n")
    with pytest.raises(ValueError, match="a1"):
        replace_block(text, "a1", "new")


def test_the_results_page_has_every_marker():
    text = (REPO / "docs/results/m1.md").read_text()
    for key in ("a0", "early", "a1"):
        assert f"<!-- m1_verdict:{key} -->" in text and f"<!-- /m1_verdict:{key} -->" in text


def test_the_script_writes_the_a0_and_a1_tables(tmp_path):
    root = tmp_path / "runs"
    for name, loss in zip(A0_RUNS, (3.30, 3.31, 3.29)):
        export(root, name, loss)
    for name in EARLY_RUNS:
        export(root, name, 3.35)
    for name, loss in [*zip(A1_CFC, (3.00, 3.01, 3.02)), *zip(A1_CONV, (3.05, 3.06, 3.07))]:
        export(root, name, loss)
    page = tmp_path / "m1.md"
    page.write_text((REPO / "docs/results/m1.md").read_text())

    assert m1_verdict.main(["a0"], root=root, page=page) == 0
    assert "**A0: pass.**" in page.read_text()
    assert m1_verdict.main(["a1"], root=root, page=page) == 0
    text = page.read_text()
    assert "**A1: GO.**" in text and "`m1-a1s-lru` - CfC: +5.00 noise0" in text
    assert "## Caveats" in text                     # the prose is untouched


def test_the_dry_run_reads_any_name_and_writes_nothing(tmp_path, capsys):
    export(tmp_path, "rehearse-m1", 3.3)
    page = tmp_path / "m1.md"
    page.write_text("untouched")
    assert m1_verdict.main(["--dry-run", "rehearse-m1"], root=tmp_path, page=page) == 0
    assert "rehearse-m1" in capsys.readouterr().out and page.read_text() == "untouched"


def test_a_verdict_with_runs_missing_names_them(tmp_path):
    with pytest.raises(SystemExit, match="m1-a0-cfc-s1"):
        m1_verdict.main(["a0"], root=tmp_path, page=tmp_path / "m1.md")


def test_a_rerun_under_a_new_name_stands_in_for_its_role(tmp_path):
    # Design 8.2-8.3 rerun a broken run under a new name; the verdict must be
    # able to read it, and the table must say which run it read.
    root = tmp_path / "runs"
    for name, loss in zip(A0_RUNS, (3.30, 3.31, 3.29)):
        export(root, name, loss)
    export(root, "m1-a0-xfmr-2", 3.20)
    page = tmp_path / "m1.md"
    page.write_text((REPO / "docs/results/m1.md").read_text())
    assert m1_verdict.main(["a0", "--run", "m1-a0-xfmr=m1-a0-xfmr-2"],
                           root=root, page=page) == 0
    text = page.read_text()
    assert "| `m1-a0-xfmr-2` |" in text and "CfC s1 - transformer = +0.1000" in text
    export(root, "rehearse-m1", 3.0)
    for bad in ("m1-a0-xfrm=m1-a0-xfmr-2", "m1-a0-xfmr=rehearse-m1"):
        with pytest.raises(SystemExit):
            m1_verdict.main(["a0", "--run", bad], root=root, page=page)


def test_the_binding_verdict_does_not_wait_on_the_early_read(tmp_path):
    # The early runs bind nothing. One skipped after crashing never exports,
    # and it must not hold up the verdict the project turns on.
    root = tmp_path / "runs"
    for name, loss in [*zip(A0_RUNS, (3.30, 3.31, 3.29)), (EARLY_RUNS[0], 3.35),
                       *zip(A1_CFC, (3.00, 3.01, 3.02)), *zip(A1_CONV, (3.05, 3.06, 3.07))]:
        export(root, name, loss)
    page = tmp_path / "m1.md"
    page.write_text((REPO / "docs/results/m1.md").read_text())
    assert m1_verdict.main(["a1"], root=root, page=page) == 0
    text = page.read_text()
    assert "**A1: GO.**" in text and f"`{EARLY_RUNS[0]}` - CfC" in text
    assert f"`{EARLY_RUNS[1]}` - CfC" not in text
```

- [ ] **Step 2: Run them to see them fail**

Run: `$PY -m pytest tests/test_m1_verdict.py -q`
Expected: collection error, `ModuleNotFoundError: No module named 'deluge.eval'`.

- [ ] **Step 3: Write the rules, the script and the page**

**Create `deluge/eval/__init__.py`:**

```python
"""Evaluation and verdicts over finished runs. Importable without torch."""
```

**Create `deluge/eval/m1.py`:**

```python
"""The M1 verdicts: A0's gate and A1's go/no-go (M1 design 7.3 and 8.3).

Pre-registered: these rules were fixed before any result existed, and this
module is them and nothing more. Stability is judged first, with fixed
thresholds only; seed noise is then computed from stable runs only, so a
broken run can neither inflate the bar nor pass its own check.

Reads what deluge/chain/export.py committed to docs/results/runs/<name>/:
final_eval.json and evals.csv. scripts/m1_verdict.py is the command line.

Comparisons carry EPS, so a value exactly on a boundary lands on the side the
rule names (<= for A0, >= for A1) whatever the float rounding.
"""

import csv
import json
import math
import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

EPS = 1e-12
NOISE_FLOOR = 0.01            # nats; stops a lucky close pair setting the bar
LATE_DIVERGENCE = 0.02        # nats; final subset <= best in-run subset + this
AMNESIA = 0.5                 # a layer with every head below: amnesia
FROZEN = 0.9999               # every head above: ~10k-token memory, b ~ 0.014
MAX_SKIPPED = 0.01            # of steps, skipped by the fp16 scaler

A0_RUNS = ("m1-a0-cfc-s1", "m1-a0-cfc-s2", "m1-a0-xfmr")
EARLY_RUNS = ("m1-a1s-conv", "m1-a1s-lru")
A1_CFC = ("m1-a1d-cfc-s1", "m1-a1d-cfc-s2", "m1-a1d-cfc-s3")
A1_CONV = ("m1-a1d-conv-s1", "m1-a1d-conv-s2", "m1-a1d-conv-s3")


@dataclass(frozen=True)
class Run:
    name: str
    full_loss: float
    subset_loss: float
    best_in_run_subset: Optional[float]      # None: no in-run evals
    decay_min: List[float]                   # per recurrent layer, over heads
    decay_max: List[float]
    steps: int
    skipped_steps: int
    buckets: Dict[str, Optional[float]] = field(default_factory=dict)


def load_run(directory: Path) -> Run:
    final = json.loads((directory / "final_eval.json").read_text())
    in_run: List[float] = []
    evals = directory / "evals.csv"
    if evals.exists():
        with open(evals, newline="") as handle:
            in_run = [float(row["subset_loss"]) for row in csv.DictReader(handle)]
    decay = final.get("decay") or {}
    return Run(name=directory.name, full_loss=float(final["full_loss"]),
               subset_loss=float(final["subset_loss"]),
               best_in_run_subset=min(in_run) if in_run else None,
               decay_min=list(decay.get("min", [])), decay_max=list(decay.get("max", [])),
               steps=int(final["step"]), skipped_steps=int(final["skipped_steps"]),
               buckets=dict(final.get("buckets") or {}))


def stability(run: Run) -> List[str]:
    """The criteria of design 7.3 a run fails; empty means stable."""
    failures = []
    if not math.isfinite(run.full_loss):
        failures.append(f"final loss is {run.full_loss}")
    if run.best_in_run_subset is not None and not (
            run.subset_loss <= run.best_in_run_subset + LATE_DIVERGENCE + EPS):
        failures.append(f"late divergence: final subset loss {run.subset_loss:.4f} > "
                        f"best in-run {run.best_in_run_subset:.4f} + {LATE_DIVERGENCE}")
    for layer, (low, high) in enumerate(zip(run.decay_min, run.decay_max)):
        if high < AMNESIA:
            failures.append(f"recurrent layer {layer}: every head below a = {AMNESIA}")
        if low > FROZEN:
            failures.append(f"recurrent layer {layer}: every head above a = {FROZEN}")
    if run.skipped_steps > MAX_SKIPPED * run.steps + EPS:
        failures.append(f"{run.skipped_steps} of {run.steps} steps skipped by the "
                        f"loss scaler, over {MAX_SKIPPED:.0%}")
    return failures


def _unstable(runs: Sequence[Run]) -> Dict[str, List[str]]:
    return {run.name: failures for run in runs if (failures := stability(run))}


@dataclass(frozen=True)
class A0Verdict:
    outcome: str                       # "pass" | "behind" | "unstable"
    noise0: Optional[float] = None
    gap: Optional[float] = None        # CfC s1 - transformer; > 0 means CfC is behind
    unstable: Dict[str, List[str]] = field(default_factory=dict)

    @property
    def bar(self) -> Optional[float]:
        return None if self.noise0 is None else 2 * self.noise0


def a0_verdict(cfc_s1: Run, cfc_s2: Run, transformer: Run) -> A0Verdict:
    """Pass iff all three are stable and CfC s1 - transformer <= 2 noise0.

    "behind" -- stable, but past the bar -- is not a fail: it is diagnosed,
    then either fixed and rerun or carried into A1 as a caveat (design 8.3).
    """
    unstable = _unstable((cfc_s1, cfc_s2, transformer))
    if unstable:
        return A0Verdict("unstable", unstable=unstable)
    noise0 = max(abs(cfc_s1.full_loss - cfc_s2.full_loss), NOISE_FLOOR)
    gap = cfc_s1.full_loss - transformer.full_loss
    return A0Verdict("pass" if gap <= 2 * noise0 + EPS else "behind", noise0, gap)


def early_read(cfc_s1: Run, other: Run, noise0: float) -> float:
    """other - CfC at seed 1234, in units of noise0. Reported; never acted on."""
    return (other.full_loss - cfc_s1.full_loss) / noise0


@dataclass(frozen=True)
class A1Verdict:
    outcome: str                       # "GO" | "NO-GO" | "no verdict"
    noise: Optional[float] = None
    gap: Optional[float] = None        # mean(conv) - mean(CfC); > 0 means CfC is better
    bar: Optional[float] = None
    unstable: Dict[str, List[str]] = field(default_factory=dict)


def a1_verdict(cfc: Sequence[Run], conv: Sequence[Run]) -> A1Verdict:
    """GO iff all six are stable and mean(conv) - mean(CfC) >= 2 noise / sqrt(3),
    noise = max(sqrt(2) s, NOISE_FLOOR) with s the n - 1 sample SD of the CfC
    losses. An unstable run means no verdict -- not a no-go."""
    if len(cfc) != 3 or len(conv) != 3:
        raise ValueError("the binding verdict needs three seeds per arm")
    unstable = _unstable((*cfc, *conv))
    if unstable:
        return A1Verdict("no verdict", unstable=unstable)
    s = statistics.stdev(run.full_loss for run in cfc)
    noise = max(math.sqrt(2) * s, NOISE_FLOOR)
    gap = (statistics.fmean(run.full_loss for run in conv)
           - statistics.fmean(run.full_loss for run in cfc))
    bar = 2 * noise / math.sqrt(3)
    return A1Verdict("GO" if gap >= bar - EPS else "NO-GO", noise, gap, bar)


# ---- docs/results/m1.md --------------------------------------------------------- #

def runs_table(runs: Sequence[Run]) -> str:
    buckets = sorted({b for run in runs for b in run.buckets},
                     key=lambda b: int(b.split("-")[0]))
    head = ["run", "full loss", "subset", "best in-run", *buckets, "skipped", "stable"]
    rows = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for run in runs:
        failures = stability(run)
        cells = [f"`{run.name}`", f"{run.full_loss:.4f}", f"{run.subset_loss:.4f}",
                 "-" if run.best_in_run_subset is None else f"{run.best_in_run_subset:.4f}",
                 *("-" if run.buckets.get(b) is None else f"{run.buckets[b]:.4f}"
                   for b in buckets),
                 f"{run.skipped_steps}/{run.steps}",
                 "yes" if not failures else "no: " + "; ".join(failures)]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def render_a0(runs: Sequence[Run], verdict: A0Verdict) -> str:
    lines = [runs_table(runs), ""]
    if verdict.outcome == "unstable":
        lines.append("**A0: unstable.** Debug, fix, and rerun under new names.")
    else:
        lines += [f"noise0 = {verdict.noise0:.4f} nats; CfC s1 - transformer = "
                  f"{verdict.gap:+.4f}; bar 2 x noise0 = {verdict.bar:.4f}.", "",
                  "**A0: pass.**" if verdict.outcome == "pass" else
                  "**A0: stable but behind.** Diagnose before rerunning anything "
                  "(design 8.3)."]
    return "\n".join(lines)


def render_early(cfc_s1: Run, others: Sequence[Run], noise0: float) -> str:
    lines = [runs_table([cfc_s1, *others]), ""]
    lines += [f"- `{run.name}` - CfC: {early_read(cfc_s1, run, noise0):+.2f} noise0"
              for run in others]
    lines += ["", "Not binding: an early read triggers nothing."]
    return "\n".join(lines)


def render_a1(runs: Sequence[Run], verdict: A1Verdict) -> str:
    lines = [runs_table(runs), ""]
    if verdict.outcome == "no verdict":
        lines.append("**No verdict:** a binding run is unstable. Debug, fix, and "
                     "rerun under new names; instability is not a no-go.")
    else:
        lines += [f"noise = {verdict.noise:.4f} nats; gap = mean(conv) - mean(CfC) = "
                  f"{verdict.gap:+.4f}; bar 2 x noise / sqrt(3) = {verdict.bar:.4f}.", "",
                  f"**A1: {verdict.outcome}.**"]
    return "\n".join(lines)


def replace_block(text: str, key: str, body: str) -> str:
    """Put body between <!-- m1_verdict:key --> and <!-- /m1_verdict:key -->,
    leaving everything outside the markers alone."""
    pattern = re.compile(rf"(<!-- m1_verdict:{key} -->\n).*?(\n<!-- /m1_verdict:{key} -->)",
                         re.DOTALL)
    if not pattern.search(text):
        raise ValueError(f"no <!-- m1_verdict:{key} --> block to write into")
    return pattern.sub(lambda m: m.group(1) + body + m.group(2), text, count=1)
```

**Create `scripts/m1_verdict.py`:**

```python
#!/usr/bin/env python
"""Write the M1 verdict tables into docs/results/m1.md (M1 design 8.4).

    python scripts/m1_verdict.py a0                   # after batch 1
    python scripts/m1_verdict.py a1                   # after batch 2
    python scripts/m1_verdict.py --dry-run rehearse-m1
    python scripts/m1_verdict.py a0 --run m1-a0-xfmr=m1-a0-xfmr-2

Reads only docs/results/runs/<name>/, which the export workflow commits --
never Kaggle. Writes only between the marker comments in m1.md; the prose
around them is written by hand. --dry-run parses one run, under any name, and
prints what it read without judging or writing anything (batch 0).

--run ROLE=RUN reads a rerun in place of the run a role names. The design
reruns a broken run under a new name (8.2, 8.3), and the tables name every
run they read, so a substitution is on the record. The rerun must be an m1-*
run: the rehearsal never stands in for one.

The early read is not binding, so an early run that never exported is left
out of its table rather than holding up the binding verdict.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deluge.eval.m1 import (A0_RUNS, A1_CFC, A1_CONV, EARLY_RUNS, a0_verdict,  # noqa: E402
                            a1_verdict, load_run, render_a0, render_a1,
                            render_early, replace_block, stability)

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "docs/results/runs"
PAGE = REPO / "docs/results/m1.md"


def load(root: Path, names):
    missing = [name for name in names if not (root / name / "final_eval.json").exists()]
    if missing:
        raise SystemExit(f"not exported yet: {', '.join(missing)} (under {root})")
    return [load_run(root / name) for name in names]


def main(argv=None, root: Path = RUNS, page: Path = PAGE) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("verdict", nargs="?", choices=("a0", "a1"))
    parser.add_argument("--dry-run", metavar="RUN")
    parser.add_argument("--run", action="append", default=[], metavar="ROLE=RUN",
                        help="read RUN in place of ROLE's run, e.g. "
                             "m1-a0-xfmr=m1-a0-xfmr-2; repeatable")
    args = parser.parse_args(argv)
    if args.dry_run:
        [run] = load(root, [args.dry_run])
        print(run)
        print("stability:", stability(run) or "stable")
        return 0
    if args.verdict is None:
        parser.error("name a verdict (a0, a1) or pass --dry-run RUN")

    roles = (*A0_RUNS, *EARLY_RUNS, *A1_CFC, *A1_CONV)
    reruns = dict(item.partition("=")[::2] for item in args.run)
    for role, name in reruns.items():
        if role not in roles:
            parser.error(f"--run {role}={name}: {role} is not one of {', '.join(roles)}")
        if not name.startswith("m1-"):
            parser.error(f"--run {role}={name}: a rerun must be an m1-* run")

    def named(names):
        return [reruns.get(name, name) for name in names]

    cfc_s1, cfc_s2, xfmr = load(root, named(A0_RUNS))
    a0 = a0_verdict(cfc_s1, cfc_s2, xfmr)
    blocks = {}
    if args.verdict == "a0":
        blocks["a0"] = render_a0([cfc_s1, cfc_s2, xfmr], a0)
        print(f"A0: {a0.outcome}")
    else:
        early = [name for name in named(EARLY_RUNS)
                 if (root / name / "final_eval.json").exists()]
        for name in sorted(set(named(EARLY_RUNS)) - set(early)):
            print(f"early read: {name} is not exported; left out")
        if a0.noise0 is not None and early:     # in units of A0's noise
            blocks["early"] = render_early(cfc_s1, load(root, early), a0.noise0)
        cfc, conv = load(root, named(A1_CFC)), load(root, named(A1_CONV))
        a1 = a1_verdict(cfc, conv)
        blocks["a1"] = render_a1([*cfc, *conv], a1)
        print(f"A1: {a1.outcome}")
    text = page.read_text()
    for key, body in blocks.items():
        text = replace_block(text, key, body)
    page.write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

**Create `docs/results/m1.md`:**

```markdown
# M1: A0 and the A1 go/no-go

The design and the pre-registered rules are in
`docs/superpowers/specs/2026-10-01-m1-design.md` (§7.3 stability, §8.3
verdicts). `scripts/m1_verdict.py` writes the tables between the marker
comments, from what the export workflow committed to `docs/results/runs/`.
The prose around them is written by hand once each verdict is in.

## A0: does CfC train stably to a matched transformer's loss?

Batch 1, screening budget (500M tokens): `m1-a0-cfc-s1`, `m1-a0-cfc-s2`,
`m1-a0-xfmr`.

<!-- m1_verdict:a0 -->
Not run yet.
<!-- /m1_verdict:a0 -->

## A1, early read (screening budget; not binding)

Batch 2: `m1-a1s-conv` and `m1-a1s-lru` against `m1-a0-cfc-s1`, in units of
A0's noise₀.

<!-- m1_verdict:early -->
Not run yet.
<!-- /m1_verdict:early -->

## A1, binding verdict (dev budget, three seeds per arm)

Batch 2: `m1-a1d-cfc-s1..3` against `m1-a1d-conv-s1..3`.

<!-- m1_verdict:a1 -->
Not run yet.
<!-- /m1_verdict:a1 -->

## Caveats

Known before any result:

- **Parameter matching.** Every arm is matched to A0's 110.02M parameters to
  within 0.07%: conv 110.09M, LRU 109.95M, transformer 110.07M. Both the conv
  and the transformer come out slightly larger, so a mismatch works against
  CfC.
- **The conv's width differs.** The conv arm runs at `d_inner` 872 against
  CfC's 1152, because that is where its parameters match.
- **`b_g`.** CfC and the LRU carry a gate bias, initialised at 1.278, that
  spec §3 does not list. Without it the gate cannot start near 1 (design D7).
- **The λ grid.** The init reads spec §3's "log-uniform" as a geometric grid
  of λ over heads (memories of 999 to 9 tokens), not a linear one (design D6).
- **The LRU arm measures the conv only.** Δ is always 1 at A1, so CfC against
  the LRU is what the short conv is worth. Δ is A3's question.
- **The transformer is the hybrid's attention, not a tuned transformer's.**
  GQA 12/4, four learned sinks, RoPE θ = 1M, and the same init and schedule
  as the hybrid.
- **A0's gap, if it was carried forward.** If A0 was stable but behind and
  its diagnosis found no bug, the gap and the diagnosis are recorded here
  (design 8.3).
```

- [ ] **Step 4: Run them to see them pass**

Run: `$PY -m pytest tests/test_m1_verdict.py -q`
Expected: `28 passed`. Then `$PY -m pytest -q`: `507 passed, 1 skipped`.

- [ ] **Step 5: Commit**

```bash
git add deluge/eval scripts/m1_verdict.py docs/results/m1.md tests/test_m1_verdict.py
git commit -F - <<'EOF'
eval: the pre-registered M1 verdicts and the results page

Stability first, on fixed thresholds; noise from stable runs only. A0
passes within 2 x noise0, and stable-but-behind is its own outcome. A1
is GO iff the three-seed mean gap is at least 2 noise / sqrt(3). The
script writes tables between markers in docs/results/m1.md from the
exported runs, and --dry-run parses batch 0. --run reads a rerun in its
role's place, and a missing early run never blocks the binding verdict.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_014aUsWk2mR3EEzk211iLJE2
EOF
```

---

