"""The M2 stage 1 verdict: which long-range path the M3 run gets (design 7).

Pre-registered on 2026-12-17, before any stage 1 result existed: this module
is the rule and nothing more. The M1 design's stability rule (7.3) is judged
first, with its fixed thresholds, and an unstable run among the nine means no
verdict -- not an outcome.

Three arms of three seeds: A0 (window-only; M1's m1-a1d-cfc-s1..3, reused),
S (chunk summaries, m2-a2-sum-s1..3) and G (one global-attention layer,
m2-a2-glob-s1..3). Roles are checked as M1's are, with two more fields: the
summary sources and the global layers, so that an A2 run cannot stand in for
A0 and M1's files, which predate the fields, read as window-only.

Comparisons carry EPS, so a value exactly on a boundary lands on the side the
rule names (>= at the bar and at R = 0.5) whatever the float rounding.
scripts/m2_verdict.py is the command line.
"""

import math
import statistics
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from deluge.eval.m1 import EPS, NOISE_FLOOR, Run, _unstable, runs_table

A2_A0 = ("m1-a1d-cfc-s1", "m1-a1d-cfc-s2", "m1-a1d-cfc-s3")
A2_SUM = ("m2-a2-sum-s1", "m2-a2-sum-s2", "m2-a2-sum-s3")
A2_GLOB = ("m2-a2-glob-s1", "m2-a2-glob-s2", "m2-a2-glob-s3")

# What each role's run is trained as: the mixer, the dev budget, the seed
# (1234, 4321, 7777), and the arm: which blocks feed summaries and which
# attention blocks are global.
ROLE_FIELDS = ("mixer", "total_tokens", "seed", "summary_sources", "global_layers")
_SEEDS = (1234, 4321, 7777)
ROLES = {
    **{name: ("cfc", 2_260_000_000, seed, (), ()) for name, seed in zip(A2_A0, _SEEDS)},
    **{name: ("cfc", 2_260_000_000, seed, (-1,), ()) for name, seed in zip(A2_SUM, _SEEDS)},
    **{name: ("cfc", 2_260_000_000, seed, (), (1,)) for name, seed in zip(A2_GLOB, _SEEDS)},
}
# Roles that differ only in their seed, whose spread is the noise estimate.
SEED_ROLES = (A2_A0, A2_SUM, A2_GLOB)

R_FLOOR = 0.5       # the share of the global layer's gain summaries must recover


@dataclass(frozen=True)
class A2Verdict:
    outcome: str      # "SUMMARIES" | "GLOBAL" | "WINDOW-ONLY" | "no verdict"
    noise: Optional[float] = None
    bar: Optional[float] = None
    d_s: Optional[float] = None          # mean(A0) - mean(S); > 0 means S is better
    d_g: Optional[float] = None          # mean(A0) - mean(G)
    r: Optional[float] = None            # d_s / d_g; None unless d_g > 0
    s_minus_g: Optional[float] = None    # mean(S) - mean(G); < 0 means S is better
    unstable: Dict[str, List[str]] = field(default_factory=dict)


def a2_verdict(a0: Sequence[Run], summaries: Sequence[Run], glob: Sequence[Run]) -> A2Verdict:
    """Design 7. All nine runs stable, else "no verdict". s is the largest n - 1
    sample SD of the three arms' losses, noise = max(sqrt(2) s, NOISE_FLOOR),
    bar = 2 noise / sqrt(3). d_S and d_G are the gains over A0 in mean loss.
    If the global layer helps (d_G >= bar): SUMMARIES if R = d_S / d_G >= 0.5,
    else GLOBAL -- summaries need not clear the bar themselves there. If it
    does not: SUMMARIES if d_S >= bar, else WINDOW-ONLY."""
    if len(a0) != 3 or len(summaries) != 3 or len(glob) != 3:
        raise ValueError("the verdict needs three seeds per arm")
    unstable = _unstable((*a0, *summaries, *glob))
    if unstable:
        return A2Verdict("no verdict", unstable=unstable)
    losses = [[run.full_loss for run in arm] for arm in (a0, summaries, glob)]
    s = max(statistics.stdev(arm) for arm in losses)
    noise = max(math.sqrt(2) * s, NOISE_FLOOR)
    bar = 2 * noise / math.sqrt(3)
    mean_a0, mean_s, mean_g = (statistics.fmean(arm) for arm in losses)
    d_s, d_g = mean_a0 - mean_s, mean_a0 - mean_g
    r = d_s / d_g if d_g > 0 else None
    if d_g >= bar - EPS:
        outcome = "SUMMARIES" if d_s / d_g >= R_FLOOR - EPS else "GLOBAL"
    else:
        outcome = "SUMMARIES" if d_s >= bar - EPS else "WINDOW-ONLY"
    return A2Verdict(outcome, noise, bar, d_s, d_g, r, mean_s - mean_g)


def render_a2(runs: Sequence[Run], verdict: A2Verdict) -> str:
    """The runs, the numbers, the two tests the outcome came from, the outcome.
    A number rounded for print can land on the far side of a boundary from the
    value the rule judged (R 0.4951 prints 0.50 at 2 dp), so the numbers carry
    6 places (R 4), and the two tests are printed as a2_verdict decides them:
    the same comparisons, with its EPS."""
    lines = [runs_table(runs), ""]
    if verdict.outcome == "no verdict":
        lines.append("**No verdict:** a run is unstable. Debug, fix, and rerun under "
                     "new names; instability is not an outcome.")
    else:
        r = "n/a (d_G <= 0)" if verdict.r is None else f"{verdict.r:.4f}"
        global_helps = verdict.d_g >= verdict.bar - EPS
        if global_helps:        # then d_G > 0, so R is a number
            second = f"R >= {R_FLOOR}: {_yes(verdict.r >= R_FLOOR - EPS)}"
        else:
            second = f"summaries help (d_S >= bar): {_yes(verdict.d_s >= verdict.bar - EPS)}"
        lines += [f"noise = {verdict.noise:.6f} nats; bar 2 x noise / sqrt(3) = "
                  f"{verdict.bar:.6f}; d_S = mean(A0) - mean(S) = {verdict.d_s:+.6f}; "
                  f"d_G = mean(A0) - mean(G) = {verdict.d_g:+.6f}; R = d_S / d_G = {r}; "
                  f"mean(S) - mean(G) = {verdict.s_minus_g:+.6f}.", "",
                  f"global helps (d_G >= bar): {_yes(global_helps)}; {second}.", "",
                  f"**A2: {verdict.outcome}.**"]
    return "\n".join(lines)


def _yes(test: bool) -> str:
    return "yes" if test else "no"
