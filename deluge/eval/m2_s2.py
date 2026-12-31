"""The M2 stage 2 verdict: which recurrent core Stage 3 and M3 use (design 7).

Pre-registered on 2026-12-29, before any stage 2 run existed: this module is
the rule and nothing more, and it is not edited once a stage 2 dev run starts
(design 4, anti-goals). Stage 1's deluge/eval/m2.py stays frozen at 9323b7f.
The M1 design's stability rule (7.3) is judged first, with its fixed
thresholds, and an unstable run among the nine means no verdict -- not an
outcome.

Three arms of three seeds:
  G   m2-a2-glob-s1..3   v0.2 CfC + one global layer, reused from stage 1
  V   m2-s2-vec-s1..3    cfc_v3: decoupled beta_t + 2D damped oscillators
  M   m2-s2-mat-s1..3    cfc_delta: + continuous-time DeltaRule matrix state

Roles are checked as stage 1's are, on the same five fields; the mixer is what
tells the arms apart. A winner must clear the bar over G, and M must clear it
over V too, to earn its larger state (R4). Comparisons carry EPS, so a value
exactly on a boundary lands on the side the rule names (>=) whatever the float
rounding. scripts/m2_verdict.py s2 is the command line.
"""

import math
import statistics
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from deluge.eval.m1 import EPS, NOISE_FLOOR, Run, _unstable, runs_table

S2_GLOB = ("m2-a2-glob-s1", "m2-a2-glob-s2", "m2-a2-glob-s3")
S2_VEC = ("m2-s2-vec-s1", "m2-s2-vec-s2", "m2-s2-vec-s3")
S2_MAT = ("m2-s2-mat-s1", "m2-s2-mat-s2", "m2-s2-mat-s3")

# What each role's run is trained as: the mixer, the dev budget, the seed
# (1234, 4321, 7777), and stage 1's arm fields -- no summaries, block 8 global
# (unit 1's attention block) -- which all three arms share.
ROLE_FIELDS = ("mixer", "total_tokens", "seed", "summary_sources", "global_layers")
_SEEDS = (1234, 4321, 7777)
ROLES = {
    **{name: ("cfc", 2_260_000_000, seed, (), (1,)) for name, seed in zip(S2_GLOB, _SEEDS)},
    **{name: ("cfc_v3", 2_260_000_000, seed, (), (1,)) for name, seed in zip(S2_VEC, _SEEDS)},
    **{name: ("cfc_delta", 2_260_000_000, seed, (), (1,)) for name, seed in zip(S2_MAT, _SEEDS)},
}
# Roles that differ only in their seed, whose spread is the noise estimate.
SEED_ROLES = (S2_GLOB, S2_VEC, S2_MAT)


@dataclass(frozen=True)
class S2Verdict:
    outcome: str      # "MATRIX" | "VECTOR" | "BASELINE" | "no verdict"
    noise: Optional[float] = None
    bar: Optional[float] = None
    d_v: Optional[float] = None          # mean(G) - mean(V); > 0 means V beats G
    d_m: Optional[float] = None          # mean(G) - mean(M); > 0 means M beats G
    d_mv: Optional[float] = None         # mean(V) - mean(M); > 0 means M beats V
    unstable: Dict[str, List[str]] = field(default_factory=dict)


def s2_verdict(glob: Sequence[Run], vec: Sequence[Run], mat: Sequence[Run]) -> S2Verdict:
    """Design 7. All nine runs stable, else "no verdict". s is the largest n - 1
    sample SD of the three arms' losses, noise = max(sqrt(2) s, NOISE_FLOOR),
    bar = 2 noise / sqrt(3). If V helps (d_V >= bar): MATRIX if M beats V by the
    bar (d_MV >= bar), else VECTOR. If it does not: MATRIX if M helps
    (d_M >= bar), else BASELINE.

    d_MV is mean(V) - mean(M) taken directly, not d_M - d_V, so mean(G)'s
    rounding cannot move it across the bar by an ulp."""
    if len(glob) != 3 or len(vec) != 3 or len(mat) != 3:
        raise ValueError("the verdict needs three seeds per arm")
    unstable = _unstable((*glob, *vec, *mat))
    if unstable:
        return S2Verdict("no verdict", unstable=unstable)
    losses = [[run.full_loss for run in arm] for arm in (glob, vec, mat)]
    s = max(statistics.stdev(arm) for arm in losses)
    noise = max(math.sqrt(2) * s, NOISE_FLOOR)
    bar = 2 * noise / math.sqrt(3)
    mean_g, mean_v, mean_m = (statistics.fmean(arm) for arm in losses)
    d_v, d_m, d_mv = mean_g - mean_v, mean_g - mean_m, mean_v - mean_m
    if d_v >= bar - EPS:
        outcome = "MATRIX" if d_mv >= bar - EPS else "VECTOR"
    else:
        outcome = "MATRIX" if d_m >= bar - EPS else "BASELINE"
    return S2Verdict(outcome, noise, bar, d_v, d_m, d_mv)


def render_s2(runs: Sequence[Run], verdict: S2Verdict) -> str:
    """The runs, the numbers, the three tests the outcome came from, the
    outcome. The numbers carry 6 places, and the tests are printed as
    s2_verdict decides them, with its EPS, so a gain that rounds onto the bar
    prints on the side it was judged."""
    lines = [runs_table(runs), ""]
    if verdict.outcome == "no verdict":
        lines.append("**No verdict:** a run is unstable. Debug, fix, and rerun under "
                     "new names; instability is not an outcome.")
    else:
        v_helps = verdict.d_v >= verdict.bar - EPS
        m_helps = verdict.d_m >= verdict.bar - EPS
        m_beats_v = verdict.d_mv >= verdict.bar - EPS
        lines += [
            f"noise = {verdict.noise:.6f} nats; bar 2 x noise / sqrt(3) = {verdict.bar:.6f}; "
            f"d_V = mean(G) - mean(V) = {verdict.d_v:+.6f}; "
            f"d_M = mean(G) - mean(M) = {verdict.d_m:+.6f}; "
            f"d_MV = mean(V) - mean(M) = {verdict.d_mv:+.6f}.",
            "",
            f"V helps (d_V >= bar): {_yes(v_helps)}; "
            f"M helps (d_M >= bar): {_yes(m_helps)}; "
            f"M beats V by bar (d_MV >= bar): {_yes(m_beats_v)}.",
            "",
            f"**S2: {verdict.outcome}.**",
        ]
    return "\n".join(lines)


def _yes(test: bool) -> str:
    return "yes" if test else "no"
