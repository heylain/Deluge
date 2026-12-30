### Task 6: Frozen Stage 2 pre-registered verdict (`deluge/eval/m2_s2.py`, `scripts/m2_verdict.py s2`, `docs/results/m2.md`)

**Files:**
- Create: `deluge/eval/m2_s2.py`
- Modify: `scripts/m2_verdict.py`
- Modify: `docs/results/m2.md`
- Modify: `docs/project-structure.md`
- Create: `tests/test_m2_s2_verdict.py`

**Interfaces:**
- Consumes: `EPS`, `NOISE_FLOOR`, `Run`, `_unstable`, `runs_table`, `data_problems`, `repeated_runs`, `replace_block`, `role_problems` from `deluge/eval/m1.py`; untouched `deluge/eval/m2.py`.
- Produces in `deluge/eval/m2_s2.py`:
  - `S2_GLOB = ("m2-a2-glob-s1", "m2-a2-glob-s2", "m2-a2-glob-s3")`
  - `S2_VEC = ("m2-s2-vec-s1", "m2-s2-vec-s2", "m2-s2-vec-s3")`
  - `S2_MAT = ("m2-s2-mat-s1", "m2-s2-mat-s2", "m2-s2-mat-s3")`
  - `ROLE_FIELDS = ("mixer", "total_tokens", "seed", "summary_sources", "global_layers")`, `ROLES`, `SEED_ROLES = (S2_GLOB, S2_VEC, S2_MAT)`.
  - `S2Verdict(outcome, noise=None, bar=None, d_v=None, d_m=None, d_mv=None, unstable={})` (`outcome ∈ {"MATRIX", "VECTOR", "BASELINE", "no verdict"}`).
  - `s2_verdict(glob: Sequence[Run], vec: Sequence[Run], mat: Sequence[Run]) -> S2Verdict`.
  - `render_s2(runs: Sequence[Run], verdict: S2Verdict) -> str`.
- Produces in `scripts/m2_verdict.py`:
  - `platform_check(root, names, accept, base_label: str = "A0")` (`"A0"` default preserves existing callers in `tests/test_m2_verdict.py` and `a2` character-for-character; `"G"` is used by `s2`).
  - `main(argv)` accepts `choices=("a2", "s2")`, writing `s2` into `<!-- m2_verdict:s2 --> ... <!-- /m2_verdict:s2 -->`.

- [ ] **Step 1: Write the failing tests in `tests/test_m2_s2_verdict.py`**

Create `tests/test_m2_s2_verdict.py`:
```python
"""Boundary, monotonicity, role and platform tests for M2 stage 2's pre-registered rule."""

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from deluge.chain.export import eval_row, write_csv
from deluge.eval.m1 import EPS, Run, role_problems
from deluge.eval.m2_s2 import (ROLE_FIELDS, ROLES, S2_GLOB, S2_MAT, S2_VEC, SEED_ROLES,
                               render_s2, s2_verdict)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import m2_verdict  # noqa: E402

BAR = 2 * 0.01 / math.sqrt(3)
SEEDS = (1234, 4321, 7777)
DATA = {"dataset": "HeyLain/deluge-long4k", "revision": "a" * 40,
        "train_tokens": 2_400_000_000}
SESSION = {"torch": "2.14.0+cu130", "cuda": "13.0", "cudnn": 92400,
           "gpu_names": ["NVIDIA GeForce RTX 5070 Ti"], "gpu_count": 1,
           "driver": "620.85.02", "micro_batch": 2, "data_parallel": False}
BOUNDARY_MEANS = (3.0, 2.82)


def make_run(name, loss, mixer="cfc", seed=1234, summary_sources=(), global_layers=(1,),
             best=None, subset=None):
    subset = loss if subset is None else subset
    return Run(name=name, full_loss=loss, subset_loss=subset,
               best_in_run_subset=subset if best is None else best,
               decay_min=[0.9], decay_max=[0.999], steps=8621, skipped_steps=0,
               seed=seed, total_tokens=2_260_000_000, seq_len=4096, mixer=mixer,
               data=DATA, summary_sources=summary_sources, global_layers=global_layers)


def around(mean, sd=0.001):
    return [mean - sd, mean, mean + sd]


def make_arm(names, mixer, mean, sd=0.001):
    return [make_run(name, loss, mixer=mixer, seed=seed)
            for name, loss, seed in zip(names, around(mean, sd), SEEDS)]


def three(g=(2.82, 0.001), v=(2.82, 0.001), m=(2.82, 0.001)):
    return (make_arm(S2_GLOB, "cfc", *g),
            make_arm(S2_VEC, "cfc_v3", *v),
            make_arm(S2_MAT, "cfc_delta", *m))


def test_stage1_m2_py_stays_frozen_at_9323b7f():
    diff = subprocess.run(["git", "diff", "9323b7f", "--", "deluge/eval/m2.py"],
                          cwd=REPO, check=True, capture_output=True, text=True)
    assert diff.stdout == ""


def test_floor_and_noisiest_arm_set_bar():
    res = s2_verdict(*three())
    assert res.noise == pytest.approx(0.01, abs=1e-12)
    assert res.bar == pytest.approx(BAR, abs=1e-12)
    for noisy in ("g", "v", "m"):
        sds = {"g": 0.001, "v": 0.001, "m": 0.001, noisy: 0.02}
        r = s2_verdict(*three((2.82, sds["g"]), (2.82, sds["v"]), (2.82, sds["m"])))
        assert r.noise == pytest.approx(math.sqrt(2) * 0.02, abs=1e-12)


@pytest.mark.parametrize("base", BOUNDARY_MEANS)
def test_exact_bar_boundaries_for_vector_and_matrix(base):
    # Neither helps -> BASELINE
    assert s2_verdict(*three((base, 0.001), (base - BAR + 1e-6, 0.001),
                             (base - BAR + 1e-6, 0.001))).outcome == "BASELINE"
    # Only V at bar -> VECTOR
    rv = s2_verdict(*three((base, 0.001), (base - BAR, 0.001), (base, 0.001)))
    assert rv.outcome == "VECTOR"
    # Only M at bar (even when V has a sub-bar gain, e.g. +0.008) -> MATRIX
    rm = s2_verdict(*three((base, 0.001), (base - 0.008, 0.001), (base - BAR, 0.001)))
    assert rm.outcome == "MATRIX"
    # Both beat G by bar, M beats V by < bar -> VECTOR
    rv2 = s2_verdict(*three((base, 0.001), (base - BAR, 0.001),
                            (base - 2 * BAR + 1e-6, 0.001)))
    assert rv2.outcome == "VECTOR"
    # Both beat G by bar, M beats V by exactly bar -> MATRIX
    rm2 = s2_verdict(*three((base, 0.001), (base - BAR, 0.001), (base - 2 * BAR, 0.001)))
    assert rm2.outcome == "MATRIX"


def test_monotonicity_across_dv_and_dm_grid():
    rank_m = {"BASELINE": 0, "VECTOR": 1, "MATRIX": 2}
    grid = [-0.01, 0.0, 0.008, BAR - 1e-5, BAR, BAR + 0.005, 2 * BAR, 3 * BAR]
    for dv in grid:
        outcomes = [s2_verdict(*three((3.0, 0.001), (3.0 - dv, 0.001), (3.0 - dm, 0.001))).outcome
                    for dm in grid]
        # Increasing d_M never downgrades MATRIX to VECTOR/BASELINE, nor VECTOR to BASELINE.
        for a, b in zip(outcomes, outcomes[1:]):
            assert rank_m[b] >= rank_m[a], (dv, outcomes)


@pytest.mark.parametrize("which", ["g", "v", "m"])
def test_any_unstable_run_gives_no_verdict(which):
    g, v, m = three(v=(2.80, 0.001), m=(2.78, 0.001))
    arms = {"g": g, "v": v, "m": m}
    bad = arms[which][2]
    arms[which][2] = Run(**{**bad.__dict__, "skipped_steps": 200})
    res = s2_verdict(arms["g"], arms["v"], arms["m"])
    assert res.outcome == "no verdict" and list(res.unstable) == [bad.name]


def test_roles_distinguish_cfc_cfc_v3_and_cfc_delta():
    g, v, m = three()
    clean = dict(zip((*S2_GLOB, *S2_VEC, *S2_MAT), (*g, *v, *m)))
    assert role_problems(clean, ROLES, ROLE_FIELDS, SEED_ROLES) == []
    swapped = dict(clean)
    swapped[S2_VEC[0]] = make_run(S2_VEC[0], 2.80, mixer="cfc_delta", seed=1234)
    problems = role_problems(swapped, ROLES, ROLE_FIELDS, SEED_ROLES)
    assert problems and any("cfc_v3" in p for p in problems)


def export_s2(root, g_loss=2.82, v_loss=2.80, m_loss=2.78):
    for names, loss in ((S2_GLOB, g_loss), (S2_VEC, v_loss), (S2_MAT, m_loss)):
        for i, name in enumerate(names):
            mixer, tokens, seed, summary, glob = ROLES[name]
            out = root / name
            out.mkdir(parents=True)
            val = loss + 0.001 * i
            (out / "final_eval.json").write_text(json.dumps({
                "seed": seed, "total_tokens": tokens, "seq_len": 4096, "mixer": mixer,
                "data": DATA, "summary_sources": list(summary), "global_layers": list(glob),
                "step": 8621, "full_loss": val, "subset_loss": val, "skipped_steps": 0,
                "buckets": {"0-512": val + 0.1, "512-1536": val, "1536-4096": val - 0.03},
                "decay": {"min": [0.9], "median": [0.95], "max": [0.999]},
                "state_rms": [1.0],
            }))
            write_csv(out / "evals.csv", [eval_row({"step": 381, "subset_loss": val + 0.2})])
            (out / "platform.json").write_text(json.dumps({
                "env": [dict(SESSION)], "gpu": "RTX 5070 Ti",
                "history": [{"session": 1, "exit_code": 0}],
            }))


def test_cli_writes_s2_marker_and_keeps_a2_untouched(tmp_path):
    root = tmp_path / "runs"
    export_s2(root)
    page = tmp_path / "m2.md"
    original = (REPO / "docs/results/m2.md").read_text()
    page.write_text(original)
    assert m2_verdict.main(["s2"], root=root, page=page) == 0
    written = page.read_text()
    assert "**S2: MATRIX.**" in written
    assert "Platform: every session of the nine runs ran on G's (`m2-a2-glob-s1` session 1):" in written
    # Stage 1's a2 block stays untouched.
    assert "**A2: GLOBAL.**" in written
    rendered = render_s2([], s2_verdict(*three((2.82, 0.001), (2.80, 0.001), (2.78, 0.001))))
    assert "V helps (d_V >= bar): yes; M helps (d_M >= bar): yes; M beats V by bar (d_MV >= bar): yes." in rendered
```

- [ ] **Step 2: Run pytest to verify failure**

Run: `.venv/bin/python -m pytest -q tests/test_m2_s2_verdict.py`
Expected: FAIL with `ModuleNotFoundError: No module named 'deluge.eval.m2_s2'`.

- [ ] **Step 3: Implement `deluge/eval/m2_s2.py`, extend `scripts/m2_verdict.py`, and add the Stage 2 marker to `docs/results/m2.md`**

Create `deluge/eval/m2_s2.py`:
```python
"""The M2 stage 2 verdict: which recurrent core Stage 3 and M3 use (design §7).

Pre-registered on 2026-12-29, before any stage 2 run existed: this module is
the rule and nothing more. Stage 1's deluge/eval/m2.py stays frozen at 9323b7f.

Three arms of three seeds:
  G   m2-a2-glob-s1..3  (reused Stage 1 winner: v0.2 CfC + global layer 1)
  V   m2-s2-vec-s1..3   (cfc_v3: decoupled beta_t + 2D damped oscillators)
  M   m2-s2-mat-s1..3   (cfc_delta: + continuous-time DeltaRule matrix state)
"""

import math
import statistics
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from deluge.eval.m1 import EPS, NOISE_FLOOR, Run, _unstable, runs_table

S2_GLOB = ("m2-a2-glob-s1", "m2-a2-glob-s2", "m2-a2-glob-s3")
S2_VEC = ("m2-s2-vec-s1", "m2-s2-vec-s2", "m2-s2-vec-s3")
S2_MAT = ("m2-s2-mat-s1", "m2-s2-mat-s2", "m2-s2-mat-s3")

ROLE_FIELDS = ("mixer", "total_tokens", "seed", "summary_sources", "global_layers")
_SEEDS = (1234, 4321, 7777)
ROLES = {
    **{name: ("cfc", 2_260_000_000, seed, (), (1,)) for name, seed in zip(S2_GLOB, _SEEDS)},
    **{name: ("cfc_v3", 2_260_000_000, seed, (), (1,)) for name, seed in zip(S2_VEC, _SEEDS)},
    **{name: ("cfc_delta", 2_260_000_000, seed, (), (1,)) for name, seed in zip(S2_MAT, _SEEDS)},
}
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
    """Design §7. All nine runs stable, else 'no verdict'. Qualifying + bar step-up."""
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
    d_v = mean_g - mean_v
    d_m = mean_g - mean_m
    d_mv = mean_v - mean_m
    if d_v >= bar - EPS:
        outcome = "MATRIX" if d_mv >= bar - EPS else "VECTOR"
    else:
        outcome = "MATRIX" if d_m >= bar - EPS else "BASELINE"
    return S2Verdict(outcome, noise, bar, d_v, d_m, d_mv)


def render_s2(runs: Sequence[Run], verdict: S2Verdict) -> str:
    """Render runs table, 6-dp statistics, boolean tests, and bold outcome."""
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
```

Update `scripts/m2_verdict.py` so `platform_check` accepts `base_label: str = "A0"` (keeping `a2` character-for-character identical) and `main` dispatches `"a2"` or `"s2"`:

```python
from deluge.eval import m2_s2  # noqa: E402

DESIGNS = {
    "a2": ("A0", "M2 stage 1 design 6.2, and 5.4 for A0",
           (A2_A0, A2_SUM, A2_GLOB), ROLES, ROLE_FIELDS, SEED_ROLES,
           a2_verdict, render_a2, "A2"),
    "s2": ("G", "M2 stage 2 design 6.2, and 5.5 for G",
           (m2_s2.S2_GLOB, m2_s2.S2_VEC, m2_s2.S2_MAT),
           m2_s2.ROLES, m2_s2.ROLE_FIELDS, m2_s2.SEED_ROLES,
           m2_s2.s2_verdict, m2_s2.render_s2, "S2"),
}
```
Inside `platform_check(root: Path, names: Sequence[str], accept: Sequence[str], base_label: str = "A0")`, replace the four `"A0's"` strings with `f"{base_label}'s"` (`f"{name}: no platform.json, so its software cannot be checked against {base_label}'s"`, `f"but {base_label}'s is {shown(expected)}"`, `f"no judged run differs from {base_label}'s platform that way"`, `f"Platform: every session of the nine runs ran on {base_label}'s (\`{names[0]}\` session 1): "`, and `f"not {base_label}'s {shown(a0_values.get(field))}"`).
Inside `main(argv=None, root: Path = RUNS, page: Path = PAGE) -> int`:
```python
    parser.add_argument("verdict", nargs="?", choices=("a2", "s2"))
    ...
    if args.verdict is None:
        parser.error("name a verdict (a2 or s2) or pass --dry-run RUN")

    (base_label, design_ref, groups, roles_map, role_fields, seed_roles,
     judge_fn, render_fn, label_upper) = DESIGNS[args.verdict]
    roles = tuple(role for group in groups for role in group)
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

    judged = dict(zip(roles, load(root, [resolved[role] for role in roles])))
    platform_problems, platform_note = platform_check(
        root, [resolved[role] for role in roles], args.accept_platform, base_label=base_label)
    refuse(role_problems(judged, roles_map, role_fields, seed_roles)
           + data_problems(list(judged.values())) + platform_problems, design_ref)
    arm_runs = [[judged[role] for role in group] for group in groups]
    verdict = judge_fn(*arm_runs)
    flat_runs = [run for group in arm_runs for run in group]
    body = platform_note + "\n\n" + render_fn(flat_runs, verdict)
    print(platform_note)
    print(f"{label_upper}: {verdict.outcome}")
    page.write_text(replace_block(page.read_text(), args.verdict, body, prefix="m2_verdict"))
    return 0
```

Append the Stage 2 placeholder section to `docs/results/m2.md`:
```markdown

---

## Stage 2: v0.3 recurrent core

The design and the pre-registered rule are in
`docs/superpowers/specs/2026-12-29-m2-stage2-design.md` (§7 the rule, §8 the
reported measures, §9 this section). `deluge/eval/m2_s2.py` holds the frozen
Stage 2 rule; Stage 1's `deluge/eval/m2.py` remains untouched at `9323b7f`.

Dev budget (2.26B tokens), three seeds per arm (1234, 4321, 7777):

- G, baseline (v0.2 CfC + block 8 global): `m2-a2-glob-s1..3`, reused from Stage 1.
- V, vector v0.3 CfC (`cfc_v3`, decoupled `λ_t`/`β_t` + 2D damped oscillators): `m2-s2-vec-s1..3`.
- M, matrix v0.3 CfC (`cfc_delta`, continuous-time `Δ`-DeltaRule, `d_state = 32`): `m2-s2-mat-s1..3`.

<!-- m2_verdict:s2 -->
Not run yet.
<!-- /m2_verdict:s2 -->
```

Update `docs/project-structure.md` tree lines under `mixers/`, `kernels/`, `eval/`, and `scripts/` to list `cfc_v3.py`, `cfc_delta.py`, `oscillator_scan.py`, `delta_scan.py`, `m2_s2.py`, and `m2_s2_analysis.py`.

- [ ] **Step 4: Run both test suites and verify `a2` idempotence & `m2.py` freeze**

Run:
```bash
.venv/bin/python -m pytest -q
.venv-cuda/bin/python -m pytest -q
git diff 9323b7f -- deluge/eval/m2.py
```
Expected: both suites PASS (`tests/test_m2_verdict.py` including `test_the_results_page_has_the_marker` and `tests/test_m2_s2_verdict.py`), and `git diff 9323b7f -- deluge/eval/m2.py` is empty.

- [ ] **Step 5: Commit**

```bash
git add deluge/eval/m2_s2.py scripts/m2_verdict.py docs/results/m2.md docs/project-structure.md tests/test_m2_s2_verdict.py
git commit -m "m2: pre-register stage 2 verdict rule (m2_s2) and results markers"
```

---

