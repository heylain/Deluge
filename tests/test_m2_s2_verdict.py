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
    known = subprocess.run(["git", "cat-file", "-e", "9323b7f^{commit}"], cwd=REPO,
                           capture_output=True)
    if known.returncode:
        pytest.fail("commit 9323b7f is not in this clone (a shallow clone?): fetch the "
                    "full history, or the freeze cannot be checked")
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


def test_the_verdict_needs_three_seeds_per_arm():
    g, v, m = three()
    with pytest.raises(ValueError, match="three seeds"):
        s2_verdict(g, v, m[:2])


def test_raising_d_v_only_moves_toward_vector_and_no_arm_wins_under_the_bar():
    # Design 7, R4: lowering mean(V) at fixed mean(M) moves BASELINE -> VECTOR or
    # MATRIX -> VECTOR, never away from VECTOR; and a winner always clears bar over G.
    grid = [-0.01, 0.0, 0.008, BAR - 1e-5, BAR, BAR + 0.005, 2 * BAR, 3 * BAR]
    for dm in grid:
        seen = []
        for dv in grid:
            r = s2_verdict(*three((3.0, 0.001), (3.0 - dv, 0.001), (3.0 - dm, 0.001)))
            if r.outcome == "VECTOR":
                assert r.d_v >= r.bar - EPS
            if r.outcome == "MATRIX":
                assert r.d_m >= r.bar - EPS
            seen.append(r.outcome)
        if "VECTOR" in seen:
            first = seen.index("VECTOR")
            assert set(seen[first:]) == {"VECTOR"}, (dm, seen)
        leading = next((i for i, o in enumerate(seen) if o != "BASELINE"), len(seen))
        assert "BASELINE" not in seen[leading:], (dm, seen)
        if "BASELINE" in seen:
            assert set(seen) <= {"BASELINE", "VECTOR"}, (dm, seen)


def test_render_prints_no_verdict_and_names_no_outcome():
    g, v, m = three()
    m[0] = Run(**{**m[0].__dict__, "full_loss": float("nan")})
    text = render_s2([*g, *v, *m], s2_verdict(g, v, m))
    assert "**No verdict:**" in text and "**S2:" not in text


def test_g_s_stage1_exports_fill_the_g_roles_on_one_platform():
    # The real exports of m2-a2-glob-s1..3: what stage 2 reuses as G must read as
    # G's role and share one platform, labelled G's.
    runs = dict(zip(S2_GLOB, m2_verdict.load(m2_verdict.RUNS, list(S2_GLOB))))
    assert role_problems(runs, ROLES, ROLE_FIELDS, SEED_ROLES) == []
    problems, note = m2_verdict.platform_check(m2_verdict.RUNS, list(S2_GLOB), [],
                                               base_label="G")
    assert problems == []
    assert note.startswith("Platform: every session of the nine runs ran on G's "
                           "(`m2-a2-glob-s1` session 1): ")


def test_s2_refuses_a_platform_difference_against_g_and_writes_nothing(tmp_path):
    root, page = tmp_path / "runs", tmp_path / "m2.md"
    export_s2(root)
    path = root / S2_MAT[1] / "platform.json"
    info = json.loads(path.read_text())
    info["env"][0]["driver"] = "621.10"
    path.write_text(json.dumps(info))
    text = "x\n<!-- m2_verdict:s2 -->\nNot run yet.\n<!-- /m2_verdict:s2 -->\n"
    page.write_text(text)
    with pytest.raises(SystemExit) as refused:
        m2_verdict.main(["s2"], root=root, page=page)
    assert f"{S2_MAT[1]} session 1: driver 621.10, but G's is 620.85.02" in str(refused.value)
    assert "M2 stage 2 design 6.2" in str(refused.value)
    assert page.read_text() == text
    assert m2_verdict.main(["s2", "--accept-platform", "driver=621.10"],
                           root=root, page=page) == 0
    assert (f"driver 621.10, not G's 620.85.02, in `{S2_MAT[1]}` session 1"
            in page.read_text())


def test_s2_refuses_a_run_trained_as_another_arm(tmp_path):
    root, page = tmp_path / "runs", tmp_path / "m2.md"
    export_s2(root)
    path = root / S2_VEC[2] / "final_eval.json"
    final = json.loads(path.read_text())
    final["mixer"] = "cfc"
    path.write_text(json.dumps(final))
    text = "<!-- m2_verdict:s2 -->\nNot run yet.\n<!-- /m2_verdict:s2 -->\n"
    page.write_text(text)
    with pytest.raises(SystemExit) as refused:
        m2_verdict.main(["s2"], root=root, page=page)
    assert f"{S2_VEC[2]}: {S2_VEC[2]} has mixer 'cfc'" in str(refused.value)
    assert page.read_text() == text
