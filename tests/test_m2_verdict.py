"""The pre-registered A2 rule (M2 stage 1 design 7), at its boundaries."""

import json
import math
import statistics
import sys
from pathlib import Path

import pytest

from deluge.chain.export import eval_row, write_csv
from deluge.eval.m1 import EPS, Run, replace_block, role_problems
from deluge.eval.m2 import (A2_A0, A2_GLOB, A2_SUM, R_FLOOR, ROLE_FIELDS, ROLES, SEED_ROLES,
                            a2_verdict, render_a2)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import m2_verdict  # noqa: E402

BAR = 2 * 0.01 / math.sqrt(3)            # the floor binds: 0.011547
SEEDS = (1234, 4321, 7777)
DATA = {"dataset": "heylaine/deluge-long4k", "revision": "a" * 40,
        "train_tokens": 2_400_000_000}
ARMS = {"a0": ((), ()), "summaries": ((-1,), ()), "global": ((), (1,))}


def run(name, loss, seed=1234, summary_sources=(), global_layers=(), best=None, subset=None):
    subset = loss if subset is None else subset
    return Run(name=name, full_loss=loss, subset_loss=subset,
               best_in_run_subset=subset if best is None else best,
               decay_min=[0.9], decay_max=[0.999], steps=1000, skipped_steps=0,
               seed=seed, total_tokens=2_260_000_000, seq_len=4096, mixer="cfc", data=DATA,
               summary_sources=summary_sources, global_layers=global_layers)


def arm(prefix, losses, **identity):
    """Three stable runs, one per seed, with the A2 roles' identities."""
    return [run(f"{prefix}-s{i + 1}", loss, seed=seed, **identity)
            for i, (loss, seed) in enumerate(zip(losses, SEEDS))]


def around(mean, sd):
    """Three losses with this mean and this n - 1 sample SD."""
    return [mean - sd, mean, mean + sd]


def three(a0=(3.0, 0.001), s=(3.0, 0.001), g=(3.0, 0.001)):
    """(mean, sd) per arm -> the three arms as the verdict takes them."""
    return (arm("a0", around(*a0), summary_sources=(), global_layers=()),
            arm("sum", around(*s), summary_sources=(-1,)),
            arm("glob", around(*g), global_layers=(1,)))


def test_the_floor_binds_when_every_arm_is_tight():
    v = a2_verdict(*three())
    assert v.noise == pytest.approx(0.01, abs=1e-12)
    assert v.bar == pytest.approx(BAR, abs=1e-12)


@pytest.mark.parametrize("noisy", ["a0", "summaries", "global"])
def test_the_noisiest_arm_sets_the_bar(noisy):
    sd = {"a0": 0.001, "summaries": 0.001, "global": 0.001, noisy: 0.02}
    v = a2_verdict(*three((3.0, sd["a0"]), (3.0, sd["summaries"]), (3.0, sd["global"])))
    assert v.noise == pytest.approx(math.sqrt(2) * 0.02, abs=1e-12)
    assert v.bar == pytest.approx(2 * math.sqrt(2) * 0.02 / math.sqrt(3), abs=1e-12)


def test_global_helps_and_summaries_recover_half():
    v = a2_verdict(*three(s=(2.99, 0.001), g=(2.98, 0.001)))
    assert v.d_s == pytest.approx(0.01, abs=1e-12) and v.d_g == pytest.approx(0.02, abs=1e-12)
    assert v.outcome == "SUMMARIES"
    assert v.r == pytest.approx(0.5, abs=1e-12)
    assert v.s_minus_g == pytest.approx(0.01, abs=1e-12)


def test_global_helps_and_summaries_recover_less():
    v = a2_verdict(*three(s=(3.0 - 0.0099, 0.001), g=(2.98, 0.001)))
    assert v.d_s == pytest.approx(0.0099, abs=1e-12)
    assert v.d_g == pytest.approx(0.02, abs=1e-12)
    assert v.outcome == "GLOBAL"
    assert v.r == pytest.approx(0.0099 / 0.02, abs=1e-12)


def test_summaries_under_the_bar_still_stay_on_the_half_floor():
    # The builder-check case (design 7): d_s just under the bar, d_g over it.
    v = a2_verdict(*three(s=(3.0 - 0.011, 0.001), g=(3.0 - 0.012, 0.001)))
    assert v.d_s == pytest.approx(0.011, abs=1e-12) and v.d_s < v.bar
    assert v.d_g == pytest.approx(0.012, abs=1e-12)
    assert v.outcome == "SUMMARIES" and v.r == pytest.approx(0.011 / 0.012, abs=1e-12)


def test_summaries_clearing_the_bar_do_not_rescue_a_low_r():
    # The owner's decision (design 7): with the global layer helping, R >= 0.5
    # alone decides. Summaries that clear the bar against A0 but recover 40% of
    # the global layer's gain give GLOBAL.
    v = a2_verdict(*three(s=(3.0 - 0.012, 0.001), g=(3.0 - 0.030, 0.001)))
    assert v.d_s == pytest.approx(0.012, abs=1e-12) and v.d_s > v.bar
    assert v.d_g == pytest.approx(0.030, abs=1e-12)
    assert v.r == pytest.approx(0.4, abs=1e-12)
    assert v.outcome == "GLOBAL"


# The A0 means the bar-boundary tests run at. A gain of exactly BAR computed at
# mean 3.0 lands 2.0e-16 above the bar, where >, >= and a dropped EPS all pass;
# at 2.87 it lands 2.4e-16 below, where only the rule's EPS puts it on the bar.
BOUNDARY_MEANS = (3.0, 2.87)


def at_the_bar(mean, which):
    """The three arms, all at this mean, but which ("s" or "g") one BAR better."""
    means = {"a0": mean, "s": mean, "g": mean, which: mean - BAR}
    return three((means["a0"], 0.001), (means["s"], 0.001), (means["g"], 0.001))


@pytest.mark.parametrize("which", ["s", "g"])
def test_the_boundary_means_land_on_both_sides_of_the_bar(which):
    # Guard: the boundary tests below test the EPS only while this holds.
    misses = []
    for mean in BOUNDARY_MEANS:
        v = a2_verdict(*at_the_bar(mean, which))
        misses.append((v.d_s if which == "s" else v.d_g) - v.bar)
    assert min(misses) < 0 < max(misses) and max(map(abs, misses)) < 1e-15


@pytest.mark.parametrize("mean", BOUNDARY_MEANS)
def test_global_exactly_at_the_bar_helps(mean):
    v = a2_verdict(*at_the_bar(mean, "g"))
    assert v.bar == pytest.approx(BAR, abs=1e-12)
    assert v.d_g == pytest.approx(BAR, abs=1e-12) and v.d_s == pytest.approx(0.0, abs=1e-12)
    assert v.outcome == "GLOBAL" and v.r == pytest.approx(0.0, abs=1e-12)


def test_global_just_under_the_bar_does_not_help():
    v = a2_verdict(*three(s=(3.0 - 0.005, 0.001), g=(3.0 - (BAR - 1e-6), 0.001)))
    assert v.d_s == pytest.approx(0.005, abs=1e-12)
    assert v.d_g == pytest.approx(BAR - 1e-6, abs=1e-12)
    assert v.outcome == "WINDOW-ONLY"        # neither clears the bar
    assert v.r == pytest.approx(0.005 / (BAR - 1e-6), abs=1e-12)


@pytest.mark.parametrize("mean", BOUNDARY_MEANS)
def test_without_global_summaries_at_the_bar_go_in(mean):
    v = a2_verdict(*at_the_bar(mean, "s"))
    assert v.bar == pytest.approx(BAR, abs=1e-12)
    assert v.d_s == pytest.approx(BAR, abs=1e-12) and v.d_g == pytest.approx(0.0, abs=1e-12)
    assert v.outcome == "SUMMARIES" and v.r is None


def test_without_global_summaries_under_the_bar_stay_out():
    v = a2_verdict(*three(s=(3.0 - (BAR - 1e-6), 0.001)))
    assert v.d_s == pytest.approx(BAR - 1e-6, abs=1e-12)
    assert v.d_g == pytest.approx(0.0, abs=1e-12)
    assert v.outcome == "WINDOW-ONLY"


@pytest.mark.parametrize("g_mean", [3.0, 3.01])
def test_r_is_none_when_global_does_not_beat_a0(g_mean):
    v = a2_verdict(*three(s=(2.98, 0.001), g=(g_mean, 0.001)))
    assert v.d_s == pytest.approx(0.02, abs=1e-12)
    assert v.d_g == pytest.approx(3.0 - g_mean, abs=1e-12)
    assert v.r is None
    assert v.outcome == "SUMMARIES"          # d_g <= 0: summaries judged on their own
    assert v.s_minus_g == pytest.approx(2.98 - g_mean, abs=1e-12)


def test_the_gap_between_the_paths_is_reported_whatever_the_outcome():
    v = a2_verdict(*three(s=(3.0, 0.001), g=(2.98, 0.001)))
    assert v.d_s == pytest.approx(0.0, abs=1e-12) and v.d_g == pytest.approx(0.02, abs=1e-12)
    assert v.outcome == "GLOBAL"
    assert v.s_minus_g == pytest.approx(0.02, abs=1e-12)


@pytest.mark.parametrize("arm_name", ["a0", "summaries", "global"])
def test_any_unstable_run_means_no_verdict(arm_name):
    a0, summaries, glob = three(s=(2.99, 0.001), g=(2.98, 0.001))
    arms = {"a0": a0, "summaries": summaries, "global": glob}
    bad = arms[arm_name][1]
    arms[arm_name][1] = Run(**{**bad.__dict__, "subset_loss": 3.5, "best_in_run_subset": 3.0})
    v = a2_verdict(arms["a0"], arms["summaries"], arms["global"])
    assert v.outcome == "no verdict"
    assert list(v.unstable) == [bad.name]
    assert v.bar is None and v.d_s is None and v.r is None


def test_the_verdict_needs_three_seeds_per_arm():
    a0, summaries, glob = three()
    with pytest.raises(ValueError):
        a2_verdict(a0[:2], summaries, glob)


def test_the_floor_and_constants_are_the_registered_ones():
    assert R_FLOOR == 0.5 and EPS == 1e-12
    assert all(len(group) == 3 for group in SEED_ROLES)
    assert SEED_ROLES == (A2_A0, A2_SUM, A2_GLOB)


# ---- roles ---------------------------------------------------------------------- #

def test_the_roles_are_pre_registered():
    assert ROLE_FIELDS == ("mixer", "total_tokens", "seed", "summary_sources", "global_layers")
    for names, (summary, glob) in zip((A2_A0, A2_SUM, A2_GLOB), ARMS.values()):
        for name, seed in zip(names, SEEDS):
            assert ROLES[name] == ("cfc", 2_260_000_000, seed, summary, glob)


def read(names, **identity):
    return dict(zip(names, arm("x", [3.0, 3.1, 3.2], **identity)))


def test_a_clean_set_of_roles_has_no_problems():
    runs = {**read(A2_A0), **read(A2_SUM, summary_sources=(-1,)),
            **read(A2_GLOB, global_layers=(1,))}
    assert role_problems(runs, ROLES, ROLE_FIELDS, SEED_ROLES) == []


def test_a_summary_run_cannot_stand_in_for_a0():
    problems = role_problems(read(A2_A0, summary_sources=(-1,)), ROLES, ROLE_FIELDS, SEED_ROLES)
    assert problems and all("summary_sources" in p for p in problems)
    glob = role_problems(read(A2_A0, global_layers=(1,)), ROLES, ROLE_FIELDS, SEED_ROLES)
    assert glob and all("global_layers" in p for p in glob)


def test_a_window_only_run_cannot_stand_in_for_an_arm():
    assert role_problems(read(A2_SUM), ROLES, ROLE_FIELDS, SEED_ROLES)
    assert role_problems(read(A2_GLOB), ROLES, ROLE_FIELDS, SEED_ROLES)


def test_two_seed_roles_reading_one_seed_are_named():
    runs = read(A2_A0)
    runs[A2_A0[1]] = run("other", 3.0, seed=1234)
    assert any("same seed" in p for p in role_problems(runs, ROLES, ROLE_FIELDS, SEED_ROLES))


# ---- reading exports and writing m2.md ------------------------------------------- #

# One session's env, as every session of m1-a1d-cfc-s1..3 recorded it.
SESSION = {"torch": "2.14.0+cu130", "cuda": "13.0", "cudnn": 92400,
           "gpu_names": ["NVIDIA GeForce RTX 5070 Ti"], "gpu_count": 1,
           "driver": "620.85.02", "micro_batch": 2, "data_parallel": False}


def platform(sessions=2):
    """platform.json as deluge/chain/export.py writes it for a local run."""
    return {"env": [dict(SESSION) for _ in range(sessions)], "gpu": "RTX 5070 Ti",
            "history": [{"session": i + 1, "exit_code": 0} for i in range(sessions)]}


def export(root, name, loss, role=None, in_run=(3.5, 3.4), arm_keys=True,
           platform_json=None, **overrides):
    """Write a run the way deluge/chain/export.py does, trained as role (by
    default the role its name is). arm_keys=False writes an M1-era file;
    platform_json is its platform.json (default: A0's software, two sessions)."""
    role = role or name
    mixer, total_tokens, seed, summary, glob = ROLES.get(
        role, ("cfc", 20_971_520, 1234, (), ()))
    out = root / name
    out.mkdir(parents=True)
    arm_fields = {"summary_sources": list(summary), "global_layers": list(glob)}
    (out / "final_eval.json").write_text(json.dumps({
        "seed": seed, "total_tokens": total_tokens, "seq_len": 4096, "mixer": mixer,
        "data": DATA, **(arm_fields if arm_keys else {}), **overrides,
        "step": 1907, "full_loss": loss, "subset_loss": loss, "skipped_steps": 0,
        "buckets": {"0-512": loss + 0.2, "512-1536": loss, "1536-4096": loss - 0.1},
        "decay": {"min": [0.9], "median": [0.95], "max": [0.999]}, "state_rms": [1.0]}))
    write_csv(out / "evals.csv", [eval_row({"step": 190 * (i + 1), "subset_loss": v})
                                  for i, v in enumerate(in_run)])
    (out / "platform.json").write_text(json.dumps(platform_json or platform()))


def export_all(root, a0=(3.00, 3.001, 3.002), s=(2.99, 2.991, 2.992), g=(2.98, 2.981, 2.982)):
    for names, losses in ((A2_A0, a0), (A2_SUM, s), (A2_GLOB, g)):
        for name, loss in zip(names, losses):
            # A0 is M1's, which predates the arm keys: it reads as window-only.
            export(root, name, loss, arm_keys=names is not A2_A0)


PAGE = ("# m2\nprose\n<!-- m2_verdict:a2 -->\nNot run yet.\n<!-- /m2_verdict:a2 -->\nmore prose\n")


def test_the_results_page_has_the_marker(tmp_path):
    text = (REPO / "docs/results/m2.md").read_text()
    assert "<!-- m2_verdict:a2 -->" in text and "<!-- /m2_verdict:a2 -->" in text
    assert "## Caveats" in text and "**A2: GLOBAL.**" in text
    page = tmp_path / "m2.md"
    page.write_text(text)
    assert m2_verdict.main(["a2"], page=page) == 0
    assert page.read_text() == text


def test_writes_only_between_the_markers(tmp_path):
    root, page = tmp_path / "runs", tmp_path / "m2.md"
    export_all(root)
    page.write_text(PAGE)
    assert m2_verdict.main(["a2"], root=root, page=page) == 0
    text = page.read_text()
    assert text.startswith("# m2\nprose\n<!-- m2_verdict:a2 -->\n")
    assert text.endswith("\n<!-- /m2_verdict:a2 -->\nmore prose\n")
    assert "**A2: SUMMARIES.**" in text and "Not run yet." not in text
    for name in (*A2_A0, *A2_SUM, *A2_GLOB):
        assert f"`{name}`" in text
    assert replace_block(PAGE, "a2", "x", prefix="m2_verdict").count("x") == 1


def test_a_verdict_with_runs_missing_names_them(tmp_path):
    root, page = tmp_path / "runs", tmp_path / "m2.md"
    export_all(root)
    (root / A2_GLOB[2] / "final_eval.json").unlink()
    page.write_text(PAGE)
    with pytest.raises(SystemExit, match=A2_GLOB[2]):
        m2_verdict.main(["a2"], root=root, page=page)
    assert page.read_text() == PAGE


def test_an_arm_run_named_as_a0_is_refused_and_nothing_written(tmp_path):
    root, page = tmp_path / "runs", tmp_path / "m2.md"
    export_all(root)
    # m1-a1d-cfc-s2 secretly an A2 run
    (root / A2_A0[1] / "final_eval.json").write_text(json.dumps({
        **json.loads((root / A2_A0[1] / "final_eval.json").read_text()),
        "summary_sources": [-1]}))
    page.write_text(PAGE)
    with pytest.raises(SystemExit, match="summary_sources"):
        m2_verdict.main(["a2"], root=root, page=page)
    assert page.read_text() == PAGE


def test_a_refusal_points_at_the_m2_design(tmp_path):
    root, page = tmp_path / "runs", tmp_path / "m2.md"
    export_all(root)
    export(root, "m2-a2-sum-s1-b", 2.99, role=A2_GLOB[0])      # G's config, read as S
    page.write_text(PAGE)
    with pytest.raises(SystemExit) as refused:
        m2_verdict.main(["a2", "--run", f"{A2_SUM[0]}=m2-a2-sum-s1-b"], root=root, page=page)
    assert "train configs (M2 stage 1 design 6.2, and 5.4 for A0)" in str(refused.value)
    assert "design 8.2" not in str(refused.value)
    assert page.read_text() == PAGE


def test_runs_on_different_data_are_refused(tmp_path):
    root, page = tmp_path / "runs", tmp_path / "m2.md"
    export_all(root)
    export(root, "m2-a2-sum-s9", 2.99, role=A2_SUM[0], data={"dataset": "other"})
    page.write_text(PAGE)
    with pytest.raises(SystemExit, match="different data"):
        m2_verdict.main(["a2", "--run", f"{A2_SUM[0]}=m2-a2-sum-s9"], root=root, page=page)
    assert page.read_text() == PAGE


def test_a_rerun_stands_in_for_its_role(tmp_path):
    root, page = tmp_path / "runs", tmp_path / "m2.md"
    export_all(root)
    export(root, "m2-a2-glob-s3-b", 2.5, role=A2_GLOB[2])
    page.write_text(PAGE)
    assert m2_verdict.main(["a2", "--run", f"{A2_GLOB[2]}=m2-a2-glob-s3-b"],
                           root=root, page=page) == 0
    assert "`m2-a2-glob-s3-b`" in page.read_text()
    assert f"`{A2_GLOB[2]}`" not in page.read_text()


def test_a_rerun_must_be_an_m2_run(tmp_path):
    root, page = tmp_path / "runs", tmp_path / "m2.md"
    export_all(root)
    page.write_text(PAGE)
    for bad in (f"{A2_GLOB[0]}=m1-a1d-cfc-s1", f"{A2_A0[0]}=rehearse-m2-sum",
                f"{A2_A0[0]}=m1-a1d-cfc-s1-b"):
        with pytest.raises(SystemExit):
            m2_verdict.main(["a2", "--run", bad], root=root, page=page)
    with pytest.raises(SystemExit):
        m2_verdict.main(["a2", "--run", "not-a-role=m2-x"], root=root, page=page)
    assert page.read_text() == PAGE


def test_one_run_cannot_fill_two_roles(tmp_path):
    root, page = tmp_path / "runs", tmp_path / "m2.md"
    export_all(root)
    page.write_text(PAGE)
    with pytest.raises(SystemExit):
        m2_verdict.main(["a2", "--run", f"{A2_GLOB[0]}={A2_GLOB[1]}"], root=root, page=page)
    assert page.read_text() == PAGE


def test_an_unstable_run_writes_no_verdict_but_names_the_run(tmp_path):
    root, page = tmp_path / "runs", tmp_path / "m2.md"
    export_all(root)
    (root / A2_SUM[0]).rename(root / "tmp")
    export(root, A2_SUM[0], 2.99, in_run=(2.5, 2.4))      # final far above best in-run
    page.write_text(PAGE)
    assert m2_verdict.main(["a2"], root=root, page=page) == 0
    text = page.read_text()
    assert "**No verdict:**" in text and "late divergence" in text


def test_the_dry_run_reads_any_name_and_writes_nothing(tmp_path, capsys):
    export(tmp_path, "rehearse-m2-sum", 3.3)
    page = tmp_path / "m2.md"
    page.write_text(PAGE)
    assert m2_verdict.main(["--dry-run", "rehearse-m2-sum"], root=tmp_path, page=page) == 0
    assert "rehearse-m2-sum" in capsys.readouterr().out
    assert page.read_text() == PAGE


def printed_tests(text):
    """The line of render_a2's output that gives the two tests."""
    [line] = [line for line in text.splitlines() if line.startswith("global helps")]
    return line


def test_render_names_every_number():
    v = a2_verdict(*three(s=(2.99, 0.001), g=(2.98, 0.001)))
    runs = [*three()[0], *three()[1], *three()[2]]
    text = render_a2(runs, v)
    assert text.rstrip().endswith("**A2: SUMMARIES.**")
    for shown in ("noise = 0.010000 nats", "bar 2 x noise / sqrt(3) = 0.011547;",
                  "d_S = mean(A0) - mean(S) = +0.010000;",
                  "d_G = mean(A0) - mean(G) = +0.020000;", "R = d_S / d_G = 0.5000;",
                  "mean(S) - mean(G) = +0.010000."):
        assert shown in text
    assert printed_tests(text) == "global helps (d_G >= bar): yes; R >= 0.5: yes."


def test_a_near_boundary_r_prints_on_the_side_it_was_judged():
    # R 0.495: at 2 dp it printed 0.50 beside GLOBAL.
    v = a2_verdict(*three(s=(3.0 - 0.0099, 0.001), g=(2.98, 0.001)))
    text = render_a2([], v)
    assert v.outcome == "GLOBAL" and "R = d_S / d_G = 0.4950;" in text
    assert printed_tests(text) == "global helps (d_G >= bar): yes; R >= 0.5: no."


def test_a_near_boundary_gain_prints_on_the_side_it_was_judged():
    # d_S 0.01153 against a bar of 0.011547: at 4 dp both printed 0.0115.
    v = a2_verdict(*three(s=(3.0 - 0.01153, 0.001)))
    text = render_a2([], v)
    assert v.outcome == "WINDOW-ONLY"
    assert "= 0.011547;" in text and "d_S = mean(A0) - mean(S) = +0.011530;" in text
    assert printed_tests(text) == "global helps (d_G >= bar): no; summaries help (d_S >= bar): no."


CASES = [dict(s=(2.99, 0.001), g=(2.98, 0.001)), dict(s=(3.0 - 0.0099, 0.001), g=(2.98, 0.001)),
         dict(s=(3.0 - 0.011, 0.001), g=(3.0 - 0.012, 0.001)),
         dict(s=(3.0 - 0.012, 0.001), g=(3.0 - 0.030, 0.001)),
         dict(s=(3.0 - 0.005, 0.001), g=(3.0 - (BAR - 1e-6), 0.001)),
         dict(s=(3.0 - (BAR - 1e-6), 0.001)), dict(s=(2.98, 0.001), g=(3.01, 0.001)),
         dict(s=(3.0, 0.001), g=(2.98, 0.001)), dict(s=(3.0 - 0.01153, 0.001))]


@pytest.mark.parametrize("arms", [three(**case) for case in CASES]
                         + [at_the_bar(mean, which) for mean in BOUNDARY_MEANS
                            for which in ("s", "g")])
def test_the_printed_tests_give_the_printed_outcome(arms):
    # Design 7, read off the printed tests: the record can be checked by eye.
    v = a2_verdict(*arms)
    text = render_a2([], v)
    first, second = printed_tests(text).rstrip(".").split("; ")
    if first.endswith(": yes"):
        expected = "SUMMARIES" if second == "R >= 0.5: yes" else "GLOBAL"
    else:
        expected = "SUMMARIES" if second == "summaries help (d_S >= bar): yes" else "WINDOW-ONLY"
    assert first.startswith("global helps (d_G >= bar): ")
    assert expected == v.outcome and text.rstrip().endswith(f"**A2: {expected}.**")


# ---- same software as A0 (platform.json) ----------------------------------------- #

def change_platform(root, name, session, field, value):
    """Set field in one session's env (session 1-based), or the run's gpu (session None)."""
    path = root / name / "platform.json"
    info = json.loads(path.read_text())
    if session is None:
        info[field] = value
    else:
        info["env"][session - 1][field] = value
    path.write_text(json.dumps(info))


def test_m1s_a0_exports_ran_on_one_platform():
    # The real layout: every session of m1-a1d-cfc-s1..3, against s1's first.
    problems, note = m2_verdict.platform_check(m2_verdict.RUNS, list(A2_A0), [])
    assert problems == []
    assert "driver 620.85.02" in note and "gpu RTX 5070 Ti" in note


def test_the_record_names_the_platform_every_run_matched(tmp_path):
    root, page = tmp_path / "runs", tmp_path / "m2.md"
    export_all(root)
    page.write_text(PAGE)
    assert m2_verdict.main(["a2"], root=root, page=page) == 0
    text = page.read_text()
    assert (f"Platform: every session of the nine runs ran on A0's (`{A2_A0[0]}` "
            f"session 1): cuda 13.0, cudnn 92400, data_parallel false, driver 620.85.02, "
            f"gpu RTX 5070 Ti,") in text
    assert "accepted" not in text


@pytest.mark.parametrize("name, session, field, value", [
    (A2_GLOB[2], 2, "driver", "621.10"),            # a yay -Syu mid-batch
    (A2_SUM[0], 1, "torch", "2.15.0+cu130"),
    (A2_SUM[1], 2, "cudnn", 92500),
    (A2_GLOB[0], 1, "micro_batch", 1),
    (A2_GLOB[1], 2, "data_parallel", True),
    (A2_SUM[2], 1, "gpu_names", ["NVIDIA GeForce RTX 5080"]),
    (A2_A0[1], 2, "driver", "621.10"),             # A0's own sessions are checked too
])
def test_a_session_on_other_software_is_refused_by_run_session_and_field(
        tmp_path, name, session, field, value):
    root, page = tmp_path / "runs", tmp_path / "m2.md"
    export_all(root)
    change_platform(root, name, session, field, value)
    page.write_text(PAGE)
    with pytest.raises(SystemExit) as refused:
        m2_verdict.main(["a2"], root=root, page=page)
    assert f"{name} session {session}: {field} " in str(refused.value)
    assert page.read_text() == PAGE


def test_a_run_on_another_gpu_is_refused(tmp_path):
    root, page = tmp_path / "runs", tmp_path / "m2.md"
    export_all(root)
    change_platform(root, A2_SUM[1], None, "gpu", "RTX 5080")
    page.write_text(PAGE)
    with pytest.raises(SystemExit) as refused:
        m2_verdict.main(["a2"], root=root, page=page)
    assert (f"{A2_SUM[1]}: gpu RTX 5080, but A0's is RTX 5070 Ti ({A2_A0[0]} session 1); "
            f"if the owner accepts the difference: --accept-platform 'gpu=RTX 5080'"
            in str(refused.value))
    assert page.read_text() == PAGE


@pytest.mark.parametrize("damage", ["no file", "no sessions", "a session without env"])
def test_a_run_whose_platform_cannot_be_read_is_refused(tmp_path, damage):
    root, page = tmp_path / "runs", tmp_path / "m2.md"
    export_all(root)
    path = root / A2_GLOB[0] / "platform.json"
    if damage == "no file":
        path.unlink()
    else:
        path.write_text(json.dumps({**platform(), "env": [] if damage == "no sessions"
                                    else [SESSION, None]}))
    page.write_text(PAGE)
    with pytest.raises(SystemExit, match=A2_GLOB[0]):
        m2_verdict.main(["a2"], root=root, page=page)
    assert page.read_text() == PAGE


def test_a_difference_the_owner_accepts_is_judged_and_on_the_record(tmp_path, capsys):
    root, page = tmp_path / "runs", tmp_path / "m2.md"
    export_all(root)
    export(root, "m2-a2-glob-s3-b", 2.982, role=A2_GLOB[2], platform_json=platform(3))
    for session in (2, 3):
        change_platform(root, "m2-a2-glob-s3-b", session, "driver", "621.10")
    page.write_text(PAGE)
    assert m2_verdict.main(["a2", "--run", f"{A2_GLOB[2]}=m2-a2-glob-s3-b",
                            "--accept-platform", "driver=621.10"], root=root, page=page) == 0
    accepted = (", except where the owner accepted a difference (--accept-platform): "
                "driver 621.10, not A0's 620.85.02, in `m2-a2-glob-s3-b` sessions 2, 3.")
    assert accepted in page.read_text() and "**A2: SUMMARIES.**" in page.read_text()
    assert accepted in capsys.readouterr().out


def test_an_accepted_difference_covers_only_its_own_value(tmp_path):
    root, page = tmp_path / "runs", tmp_path / "m2.md"
    export_all(root)
    change_platform(root, A2_GLOB[2], 2, "driver", "621.10")
    change_platform(root, A2_SUM[0], 1, "driver", "622.00")
    page.write_text(PAGE)
    with pytest.raises(SystemExit) as refused:
        m2_verdict.main(["a2", "--accept-platform", "driver=621.10"], root=root, page=page)
    assert f"{A2_SUM[0]} session 1: driver 622.00" in str(refused.value)
    assert f"{A2_GLOB[2]} session" not in str(refused.value)
    assert page.read_text() == PAGE


def test_an_accepted_difference_that_is_not_there_is_refused(tmp_path):
    # A typo would otherwise accept nothing, silently.
    root, page = tmp_path / "runs", tmp_path / "m2.md"
    export_all(root)
    page.write_text(PAGE)
    with pytest.raises(SystemExit, match="--accept-platform driver=621.10"):
        m2_verdict.main(["a2", "--accept-platform", "driver=621.10"], root=root, page=page)
    assert page.read_text() == PAGE


def test_an_accepted_difference_must_name_field_and_value(tmp_path, capsys):
    root, page = tmp_path / "runs", tmp_path / "m2.md"
    export_all(root)
    page.write_text(PAGE)
    with pytest.raises(SystemExit):
        m2_verdict.main(["a2", "--accept-platform", "driver"], root=root, page=page)
    assert "FIELD=VALUE" in capsys.readouterr().err
    assert page.read_text() == PAGE


def test_an_accepted_gpu_is_on_the_record_by_run(tmp_path):
    root, page = tmp_path / "runs", tmp_path / "m2.md"
    export_all(root)
    change_platform(root, A2_SUM[1], None, "gpu", "RTX 5080")
    page.write_text(PAGE)
    assert m2_verdict.main(["a2", "--accept-platform", "gpu=RTX 5080"],
                           root=root, page=page) == 0
    assert (f"(--accept-platform): gpu RTX 5080, not A0's RTX 5070 Ti, in `{A2_SUM[1]}`."
            in page.read_text())
