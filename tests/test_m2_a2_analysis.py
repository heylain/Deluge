"""scripts/m2_a2_analysis.py: which runs it reads (--run, --extra) and, in the
GPU modes, the order of its work. On CPU, with no network: the checkpoint
loading and the probes are stood in for."""

import contextlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from deluge.eval.m2 import A2_A0, A2_GLOB, A2_SUM

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts/m2_a2_analysis.py"
SUM_CONFIG = "configs/ablations/A2_chunk_summary.yaml"
GLOB_CONFIG = "configs/ablations/A2_global_layer.yaml"
A0_CONFIG = "configs/ablations/A0_scan_only.yaml"


@pytest.fixture
def analysis(monkeypatch, tmp_path):
    """The script as a fresh module, imported under an inherited
    HF_HUB_DISABLE_XET=0, reading its runs from tmp_path/runs."""
    monkeypatch.setenv("HF_HUB_DISABLE_XET", "0")
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location("m2_a2_analysis", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "RESULTS", tmp_path / "runs")
    return module


def test_xet_is_disabled_whatever_was_inherited(analysis):
    assert os.environ["HF_HUB_DISABLE_XET"] == "1"


# ---- --run and --extra ------------------------------------------------------------ #

def test_by_default_the_arms_are_the_registered_roles(analysis):
    _, arms = analysis.parse(["trajectory"])
    assert arms == {"A0": A2_A0, "S": A2_SUM, "G": A2_GLOB}


def test_a_rerun_replaces_its_role_inside_its_arm(analysis):
    _, arms = analysis.parse(["passkey", "--run", f"{A2_SUM[1]}=m2-a2-sum-s2-b"])
    assert arms == {"A0": A2_A0, "S": (A2_SUM[0], "m2-a2-sum-s2-b", A2_SUM[2]), "G": A2_GLOB}


def test_reruns_of_a0_under_m2_names_replace_its_roles(analysis):
    # Design 5.4's fallback: A0 rerun under new names.
    _, arms = analysis.parse(["decays", "--run", f"{A2_A0[0]}=m2-a0-s1",
                              "--run", f"{A2_A0[2]}=m2-a0-s3"])
    assert arms["A0"] == ("m2-a0-s1", A2_A0[1], "m2-a0-s3")


@pytest.mark.parametrize("argv", [
    ["--run", "not-a-role=m2-x"],                       # no such role
    ["--run", f"{A2_SUM[0]}=rehearse-m2-sum"],           # a rerun is an m2-* run
    ["--run", f"{A2_GLOB[0]}=m1-a1d-cfc-s1"],
    ["--run", A2_SUM[0]],                                # no =RUN
    ["--run", f"{A2_GLOB[0]}={A2_GLOB[1]}"],             # one run for two roles
    ["--extra", "rehearse-m2-sum", "--extra", "rehearse-m2-sum"],
    ["--extra", A2_SUM[0]],                              # already read for its role
    ["--run", f"{A2_SUM[0]}=m2-a2-sum-s1-b", "--extra", "m2-a2-sum-s1-b"],
])
def test_a_run_that_cannot_be_read_as_asked_is_refused(analysis, argv, capsys):
    with pytest.raises(SystemExit):
        analysis.parse(["context", *argv])
    assert "error:" in capsys.readouterr().err


def test_extras_are_read_alone_outside_the_arms(analysis):
    _, arms = analysis.parse(["mass", "--extra", "rehearse-m2-sum",
                              "--extra", "rehearse-m2-glob"])
    assert arms == {"A0": A2_A0, "S": A2_SUM, "G": A2_GLOB,
                    "?1": ("rehearse-m2-sum",), "?2": ("rehearse-m2-glob",)}


# ---- the CPU modes read what was asked ------------------------------------------- #

def write_run(root, name, loss, summary_sources=(), global_layers=(), median=0.9):
    out = root / name
    out.mkdir(parents=True)
    (out / "final_eval.json").write_text(json.dumps({
        "summary_sources": list(summary_sources), "global_layers": list(global_layers),
        "decay": {"min": [0.5], "median": [median], "max": [0.99]}}))
    (out / "evals.csv").write_text(
        "step,subset_loss,loss_0_512,loss_512_1536,loss_1536_4096\n"
        f"100,{loss},{loss},{loss},{loss}\n")
    (out / "export.json").write_text(json.dumps({"hf_repo": "x/y", "path": f"{name}/c.pt"}))


def write_arms(root, s2_loss=2.9):
    for name in A2_A0:
        write_run(root, name, 3.0)
    for name, loss in zip(A2_SUM, (2.9, s2_loss, 2.9)):
        write_run(root, name, loss, summary_sources=(-1,))
    for name in A2_GLOB:
        write_run(root, name, 2.8, global_layers=(1,))


def test_the_trajectory_reads_the_rerun_and_the_extra_alone(analysis, tmp_path, capsys):
    root = tmp_path / "runs"
    write_arms(root, s2_loss=9.9)                     # s2 diverged
    write_run(root, "m2-a2-sum-s2-b", 2.9, summary_sources=(-1,))
    write_run(root, "rehearse-m2-sum", 4.0, summary_sources=(-1,))
    analysis.main(["trajectory", "--run", f"{A2_SUM[1]}=m2-a2-sum-s2-b",
                   "--extra", "rehearse-m2-sum"])
    out = capsys.readouterr().out
    assert "S = m2-a2-sum-s1, m2-a2-sum-s2-b, m2-a2-sum-s3 (--run)" in out
    assert "?1 = rehearse-m2-sum (--extra" in out
    header, row = [line.split() for line in out.splitlines()
                   if line.strip().startswith(("step", "100"))][:2]
    assert header == ["step", "A0", "x3", "S", "x3", "G", "x3", "?1", "x1", "A0", "-", "S",
                      "A0", "-", "G"]
    assert row == ["100", "3.0000", "2.9000", "2.8000", "4.0000", "0.1000", "0.2000"]


def test_the_decays_read_the_extra_alone(analysis, tmp_path, capsys):
    root = tmp_path / "runs"
    write_arms(root)
    write_run(root, "rehearse-m2-glob", 4.0, global_layers=(1,), median=0.5)
    analysis.main(["decays", "--extra", "rehearse-m2-glob"])
    out = capsys.readouterr().out
    [row] = [line.split() for line in out.splitlines() if line.strip().startswith("0 ")]
    assert row == ["0", "10.0", "100.0", "10.0", "100.0", "10.0", "100.0", "2.0", "100.0"]


# ---- the GPU modes: configs first, rows as they come ------------------------------ #

@pytest.fixture
def gpu_mode(analysis, tmp_path, monkeypatch):
    """The GPU modes with the downloads, the data and the probes stood in for:
    loads records each run loaded; fail names runs whose load raises."""
    write_arms(tmp_path / "runs")
    queue = {name: {"model": config} for names, config in
             ((A2_A0, A0_CONFIG), (A2_SUM, SUM_CONFIG), (A2_GLOB, GLOB_CONFIG))
             for name in names}
    loads, fail, steps = [], set(), []

    def load_run(run, cfg):
        steps.append(f"load {run}")
        if run in fail:
            raise RuntimeError(f"the Hub is down for {run}")
        loads.append(run)
        return object()

    def passkey_tokens(digits):
        steps.append("tokenizer")
        return np.zeros((len(digits), 5), dtype=np.int64), [1], [2], [3]

    monkeypatch.setattr(analysis, "DEVICE", "cpu")
    monkeypatch.setattr(analysis, "local_queue", lambda: queue)
    monkeypatch.setattr(analysis, "load_run", load_run)
    monkeypatch.setattr(analysis, "passkey_tokens", passkey_tokens)
    monkeypatch.setattr(analysis, "evaluating", contextlib.nullcontext)
    monkeypatch.setattr(analysis, "pieces",
                        lambda heldout, n: np.zeros((n, analysis.PIECE_LEN), dtype=np.int64))
    monkeypatch.setattr(analysis.probes, "context_losses",
                        lambda model, data, contexts, target, batch: {k: 1.0 for k in contexts})
    monkeypatch.setattr(analysis.probes, "passkey_gain", lambda *args: 0.5)
    monkeypatch.setattr(analysis.probes, "attention_mass", lambda model, inputs, queries: [
        {"sinks": 0.1, "summaries": 0.2, "window": 0.7, "far": 0.0}])
    return analysis, queue, loads, fail, steps


@pytest.mark.parametrize("mode", ["context", "passkey", "mass"])
def test_every_config_is_checked_before_the_first_download(gpu_mode, mode):
    analysis, queue, loads, _, steps = gpu_mode
    queue[A2_SUM[2]] = {"model": GLOB_CONFIG}          # S's last run, built as G
    queue[A2_GLOB[1]] = {"model": A0_CONFIG}           # and G's second, as A0
    with pytest.raises(SystemExit) as refused:
        analysis.main([mode])
    assert A2_SUM[2] in str(refused.value) and A2_GLOB[1] in str(refused.value)
    assert steps == []                                 # no checkpoint, no tokenizer


@pytest.mark.parametrize("mode", ["context", "passkey", "mass"])
def test_each_row_prints_as_its_run_completes(gpu_mode, mode, capsys):
    analysis, _, loads, fail, _ = gpu_mode
    fail.add(A2_GLOB[0])
    with pytest.raises(RuntimeError, match="Hub is down"):
        analysis.main([mode])
    out = capsys.readouterr().out
    for run in loads:
        assert any(line.split()[:1] == [run] for line in out.splitlines()), run
    assert loads[-1] == A2_SUM[2]
    assert A2_GLOB[0] not in out


def test_the_mass_reads_the_arms_with_summaries_or_a_global_layer_and_the_extras(
        gpu_mode, tmp_path, capsys):
    analysis, queue, loads, _, _ = gpu_mode
    write_run(tmp_path / "runs", "rehearse-m2-sum", 3.3, summary_sources=(-1,))
    queue["rehearse-m2-sum"] = {"model": SUM_CONFIG}
    analysis.main(["mass", "--extra", "rehearse-m2-sum"])
    assert loads == [*A2_SUM, *A2_GLOB, "rehearse-m2-sum"]
    out = capsys.readouterr().out
    assert "S mean of 3" in out and "G mean of 3" in out and "?1 mean" not in out


def test_an_extra_not_in_the_local_queue_is_named_and_skipped(gpu_mode, tmp_path, capsys):
    analysis, _, loads, _, _ = gpu_mode
    write_run(tmp_path / "runs", "rehearse-m2-sum", 3.3, summary_sources=(-1,))
    analysis.main(["context", "--extra", "rehearse-m2-sum"])
    assert "rehearse-m2-sum (not in configs/local/runs.yaml)" in capsys.readouterr().out
    assert loads == [*A2_A0, *A2_SUM, *A2_GLOB]
