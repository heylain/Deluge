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
