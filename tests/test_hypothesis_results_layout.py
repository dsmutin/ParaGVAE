"""Mandatory: hypothesis results live only under benchmark/, never duplicated in research/ (#262)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

pytestmark = pytest.mark.mandatory


def test_no_duplicate_results_csv_under_research(repo_root: Path) -> None:
    """research/ must not contain duplicate results.csv files."""
    dupes = sorted((repo_root / "research").glob("**/results.csv"))
    assert dupes == [], f"Unexpected duplicate results under research/: {dupes}"


def test_run_hypothesis_writes_only_to_benchmark(repo_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """run_hypothesis.main writes results.csv to benchmark/<h>/results.csv only."""
    spec = importlib.util.spec_from_file_location("run_hypothesis", repo_root / "research" / "run_hypothesis.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    monkeypatch.setattr(mod, "ROOT", tmp_path)
    monkeypatch.setattr(mod, "arms_for", lambda h, me, p, lr: [type("Arm", (), {"arm": "a0"})()])
    monkeypatch.setattr(mod, "arm_is_redundant", lambda g, a: False)
    monkeypatch.setattr(
        mod,
        "run_arm",
        lambda g, a, seed, work, amber: {
            "dataset": g.name,
            "arm": a.arm,
            "seed": seed,
            "epochs_ran": 1,
            "f1": 0.5,
            "ari": 0.4,
            "amber_f1": "",
        },
    )
    monkeypatch.setattr(mod, "save_charts", lambda rows, bench: None)
    monkeypatch.setattr(mod, "write_provenance", lambda dest, h, cfg, dirty=None: None)

    fake_graph = type("G", (), {"name": "toy"})()
    cfg = {"max_epochs": 1, "patience": 1, "lr": 0.05, "seeds": [0], "amber": "false", "vaegbin_data": ""}
    out = mod.main("loss", graphs=[fake_graph], config=cfg)

    assert out == tmp_path / "benchmark" / "loss" / "results.csv"
    assert out.is_file()
    assert not (tmp_path / "research" / "loss" / "results.csv").exists()
