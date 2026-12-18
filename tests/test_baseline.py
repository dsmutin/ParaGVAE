"""Mandatory: run_pipeline trains one arm on a MetaMetro bench or a CGT (#245).

The 0.1-0.8 stub returned {"status": "baseline"} for input_path=None. Since
0.9.0 run_pipeline is a real run (Daniil, 2026-11-19, option 2), so a missing
input is an error and the result carries real training and clustering output.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from paragvae.baseline import run_pipeline

pytestmark = pytest.mark.mandatory

FAST = {"max_epochs": 4, "patience": 4}


def test_run_pipeline_requires_an_input() -> None:
    with pytest.raises(ValueError, match="input_path"):
        run_pipeline()


def test_run_pipeline_trains_and_scores_a_bench(mini_bench: Path) -> None:
    result = run_pipeline(mini_bench, seed=0, **FAST)
    assert set(result) >= {"status", "ok", "input_path"}
    assert result["status"] == "ok"
    assert result["ok"] is True
    assert result["input_path"] == str(mini_bench.resolve())
    assert result["input_kind"] == "metametro_bench"
    assert (result["arm"], result["clustering"], result["seed"]) == ("gcn", "kmeans", 0)
    assert result["n_nodes"] == 205
    assert result["n_edges"] > 0
    assert 1 <= result["epochs"] <= FAST["max_epochs"]
    assert len(result["clusters"]) == len(result["node_ids"]) == 205
    # kmeans k defaults to the 3 gold taxa of the bench.
    assert result["n_clusters"] == 3
    assert sum(result["cluster_sizes"]) == 205
    assert sorted(set(result["clusters"])) == [0, 1, 2]
    metrics = result["metrics"]
    assert metrics["n_classes"] == 3 and metrics["n_labelled"] == 205
    assert 0.0 < metrics["f1"] <= 1.0
    assert -1.0 <= metrics["ari"] <= 1.0
    assert json.loads(json.dumps(result)) == result


def test_run_pipeline_metrics_match_the_registry_score(mini_bench: Path) -> None:
    from paragvae.graphs import load_metametro_bench
    from paragvae.score import contig_f1

    result = run_pipeline(mini_bench, seed=1, **FAST)
    labels = load_metametro_bench(mini_bench).labels
    assert result["metrics"]["f1"] == pytest.approx(contig_f1(labels, np.asarray(result["clusters"])))


def test_run_pipeline_is_deterministic_per_seed(mini_bench: Path) -> None:
    first = run_pipeline(mini_bench, seed=0, **FAST)
    second = run_pipeline(mini_bench, seed=0, **FAST)
    assert first["clusters"] == second["clusters"]
    assert first["metrics"] == second["metrics"]


@pytest.mark.parametrize("arm", ["sage", "gat"])
def test_run_pipeline_other_arms(mini_bench: Path, arm: str) -> None:
    result = run_pipeline(mini_bench, arm=arm, **FAST)
    assert result["arm"] == arm
    assert result["n_clusters"] == 3


def test_run_pipeline_vamb_needs_no_k(mini_bench: Path) -> None:
    result = run_pipeline(mini_bench, clustering="vamb", **FAST)
    assert result["clustering"] == "vamb"
    assert result["n_clusters"] >= 1
    assert sum(result["cluster_sizes"]) == 205


def test_run_pipeline_on_a_cgt_directory(mini_bench: Path) -> None:
    folder = mini_bench / "cgt"
    with pytest.raises(ValueError, match="n_clusters"):
        run_pipeline(folder, **FAST)
    result = run_pipeline(folder, n_clusters=3, **FAST)
    assert result["input_kind"] == "cgt"
    assert result["input_path"] == str(folder.resolve())
    assert result["n_nodes"] == 205
    assert result["n_clusters"] == 3
    assert result["metrics"] is None
    assert result["node_ids"][0] == "u000001"
    from_file = run_pipeline(folder / "metadata.yaml", n_clusters=3, **FAST)
    assert from_file["input_path"] == result["input_path"]
    assert from_file["clusters"] == result["clusters"]


def test_run_pipeline_on_a_bench_without_gold(mini_bench_without_gold: Path) -> None:
    result = run_pipeline(mini_bench_without_gold, clustering="vamb", **FAST)
    assert result["input_kind"] == "metametro_bench"
    assert result["metrics"] is None
    assert len(result["clusters"]) == result["n_nodes"]


def test_run_pipeline_rejects_bad_inputs(tmp_path: Path, mini_bench: Path) -> None:
    with pytest.raises(FileNotFoundError, match="does not exist"):
        run_pipeline(tmp_path / "nope")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="neither a MetaMetro bench"):
        run_pipeline(empty)
    stray = tmp_path / "graph.txt"
    stray.write_text("x\n", encoding="utf-8")
    with pytest.raises(ValueError, match="is a file"):
        run_pipeline(stray)
    contract = tmp_path / "contract"
    (contract / "contract").mkdir(parents=True)
    (contract / "manifest.yaml").write_text("bench: x\nstatus: contract\n", encoding="utf-8")
    with pytest.raises(ValueError, match="only a built bench"):
        run_pipeline(contract)
    with pytest.raises(ValueError, match="unknown arm"):
        run_pipeline(mini_bench, arm="nope")
    with pytest.raises(ValueError, match="unknown clustering"):
        run_pipeline(mini_bench, clustering="nope")
    with pytest.raises(ValueError, match="at least 2"):
        run_pipeline(mini_bench, n_clusters=1)
