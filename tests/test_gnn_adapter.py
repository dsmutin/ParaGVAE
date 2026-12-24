"""Mandatory: ParaGVAE GNN adapter for GCN, GraphSAGE, and GAT (#1296)."""

from __future__ import annotations

import copy
import math
from pathlib import Path
import shutil

import numpy as np
import pytest

from paragvae import gnn_adapter
from paragvae.gnn_adapter import (
    GNN_ARCHITECTURES,
    normalize_architecture,
    resolve_evidence_graph,
    resolve_from_bench,
)
from paragvae.metametro_path import ensure_metametro
from paragvae.train import TrainResult

pytestmark = pytest.mark.mandatory

BENCH = "bubble_strain_3_n50"


def _sample_evidence_graph() -> tuple[dict[str, dict[int, float]], list[dict], dict[str, list[float]]]:
    distributions = {
        "n0": {101: 0.9, 202: 0.1},
        "n1": {101: 0.85, 202: 0.15},
        "n2": {},
        "n3": {202: 0.9, 101: 0.1},
        "n4": {202: 0.8, 101: 0.2},
        "n5": {},
    }
    edges = [
        {"source": "n0", "target": "n1", "weight": 2.0},
        {"source": "n1", "target": "n2", "weight": 1.5},
        {"source": "n0", "target": "n2", "weight": 1.5},
        {"source": "n3", "target": "n4", "weight": 2.0},
        {"source": "n4", "target": "n5", "weight": 1.5},
        {"source": "n3", "target": "n5", "weight": 1.5},
    ]
    node_features = {
        "n0": [1.0, 0.0, 500.0],
        "n1": [0.95, 0.05, 480.0],
        "n2": [0.9, 0.1, 490.0],
        "n3": [0.0, 1.0, 1200.0],
        "n4": [0.05, 0.95, 1150.0],
        "n5": [0.1, 0.9, 1180.0],
    }
    return distributions, edges, node_features


@pytest.mark.parametrize("architecture", GNN_ARCHITECTURES)
def test_all_architectures_return_deterministic_normalized_posteriors(architecture: str) -> None:
    distributions, edges, node_features = _sample_evidence_graph()
    first = resolve_evidence_graph(
        distributions,
        edges,
        architecture=architecture,
        node_features=node_features,
        max_epochs=10,
        seed=7,
    )
    second = resolve_evidence_graph(
        distributions,
        edges,
        architecture=architecture,
        node_features=node_features,
        max_epochs=10,
        seed=7,
    )
    assert first == second
    assert set(first) == set(distributions)
    observed = {101, 202}
    for node_id, dist in first.items():
        assert set(dist) == observed, f"{architecture} missing observed taxa for {node_id}"
        for taxon_id, prob in dist.items():
            assert isinstance(taxon_id, int)
            assert isinstance(prob, float)
            assert math.isfinite(prob) and 0.0 <= prob <= 1.0
        assert math.isclose(sum(dist.values()), 1.0, rel_tol=1e-9, abs_tol=1e-9)


def test_graphsage_alias_matches_sage() -> None:
    assert normalize_architecture("GraphSAGE") == "sage"
    assert normalize_architecture(" GCN ") == "gcn"
    assert normalize_architecture("GAT") == "gat"

    distributions, edges, node_features = _sample_evidence_graph()
    sage = resolve_evidence_graph(
        distributions,
        edges,
        architecture="sage",
        node_features=node_features,
        max_epochs=8,
        seed=3,
    )
    graphsage = resolve_evidence_graph(
        distributions,
        edges,
        architecture="graphsage",
        node_features=node_features,
        max_epochs=8,
        seed=3,
    )
    assert sage == graphsage


def test_inputs_are_not_mutated() -> None:
    distributions, edges, node_features = _sample_evidence_graph()
    dist_before = copy.deepcopy(distributions)
    edges_before = copy.deepcopy(edges)
    feat_before = copy.deepcopy(node_features)

    resolve_evidence_graph(
        distributions,
        edges,
        architecture="gat",
        node_features=node_features,
        max_epochs=6,
        seed=1,
    )

    assert distributions == dist_before
    assert edges == edges_before
    assert node_features == feat_before


def test_dispatches_requested_architecture_to_train_architecture(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def fake_train(**kwargs):
        seen.append(kwargs["architecture"])
        n = kwargs["features"].shape[0]
        assert kwargs["indptr"].shape == (n + 1,)
        assert kwargs["indices"].shape == kwargs["edge_weight"].shape
        emb = np.arange(n * 4, dtype=np.float32).reshape(n, 4) + 1.0
        return TrainResult(
            embedding=emb,
            epochs_ran=1,
            stopped_early=False,
            best_val_loss=0.1,
            train_loss=0.1,
        )

    monkeypatch.setattr(gnn_adapter, "train_architecture", fake_train)
    distributions, edges, _ = _sample_evidence_graph()
    for arch in ("gcn", "sage", "graphsage", "gat"):
        out = resolve_evidence_graph(distributions, edges, architecture=arch)
        assert set(out) == set(distributions)
    assert seen == ["gcn", "sage", "sage", "gat"]


def test_empty_and_isolated_edge_cases() -> None:
    assert resolve_evidence_graph({}, []) == {}
    empty_taxa = resolve_evidence_graph({"a": {}, "b": {}}, [{"source": "a", "target": "b"}])
    assert empty_taxa == {"a": {}, "b": {}}

    for arch in GNN_ARCHITECTURES:
        isolated = resolve_evidence_graph(
            {"a": {10: 3.0, 20: 1.0}, "b": {}},
            [],
            architecture=arch,
            max_epochs=5,
            seed=0,
        )
        assert set(isolated) == {"a", "b"}
        for dist in isolated.values():
            assert set(dist) == {10, 20}
            assert math.isclose(sum(dist.values()), 1.0, rel_tol=1e-9, abs_tol=1e-9)


def test_validation_rejects_invalid_inputs() -> None:
    distributions, edges, _ = _sample_evidence_graph()
    with pytest.raises(ValueError, match="unknown GNN architecture"):
        resolve_evidence_graph(distributions, edges, architecture="transformer")
    with pytest.raises(ValueError, match="temperature"):
        resolve_evidence_graph(distributions, edges, temperature=0.0)
    with pytest.raises(ValueError, match="evidence_weight"):
        resolve_evidence_graph(distributions, edges, evidence_weight=1.5)
    with pytest.raises(ValueError, match="edge weight"):
        resolve_evidence_graph(distributions, [{"source": "n0", "target": "n1", "weight": -1.0}])
    with pytest.raises(ValueError, match="distribution weight"):
        resolve_evidence_graph({"n0": {1: -0.5}}, [])
    with pytest.raises(ValueError, match="length"):
        resolve_evidence_graph(distributions, edges, node_features={"n0": [1.0, 2.0], "n1": [1.0]})


def test_resolve_from_bench_ignores_ground_truth_and_reads(tmp_path: Path) -> None:
    ensure_metametro()
    from metametro.bench import build, load_bench_cgt

    bench = tmp_path / BENCH
    bench.mkdir()
    build(BENCH, outdir=bench)
    cgt = load_bench_cgt(bench)
    node_ids = [str(row["source_id"]) for row in cgt.mapping]

    distributions: dict[str, dict[int, float]] = {}
    for idx, node_id in enumerate(node_ids):
        if idx % 3 == 0:
            distributions[node_id] = {1001: 0.8, 1002: 0.2}
        elif idx % 3 == 1:
            distributions[node_id] = {1002: 0.85, 1001: 0.15}
        else:
            distributions[node_id] = {}

    baseline = {
        arch: resolve_from_bench(bench, distributions, architecture=arch, max_epochs=5, seed=11)
        for arch in GNN_ARCHITECTURES
    }
    for arch, resolved in baseline.items():
        assert set(resolved) == set(node_ids)
        for dist in resolved.values():
            assert set(dist) == {1001, 1002}
            assert math.isclose(sum(dist.values()), 1.0, rel_tol=1e-9, abs_tol=1e-9)

    gt_dir = bench / "ground_truth"
    if gt_dir.exists():
        for csv_path in gt_dir.glob("*.csv"):
            csv_path.write_text("corrupted,truth\n0,999999\n", encoding="utf-8")
    perturbed = {
        arch: resolve_from_bench(bench, distributions, architecture=arch, max_epochs=5, seed=11)
        for arch in GNN_ARCHITECTURES
    }
    assert perturbed == baseline

    if gt_dir.exists():
        shutil.rmtree(gt_dir)
    reads_dir = bench / "reads"
    if reads_dir.exists():
        shutil.rmtree(reads_dir)
    deleted = {
        arch: resolve_from_bench(bench, distributions, architecture=arch, max_epochs=5, seed=11)
        for arch in GNN_ARCHITECTURES
    }
    assert deleted == baseline


def test_evidence_weight_bounds_and_single_taxon() -> None:
    distributions = {
        "n0": {101: 6.0, 202: 2.0},
        "n1": {202: 4.0},
        "n2": {},
    }
    edges = [
        {"source": "n0", "target": "n1", "weight": 1.0},
        {"source": "n1", "target": "n2", "weight": 1.0},
    ]
    exact_ev = resolve_evidence_graph(
        distributions, edges, architecture="gcn", evidence_weight=1.0, max_epochs=5, seed=0
    )
    assert math.isclose(exact_ev["n0"][101], 0.75, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(exact_ev["n0"][202], 0.25, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(exact_ev["n1"][202], 1.0, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(sum(exact_ev["n2"].values()), 1.0, rel_tol=1e-9, abs_tol=1e-9)

    pure_gnn = resolve_evidence_graph(
        distributions, edges, architecture="gcn", evidence_weight=0.0, max_epochs=5, seed=0
    )
    assert pure_gnn["n0"] != exact_ev["n0"]

    single = resolve_evidence_graph(
        {"a": {77: 5.0}, "b": {}},
        [{"source": "a", "target": "b"}],
        architecture="gat",
        max_epochs=5,
        seed=0,
    )
    assert single == {"a": {77: 1.0}, "b": {77: 1.0}}
