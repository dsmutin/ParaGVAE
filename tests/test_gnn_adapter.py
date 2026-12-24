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
    _embeddings_to_posteriors,
    normalize_architecture,
    resolve_evidence_graph,
    resolve_from_bench,
)
from paragvae.gnn_features import build_gnn_features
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


def _max_prob_diff(
    left: dict[str, dict[int, float]],
    right: dict[str, dict[int, float]],
) -> float:
    assert set(left) == set(right)
    diff = 0.0
    for node_id in left:
        assert set(left[node_id]) == set(right[node_id])
        for taxon_id in left[node_id]:
            diff = max(diff, abs(left[node_id][taxon_id] - right[node_id][taxon_id]))
    return diff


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


def test_real_architectures_produce_distinct_trained_outputs() -> None:
    distributions, edges, node_features = _sample_evidence_graph()
    outputs = {
        arch: resolve_evidence_graph(
            distributions,
            edges,
            architecture=arch,
            node_features=node_features,
            max_epochs=15,
            seed=7,
            evidence_weight=0.0,
        )
        for arch in GNN_ARCHITECTURES
    }
    assert _max_prob_diff(outputs["gcn"], outputs["sage"]) > 1e-4
    assert _max_prob_diff(outputs["gcn"], outputs["gat"]) > 1e-4
    assert _max_prob_diff(outputs["sage"], outputs["gat"]) > 1e-4

    # Compare against raw input features passed straight into prototype similarity
    # (kills mutating result.embedding -> features).
    node_ids = sorted(distributions)
    taxa = [101, 202]
    evidence = np.array(
        [[distributions[nid].get(t, 0.0) for t in taxa] for nid in node_ids],
        dtype=np.float32,
    )
    raw_extra = np.array([node_features[nid] for nid in node_ids], dtype=np.float32)
    raw_features = np.concatenate([raw_extra, evidence], axis=1)
    raw_probs = _embeddings_to_posteriors(raw_features, evidence, temperature=1.0)
    raw_baseline = {
        nid: {taxa[col]: float(raw_probs[row, col]) for col in range(len(taxa))}
        for row, nid in enumerate(node_ids)
    }
    for arch in GNN_ARCHITECTURES:
        assert _max_prob_diff(outputs[arch], raw_baseline) > 1e-4


def test_edges_and_edge_weights_affect_posteriors_and_zero_or_unknown_edges_are_ignored() -> None:
    distributions, edges, node_features = _sample_evidence_graph()
    with_edges = resolve_evidence_graph(
        distributions,
        edges,
        architecture="gcn",
        node_features=node_features,
        max_epochs=15,
        seed=5,
        evidence_weight=0.0,
    )
    without_edges = resolve_evidence_graph(
        distributions,
        [],
        architecture="gcn",
        node_features=node_features,
        max_epochs=15,
        seed=5,
        evidence_weight=0.0,
    )
    assert _max_prob_diff(with_edges, without_edges) > 1e-4

    # Varying edge weights change weighted-adjacency architectures (GCN / GraphSAGE).
    unit_edges = [{"source": e["source"], "target": e["target"], "weight": 1.0} for e in edges]
    skewed_edges = [
        {"source": "n0", "target": "n1", "weight": 20.0},
        {"source": "n1", "target": "n2", "weight": 0.1},
        {"source": "n0", "target": "n2", "weight": 15.0},
        {"source": "n3", "target": "n4", "weight": 0.1},
        {"source": "n4", "target": "n5", "weight": 20.0},
        {"source": "n3", "target": "n5", "weight": 0.2},
    ]
    unit_out = resolve_evidence_graph(
        distributions,
        unit_edges,
        architecture="gcn",
        node_features=node_features,
        max_epochs=15,
        seed=5,
        evidence_weight=0.0,
    )
    skewed_out = resolve_evidence_graph(
        distributions,
        skewed_edges,
        architecture="gcn",
        node_features=node_features,
        max_epochs=15,
        seed=5,
        evidence_weight=0.0,
    )
    assert _max_prob_diff(unit_out, skewed_out) > 1e-4

    # Edges to unknown nodes are ignored safely.
    with_ghost = resolve_evidence_graph(
        distributions,
        edges + [{"source": "n0", "target": "unknown_node", "weight": 5.0}],
        architecture="gcn",
        node_features=node_features,
        max_epochs=15,
        seed=5,
        evidence_weight=0.0,
    )
    assert with_ghost == with_edges

    # Zero-weight edges must be dropped (especially visible on GAT which ignores continuous weights).
    gat_clean = resolve_evidence_graph(
        distributions,
        edges,
        architecture="gat",
        node_features=node_features,
        max_epochs=12,
        seed=5,
        evidence_weight=0.0,
    )
    gat_with_zero = resolve_evidence_graph(
        distributions,
        edges + [{"source": "n0", "target": "n3", "weight": 0.0}],
        architecture="gat",
        node_features=node_features,
        max_epochs=12,
        seed=5,
        evidence_weight=0.0,
    )
    assert gat_with_zero == gat_clean


def test_evidence_enters_encoder_prototypes_and_rescues_unlabelled_nodes() -> None:
    distributions, edges, _ = _sample_evidence_graph()
    # Constant extra features mean only the evidence columns distinguish the two components.
    constant_features = {nid: [1.0, 2.0] for nid in distributions}
    resolved = resolve_evidence_graph(
        distributions,
        edges,
        architecture="gcn",
        node_features=constant_features,
        max_epochs=15,
        seed=3,
        evidence_weight=0.0,
    )
    # Kills dropping evidence from encoder features (M08) and unweighted prototypes (M10).
    assert abs(resolved["n0"][101] - resolved["n3"][101]) > 1e-3
    # Kills returning uniform 0.5 for unlabelled nodes (M25).
    assert abs(resolved["n2"][101] - 0.5) > 1e-3
    assert abs(resolved["n5"][202] - 0.5) > 1e-3
    assert resolved["n2"][101] > resolved["n5"][101]

    # Unnormalized positive evidence gives the exact same output as normalized evidence (kills M28).
    scaled = {
        nid: {tid: val * 10.0 for tid, val in dist.items()}
        for nid, dist in distributions.items()
    }
    resolved_scaled = resolve_evidence_graph(
        scaled,
        edges,
        architecture="gcn",
        node_features=constant_features,
        max_epochs=15,
        seed=3,
        evidence_weight=0.0,
    )
    assert resolved_scaled == resolved


def test_hyperparameters_and_key_order_behaviour() -> None:
    distributions, edges, node_features = _sample_evidence_graph()
    base = resolve_evidence_graph(
        distributions,
        edges,
        architecture="gcn",
        node_features=node_features,
        n_layers=2,
        lr=0.05,
        max_epochs=15,
        seed=0,
        temperature=1.0,
        evidence_weight=0.0,
    )

    # Insertion-order independence (kills M29).
    reversed_dists = dict(reversed(list(distributions.items())))
    assert (
        resolve_evidence_graph(
            reversed_dists,
            edges,
            architecture="gcn",
            node_features=node_features,
            n_layers=2,
            lr=0.05,
            max_epochs=15,
            seed=0,
            temperature=1.0,
            evidence_weight=0.0,
        )
        == base
    )

    # Temperature sharpens vs flattens posteriors (kills M11).
    sharp = resolve_evidence_graph(
        distributions,
        edges,
        architecture="gcn",
        node_features=node_features,
        n_layers=2,
        lr=0.05,
        max_epochs=15,
        seed=0,
        temperature=0.2,
        evidence_weight=0.0,
    )
    flat = resolve_evidence_graph(
        distributions,
        edges,
        architecture="gcn",
        node_features=node_features,
        n_layers=2,
        lr=0.05,
        max_epochs=15,
        seed=0,
        temperature=3.0,
        evidence_weight=0.0,
    )
    assert _max_prob_diff(sharp, flat) > 1e-3
    assert max(sharp["n0"].values()) > max(flat["n0"].values())

    # Seed, n_layers, and lr actually change training (kills M13, M26, M30).
    other_seed = resolve_evidence_graph(
        distributions,
        edges,
        architecture="gcn",
        node_features=node_features,
        n_layers=2,
        lr=0.05,
        max_epochs=15,
        seed=42,
        temperature=1.0,
        evidence_weight=0.0,
    )
    other_layers = resolve_evidence_graph(
        distributions,
        edges,
        architecture="gcn",
        node_features=node_features,
        n_layers=3,
        lr=0.05,
        max_epochs=15,
        seed=0,
        temperature=1.0,
        evidence_weight=0.0,
    )
    other_lr = resolve_evidence_graph(
        distributions,
        edges,
        architecture="gcn",
        node_features=node_features,
        n_layers=2,
        lr=0.001,
        max_epochs=15,
        seed=0,
        temperature=1.0,
        evidence_weight=0.0,
    )
    assert _max_prob_diff(base, other_seed) > 1e-4
    assert _max_prob_diff(base, other_layers) > 1e-4
    assert _max_prob_diff(base, other_lr) > 1e-4


def test_embeddings_to_posteriors_uses_l2_normalization_and_softmax() -> None:
    # Two colinear embeddings with 100x norm difference must yield identical cosine-softmax rows
    # (kills removing L2 normalization, M12) and match exact softmax values (kills linear norm, M27).
    emb = np.array([[10.0, 0.0], [0.1, 0.0], [0.0, 1.0]], dtype=np.float64)
    ev = np.array([[1.0, 0.0], [0.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    probs = _embeddings_to_posteriors(emb, ev, temperature=1.0)
    expected_hi = math.exp(1.0) / (math.exp(1.0) + 1.0)
    expected_lo = 1.0 / (math.exp(1.0) + 1.0)
    np.testing.assert_allclose(probs[0], [expected_hi, expected_lo], rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(probs[1], [expected_hi, expected_lo], rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(probs[2], [expected_lo, expected_hi], rtol=1e-9, atol=1e-9)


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
    with pytest.raises(TypeError, match="node id must be str"):
        resolve_evidence_graph({1: {101: 1.0}}, [])  # type: ignore[dict-item]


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


def test_resolve_from_bench_uses_t1_features_edges_overlap_and_ignores_truth(tmp_path: Path) -> None:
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
        arch: resolve_from_bench(
            bench, distributions, architecture=arch, max_epochs=5, seed=11, evidence_weight=0.0
        )
        for arch in GNN_ARCHITECTURES
    }
    for arch, resolved in baseline.items():
        assert set(resolved) == set(node_ids)
        for dist in resolved.values():
            assert set(dist) == {1001, 1002}
            assert math.isclose(sum(dist.values()), 1.0, rel_tol=1e-9, abs_tol=1e-9)

    # Verify resolve_from_bench actually passes T1 features and bench edges (kills M16 and M17).
    gnn = build_gnn_features(bench)
    t1_features = {nid: gnn.node_features[i] for i, nid in enumerate(gnn.node_ids)}
    bench_edges = [
        {"source": gnn.node_ids[int(gnn.edge_index[0, i])], "target": gnn.node_ids[int(gnn.edge_index[1, i])], "weight": 1.0}
        for i in range(gnn.edge_index.shape[1])
    ]
    without_t1_features = resolve_evidence_graph(
        distributions, bench_edges, architecture="gcn", node_features=None, max_epochs=5, seed=11, evidence_weight=0.0
    )
    without_bench_edges = resolve_evidence_graph(
        distributions, [], architecture="gcn", node_features=t1_features, max_epochs=5, seed=11, evidence_weight=0.0
    )
    assert _max_prob_diff(baseline["gcn"], without_t1_features) > 1e-4
    assert _max_prob_diff(baseline["gcn"], without_bench_edges) > 1e-4

    # Verify positive overlap in cdbg/links.tsv is used as edge weight (kills M15).
    links_path = bench / "cdbg" / "links.tsv"
    lines = links_path.read_text(encoding="utf-8").splitlines()
    header = lines[0].split("\t")
    overlap_idx = header.index("overlap")
    updated_lines = [lines[0]]
    for row_idx, line in enumerate(lines[1:]):
        cols = line.split("\t")
        cols[overlap_idx] = "50" if row_idx % 2 == 0 else "1"
        updated_lines.append("\t".join(cols))
    links_path.write_text("\n".join(updated_lines) + "\n", encoding="utf-8")

    with_overlap = resolve_from_bench(
        bench, distributions, architecture="gcn", max_epochs=5, seed=11, evidence_weight=0.0
    )
    assert _max_prob_diff(with_overlap, baseline["gcn"]) > 1e-4

    # Perturbing and deleting ground_truth/ and reads/ must not change predictions.
    gt_dir = bench / "ground_truth"
    if gt_dir.exists():
        for csv_path in gt_dir.glob("*.csv"):
            csv_path.write_text("corrupted,truth\n0,999999\n", encoding="utf-8")
    perturbed = resolve_from_bench(
        bench, distributions, architecture="gcn", max_epochs=5, seed=11, evidence_weight=0.0
    )
    assert perturbed == with_overlap

    if gt_dir.exists():
        shutil.rmtree(gt_dir)
    reads_dir = bench / "reads"
    if reads_dir.exists():
        shutil.rmtree(reads_dir)
    deleted = resolve_from_bench(
        bench, distributions, architecture="gcn", max_epochs=5, seed=11, evidence_weight=0.0
    )
    assert deleted == with_overlap
