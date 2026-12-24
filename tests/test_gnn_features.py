"""Mandatory: GNN features ignore benchmark truth and are deterministic (#1294)."""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pytest

from paragvae.gnn_features import build_gnn_features
from paragvae.metametro_path import ensure_metametro

pytestmark = pytest.mark.mandatory

BENCH = "bubble_strain_3_n50"
READS_BENCH = "bubble_reads_2"


def _build(tmp_path: Path, name: str = BENCH) -> Path:
    ensure_metametro()
    from metametro.bench import build

    bench = tmp_path / name
    bench.mkdir()
    build(name, outdir=bench)
    return bench


def test_builder_takes_only_the_bench_directory() -> None:
    params = list(inspect.signature(build_gnn_features).parameters)
    assert params == ["bench_dir"]


def test_toy_features_are_deterministic_and_match_unitig_lengths(tmp_path: Path) -> None:
    from metametro.bench import load_bench_cdbg

    bench = _build(tmp_path, BENCH)
    first = build_gnn_features(bench)
    second = build_gnn_features(bench)
    assert first.node_ids == second.node_ids
    assert first.node_feature_names == second.node_feature_names
    np.testing.assert_array_equal(first.node_features, second.node_features)
    np.testing.assert_array_equal(first.edge_index, second.edge_index)
    np.testing.assert_array_equal(first.edge_features, second.edge_features)
    assert first.node_features.shape[0] == len(first.node_ids) == 205
    assert any(name.startswith("kmer:") for name in first.node_feature_names)

    cdbg = load_bench_cdbg(bench)
    lengths = {u.unitig_id: float(len(u.sequence)) for u in cdbg.unitigs}
    length_idx = first.node_feature_names.index("contig_length")
    expected_lengths = np.array([lengths[uid] for uid in first.node_ids], dtype=np.float32)
    assert np.all(expected_lengths > 0)
    np.testing.assert_array_equal(first.node_features[:, length_idx], expected_lengths)

    assert "coverage" in first.node_feature_names
    cov_col = first.node_features[:, first.node_feature_names.index("coverage")]
    assert np.all(np.isfinite(cov_col)) and np.any(cov_col > 0)

    node_colour_cols = [i for i, n in enumerate(first.node_feature_names) if n.startswith("node_colour:")]
    edge_colour_cols = [i for i, n in enumerate(first.edge_feature_names) if n.startswith("edge_colour:")]
    assert len(node_colour_cols) > 0 and np.any(first.node_features[:, node_colour_cols] > 0)
    assert len(edge_colour_cols) > 0 and np.any(first.edge_features[:, edge_colour_cols] > 0)

    idx_by_id = {uid: i for i, uid in enumerate(first.node_ids)}
    expected_edges = np.array(
        [[idx_by_id[link.source] for link in cdbg.links], [idx_by_id[link.target] for link in cdbg.links]],
        dtype=np.int64,
    )
    np.testing.assert_array_equal(first.edge_index, expected_edges)

    joined = " ".join(first.node_feature_names + first.edge_feature_names).lower()
    for token in ("truth", "gold", "ground_truth", "simulation", "minimap"):
        assert token not in joined


def test_truth_files_absent_or_perturbed_do_not_change_features(tmp_path: Path) -> None:
    bench = _build(tmp_path, BENCH)
    baseline = build_gnn_features(bench)
    truth = bench / "ground_truth"
    assert truth.is_dir()
    for path in truth.iterdir():
        if path.is_file():
            path.write_text("perturbed\n", encoding="utf-8")
    perturbed = build_gnn_features(bench)
    np.testing.assert_array_equal(baseline.node_features, perturbed.node_features)
    np.testing.assert_array_equal(baseline.edge_features, perturbed.edge_features)
    assert baseline.node_feature_names == perturbed.node_feature_names

    for path in sorted(truth.rglob("*"), reverse=True):
        if path.is_file():
            path.unlink()
        elif path.is_dir():
            path.rmdir()
    truth.rmdir()
    absent = build_gnn_features(bench)
    np.testing.assert_array_equal(baseline.node_features, absent.node_features)
    np.testing.assert_array_equal(baseline.edge_index, absent.edge_index)
    np.testing.assert_array_equal(baseline.edge_features, absent.edge_features)
    assert baseline.node_ids == absent.node_ids


def test_reads_bench_overlaps_and_reads_perturbation_invariance(tmp_path: Path) -> None:
    from metametro.bench import load_bench_cdbg

    bench = _build(tmp_path, READS_BENCH)
    baseline = build_gnn_features(bench)

    cdbg = load_bench_cdbg(bench)
    overlap_idx = baseline.edge_feature_names.index("overlap")
    expected_overlaps = np.array([float(link.overlap) for link in cdbg.links], dtype=np.float32)
    assert np.any(expected_overlaps > 0)
    np.testing.assert_array_equal(baseline.edge_features[:, overlap_idx], expected_overlaps)

    reads_dir = bench / "reads"
    assert reads_dir.is_dir()
    (reads_dir / "simulation_manifest.tsv").write_text("read_id\ttaxon_id\nr1\t562\n", encoding="utf-8")
    for path in reads_dir.rglob("*"):
        if path.is_file():
            path.write_text("perturbed\n", encoding="utf-8")
    perturbed = build_gnn_features(bench)
    np.testing.assert_array_equal(baseline.node_features, perturbed.node_features)
    np.testing.assert_array_equal(baseline.edge_features, perturbed.edge_features)

    for path in sorted(reads_dir.rglob("*"), reverse=True):
        if path.is_file():
            path.unlink()
        elif path.is_dir():
            path.rmdir()
    reads_dir.rmdir()
    absent = build_gnn_features(bench)
    np.testing.assert_array_equal(baseline.node_features, absent.node_features)
    np.testing.assert_array_equal(baseline.edge_features, absent.edge_features)


def test_weighted_kraken2_colour_weights_are_preserved(tmp_path: Path) -> None:
    from metametro.bench import load_bench_cdbg, load_bench_cfa
    from metametro.contracts import classifiers
    from metametro.converters import cfa_to_cdbg
    from metametro.formats.cdbg import dump_cdbg
    from metametro.formats.cfa import dump_cfa

    colour_from_kraken2_file_weighted = getattr(classifiers, "colour_from_kraken2_file_weighted", None)
    if colour_from_kraken2_file_weighted is None:
        pytest.skip("installed MetaMetro does not provide colour_from_kraken2_file_weighted")

    bench = _build(tmp_path, READS_BENCH)
    cfa = load_bench_cfa(bench)
    cdbg0 = load_bench_cdbg(bench)
    by_uid = {u.unitig_id: list(u.members) for u in cdbg0.unitigs}
    link0 = cdbg0.links[0]
    n0 = str(by_uid[link0.source][-1])
    n1 = str(by_uid[link0.target][0])

    k2 = tmp_path / "kraken2.tsv"
    k2.write_text(
        f"C\t{n0}\t562\t100\t562:8 561:2\n"
        f"C\t{n1}\t562\t100\t562:4 1280:6\n",
        encoding="utf-8",
    )
    painted = colour_from_kraken2_file_weighted(cfa, k2)
    dump_cfa(painted, bench / "cfa")
    dump_cdbg(cfa_to_cdbg(painted), bench / "cdbg")

    features = build_gnn_features(bench)
    assert "node_colour_weight:kraken2:562" in features.node_feature_names
    assert "node_colour_weight:kraken2:561" in features.node_feature_names
    assert "node_colour_weight:kraken2:1280" in features.node_feature_names
    w562 = features.node_features[:, features.node_feature_names.index("node_colour_weight:kraken2:562")]
    w561 = features.node_features[:, features.node_feature_names.index("node_colour_weight:kraken2:561")]
    w1280 = features.node_features[:, features.node_feature_names.index("node_colour_weight:kraken2:1280")]
    assert np.any(np.isclose(w562, 0.8))
    assert np.any(np.isclose(w561, 0.2))
    assert np.any(np.isclose(w1280, 0.6))
    assert "edge_colour_weight:kraken2:562" in features.edge_feature_names
    ew562 = features.edge_features[:, features.edge_feature_names.index("edge_colour_weight:kraken2:562")]
    assert np.any(np.isclose(ew562, 0.4))


def test_injected_gold_namespace_is_filtered_out(tmp_path: Path) -> None:
    bench = _build(tmp_path, READS_BENCH)
    colors_path = bench / "cdbg" / "colors.tsv"
    existing = colors_path.read_text(encoding="utf-8").rstrip("\n")
    colors_path.write_text(existing + "\n999\ttaxon\tleaked_sp\n", encoding="utf-8")

    features = build_gnn_features(bench)
    assert not any(":taxon:" in name for name in features.node_feature_names)
    assert not any(":taxon:" in name for name in features.edge_feature_names)


def test_forbidden_cgt_feature_column_is_dropped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import metametro.bench as bench_mod

    bench = _build(tmp_path, READS_BENCH)
    real_load = bench_mod.load_bench_cgt

    def _with_forbidden_col(folder: Path, *args, **kwargs):
        cgt = real_load(folder, *args, **kwargs)
        extra = np.ones((cgt.node_features.shape[0], 1), dtype=np.float32)
        cgt.node_features = np.concatenate([cgt.node_features, extra], axis=1)
        cgt.metadata = dict(cgt.metadata or {})
        cgt.metadata["node_feature_names"] = list(cgt.metadata.get("node_feature_names") or []) + ["truth_taxon_id"]
        return cgt

    monkeypatch.setattr(bench_mod, "load_bench_cgt", _with_forbidden_col)
    features = build_gnn_features(bench)
    assert "truth_taxon_id" not in features.node_feature_names
    assert not any("truth" in name.lower() or "taxon_id" in name.lower() for name in features.node_feature_names)


def test_colour_weights_fallback_maps_cfa_nodes_and_edges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import metametro.bench as bench_mod

    bench = _build(tmp_path, READS_BENCH)
    real_load_cdbg = bench_mod.load_bench_cdbg
    real_load_cgt = bench_mod.load_bench_cgt
    cdbg0 = real_load_cdbg(bench)
    cgt0 = real_load_cgt(bench)

    first_unitig = next(u for u in cdbg0.unitigs if u.color_ids)
    cid = str(first_unitig.color_ids[0])
    cfa_member = str(
        next(row["cfa_node_ids"][0] for row in cgt0.mapping if str(row["source_id"]) == first_unitig.unitig_id)
    )
    first_link = next(link for link in cdbg0.links if link.color_ids)
    edge_cid = str(first_link.color_ids[0])
    color_row = next(row for row in cdbg0.colors if str(row["color_id"]) == cid)
    edge_color_row = next(row for row in cdbg0.colors if str(row["color_id"]) == edge_cid)

    def _cdbg_with_weights(folder: Path, *args, **kwargs):
        graph = real_load_cdbg(folder, *args, **kwargs)
        graph.color_weights = [
            {"target_type": "node", "target_id": cfa_member, "color_id": cid, "weight": "0.75"},
            {"target_type": "edge", "target_id": str(first_link.link_id), "color_id": edge_cid, "weight": "0.5"},
        ]
        return graph

    def _cgt_without_weights(folder: Path, *args, **kwargs):
        tensor = real_load_cgt(folder, *args, **kwargs)
        if hasattr(tensor, "node_color_weights"):
            tensor.node_color_weights = None
        return tensor

    monkeypatch.setattr(bench_mod, "load_bench_cdbg", _cdbg_with_weights)
    monkeypatch.setattr(bench_mod, "load_bench_cgt", _cgt_without_weights)

    features = build_gnn_features(bench)
    node_col = f"node_colour_weight:{color_row['namespace']}:{color_row['value']}"
    edge_col = f"edge_colour_weight:{edge_color_row['namespace']}:{edge_color_row['value']}"
    assert node_col in features.node_feature_names
    assert edge_col in features.edge_feature_names
    nw = features.node_features[:, features.node_feature_names.index(node_col)]
    ew = features.edge_features[:, features.edge_feature_names.index(edge_col)]
    assert np.any(np.isclose(nw, 0.75))
    assert np.any(np.isclose(ew, 0.5))
