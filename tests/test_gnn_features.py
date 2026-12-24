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


def _build(tmp_path: Path) -> Path:
    ensure_metametro()
    from metametro.bench import build

    bench = tmp_path / BENCH
    bench.mkdir()
    build(BENCH, outdir=bench)
    return bench


def test_builder_takes_only_the_bench_directory() -> None:
    params = list(inspect.signature(build_gnn_features).parameters)
    assert params == ["bench_dir"]


def test_toy_features_are_deterministic_and_hide_truth(tmp_path: Path) -> None:
    bench = _build(tmp_path)
    first = build_gnn_features(bench)
    second = build_gnn_features(bench)
    assert first.node_ids == second.node_ids
    assert first.node_feature_names == second.node_feature_names
    np.testing.assert_array_equal(first.node_features, second.node_features)
    np.testing.assert_array_equal(first.edge_index, second.edge_index)
    np.testing.assert_array_equal(first.edge_features, second.edge_features)
    assert first.node_features.shape[0] == len(first.node_ids) == 205
    assert "contig_length" in first.node_feature_names
    assert any(name.startswith("kmer:") for name in first.node_feature_names)
    joined = " ".join(first.node_feature_names + first.edge_feature_names).lower()
    for token in ("truth", "gold", "ground_truth", "simulation", "minimap"):
        assert token not in joined


def test_truth_files_absent_or_perturbed_do_not_change_features(tmp_path: Path) -> None:
    bench = _build(tmp_path)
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
