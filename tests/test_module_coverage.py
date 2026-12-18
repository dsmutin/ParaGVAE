"""Mandatory: fixture tests for cache, amber CSV, suite, completion, heldout, and ds.analyze (#239)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from paragvae.amber import load_gold
from paragvae.cache import save_study
from paragvae.completion import _manifest_status, completion_paths
from paragvae.ds.analyze import (
    boundary_fraction,
    distance_to_class_mean,
    graph_metrics,
    majority_error,
    route_cohesion,
    spearman_with_permutation,
)
from paragvae.graphs import load_metametro_bubble
from paragvae.heldout import _best_hits, _gc, _species_by_accession
from paragvae.suite import load_graphs

pytestmark = pytest.mark.mandatory


def test_cache_save_study_writes_arrays_and_cgt(tmp_path: Path) -> None:
    graph = load_metametro_bubble()
    dest = save_study(graph, root=tmp_path)
    assert dest == tmp_path / graph.name
    for fname in ("vae_features.npy", "raw_features.npy", "labels.npy", "different_pairs.npy", "node_colors.npy"):
        assert (dest / fname).is_file()
    assert (dest / "cgt" / "metadata.yaml").is_file()


def test_amber_load_gold_csv_branch_and_validation(tmp_path: Path) -> None:
    csv_path = tmp_path / "gold.csv"
    csv_path.write_text("contig_id,genome_id,length\nc1,gA,1200\nc2,gB,800\n", encoding="utf-8")
    gold = load_gold(csv_path)
    assert gold == {"c1": ("gA", 1200), "c2": ("gB", 800)}

    bad_path = tmp_path / "bad.csv"
    bad_path.write_text("contig_id,genome_id,length\nc1,gA,0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="length"):
        load_gold(bad_path)


def test_suite_load_graphs_bubble_and_gold(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VAEGBIN_DATA", raising=False)
    monkeypatch.delenv("VAEGBIN_GOLD_BUBBLE", raising=False)
    cfg = {"bundles": {}, "amber": "auto", "gold": {}}
    graphs = load_graphs(cfg)
    assert len(graphs) == 1
    assert graphs[0].name == "metametro_bubble"
    assert graphs[0].gold is not None
    assert len(graphs[0].gold) == 4


def test_completion_manifest_status_and_missing_bench(tmp_path: Path) -> None:
    bench = tmp_path / "fake_bench"
    bench.mkdir()
    assert _manifest_status(bench) is None
    (bench / "manifest.yaml").write_text("status: contract\n", encoding="utf-8")
    assert _manifest_status(bench) == "contract"

    with pytest.raises(ValueError, match="completion"):
        completion_paths({}, bench_root=tmp_path)

    full_cfg = {
        "completion": {
            "phage_x10": "nonexistent_phage",
            "heldout_genera": "nonexistent_hg",
            "low75half": "nonexistent_l75",
            "half100half": "nonexistent_h100",
        }
    }
    with pytest.raises(FileNotFoundError):
        completion_paths(full_cfg, bench_root=tmp_path)


def test_heldout_helpers_gc_accessions_and_paf(tmp_path: Path) -> None:
    assert _gc("GGCCAA") == pytest.approx(4 / 6)
    with pytest.raises(ValueError, match="empty"):
        _gc("")

    report = tmp_path / "assembly_data_report.jsonl"
    report.write_text(
        json.dumps({"accession": "GCF_001.1", "organism": {"taxId": 562}}) + "\n"
        + json.dumps({"accession": "GCF_002.2", "organism": {"taxId": 1280}}) + "\n",
        encoding="utf-8",
    )
    assert _species_by_accession(report) == {"GCF_001": 562, "GCF_002": 1280}

    paf = tmp_path / "hits.paf"
    paf.write_text(
        "u1\t500\t0\t400\t+\tGCF_001.1\t1000\t0\t400\t350\t400\t60\n"
        "u1\t500\t0\t300\t+\tGCF_002.1\t1000\t0\t300\t200\t300\t60\n",
        encoding="utf-8",
    )
    assert _best_hits(paf) == {"u1": "GCF_001.1"}


def test_ds_analyze_core_metrics() -> None:
    labels = np.array([0, 0, 1, 1])
    clusters = np.array([0, 0, 0, 1])
    err = majority_error(labels, clusters)
    assert err.tolist() == [0, 0, 1, 0]

    # Simple undirected path 0-1-2 and isolated node 3
    indptr = np.array([0, 1, 3, 4, 4], dtype=np.int32)
    indices = np.array([1, 0, 2, 1], dtype=np.int32)
    gm = graph_metrics(indptr, indices)
    assert gm["degree"].tolist() == [1, 2, 1, 0]
    assert gm["component_size"].tolist() == [3, 3, 3, 1]

    bf = boundary_fraction(labels, [[1], [0, 2], [1], []])
    assert bf[0] == pytest.approx(0.0)
    assert bf[1] == pytest.approx(0.5)
    assert bf[2] == pytest.approx(1.0)
    assert np.isnan(bf[3])

    feats = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 4.0], [0.0, 6.0]])
    dists = distance_to_class_mean(feats, labels)
    assert np.isfinite(dists).all()
    assert dists[0] == pytest.approx(dists[1])
    assert dists[2] == pytest.approx(dists[3])
    assert (dists > 0.3).all()
    assert dists[0] == pytest.approx(2.0 / np.sqrt(3.0))

    x = np.arange(12, dtype=float)
    y = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
    sp = spearman_with_permutation(x, y, seed=0)
    assert sp["rho"] > 0.7
    assert sp["permutation_p"] < 0.05

    rc = route_cohesion(
        colors=np.ones((8, 1), dtype=np.int8),
        color_names=[("route", "R1")],
        clusters=np.array([0, 0, 0, 0, 0, 0, 1, 1]),
        coordinates=np.column_stack([np.arange(8, dtype=float), np.zeros(8)]),
        min_stops=8,
    )
    assert len(rc) == 1
    assert rc.iloc[0]["cohesion"] == pytest.approx(0.75)
