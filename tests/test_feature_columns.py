"""Mandatory: column-name splitting of k-mer/coverage features and explicit contig lengths (#1064)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from paragvae import completion
from paragvae.graphs import StudyGraph, load_metametro_bench, split_feature_columns
from paragvae.study import Arm, _topology, arm_is_redundant, kmer_feature_matrix, knn_adjacency

pytestmark = pytest.mark.mandatory


def test_split_feature_columns_by_name_and_order() -> None:
    """Columns are selected strictly by name, independent of positional order."""
    rng = np.random.default_rng(7)
    raw = rng.random((6, 5)).astype(np.float32)
    names = ["coverage", "kmer:k4:AAAA", "gc", "kmer:k4:AAAC", "depth:sample1"]
    kmer, cov = split_feature_columns(raw, names)
    assert kmer is not None and cov is not None
    assert np.array_equal(kmer, raw[:, [1, 3]])
    assert np.array_equal(cov, raw[:, [0, 4]])

    none_kmer, none_cov = split_feature_columns(raw, None)
    assert none_kmer is None and none_cov is None

    with pytest.raises(ValueError, match="node_feature_names length"):
        split_feature_columns(raw, ["coverage", "kmer:k4:AAAA"])


def test_bench_separates_kmer_coverage_and_knn_kmer_excludes_coverage(tmp_path: Path) -> None:
    """On a built MetaMetro bench, k-mers and coverage split by name and knn_kmer uses k-mers only."""
    from metametro.bench import build, load_bench_cdbg

    outdir = tmp_path / "b3"
    build("bubble_strain_3_n50", outdir=outdir)
    graph = load_metametro_bench(outdir)

    assert graph.kmer_features is not None
    assert graph.coverage_features is not None
    assert graph.contig_lengths is not None
    assert graph.kmer_features.shape == (205, 136)
    assert graph.coverage_features.shape == (205, 1)
    assert graph.raw_features.shape == (205, 137)

    cdbg = load_bench_cdbg(outdir)
    expected_lengths = {u.unitig_id: len(u.sequence) for u in cdbg.unitigs}
    assert np.array_equal(
        graph.contig_lengths,
        np.asarray([expected_lengths[sid] for sid in graph.sequence_ids], dtype=np.float64),
    )

    arm = Arm("graph_type", "knn_kmer", graph="knn_kmer")
    assert not arm_is_redundant(graph, arm)
    assert np.array_equal(kmer_feature_matrix(graph), graph.kmer_features)

    kmer_indptr, kmer_indices = _topology(graph, arm)
    expected_kmer = knn_adjacency(graph.kmer_features, k=5)
    assert np.array_equal(kmer_indptr, expected_kmer.indptr.astype(np.int64))
    assert np.array_equal(kmer_indices, expected_kmer.indices.astype(np.int64))

    full_adj = knn_adjacency(graph.raw_features, k=5)
    assert not (
        np.array_equal(kmer_indptr, full_adj.indptr.astype(np.int64))
        and np.array_equal(kmer_indices, full_adj.indices.astype(np.int64))
    )


def test_completion_uses_explicit_contig_lengths_not_first_feature_column(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """completion.load_completion never reads raw_features[:, 0] as contig length."""
    from metametro.formats.cdbg.io import dump_cdbg
    from metametro.formats.cdbg.model import Cdbg, NodeMap, Unitig

    cdbg_path = tmp_path / "cdbg"
    unitigs = [
        Unitig(unitig_id="u0", sequence="ACGT" * 25, members=["c0"], color_ids=[]),   # length 100
        Unitig(unitig_id="u1", sequence="TGCA" * 60, members=["c1"], color_ids=[]),   # length 240
    ]
    mapping = [
        NodeMap(cfa_node_id="c0", unitig_id="u0", ordinal=0, length=100, color_ids=[]),
        NodeMap(cfa_node_id="c1", unitig_id="u1", ordinal=0, length=240, color_ids=[]),
    ]
    dump_cdbg(
        Cdbg(
            metadata={"graph_id": "tiny", "schema_version": "1.0", "graph_type": "assembly"},
            k=None,
            unitigs=unitigs,
            links=[],
            mapping=mapping,
            colors=[],
        ),
        cdbg_path,
    )

    reprofile = tmp_path / "work" / "reprofile"
    reprofile.mkdir(parents=True)
    (reprofile / "kraken_calls.tsv").write_text("", encoding="utf-8")
    (reprofile / "kraken_counts.tsv").write_text("", encoding="utf-8")

    # Column 0 is a k-mer frequency (0.004, 0.008), NOT contig length.
    kmer_first = np.array([[0.004, 12.0], [0.008, 34.0]], dtype=np.float32)
    fake_graph = StudyGraph(
        name="heldout_genera",
        cgt=None,
        different_pairs=np.zeros((0, 2), dtype=np.int64),
        vae_features=kmer_first,
        raw_features=kmer_first.copy(),
        labels=np.array([0, 1], dtype=np.int64),
        sequence_ids=["u0", "u1"],
        contig_lengths=np.array([100.0, 240.0], dtype=np.float64),
    )

    captured: dict[str, np.ndarray] = {}

    def _capture_targets(calls: Path, counts: Path, members: list[list[str]], lengths: np.ndarray) -> str:
        captured["lengths"] = np.asarray(lengths, dtype=np.float64)
        return "ok"

    monkeypatch.setattr(completion, "_assembly_report", lambda name, path: tmp_path / "report.jsonl")
    monkeypatch.setattr(completion, "load_heldout_graph", lambda path, report: fake_graph)
    monkeypatch.setattr(completion, "cdbg_dir", lambda path: cdbg_path)
    monkeypatch.setattr(completion, "load_kraken_targets", _capture_targets)

    _graph, targets = completion.load_completion("heldout_genera", tmp_path)
    assert targets == "ok"
    assert np.array_equal(captured["lengths"], np.array([100.0, 240.0], dtype=np.float64))

    # Also verify fallback to CDBG unitig lengths when contig_lengths is None.
    fake_graph.contig_lengths = None
    _graph, targets = completion.load_completion("heldout_genera", tmp_path)
    assert targets == "ok"
    assert np.array_equal(captured["lengths"], np.array([100.0, 240.0], dtype=np.float64))
