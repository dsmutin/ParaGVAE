"""Mandatory: contig F1 does not depend on cluster id order."""

from __future__ import annotations

import numpy as np
import pytest

from paragvae.score import contig_f1, evaluate

pytestmark = pytest.mark.mandatory


def test_contig_f1_is_invariant_to_cluster_ids() -> None:
    """Two clusters that share a majority genome must be matched by overlap, not id order."""
    truth = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1])
    predicted = np.array([0, 0, 1, 1, 1, 1, 2, 2, 2, 2])
    renamed = np.where(predicted == 0, 9, predicted)
    assert contig_f1(truth, predicted) == pytest.approx(0.8)
    assert contig_f1(truth, renamed) == pytest.approx(contig_f1(truth, predicted))


def test_ari_ignores_unlabelled_nodes() -> None:
    """Label -1 is missing data, not a genome."""
    embedding = np.array([[0.0], [0.0], [5.0], [5.0], [9.0]], dtype=np.float64)
    labels = np.array([0, 0, 1, 1, -1])
    scores = evaluate(embedding, labels, "kmeans", seed=0)
    assert scores["ari"] == pytest.approx(1.0)


def test_contig_f1_unlabelled_policy_precision_vs_recall() -> None:
    """Negative labels (-1) stay out of recall denominator but remain in precision denominator."""
    # 4 labelled nodes (2 of genome 0, 2 of genome 1) + 2 unlabelled (-1) nodes
    # Predicted clusters perfectly separate 0, 1, and -1 into clusters 0, 1, 2
    truth = np.array([0, 0, 1, 1, -1, -1])
    pred = np.array([0, 0, 1, 1, 2, 2])
    # matched = 4; precision = 4 / 6 = 2/3; recall = 4 / 4 = 1.0; F1 = 2*(2/3)*1 / (5/3) = 0.8
    assert contig_f1(truth, pred) == pytest.approx(0.8)


def test_contig_f1_majority_unlabelled_cluster_is_unmatched() -> None:
    """A cluster whose majority true label is -1 is left unmatched."""
    # Cluster 0 has two -1 nodes and one genome-0 node -> majority is -1 -> unmatched
    # Cluster 1 has two genome-1 nodes -> matched (hit=2)
    truth = np.array([-1, -1, 0, 1, 1])
    pred = np.array([0, 0, 0, 1, 1])
    # matched = 2; precision = 2 / 5 = 0.4; recall = 2 / 3; F1 = 2*0.4*(2/3)/(0.4+2/3) = 0.5
    assert contig_f1(truth, pred) == pytest.approx(0.5)


def test_contig_f1_and_evaluate_all_unlabelled() -> None:
    """All -1 labels return 0.0 for both contig_f1 and ARI."""
    truth = np.array([-1, -1, -1, -1])
    pred = np.array([0, 0, 1, 1])
    assert contig_f1(truth, pred) == 0.0
    scores = evaluate(np.zeros((4, 2)), truth, "kmeans", seed=0, predicted=pred)
    assert scores["ari"] == 0.0
    assert scores["f1"] == 0.0
