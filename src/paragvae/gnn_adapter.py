"""Optional ParaGVAE GNN adapter for MetaMalevich evidence graphs (#1296, gnn-plan T3).

Maps MetaMalevich-style node evidence distributions and graph edges to ParaGVAE's
NumPy/SciPy ``gcn``, ``sage`` (GraphSAGE), and ``gat`` encoders without adding
external deep-learning dependencies or mutating the caller's inputs.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from pathlib import Path
from typing import Any

import numpy as np

from paragvae.gnn_features import build_gnn_features
from paragvae.models.arch import train_architecture

GNN_ARCHITECTURES = ("gcn", "sage", "gat")
_ARCHITECTURE_ALIASES = {
    "gcn": "gcn",
    "sage": "sage",
    "graphsage": "sage",
    "gat": "gat",
}


def normalize_architecture(architecture: str) -> str:
    """Validate and canonicalize a GNN encoder name (``gcn``, ``sage``, ``gat``)."""
    if not isinstance(architecture, str):
        raise ValueError(f"architecture must be a string, got {type(architecture).__name__}")
    key = architecture.strip().lower()
    canonical = _ARCHITECTURE_ALIASES.get(key)
    if canonical is None:
        supported = ", ".join(GNN_ARCHITECTURES)
        raise ValueError(f"unknown GNN architecture {architecture!r}; expected one of: {supported} (or 'graphsage')")
    return canonical


def resolve_evidence_graph(
    distributions: Mapping[str, Mapping[int, float]],
    edges: Sequence[Mapping[str, Any]],
    *,
    architecture: str = "gcn",
    node_features: Mapping[str, Sequence[float]] | None = None,
    n_layers: int = 2,
    latent: int = 16,
    hidden: int = 32,
    max_epochs: int = 30,
    patience: int = 5,
    lr: float = 0.05,
    seed: int = 0,
    temperature: float = 1.0,
    evidence_weight: float = 0.5,
) -> dict[str, dict[int, float]]:
    """Run a ParaGVAE GNN encoder on an evidence graph and return normalized posteriors.

    Parameters
    ----------
    distributions:
        Per-node taxon evidence ``{node_id: {taxon_id: weight, ...}}``. Never mutated.
    edges:
        Graph edges in MetaMalevich format: dicts with ``"source"``, ``"target"``,
        and optional positive ``"weight"`` (defaults to ``1.0``). Never mutated.
        Note: ``gcn`` and ``sage`` use edge weights via normalized adjacency;
        ``gat`` in ``paragvae.models.arch`` computes attention over unweighted
        graph topology (zero-weight edges are still excluded).
    architecture:
        One of ``"gcn"``, ``"sage"`` (or ``"graphsage"``), or ``"gat"``.
    node_features:
        Optional per-node feature vectors ``{node_id: sequence_of_floats}`` concatenated
        with the normalized node evidence features before encoding.
    temperature:
        Positive softmax temperature over cosine similarity to taxon prototypes.
    evidence_weight:
        Blend weight in ``[0, 1]`` for a node's own normalized evidence when present.
        Unlabelled nodes (empty input evidence) receive the pure GNN posterior.
    """
    arch = normalize_architecture(architecture)
    _validate_hyperparameters(
        n_layers=n_layers,
        latent=latent,
        hidden=hidden,
        max_epochs=max_epochs,
        patience=patience,
        lr=lr,
        temperature=temperature,
        evidence_weight=evidence_weight,
    )
    if not distributions:
        return {}

    for node_id in distributions:
        if not isinstance(node_id, str):
            raise TypeError(f"distribution node id must be str, got {type(node_id).__name__}")
    node_ids = sorted(distributions)
    node_index = {node_id: idx for idx, node_id in enumerate(node_ids)}
    cleaned = {node_id: _normalize_distribution(distributions[node_id]) for node_id in node_ids}
    taxa = sorted({taxon_id for dist in cleaned.values() for taxon_id in dist})
    if not taxa:
        return {node_id: {} for node_id in node_ids}

    taxon_index = {taxon_id: col for col, taxon_id in enumerate(taxa)}
    evidence = np.zeros((len(node_ids), len(taxa)), dtype=np.float32)
    has_evidence = np.zeros(len(node_ids), dtype=bool)
    for row_idx, node_id in enumerate(node_ids):
        dist = cleaned[node_id]
        if not dist:
            continue
        has_evidence[row_idx] = True
        for taxon_id, weight in dist.items():
            evidence[row_idx, taxon_index[taxon_id]] = weight

    features = _assemble_features(node_ids, evidence, node_features)
    indptr, indices, edge_weight = _edges_to_csr(edges, node_index)

    result = train_architecture(
        features=features,
        indptr=indptr,
        indices=indices,
        architecture=arch,
        n_layers=n_layers,
        loss="standard",
        edge_weight=edge_weight,
        max_epochs=max_epochs,
        patience=patience,
        latent=latent,
        hidden=hidden,
        seed=seed,
        lr=lr,
    )

    gnn_probs = _embeddings_to_posteriors(result.embedding, evidence, temperature=temperature)
    resolved: dict[str, dict[int, float]] = {}
    for row_idx, node_id in enumerate(node_ids):
        if has_evidence[row_idx]:
            posterior = (1.0 - evidence_weight) * gnn_probs[row_idx] + evidence_weight * evidence[row_idx].astype(np.float64)
        else:
            posterior = gnn_probs[row_idx]
        total = float(posterior.sum())
        if not math.isfinite(total) or total <= 0.0:
            posterior = np.full(len(taxa), 1.0 / len(taxa), dtype=np.float64)
        else:
            posterior = posterior / total
        resolved[node_id] = {taxon_id: float(posterior[col]) for col, taxon_id in enumerate(taxa)}
    return resolved


def resolve_from_bench(
    bench_dir: str | Path,
    distributions: Mapping[str, Mapping[int, float]],
    *,
    architecture: str = "gcn",
    n_layers: int = 2,
    latent: int = 16,
    hidden: int = 32,
    max_epochs: int = 30,
    patience: int = 5,
    lr: float = 0.05,
    seed: int = 0,
    temperature: float = 1.0,
    evidence_weight: float = 0.5,
) -> dict[str, dict[int, float]]:
    """Build leakage-free bench features via T1 (``gnn_features``) and resolve with a GNN.

    Reads only the bench graph and annotator features via ``build_gnn_features``;
    truth files under ``ground_truth/`` or ``reads/`` are never opened.
    """
    gnn = build_gnn_features(bench_dir)
    node_features = {
        node_id: gnn.node_features[idx]
        for idx, node_id in enumerate(gnn.node_ids)
    }
    overlap_col = gnn.edge_feature_names.index("overlap") if "overlap" in gnn.edge_feature_names else None
    edges: list[dict[str, Any]] = []
    for edge_idx in range(gnn.edge_index.shape[1]):
        src = gnn.node_ids[int(gnn.edge_index[0, edge_idx])]
        dst = gnn.node_ids[int(gnn.edge_index[1, edge_idx])]
        weight = 1.0
        if overlap_col is not None and gnn.edge_features.shape[0] > edge_idx:
            raw_overlap = float(gnn.edge_features[edge_idx, overlap_col])
            if math.isfinite(raw_overlap) and raw_overlap > 0.0:
                weight = raw_overlap
        edges.append({"source": src, "target": dst, "weight": weight})

    merged_distributions: dict[str, Mapping[int, float]] = {
        node_id: distributions.get(node_id, {})
        for node_id in gnn.node_ids
    }
    for node_id, dist in distributions.items():
        if node_id not in merged_distributions:
            merged_distributions[node_id] = dist

    return resolve_evidence_graph(
        merged_distributions,
        edges,
        architecture=architecture,
        node_features=node_features,
        n_layers=n_layers,
        latent=latent,
        hidden=hidden,
        max_epochs=max_epochs,
        patience=patience,
        lr=lr,
        seed=seed,
        temperature=temperature,
        evidence_weight=evidence_weight,
    )


def _validate_hyperparameters(
    *,
    n_layers: int,
    latent: int,
    hidden: int,
    max_epochs: int,
    patience: int,
    lr: float,
    temperature: float,
    evidence_weight: float,
) -> None:
    if n_layers < 1:
        raise ValueError("n_layers must be at least 1")
    if latent < 1:
        raise ValueError("latent must be at least 1")
    if hidden < 1:
        raise ValueError("hidden must be at least 1")
    if max_epochs < 1:
        raise ValueError("max_epochs must be at least 1")
    if patience < 1:
        raise ValueError("patience must be at least 1")
    if not math.isfinite(lr) or lr <= 0.0:
        raise ValueError("lr must be a finite positive number")
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError("temperature must be a finite positive number")
    if not math.isfinite(evidence_weight) or evidence_weight < 0.0 or evidence_weight > 1.0:
        raise ValueError("evidence_weight must be in [0, 1]")


def _normalize_distribution(weights: Mapping[int, float]) -> dict[int, float]:
    positive: dict[int, float] = {}
    for taxon_id, raw_value in weights.items():
        value = float(raw_value)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"distribution weight for taxon {taxon_id!r} must be finite and non-negative")
        if value > 0.0:
            positive[int(taxon_id)] = value
    total = sum(positive.values())
    if total <= 0.0:
        return {}
    return {taxon_id: value / total for taxon_id, value in positive.items()}


def _assemble_features(
    node_ids: Sequence[str],
    evidence: np.ndarray,
    node_features: Mapping[str, Sequence[float]] | None,
) -> np.ndarray:
    if node_features is None or not node_features:
        return evidence.astype(np.float32, copy=True)

    width: int | None = None
    vectors: dict[str, np.ndarray] = {}
    for node_id in node_ids:
        if node_id not in node_features:
            continue
        vec = np.asarray(node_features[node_id], dtype=np.float32).reshape(-1)
        if not np.all(np.isfinite(vec)):
            raise ValueError(f"node_features[{node_id!r}] contains non-finite values")
        if width is None:
            width = int(vec.shape[0])
        elif vec.shape[0] != width:
            raise ValueError(
                f"node_features[{node_id!r}] has length {vec.shape[0]}, expected {width}"
            )
        vectors[node_id] = vec

    if width is None or width == 0:
        return evidence.astype(np.float32, copy=True)

    extra = np.zeros((len(node_ids), width), dtype=np.float32)
    for row_idx, node_id in enumerate(node_ids):
        vec = vectors.get(node_id)
        if vec is not None:
            extra[row_idx] = vec
    return np.concatenate([extra, evidence], axis=1).astype(np.float32, copy=False)


def _edges_to_csr(
    edges: Sequence[Mapping[str, Any]],
    node_index: Mapping[str, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(node_index)
    rows: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for edge in edges:
        src_id = str(edge["source"])
        dst_id = str(edge["target"])
        if src_id not in node_index or dst_id not in node_index:
            continue
        u = node_index[src_id]
        v = node_index[dst_id]
        if u == v:
            continue
        weight = float(edge.get("weight", 1.0))
        if not math.isfinite(weight) or weight < 0.0:
            raise ValueError(f"edge weight for ({src_id!r}, {dst_id!r}) must be finite and non-negative")
        if weight == 0.0:
            continue
        rows[u].append((v, weight))

    indptr = np.zeros(n + 1, dtype=np.int64)
    col_list: list[int] = []
    weight_list: list[float] = []
    for u, entries in enumerate(rows):
        entries.sort(key=lambda item: item[0])
        for v, w in entries:
            col_list.append(v)
            weight_list.append(w)
        indptr[u + 1] = len(col_list)

    indices = np.array(col_list, dtype=np.int64)
    edge_weight = np.array(weight_list, dtype=np.float32)
    return indptr, indices, edge_weight


def _embeddings_to_posteriors(
    embedding: np.ndarray,
    evidence: np.ndarray,
    *,
    temperature: float,
) -> np.ndarray:
    emb = np.asarray(embedding, dtype=np.float64)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb_unit = np.divide(emb, np.maximum(norms, 1e-12))

    ev = np.asarray(evidence, dtype=np.float64)
    taxon_mass = np.maximum(ev.sum(axis=0, keepdims=True).T, 1e-12)
    prototypes = (ev.T @ emb_unit) / taxon_mass
    proto_norms = np.linalg.norm(prototypes, axis=1, keepdims=True)
    proto_unit = np.divide(prototypes, np.maximum(proto_norms, 1e-12))

    logits = (emb_unit @ proto_unit.T) / float(temperature)
    logits = logits - np.max(logits, axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    row_sums = np.maximum(exp_logits.sum(axis=1, keepdims=True), 1e-12)
    return exp_logits / row_sums
