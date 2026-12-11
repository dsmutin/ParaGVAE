"""One real ParaGVAE run: a MetaMetro bench or a CGT, one arm, one clustering.

``run_pipeline`` is what the ``paragvae`` command runs. It loads the graph,
trains one encoder arm on the CGT features and topology, clusters the
embedding, and scores the clusters against the bench gold when the input
is a MetaMetro bench with ``ground_truth/taxon_nodes.tsv``. The module keeps
its historical name; the result keeps the ``status``, ``ok``, ``input_path`` keys.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

ARMS = ("gcn", "sage", "gat", "transformer")
CLUSTERINGS = ("kmeans", "hdbscan", "vamb")
CGT_FILES = ("metadata.yaml", "indptr.npy", "indices.npy")


@dataclass
class _Input:
    kind: str
    path: Path
    cgt: object
    features: np.ndarray
    labels: np.ndarray | None
    node_ids: list[str]


def run_pipeline(
    input_path: str | Path | None = None,
    *,
    arm: str = "gcn",
    clustering: str = "kmeans",
    n_clusters: int | None = None,
    seed: int = 0,
    n_layers: int = 2,
    max_epochs: int = 60,
    patience: int = 8,
    lr: float = 0.05,
) -> dict:
    """Train one arm on ``input_path`` and return a JSON-serialisable result.

    ``input_path`` is a built MetaMetro bench directory (``manifest.yaml`` with
    ``status: built``) or a CGT directory (``metadata.yaml``, ``indptr.npy``,
    ``indices.npy``; its ``metadata.yaml`` file is accepted too). ``None``
    raises ``ValueError``; a path that does not exist raises
    ``FileNotFoundError``. ``kmeans`` uses ``n_clusters``, or the number of gold
    classes of a bench; it is rejected for the other clusterings. ``metrics`` is ``None`` when there is no gold.
    """
    if input_path is None:
        raise ValueError(
            "run_pipeline needs input_path: a built MetaMetro bench directory or a CGT directory"
        )
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; choose one of {', '.join(ARMS)}")
    if clustering not in CLUSTERINGS:
        raise ValueError(f"unknown clustering {clustering!r}; choose one of {', '.join(CLUSTERINGS)}")
    if n_clusters is not None and int(n_clusters) < 2:
        raise ValueError("n_clusters must be at least 2")
    if n_clusters is not None and clustering != "kmeans":
        raise ValueError(f"n_clusters only applies to kmeans, not to {clustering}")
    _check_training(max_epochs, patience, lr)
    loaded = _load_input(Path(input_path))

    from paragvae import __version__
    from paragvae.arch import train_architecture
    from paragvae.metametro_path import training_arrays
    from paragvae.provenance_checks import assert_training_inputs_hide_labels

    _tensor_features, indptr, indices, edge_weight = training_arrays(loaded.cgt)
    features = loaded.features
    if features.shape[0] != _tensor_features.shape[0]:
        raise ValueError(f"{loaded.path}: features do not match the CGT node count")
    groups = _groups(loaded.labels, clustering, n_clusters)
    if loaded.labels is not None:
        assert_training_inputs_hide_labels(loaded.labels, features, edge_weight=edge_weight)
    trained = train_architecture(
        features=features,
        indptr=indptr,
        indices=indices,
        architecture=arm,
        n_layers=int(n_layers),
        loss="standard",
        edge_weight=edge_weight,
        max_epochs=int(max_epochs),
        patience=int(patience),
        seed=int(seed),
        lr=float(lr),
    )
    embedding = np.asarray(trained.embedding)
    predicted = _cluster(embedding, clustering, groups, int(seed))
    sizes = np.bincount(predicted) if predicted.size else np.zeros(0, dtype=np.int64)
    return {
        "status": "ok",
        "ok": True,
        "input_path": str(loaded.path),
        "input_kind": loaded.kind,
        "paragvae_version": __version__,
        "arm": arm,
        "n_layers": int(n_layers),
        "loss": "standard",
        "clustering": clustering,
        "seed": int(seed),
        "n_nodes": int(features.shape[0]),
        "n_edges": int(indptr[-1]) if len(indptr) else 0,
        "n_features": int(features.shape[1]),
        "embedding_dim": int(embedding.shape[1]),
        "epochs": int(trained.epochs_ran),
        "stopped_early": bool(trained.stopped_early),
        "n_clusters": int((sizes > 0).sum()),
        "cluster_sizes": sorted((int(size) for size in sizes if size > 0), reverse=True),
        "node_ids": loaded.node_ids,
        "clusters": [int(label) for label in predicted],
        "metrics": _metrics(loaded.labels, embedding, predicted, clustering, int(seed)),
    }


def _check_training(max_epochs: object, patience: object, lr: object) -> None:
    import math

    for name, value in (("max_epochs", max_epochs), ("patience", patience)):
        try:
            number = int(value)  # type: ignore[call-overload]
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be an integer of at least 1, not {value!r}") from None
        if number != value or number < 1:
            raise ValueError(f"{name} must be an integer of at least 1, not {value!r}")
    try:
        rate = float(lr)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise ValueError(f"lr must be a finite number greater than 0, not {lr!r}") from None
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError(f"lr must be a finite number greater than 0, not {lr!r}")


def _check_yaml(path: Path) -> None:
    """Raise ValueError when a YAML file cannot be read as a mapping."""
    import yaml

    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"{path} is not valid YAML: {' '.join(str(exc).split())}") from exc
    except UnicodeDecodeError as exc:
        raise ValueError(f"{path} is not valid YAML: {exc}") from exc
    if data is not None and not isinstance(data, dict):
        raise ValueError(f"{path}: YAML root must be a mapping, not {type(data).__name__}")


def _load_input(path: Path) -> _Input:
    if not path.exists():
        raise FileNotFoundError(f"input path does not exist: {path}")
    if path.is_file():
        if path.name == "metadata.yaml" and _is_cgt_dir(path.parent):
            path = path.parent
        else:
            raise ValueError(
                f"{path} is a file; pass a MetaMetro bench directory or a CGT directory "
                "(or the CGT's metadata.yaml)"
            )
    path = path.resolve()
    if (path / "manifest.yaml").is_file():
        _check_yaml(path / "manifest.yaml")
        return _load_bench(path)
    if _is_cgt_dir(path):
        _check_yaml(path / "metadata.yaml")
        return _load_cgt(path)
    raise ValueError(
        f"{path} is neither a MetaMetro bench (no manifest.yaml) nor a CGT directory "
        f"(needs {', '.join(CGT_FILES)})"
    )


def _is_cgt_dir(path: Path) -> bool:
    return all((path / name).is_file() for name in CGT_FILES)


def _load_bench(path: Path) -> _Input:
    from paragvae.metametro_path import ensure_metametro

    ensure_metametro()
    from metametro.tables import read_yaml

    manifest = read_yaml(path / "manifest.yaml")
    status = str((manifest or {}).get("status", "")) if isinstance(manifest, dict) else ""
    if status != "built":
        raise ValueError(
            f"{path} has manifest status {status or 'unknown'!r}; only a built bench has a graph to train on"
        )
    if (path / "ground_truth" / "taxon_nodes.tsv").is_file():
        from paragvae.graphs import load_metametro_bench

        graph = load_metametro_bench(path)
        return _Input(
            kind="metametro_bench",
            path=path,
            cgt=graph.cgt,
            features=np.asarray(graph.raw_features, dtype=np.float32),
            labels=np.asarray(graph.labels, dtype=np.int64),
            node_ids=list(graph.sequence_ids),
        )
    from metametro.bench import load_bench_cgt

    cgt = load_bench_cgt(path)
    return _Input(
        kind="metametro_bench",
        path=path,
        cgt=cgt,
        features=np.asarray(cgt.node_features, dtype=np.float32),
        labels=None,
        node_ids=_node_ids(cgt),
    )


def _load_cgt(path: Path) -> _Input:
    from paragvae.metametro_path import ensure_metametro

    ensure_metametro()
    from metametro.formats.cgt.io import load_cgt

    cgt = load_cgt(path)
    return _Input(
        kind="cgt",
        path=path,
        cgt=cgt,
        features=np.asarray(cgt.node_features, dtype=np.float32),
        labels=None,
        node_ids=_node_ids(cgt),
    )


def _node_ids(cgt: object) -> list[str]:
    count = int(np.asarray(cgt.indptr).shape[0]) - 1
    mapping = list(getattr(cgt, "mapping", None) or [])
    if len(mapping) == count and all(isinstance(row, dict) and "source_id" in row for row in mapping):
        return [str(row["source_id"]) for row in mapping]
    return [str(index) for index in range(count)]


def _groups(labels: np.ndarray | None, clustering: str, n_clusters: int | None) -> int | None:
    if n_clusters is not None:
        return int(n_clusters)
    if clustering != "kmeans":
        return None
    if labels is not None:
        classes = np.unique(labels[labels >= 0])
        if classes.size >= 2:
            return int(classes.size)
    raise ValueError(
        "kmeans needs n_clusters when the input has no gold with at least two classes; "
        "pass n_clusters (--n-clusters) or use clustering hdbscan or vamb"
    )


def _cluster(embedding: np.ndarray, clustering: str, groups: int | None, seed: int) -> np.ndarray:
    from paragvae.cluster_methods import cluster_hdbscan, cluster_kmeans, cluster_vamb

    if clustering == "kmeans":
        assert groups is not None
        return np.asarray(cluster_kmeans(embedding, groups, seed), dtype=np.int64)
    if clustering == "vamb":
        return np.asarray(cluster_vamb(embedding), dtype=np.int64)
    return np.asarray(cluster_hdbscan(embedding), dtype=np.int64)


def _metrics(labels: np.ndarray | None, embedding: np.ndarray, predicted: np.ndarray, clustering: str, seed: int) -> dict | None:
    if labels is None:
        return None
    from paragvae.score import evaluate

    scores = evaluate(embedding, labels, clustering, seed, predicted=predicted)
    usable = labels >= 0
    return {
        "f1": float(scores["f1"]),
        "ari": float(scores["ari"]),
        "n_labelled": int(usable.sum()),
        "n_classes": int(np.unique(labels[usable]).size),
        "score": "contig F1 and ARI from paragvae.score.evaluate, as in the registry",
    }
