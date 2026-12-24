"""Leakage-free node and edge features for a GNN (#1294, gnn-plan T1).

The builder reads a MetaMetro bench directory and uses only the graph and
annotator evidence: canonical k-mer frequencies, node coverage when present,
contig length, graph topology, and colour namespaces that are not declared
gold. It does not open ``ground_truth/``, simulated read taxids, minimap2
truth alignments, or gold profiles.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from paragvae.metametro_path import ensure_metametro

FORBIDDEN_FEATURE_TOKENS = (
    "truth",
    "ground_truth",
    "gold",
    "simulation",
    "simulated",
    "minimap",
    "taxon_id",
)


@dataclass(frozen=True)
class GnnFeatures:
    """Node and edge features built without benchmark truth."""

    node_ids: tuple[str, ...]
    node_features: np.ndarray
    node_feature_names: tuple[str, ...]
    edge_index: np.ndarray
    edge_features: np.ndarray
    edge_feature_names: tuple[str, ...]


def build_gnn_features(bench_dir: str | Path) -> GnnFeatures:
    """Build deterministic GNN features from a MetaMetro bench.

    ``bench_dir`` is the bench root. Truth files that happen to sit beside the
    graph are not read, so removing or rewriting them does not change the
    result.
    """
    folder = Path(bench_dir)
    if not (folder / "cdbg").is_dir():
        raise FileNotFoundError(f"{folder}: missing cdbg/; expected a MetaMetro bench directory")
    ensure_metametro()
    from metametro.bench import load_bench_cdbg, load_bench_cgt
    from metametro.bench.select import bench_gold_namespaces

    gold = {str(name) for name in bench_gold_namespaces(folder)}
    cdbg = load_bench_cdbg(folder)
    cgt = load_bench_cgt(folder)

    node_ids = tuple(str(row["source_id"]) for row in cgt.mapping)
    if len(node_ids) != int(cgt.num_nodes):
        raise ValueError(f"{folder}: CGT mapping length does not match the node count")

    raw = np.asarray(cgt.node_features, dtype=np.float32)
    names = [str(name) for name in (cgt.metadata or {}).get("node_feature_names") or []]
    if raw.ndim != 2 or raw.shape[0] != len(node_ids):
        raise ValueError(f"{folder}: node features do not match the node count")
    if names and len(names) != raw.shape[1]:
        raise ValueError(f"{folder}: node feature names do not match the feature columns")
    if not names:
        names = [f"f{i}" for i in range(raw.shape[1])]

    kept_cols = [i for i, name in enumerate(names) if not _forbidden_name(name)]
    node_names = [names[i] for i in kept_cols]
    node_matrix = raw[:, kept_cols] if kept_cols else np.zeros((len(node_ids), 0), dtype=np.float32)

    lengths = {unitig.unitig_id: float(len(unitig.sequence)) for unitig in cdbg.unitigs}
    length_col = np.array([lengths.get(node_id, 0.0) for node_id in node_ids], dtype=np.float32).reshape(-1, 1)
    node_matrix = np.concatenate([node_matrix, length_col], axis=1)
    node_names.append("contig_length")

    colour_ns = _colour_namespaces(cdbg.colors or [], gold)
    node_colours, node_colour_names = _node_colour_matrix(cdbg, node_ids, colour_ns)
    if node_colours.shape[1]:
        node_matrix = np.concatenate([node_matrix, node_colours], axis=1)
        node_names.extend(node_colour_names)

    _assert_names_clean(node_names)

    index = {node_id: i for i, node_id in enumerate(node_ids)}
    sources: list[int] = []
    targets: list[int] = []
    edge_rows: list[list[float]] = []
    edge_colour_names = [f"edge_colour:{ns}:{value}" for ns, value, _cid in colour_ns]
    colour_lookup = {cid: j for j, (_ns, _value, cid) in enumerate(colour_ns)}
    for link in cdbg.links or []:
        if link.source not in index or link.target not in index:
            continue
        sources.append(index[link.source])
        targets.append(index[link.target])
        row = [0.0] * len(colour_lookup)
        for cid in link.color_ids or []:
            pos = colour_lookup.get(str(cid))
            if pos is not None:
                row[pos] = 1.0
        overlap = 0.0 if link.overlap in (None, "") else float(link.overlap)
        edge_rows.append(row + [overlap])

    edge_index = np.array([sources, targets], dtype=np.int64) if sources else np.zeros((2, 0), dtype=np.int64)
    edge_names = edge_colour_names + ["overlap"]
    if edge_rows:
        edge_matrix = np.asarray(edge_rows, dtype=np.float32)
    else:
        edge_matrix = np.zeros((0, len(edge_names)), dtype=np.float32)
    _assert_names_clean(edge_names)

    return GnnFeatures(
        node_ids=node_ids,
        node_features=np.asarray(node_matrix, dtype=np.float32),
        node_feature_names=tuple(node_names),
        edge_index=edge_index,
        edge_features=edge_matrix,
        edge_feature_names=tuple(edge_names),
    )


def _forbidden_name(name: str) -> bool:
    lowered = name.lower().replace("-", "_")
    return any(token in lowered for token in FORBIDDEN_FEATURE_TOKENS)


def _assert_names_clean(names: list[str]) -> None:
    bad = [name for name in names if _forbidden_name(name)]
    if bad:
        raise ValueError(f"feature names include truth inputs: {bad[:8]}")


def _colour_namespaces(colors: list, gold: set[str]) -> list[tuple[str, str, str]]:
    rows: list[tuple[str, str, str]] = []
    for row in colors:
        namespace = str(row.get("namespace", ""))
        if not namespace or namespace in gold or _forbidden_name(namespace):
            continue
        rows.append((namespace, str(row.get("value", "")), str(row.get("color_id"))))
    rows.sort(key=lambda item: (item[0], item[1], item[2]))
    return rows


def _node_colour_matrix(cdbg: object, node_ids: tuple[str, ...], colour_ns: list[tuple[str, str, str]]) -> tuple[np.ndarray, list[str]]:
    names = [f"node_colour:{ns}:{value}" for ns, value, _cid in colour_ns]
    lookup = {cid: j for j, (_ns, _value, cid) in enumerate(colour_ns)}
    by_id = {unitig.unitig_id: unitig for unitig in cdbg.unitigs}
    matrix = np.zeros((len(node_ids), len(names)), dtype=np.float32)
    for i, node_id in enumerate(node_ids):
        unitig = by_id.get(node_id)
        if unitig is None:
            continue
        for cid in unitig.color_ids or []:
            pos = lookup.get(str(cid))
            if pos is not None:
                matrix[i, pos] = 1.0
    weights = getattr(cdbg, "color_weights", None)
    if weights:
        weight_names = [f"node_colour_weight:{ns}:{value}" for ns, value, _cid in colour_ns]
        weight_matrix = np.zeros((len(node_ids), len(names)), dtype=np.float32)
        id_index = {node_id: i for i, node_id in enumerate(node_ids)}
        for row in weights:
            target = str(row.get("target_id", ""))
            if str(row.get("target_type", "node")) not in ("node", "unitig", ""):
                continue
            if target not in id_index:
                continue
            pos = lookup.get(str(row.get("color_id")))
            if pos is None:
                continue
            weight_matrix[id_index[target], pos] = float(row.get("weight") or 0.0)
        if np.any(weight_matrix):
            matrix = np.concatenate([matrix, weight_matrix], axis=1)
            names = names + weight_names
    return matrix, names
