"""Leakage-free node and edge features for a GNN (#1294, gnn-plan T1).

The builder reads a MetaMetro bench directory and uses only the graph and
annotator evidence: canonical k-mer frequencies, node coverage when present,
contig length, graph topology, and colour namespaces that are not declared
gold (including Kraken2 hitlist weights when present). It does not open
``ground_truth/``, simulated read taxids, minimap2 truth alignments, or gold
profiles.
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
    node_colours, node_colour_names = _node_colour_matrix(cdbg, cgt, node_ids, colour_ns)
    if node_colours.shape[1]:
        node_matrix = np.concatenate([node_matrix, node_colours], axis=1)
        node_names.extend(node_colour_names)

    _assert_names_clean(node_names)

    index = {node_id: i for i, node_id in enumerate(node_ids)}
    sources: list[int] = []
    targets: list[int] = []
    edge_rows: list[list[float]] = []
    edge_weight_rows: list[list[float]] = []
    edge_colour_names = [f"edge_colour:{ns}:{value}" for ns, value, _cid in colour_ns]
    colour_lookup = {cid: j for j, (_ns, _value, cid) in enumerate(colour_ns)}
    edge_weights_by_id = _edge_weight_lookup(getattr(cdbg, "color_weights", None))

    for link in cdbg.links or []:
        if link.source not in index or link.target not in index:
            continue
        sources.append(index[link.source])
        targets.append(index[link.target])
        row = [0.0] * len(colour_lookup)
        wrow = [0.0] * len(colour_lookup)
        link_w = edge_weights_by_id.get(str(link.link_id), {})
        for cid in link.color_ids or []:
            pos = colour_lookup.get(str(cid))
            if pos is not None:
                row[pos] = 1.0
                if str(cid) in link_w:
                    wrow[pos] = link_w[str(cid)]
        overlap = 0.0 if link.overlap in (None, "") else float(link.overlap)
        edge_rows.append(row + [overlap])
        edge_weight_rows.append(wrow)

    edge_index = np.array([sources, targets], dtype=np.int64) if sources else np.zeros((2, 0), dtype=np.int64)
    edge_names = edge_colour_names + ["overlap"]
    if edge_rows:
        edge_matrix = np.asarray(edge_rows, dtype=np.float32)
        edge_weight_matrix = np.asarray(edge_weight_rows, dtype=np.float32)
        if edge_weight_matrix.shape[1] and np.any(edge_weight_matrix):
            edge_matrix = np.concatenate([edge_matrix, edge_weight_matrix], axis=1)
            edge_names.extend(f"edge_colour_weight:{ns}:{value}" for ns, value, _cid in colour_ns)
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


def _edge_weight_lookup(weights: list | None) -> dict[str, dict[str, float]]:
    if not weights:
        return {}
    by_edge: dict[str, dict[str, float]] = {}
    for row in weights:
        if str(row.get("target_type", "")).strip() != "edge":
            continue
        target = str(row.get("target_id", "")).strip()
        cid = str(row.get("color_id", "")).strip()
        if target and cid:
            by_edge.setdefault(target, {})[cid] = float(row.get("weight") or 0.0)
    return by_edge


def _node_colour_matrix(
    cdbg: object,
    cgt: object,
    node_ids: tuple[str, ...],
    colour_ns: list[tuple[str, str, str]],
) -> tuple[np.ndarray, list[str]]:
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

    weight_matrix = _node_colour_weights(cdbg, cgt, node_ids, colour_ns)
    if weight_matrix is not None and np.any(weight_matrix):
        weight_names = [f"node_colour_weight:{ns}:{value}" for ns, value, _cid in colour_ns]
        matrix = np.concatenate([matrix, weight_matrix], axis=1)
        names = names + weight_names
    return matrix, names


def _node_colour_weights(
    cdbg: object,
    cgt: object,
    node_ids: tuple[str, ...],
    colour_ns: list[tuple[str, str, str]],
) -> np.ndarray | None:
    if not colour_ns:
        return None
    cgt_weights = getattr(cgt, "node_color_weights", None)
    if cgt_weights is not None:
        arr = np.asarray(cgt_weights, dtype=np.float32)
        cgt_cols = {str(cid): j for j, cid in enumerate(getattr(cgt, "color_ids", None) or [])}
        weight_matrix = np.zeros((len(node_ids), len(colour_ns)), dtype=np.float32)
        for out_j, (_ns, _value, cid) in enumerate(colour_ns):
            src_j = cgt_cols.get(cid)
            if src_j is not None and src_j < arr.shape[1]:
                weight_matrix[:, out_j] = arr[:, src_j]
        return weight_matrix

    weights = getattr(cdbg, "color_weights", None)
    if not weights:
        return None
    lookup = {cid: j for j, (_ns, _value, cid) in enumerate(colour_ns)}
    by_target: dict[str, dict[str, float]] = {}
    for row in weights:
        if str(row.get("target_type", "node")).strip() not in ("node", "unitig", ""):
            continue
        target = str(row.get("target_id", "")).strip()
        cid = str(row.get("color_id", "")).strip()
        if target and cid in lookup:
            by_target.setdefault(target, {})[cid] = float(row.get("weight") or 0.0)
    if not by_target:
        return None

    members_by_row: list[list[str]] = []
    for row in getattr(cgt, "mapping", None) or []:
        members = [str(m) for m in (row.get("cfa_node_ids") or [])]
        source_id = str(row.get("source_id", ""))
        members_by_row.append(members or [source_id])
    weight_matrix = np.zeros((len(node_ids), len(colour_ns)), dtype=np.float32)
    for i, node_id in enumerate(node_ids):
        members = members_by_row[i] if i < len(members_by_row) else [node_id]
        for cid, pos in lookup.items():
            vals = [by_target[m][cid] for m in members if m in by_target and cid in by_target[m]]
            if not vals and node_id in by_target and cid in by_target[node_id]:
                vals = [by_target[node_id][cid]]
            if vals:
                weight_matrix[i, pos] = float(sum(vals) / len(vals))
    return weight_matrix
