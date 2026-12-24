"""Dynamic MetaMetro colouring selection and ``colourings_used`` metadata (#203).

Schema matches ``metaMalevich``'s ``colourings_used`` block so benchmark outputs
across MetaMetro, metaMalevich, and ParaGVAE identify every colouring variant
unambiguously:

- ``name``: registered MetaMetro colouring name (or explicit local variant).
- ``namespace``: colour-dictionary namespace, or ``None`` for ``as_built``.
- ``variant``: registered colouring name (each variant has its own name).
- ``method``: human-readable description of how the colours are produced.
- ``parameters``: build parameters from ``manifest.yaml`` or defaults.
- ``source``: ``{"tool": "metametro", "version", "commit"}`` or
  ``{"tool": "paragvae", "module": "paragvae.graphs.composition_colors"}``.
- ``status``: ``"applied"`` or ``"skipped"``.
- ``n_colour_ids``: number of distinct ``color_id`` entries in that namespace.
"""

from __future__ import annotations

import copy
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from paragvae.metametro_path import ensure_metametro, metametro_root
from paragvae.run_record import git_head, installed_metametro_version

LOCAL_KMEANS_COLOURINGS = ("composition_kmeans_local", "kmeans_raw")

_METHODS = {
    "as_built": "keep colours already on the graph",
    "read_depth": "read depth per sample",
    "composition_kmeans": "k-means of k-mer composition features",
    "composition_kmeans_local": "local k-means of raw features for non-bench graphs",
    "kmeans_raw": "local k-means of raw features for non-bench graphs",
    "kraken2": "Kraken2 classification",
    "kaiju": "Kaiju classification",
    "decaying": "decaying leak of a neighbour colour layer",
    "read_accession": "read accessions",
    "coverage": "node coverage",
    "entropy": "sequence entropy",
    "edge_average": "edge colour from incident vertex distributions",
    "edge_decaying": "decaying edge colour",
}

_DEFAULT_PARAMETERS: dict[str, dict[str, Any]] = {
    "read_depth": {"min_vertex_depth": 1, "min_edge_kmer_density": 2},
    "composition_kmeans": {"composition_k": 4, "composition_n_clusters": 8, "composition_seed": 0},
    "composition_kmeans_local": {"n_colors": 8, "seed": 0},
    "kmeans_raw": {"n_colors": 8, "seed": 0},
    "decaying": {"decay": 0.5, "decay_iterations": 4, "decay_threshold": 0.5},
    "edge_average": {"edge_colouring_mode": "average", "edge_colouring_threshold": 0.5},
    "edge_decaying": {"decay": 0.5, "decay_iterations": 4, "decay_threshold": 0.5},
}


class _NoAliasSafeDumper(yaml.SafeDumper):
    """Safe YAML dumper that emits human-readable output without anchors/aliases."""

    def ignore_aliases(self, data: Any) -> bool:
        return True


def normalize_colouring_names(colourings: str | Sequence[str] | None) -> tuple[str, ...]:
    """Normalize a colouring name or sequence of names into a deduplicated tuple."""
    if colourings is None:
        return ()
    if isinstance(colourings, str):
        parts = [part.strip() for part in colourings.replace("+", ",").split(",") if part.strip()]
    elif isinstance(colourings, Sequence):
        parts = []
        for item in colourings:
            for part in str(item).replace("+", ",").split(","):
                cleaned = part.strip()
                if cleaned:
                    parts.append(cleaned)
    else:
        raise ValueError(f"colourings must be a string or sequence of strings, got {type(colourings).__name__}")
    return tuple(dict.fromkeys(parts))


def colouring_set_id(colourings: Sequence[str]) -> str:
    """Return an unambiguous identifier for a colouring set (``none`` when empty)."""
    normalized = normalize_colouring_names(colourings)
    if not normalized:
        return "none"
    return "+".join(normalized)


def load_bench_manifest(bench_dir: str | Path | None) -> dict[str, Any] | None:
    """Read MetaMetro's ``manifest.yaml`` from ``bench_dir``, or ``None`` if absent."""
    if bench_dir is None:
        return None
    path = Path(bench_dir) / "manifest.yaml"
    if not path.is_file():
        return None
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else None


def metametro_source(manifest: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return the MetaMetro tool source block from ``manifest.yaml`` or the installed package."""
    if isinstance(manifest, Mapping) and ("metametro_version" in manifest or "metametro_commit" in manifest):
        return {
            "tool": "metametro",
            "version": manifest.get("metametro_version"),
            "commit": manifest.get("metametro_commit"),
        }
    return {
        "tool": "metametro",
        "version": installed_metametro_version(),
        "commit": git_head(metametro_root()),
    }


def manifest_parameters(
    name: str,
    manifest: Mapping[str, Any] | None = None,
    *,
    assume_defaults: bool = True,
) -> dict[str, Any] | None:
    """Return colouring parameters recorded in ``manifest.yaml``, or defaults."""
    if name in LOCAL_KMEANS_COLOURINGS:
        return dict(_DEFAULT_PARAMETERS[name])
    if name == "composition_kmeans":
        params: dict[str, Any] = dict(_DEFAULT_PARAMETERS[name]) if assume_defaults else {}
        if isinstance(manifest, Mapping):
            features = manifest.get("features")
            if isinstance(features, Mapping) and features.get("kmer_k") is not None:
                params["composition_k"] = features["kmer_k"]
            if manifest.get("composition_n_clusters") is not None:
                params["composition_n_clusters"] = manifest["composition_n_clusters"]
            if manifest.get("composition_seed") is not None:
                params["composition_seed"] = manifest["composition_seed"]
        return params if params else None
    if name == "edge_average":
        params = dict(_DEFAULT_PARAMETERS[name]) if assume_defaults else {}
        if isinstance(manifest, Mapping):
            edge = manifest.get("edge_colouring")
            if isinstance(edge, Mapping):
                if edge.get("mode") is not None:
                    params["edge_colouring_mode"] = edge["mode"]
                if edge.get("threshold") is not None:
                    params["edge_colouring_threshold"] = edge["threshold"]
        return params if params else None
    if name in _DEFAULT_PARAMETERS:
        return dict(_DEFAULT_PARAMETERS[name]) if assume_defaults else None
    return {}


def colour_id_counts(colors: Iterable[Mapping[str, Any]] | None) -> dict[str, int]:
    """Count distinct ``color_id`` values per namespace, plus ``""`` for all colour ids."""
    counts: dict[str, set[str]] = {}
    every: set[str] = set()
    for row in colors or []:
        cid = str(row["color_id"])
        ns = str(row.get("namespace", ""))
        counts.setdefault(ns, set()).add(cid)
        every.add(cid)
    result = {namespace: len(ids) for namespace, ids in counts.items()}
    result[""] = len(every)
    return result


def _known_namespaces_and_reverse_map() -> tuple[set[str], dict[str, str]]:
    """Return all known namespaces (static + dynamically registered) and namespace -> registered name."""
    ensure_metametro()
    from metametro.bench.colourings import NAMESPACES, colouring_namespace, registered_names

    known: set[str] = {ns for ns in NAMESPACES.values() if ns}
    reverse: dict[str, str] = {}
    for reg_name in registered_names():
        ns = colouring_namespace(reg_name)
        if ns:
            known.add(ns)
            reverse.setdefault(ns, reg_name)
    return known, reverse


def _lookup_namespace(name: str, *, colors: Iterable[Mapping[str, Any]] | None = None) -> str | None:
    ensure_metametro()
    from metametro.bench.colourings import colouring_namespace

    if name == "as_built":
        return None
    if name in LOCAL_KMEANS_COLOURINGS:
        return "composition"
    mapped = colouring_namespace(name)
    if mapped is not None:
        return mapped
    known, _reverse = _known_namespaces_and_reverse_map()
    if name in known:
        return name
    if colors is not None:
        present = {str(row.get("namespace")) for row in colors if row.get("namespace")}
        if name in present:
            return name
    return None


def resolve_colouring_namespaces(
    colourings: Sequence[str],
    *,
    bench_dir: str | Path | None = None,
) -> list[tuple[str, str | None]]:
    """Map requested colouring names or namespaces to ``(name, namespace)`` pairs.

    Accepts any colouring registered in MetaMetro (including ones registered in
    tests via ``metametro.bench.colourings.register``) as well as any namespace
    registered in MetaMetro or present on ``bench_dir``. Raises ``ValueError``
    for unknown names or when a local k-means variant is requested on a
    MetaMetro bench.
    """
    ensure_metametro()
    from metametro.bench.colourings import colouring_namespace, registered_names

    normalized = normalize_colouring_names(colourings)
    if not normalized:
        return []

    registered = set(registered_names())
    known_namespaces, reverse_map = _known_namespaces_and_reverse_map()

    present_namespaces: set[str] = set()
    if bench_dir is not None:
        from metametro.bench import load_bench_cdbg

        cdbg = load_bench_cdbg(Path(bench_dir))
        present_namespaces = {str(row.get("namespace")) for row in (cdbg.colors or []) if row.get("namespace")}

    resolved: list[tuple[str, str | None]] = []
    seen_pairs: set[tuple[str, str | None]] = set()

    def _add(pair: tuple[str, str | None]) -> None:
        if pair not in seen_pairs:
            seen_pairs.add(pair)
            resolved.append(pair)

    for token in normalized:
        if token in LOCAL_KMEANS_COLOURINGS:
            if bench_dir is not None:
                raise ValueError(
                    f"colouring {token!r} is local k-means and cannot be used on MetaMetro bench {bench_dir}; "
                    "a bench does not fall back to k-means."
                )
            _add((token, "composition"))
            continue
        if token in registered:
            ns = colouring_namespace(token)
            if ns is None and token != "as_built":
                raise ValueError(f"registered MetaMetro colouring {token!r} declares no namespace")
            _add((token, ns))
            continue
        if token in known_namespaces or token in present_namespaces:
            canonical_name = reverse_map.get(token, token)
            _add((canonical_name, token))
            continue
        raise ValueError(f"unknown colouring or namespace: {token!r}")
    return resolved


def load_bench_colour_matrix(
    bench_dir: str | Path,
    colourings: Sequence[str],
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Load selected MetaMetro colouring layers from ``bench_dir`` via ``load_bench_cgt``.

    Raises ``ValueError`` when a colouring is unknown, absent from the bench
    CDBG, declares no painted nodes, or produces an empty/all-zero colour
    matrix. Never falls back to local k-means.
    """
    ensure_metametro()
    from metametro.bench import load_bench_cdbg, load_bench_cgt

    folder = Path(bench_dir)
    resolved = resolve_colouring_namespaces(colourings, bench_dir=folder)
    if not resolved:
        cgt = load_bench_cgt(folder)
        return np.zeros((int(cgt.num_nodes), 0), dtype=np.uint8), []

    cdbg = load_bench_cdbg(folder)
    manifest = load_bench_manifest(folder)
    counts = colour_id_counts(cdbg.colors or [])
    present = {ns for ns, count in counts.items() if ns and count > 0}

    use_all = any(name == "as_built" for name, _ns in resolved)
    selected_namespaces: list[str] = []
    missing: list[str] = []
    for name, ns in resolved:
        if name == "as_built":
            if counts.get("", 0) == 0:
                missing.append("as_built")
            continue
        if ns is None or ns not in present:
            missing.append(name)
            continue
        if ns not in selected_namespaces:
            selected_namespaces.append(ns)

    if missing:
        names = ", ".join(missing)
        raise ValueError(
            f"{folder.name} is a MetaMetro bench without colour layer(s) {names}; "
            "the colouring arm does not fall back to k-means."
        )

    # Check each requested layer for painted nodes so an empty layer cannot hide in a multi-layer set.
    single_cgt = None
    empty_layers: list[str] = []
    for name, ns in resolved:
        if name == "as_built":
            layer_cgt = load_bench_cgt(folder)
        else:
            layer_cgt = load_bench_cgt(folder, namespaces=(ns,))
            if len(selected_namespaces) == 1 and not use_all:
                single_cgt = layer_cgt
        layer_mat = np.asarray(layer_cgt.node_colors, dtype=np.uint8)
        if layer_mat.ndim != 2 or layer_mat.shape[1] == 0 or int(layer_mat.sum()) == 0:
            empty_layers.append(name)

    if empty_layers:
        names = ", ".join(empty_layers)
        raise ValueError(
            f"{folder.name} has empty colour layer(s) {names} (no painted nodes); "
            "the colouring arm does not fall back to k-means."
        )

    if use_all:
        cgt = load_bench_cgt(folder)
    elif single_cgt is not None:
        cgt = single_cgt
    else:
        cgt = load_bench_cgt(folder, namespaces=tuple(selected_namespaces))

    matrix = np.asarray(cgt.node_colors, dtype=np.uint8)
    if matrix.ndim != 2 or matrix.shape[1] == 0 or int(matrix.sum()) == 0:
        names = ", ".join(name for name, _ns in resolved)
        raise ValueError(
            f"{folder.name} produced an empty colour matrix for {names}; "
            "the colouring arm does not fall back to k-means."
        )

    entries = describe_colourings(
        [name for name, _ns in resolved],
        colors=cdbg.colors or [],
        manifest=manifest,
        assume_defaults=True,
    )
    return matrix, entries


def describe_colourings(
    applied: Sequence[str],
    *,
    requested: Sequence[str] | None = None,
    colors: Iterable[Mapping[str, Any]] | None = None,
    source: Mapping[str, Any] | None = None,
    manifest: Mapping[str, Any] | None = None,
    assume_defaults: bool = True,
) -> list[dict[str, Any]]:
    """Build ``colourings_used`` entries matching the MetaMalevich/MetaMetro schema."""
    ensure_metametro()
    from metametro.bench.colourings import colouring_namespace

    mm_source = dict(source) if source is not None else metametro_source(manifest)
    counts = colour_id_counts(colors) if colors is not None else None
    _known, reverse_map = _known_namespaces_and_reverse_map()

    def _canonical_name(raw: Any) -> str:
        token = str(raw)
        if token == "as_built" or token in LOCAL_KMEANS_COLOURINGS:
            return token
        if colouring_namespace(token) is not None:
            return token
        return reverse_map.get(token, token)

    entries: list[dict[str, Any]] = []
    seen: set[str] = set()

    for raw_name in applied:
        name = _canonical_name(raw_name)
        if name in seen:
            continue
        seen.add(name)
        if name in LOCAL_KMEANS_COLOURINGS:
            entries.append(describe_local_colouring(name))
            continue
        namespace = _lookup_namespace(name, colors=colors)
        entries.append(
            {
                "name": name,
                "namespace": namespace,
                "variant": name,
                "method": _METHODS.get(name, name),
                "parameters": manifest_parameters(name, manifest, assume_defaults=assume_defaults),
                "source": dict(mm_source),
                "status": "applied",
                "n_colour_ids": None if counts is None else counts.get(namespace or "", 0),
            }
        )

    for raw_name in requested or ():
        name = _canonical_name(raw_name)
        if name in seen:
            continue
        seen.add(name)
        namespace = _lookup_namespace(name, colors=colors)
        entries.append(
            {
                "name": name,
                "namespace": namespace,
                "variant": name,
                "method": _METHODS.get(name, name),
                "parameters": manifest_parameters(name, manifest, assume_defaults=assume_defaults),
                "source": dict(mm_source),
                "status": "skipped",
                "n_colour_ids": 0,
            }
        )
    return entries


def describe_local_colouring(name: str = "composition_kmeans_local", *, n_colors: int = 8, seed: int = 0) -> dict[str, Any]:
    """Describe an explicit local k-means colouring computed on a non-bench graph."""
    return {
        "name": name,
        "namespace": "composition",
        "variant": name,
        "method": _METHODS.get(name, "local k-means of raw features for non-bench graphs"),
        "parameters": {"n_colors": int(n_colors), "seed": int(seed)},
        "source": {"tool": "paragvae", "module": "paragvae.graphs.composition_colors"},
        "status": "applied",
        "n_colour_ids": int(n_colors),
    }


def write_colourings_yaml(
    dest: str | Path,
    *,
    hypothesis: str,
    arms: Mapping[str, Mapping[str, Any]],
    datasets: Mapping[str, Mapping[str, Any]] | None = None,
    dataset_origins: Mapping[str, str] | None = None,
) -> Path:
    """Write ``colourings.yaml`` next to ``results.csv`` with per-dataset ``colourings_used`` metadata."""
    folder = Path(dest)
    folder.mkdir(parents=True, exist_ok=True)

    merged: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str | None, str | None]] = set()

    def _collect(entries: Iterable[Mapping[str, Any]] | None) -> None:
        for entry in entries or ():
            key = (
                str(entry.get("name", "")),
                None if entry.get("namespace") is None else str(entry.get("namespace")),
                None if not isinstance(entry.get("source"), Mapping) else str(entry["source"].get("tool")),
            )
            if key[0] and key not in seen_keys:
                seen_keys.add(key)
                merged.append(copy.deepcopy(dict(entry)))

    if datasets:
        for ds_info in datasets.values():
            for arm_info in (ds_info.get("arms") or {}).values():
                _collect(arm_info.get("colourings_used"))
    else:
        for arm_info in arms.values():
            _collect(arm_info.get("colourings_used"))

    payload: dict[str, Any] = {
        "hypothesis": str(hypothesis),
        "colourings_used": merged,
        "arms": copy.deepcopy({str(arm_name): dict(info) for arm_name, info in arms.items()}),
        "datasets": copy.deepcopy({str(ds_name): dict(info) for ds_name, info in (datasets or {}).items()}),
        "dataset_origins": {str(k): str(v) for k, v in (dataset_origins or {}).items()},
    }
    out = folder / "colourings.yaml"
    out.write_text(
        yaml.dump(payload, Dumper=_NoAliasSafeDumper, sort_keys=False),
        encoding="utf-8",
    )
    return out
