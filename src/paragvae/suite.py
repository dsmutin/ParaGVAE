"""Load study graphs and the one-factor hypothesis grid."""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import yaml

from collections.abc import Mapping, Sequence

from paragvae.amber import load_gold
from paragvae.colourings_used import colouring_set_id, normalize_colouring_names
from paragvae.graphs import StudyGraph, load_metametro_bubble, load_vaegbin_bundle
from paragvae.metametro_path import ensure_metametro
from paragvae.study import Arm, amber_mode

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: Path | None = None) -> dict:
    """Read ``configs/datasets.yaml``."""
    chosen = path or (ROOT / "configs" / "datasets.yaml")
    return yaml.safe_load(chosen.read_text(encoding="utf-8"))


def _optional_path(value: object, env_name: str) -> Path | None:
    """Return a path from the config or from ``env_name``, or None if both are empty."""
    text = "" if value is None else str(value).strip()
    if not text:
        text = os.environ.get(env_name, "").strip()
    if not text:
        return None
    return Path(text)


def _configured_path(value: object, env_name: str) -> Path:
    """Return a path from the config or from ``env_name``. An empty value is an error."""
    path = _optional_path(value, env_name)
    if path is None:
        raise ValueError(f"set {env_name}; a machine path is not stored in this repository")
    return path


def _attach_gold(graph: StudyGraph, name: str, config: dict, mode: str, missing_gold: list[str]) -> None:
    """Load gold for ``name`` when the amber mode requires or allows it."""
    if mode == "false":
        return
    gold_paths = config.get("gold") or {}
    configured = gold_paths[name] if name in gold_paths else ""
    gold_path = _optional_path(configured, f"VAEGBIN_GOLD_{name.upper()}")
    if gold_path is None:
        missing_gold.append(name)
        if mode == "true":
            raise ValueError(
                f"{name} has no AMBER gold standard; set gold.{name} in "
                f"configs/datasets.yaml or VAEGBIN_GOLD_{name.upper()}, "
                "or set amber: auto or amber: false"
            )
        return
    if not gold_path.is_file():
        raise ValueError(f"{name} gold standard is missing: {gold_path}")
    graph.gold = load_gold(gold_path)
    missing = [sequence_id for sequence_id in graph.sequence_ids if sequence_id not in graph.gold]
    if missing:
        raise ValueError(f"{name}: {len(missing)} nodes are absent from {gold_path}")


def load_graphs(config: dict | None = None) -> list[StudyGraph]:
    """Bubble fixture plus the VAEGbin bundles named in the config."""
    config = config or load_config()
    ensure_metametro()
    graphs = [load_metametro_bubble()]
    mode = amber_mode(config.get("amber", "auto"))
    bundles = config.get("bundles") or {}
    if not bundles:
        return graphs
    root = _configured_path(config.get("vaegbin_data"), "VAEGBIN_DATA")
    missing_gold: list[str] = []
    for name, folder in bundles.items():
        graph = load_vaegbin_bundle(root / folder, name=name)
        _attach_gold(graph, name, config, mode, missing_gold)
        graphs.append(graph)
    if mode == "auto" and missing_gold:
        names = ", ".join(missing_gold)
        warnings.warn(
            "AMBER is disabled for graphs without gold "
            f"({names}); set VAEGBIN_GOLD_<NAME> or a gold path in "
            "configs/datasets.yaml. Contig F1 and ARI are still computed, "
            "and amber_* columns stay empty for those graphs.",
            UserWarning,
            stacklevel=2,
        )
    return graphs


def parse_colouring_arms(
    spec: object,
    common: Mapping[str, object],
) -> list[Arm]:
    """Build ``coloring`` hypothesis arms from a config/CLI specification.

    ``spec`` may be:
    - ``None``: the default pair (``uncoloured`` and ``cgt_colors`` using ``composition_kmeans``).
    - a mapping ``{arm_name: [colouring_name, ...]}`` (empty list = uncoloured).
    - a sequence of colouring-set specs (each a string like ``"a+b"`` / ``"a,b"``
      or a list of colouring names); an ``uncoloured`` baseline arm is included
      first unless an empty/``"none"`` entry is already present.
    """
    if spec is None:
        return [
            Arm("coloring", "uncoloured", colors=False, **common),
            Arm("coloring", "cgt_colors", colors=True, colourings=("composition_kmeans",), **common),
        ]
    arms: list[Arm] = []
    if isinstance(spec, Mapping):
        for arm_name, raw_names in spec.items():
            if raw_names in (None, "", "none") or (
                isinstance(raw_names, Sequence) and not isinstance(raw_names, str) and len(raw_names) == 0
            ):
                cols: tuple[str, ...] = ()
            else:
                cols = normalize_colouring_names(raw_names)
                if not cols:
                    raise ValueError(f"invalid empty colouring specification for arm {arm_name!r}: {raw_names!r}")
            arms.append(Arm("coloring", str(arm_name), colors=bool(cols), colourings=cols, **common))
        if not arms:
            raise ValueError("colourings mapping must contain at least one arm")
        return arms
    if isinstance(spec, str):
        items: Sequence[object] = [spec]
    elif isinstance(spec, Sequence):
        items = list(spec)
    else:
        raise ValueError(
            f"colourings spec must be a mapping, string, or sequence of colouring sets, got {type(spec).__name__}"
        )
    if not items:
        raise ValueError("colourings sequence must contain at least one colouring set")
    seen_arm_names: set[str] = set()
    has_uncoloured = False
    for entry in items:
        if entry in (None, "", "none") or (
            isinstance(entry, Sequence) and not isinstance(entry, str) and len(entry) == 0
        ):
            has_uncoloured = True
            if "uncoloured" not in seen_arm_names:
                arms.append(Arm("coloring", "uncoloured", colors=False, **common))
                seen_arm_names.add("uncoloured")
            continue
        cols = normalize_colouring_names(entry)
        if not cols:
            raise ValueError(f"invalid empty colouring specification: {entry!r}")
        arm_name = colouring_set_id(cols)
        if arm_name in seen_arm_names:
            continue
        arms.append(Arm("coloring", arm_name, colors=True, colourings=cols, **common))
        seen_arm_names.add(arm_name)
    if not has_uncoloured:
        arms.insert(0, Arm("coloring", "uncoloured", colors=False, **common))
    return arms


def arms_for(
    hypothesis: str,
    max_epochs: int,
    patience: int,
    lr: float = 0.05,
    *,
    colourings: object = None,
) -> list[Arm]:
    """Return the arms that isolate one historical question."""
    common = {"max_epochs": max_epochs, "patience": patience, "lr": lr}
    if hypothesis == "feature_source":
        # Raw k-mer and depth versus the frozen VAE latent. This is not
        # end-to-end VAE+GCN training; only Strong100 has two different matrices.
        return [
            Arm("feature_source", "vae_latent", joint=False, **common),
            Arm("feature_source", "raw_features", joint=True, **common),
        ]
    if hypothesis == "loss":
        return [
            Arm("loss", name, loss=name, **common)
            for name in ("standard", "diff_c", "proxy", "contrastive")
        ]
    if hypothesis == "coloring":
        return parse_colouring_arms(colourings, common)
    if hypothesis == "graph_type":
        return [
            Arm("graph_type", "assembly", graph="assembly", **common),
            Arm("graph_type", "knn_vae", graph="knn_vae", **common),
            Arm("graph_type", "knn_kmer", graph="knn_kmer", **common),
        ]
    if hypothesis == "multiscale":
        return [
            Arm("multiscale", "latent_only", multiscale=False, **common),
            Arm("multiscale", "degree_clustering", multiscale=True, **common),
        ]
    if hypothesis == "clustering":
        return [
            Arm("clustering", "kmeans", clustering="kmeans", **common),
            Arm("clustering", "agglomerative", clustering="agglomerative", **common),
        ]
    raise ValueError(hypothesis)


HYPOTHESES = (
    "feature_source",
    "loss",
    "coloring",
    "graph_type",
    "multiscale",
    "clustering",
)
