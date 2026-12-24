"""Mandatory tests for dynamic MetaMetro colouring support (#203)."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import yaml

from paragvae.colourings_used import (
    colouring_set_id,
    describe_colourings,
    load_bench_colour_matrix,
    normalize_colouring_names,
    resolve_colouring_namespaces,
)
from paragvae.graphs import load_metametro_bench, load_metametro_bubble
from paragvae.metametro_path import ensure_metametro
from paragvae.study import Arm, _features, _topology, arm_colour_matrix_and_meta, coloring_source, run_arm
from paragvae.suite import arms_for

ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.mandatory


def _load_run_hypothesis():
    spec = importlib.util.spec_from_file_location("run_hypothesis_dyn", ROOT / "research" / "run_hypothesis.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _register_test_colouring(name: str, namespace: str, *, n_buckets: int, offset: int) -> None:
    ensure_metametro()
    from metametro.bench.colourings import register
    from metametro.contracts.colouring import paint_namespace

    def apply(graph, ctx):
        vals = [f"{name}_{i}" for i in range(n_buckets)]
        node_map = {
            node["node_id"]: [vals[(pos + offset) % n_buckets]]
            for pos, node in enumerate(graph.nodes)
        }
        return paint_namespace(graph, node_map, namespace=namespace, values=vals)

    register(name, apply, available=lambda g, ctx: True, namespace=namespace)


def _build_bench_with_colourings(tmp_path: Path, colourings: tuple[str, ...]) -> Path:
    ensure_metametro()
    from metametro.bench import build

    out = tmp_path / ("bench_" + "_".join(colourings))
    out.mkdir(parents=True, exist_ok=True)
    build("bubble_strain_3_n50", outdir=out, colourings=colourings)
    return out


def test_dynamic_registered_variants_produce_distinct_features_rows_and_yaml(tmp_path, monkeypatch):
    """Two dynamically registered variants run end-to-end without changing ParaGVAE code."""
    ensure_metametro()
    from metametro.bench.colourings import unregister

    v1_name, v1_ns = "pgv_dyn_variant_a", "pgv_dyn_ns_a"
    v2_name, v2_ns = "pgv_dyn_variant_b", "pgv_dyn_ns_b"
    _register_test_colouring(v1_name, v1_ns, n_buckets=3, offset=0)
    _register_test_colouring(v2_name, v2_ns, n_buckets=5, offset=1)
    try:
        bench_dir = _build_bench_with_colourings(tmp_path, ("composition_kmeans", v1_name, v2_name))
        graph = load_metametro_bench(bench_dir, name="bubble_dyn")

        arm_plain = Arm("coloring", "uncoloured", colors=False, max_epochs=1, patience=1)
        arm_v1 = Arm("coloring", v1_name, colourings=(v1_name,), max_epochs=1, patience=1)
        arm_v2 = Arm("coloring", v2_name, colourings=(v2_name,), max_epochs=1, patience=1)
        arm_both = Arm("coloring", f"{v1_name}+{v2_name}", colourings=(v1_name, v2_name), max_epochs=1, patience=1)

        indptr, indices = _topology(graph, arm_plain)
        f_plain = _features(graph, arm_plain, indptr, indices)
        f_v1 = _features(graph, arm_v1, indptr, indices)
        f_v2 = _features(graph, arm_v2, indptr, indices)
        f_both = _features(graph, arm_both, indptr, indices)

        base_w = f_plain.shape[1]
        assert f_v1.shape[1] == base_w + 3
        assert f_v2.shape[1] == base_w + 5
        assert f_both.shape[1] == base_w + 8
        assert not np.array_equal(f_v1[:, base_w:], f_v2[:, base_w : base_w + 3])

        mat_v1, meta_v1 = load_bench_colour_matrix(bench_dir, (v1_name,))
        mat_v2, meta_v2 = load_bench_colour_matrix(bench_dir, (v2_name,))
        assert np.array_equal(f_v1[:, base_w:], mat_v1.astype(np.float32))
        assert np.array_equal(f_v2[:, base_w:], mat_v2.astype(np.float32))
        assert meta_v1[0]["name"] == v1_name
        assert meta_v1[0]["namespace"] == v1_ns
        assert meta_v1[0]["variant"] == v1_name
        assert meta_v1[0]["n_colour_ids"] == 3
        assert meta_v2[0]["n_colour_ids"] == 5

        mod = _load_run_hypothesis()
        monkeypatch.setattr(mod, "ROOT", tmp_path)
        monkeypatch.setattr(mod, "save_charts", lambda rows, dest: None)
        cfg = {
            "max_epochs": 1,
            "patience": 1,
            "lr": 0.05,
            "seeds": [0],
            "amber": "false",
            "vaegbin_data": "",
        }
        csv_path = mod.main(
            "coloring",
            graphs=[graph],
            config=cfg,
            colourings=[v1_name, v2_name, f"{v1_name}+{v2_name}"],
        )
        assert csv_path == tmp_path / "benchmark" / "coloring" / "results.csv"
        rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
        assert [row["arm"] for row in rows] == ["uncoloured", v1_name, v2_name, f"{v1_name}+{v2_name}"]
        assert [row["colouring_set"] for row in rows] == ["none", v1_name, v2_name, f"{v1_name}+{v2_name}"]
        assert [row["coloring_source"] for row in rows] == ["none", v1_name, v2_name, f"{v1_name}+{v2_name}"]

        yaml_path = tmp_path / "benchmark" / "coloring" / "colourings.yaml"
        assert yaml_path.is_file()
        doc = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        assert doc["hypothesis"] == "coloring"
        by_name = {entry["name"]: entry for entry in doc["colourings_used"]}
        assert set(by_name) == {v1_name, v2_name}
        for cname, cns, expected_n in ((v1_name, v1_ns, 3), (v2_name, v2_ns, 5)):
            entry = by_name[cname]
            assert entry["namespace"] == cns
            assert entry["variant"] == cname
            assert entry["status"] == "applied"
            assert entry["n_colour_ids"] == expected_n
            assert entry["source"]["tool"] == "metametro"
        assert doc["arms"][f"{v1_name}+{v2_name}"]["colouring_set"] == f"{v1_name}+{v2_name}"
        assert len(doc["arms"][f"{v1_name}+{v2_name}"]["colourings_used"]) == 2
        assert doc["dataset_origins"]["bubble_dyn"].startswith("metametro_bench:")
    finally:
        unregister(v1_name)
        unregister(v2_name)


def test_unknown_missing_and_local_fallback_errors(tmp_path):
    """Unknown colourings, missing bench layers, and local k-means on a bench all fail loudly."""
    bench_dir = _build_bench_with_colourings(tmp_path, ("composition_kmeans",))
    graph = load_metametro_bench(bench_dir, name="bubble_comp_only")

    with pytest.raises(ValueError, match="unknown colouring or namespace"):
        resolve_colouring_namespaces(("totally_unknown_colouring_xyz",), bench_dir=bench_dir)

    with pytest.raises(ValueError, match="does not fall back to k-means"):
        coloring_source(graph, Arm("coloring", "decay", colourings=("decaying",), max_epochs=1, patience=1))

    with pytest.raises(ValueError, match="does not fall back to k-means"):
        coloring_source(
            graph,
            Arm("coloring", "local", colourings=("composition_kmeans_local",), max_epochs=1, patience=1),
        )

    non_bench = load_metametro_bubble()
    with pytest.raises(ValueError, match="no MetaMetro bench directory"):
        coloring_source(non_bench, Arm("coloring", "decay", colourings=("decaying",), max_epochs=1, patience=1))

    with pytest.raises(ValueError, match="at least one arm"):
        arms_for("coloring", 1, 1, colourings={})

    with pytest.raises(ValueError, match="at least one colouring set"):
        arms_for("coloring", 1, 1, colourings=[])


def test_config_cli_and_local_non_bench_colouring(tmp_path):
    """arms_for, CLI --colourings, and non-bench explicit local k-means work consistently."""
    arms_map = arms_for(
        "coloring",
        2,
        1,
        colourings={"baseline": [], "comp": ["composition_kmeans"], "combo": ["composition_kmeans", "decaying"]},
    )
    assert [a.arm for a in arms_map] == ["baseline", "comp", "combo"]
    assert arms_map[0].colors is False and arms_map[0].colourings == ()
    assert arms_map[1].colors is True and arms_map[1].colourings == ("composition_kmeans",)
    assert arms_map[2].colors is True and arms_map[2].colourings == ("composition_kmeans", "decaying")

    arms_list = arms_for("coloring", 2, 1, colourings=["composition_kmeans", "composition_kmeans+decaying"])
    assert [a.arm for a in arms_list] == ["uncoloured", "composition_kmeans", "composition_kmeans+decaying"]

    non_bench = load_metametro_bubble()
    local_arm = Arm("coloring", "local_km", colourings=("composition_kmeans_local",), max_epochs=1, patience=1)
    mat, src, entries = arm_colour_matrix_and_meta(non_bench, local_arm)
    assert src == "composition_kmeans_local"
    expected_w = min(8, non_bench.cgt.num_nodes)
    assert mat.shape == (non_bench.cgt.num_nodes, expected_w)
    assert entries[0]["source"]["tool"] == "paragvae"
    assert entries[0]["parameters"] == {"n_colors": expected_w, "seed": 0}
    assert entries[0]["n_colour_ids"] == expected_w

    row = run_arm(non_bench, local_arm, seed=0, work=tmp_path / "job_local", amber="false")
    assert row["coloring_source"] == "composition_kmeans_local"
    assert row["colouring_set"] == "composition_kmeans_local"

    mod = _load_run_hypothesis()
    parsed = mod._parse_args(["coloring", "--colourings", "composition_kmeans", "--colourings", "composition_kmeans+decaying"])
    assert parsed.hypothesis == "coloring"
    assert parsed.colourings == ["composition_kmeans", "composition_kmeans+decaying"]


def test_legacy_cgt_colors_regression_and_describe_skipped(tmp_path):
    """Default coloring arms match legacy colors=True bit-for-bit, and skipped entries are recorded."""
    bench_dir = _build_bench_with_colourings(tmp_path, ("composition_kmeans",))
    graph = load_metametro_bench(bench_dir, name="bubble_legacy")

    default_arms = arms_for("coloring", 1, 1)
    assert [a.arm for a in default_arms] == ["uncoloured", "cgt_colors"]
    legacy_arm = Arm("coloring", "cgt_colors", colors=True, max_epochs=1, patience=1)
    indptr, indices = _topology(graph, legacy_arm)
    assert np.array_equal(
        _features(graph, default_arms[1], indptr, indices),
        _features(graph, legacy_arm, indptr, indices),
    )

    assert normalize_colouring_names("a + b, a") == ("a", "b")
    assert colouring_set_id(()) == "none"
    assert colouring_set_id(("a", "b", "a")) == "a+b"

    described = describe_colourings(
        ["composition_kmeans"],
        requested=["composition_kmeans", "decaying"],
        colors=[{"color_id": "composition:0", "namespace": "composition"}],
    )
    by_name = {entry["name"]: entry for entry in described}
    assert by_name["composition_kmeans"]["status"] == "applied"
    assert by_name["composition_kmeans"]["n_colour_ids"] == 1
    assert by_name["decaying"]["status"] == "skipped"
    assert by_name["decaying"]["n_colour_ids"] == 0


def test_as_built_direct_namespace_empty_and_config_dict(tmp_path, monkeypatch):
    """as_built, direct namespace selection, empty colourings, and config['colourings'] work."""
    bench_dir = _build_bench_with_colourings(tmp_path, ("composition_kmeans", "decaying"))
    graph = load_metametro_bench(bench_dir, name="bubble_multi")

    mat_empty, meta_empty = load_bench_colour_matrix(bench_dir, ())
    assert mat_empty.shape == (graph.cgt.num_nodes, 0)
    assert meta_empty == []

    mat_comp, meta_comp = load_bench_colour_matrix(bench_dir, ("composition_kmeans",))
    mat_ns, _ = load_bench_colour_matrix(bench_dir, ("composition",))
    assert np.array_equal(mat_comp, mat_ns)
    assert meta_comp[0]["parameters"]["composition_k"] == 4
    assert meta_comp[0]["source"]["tool"] == "metametro"

    mat_all, meta_all = load_bench_colour_matrix(bench_dir, ("as_built",))
    assert mat_all.shape[1] > mat_comp.shape[1]
    assert meta_all[0]["name"] == "as_built"
    assert meta_all[0]["namespace"] is None

    mod = _load_run_hypothesis()
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    monkeypatch.setattr(mod, "save_charts", lambda rows, dest: None)
    cfg = {
        "max_epochs": 1,
        "patience": 1,
        "lr": 0.05,
        "seeds": [0],
        "amber": "false",
        "vaegbin_data": "",
        "colourings": {"plain": [], "comp": ["composition_kmeans"], "both": ["composition_kmeans", "decaying"]},
    }
    csv_path = mod.main("coloring", graphs=[graph], config=cfg)
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    assert [row["arm"] for row in rows] == ["plain", "comp", "both"]
    assert [row["colouring_set"] for row in rows] == ["none", "composition_kmeans", "composition_kmeans+decaying"]
    yaml_doc = yaml.safe_load((tmp_path / "benchmark" / "coloring" / "colourings.yaml").read_text(encoding="utf-8"))
    assert set(yaml_doc["arms"]) == {"plain", "comp", "both"}
    assert len(yaml_doc["arms"]["both"]["colourings_used"]) == 2


def test_empty_painted_layer_raises_value_error(tmp_path):
    """A layer that declares color_ids but paints zero nodes raises ValueError (blocker 2, M06)."""
    ensure_metametro()
    from metametro.bench.colourings import register, unregister
    from metametro.contracts.colouring import paint_namespace

    empty_name, empty_ns = "pgv_empty_layer", "pgv_empty_ns"

    def apply_empty(graph, ctx):
        return paint_namespace(graph, {}, namespace=empty_ns, values=["e0", "e1", "e2"])

    register(empty_name, apply_empty, available=lambda g, ctx: True, namespace=empty_ns)
    try:
        bench_dir = _build_bench_with_colourings(tmp_path, ("composition_kmeans", empty_name))
        with pytest.raises(ValueError, match="empty colour layer"):
            load_bench_colour_matrix(bench_dir, (empty_name,))
        with pytest.raises(ValueError, match="empty colour layer"):
            load_bench_colour_matrix(bench_dir, ("composition_kmeans", empty_name))
    finally:
        unregister(empty_name)


def test_dynamic_namespace_token_metadata_and_manifest_overrides(tmp_path):
    """Requesting a dynamic colouring by namespace records exact namespace/n_colour_ids; manifest overrides apply."""
    ensure_metametro()
    from metametro.bench.colourings import unregister

    v1_name, v1_ns = "pgv_ns_tok_a", "pgv_ns_tok_ns_a"
    _register_test_colouring(v1_name, v1_ns, n_buckets=3, offset=0)
    try:
        bench_dir = _build_bench_with_colourings(tmp_path, ("composition_kmeans", v1_name))

        # Request by namespace token directly maps back to registered colouring name (#1373)
        mat_by_name, meta_by_name = load_bench_colour_matrix(bench_dir, (v1_name,))
        mat_by_ns, meta_by_ns = load_bench_colour_matrix(bench_dir, (v1_ns,))
        assert np.array_equal(mat_by_name, mat_by_ns)
        assert meta_by_ns[0]["name"] == v1_name
        assert meta_by_ns[0]["variant"] == v1_name
        assert meta_by_ns[0]["namespace"] == v1_ns
        assert meta_by_ns[0]["n_colour_ids"] == 3
        assert meta_by_name[0]["n_colour_ids"] == 3

        # Direct describe_colourings call with a namespace token also records the registered name
        from metametro.bench import load_bench_cdbg

        cdbg_colors = load_bench_cdbg(bench_dir).colors or []
        direct = describe_colourings([v1_ns], colors=cdbg_colors)
        assert direct[0]["name"] == v1_name
        assert direct[0]["variant"] == v1_name
        assert direct[0]["namespace"] == v1_ns
        assert direct[0]["n_colour_ids"] == 3

        # Built-in namespace token ("composition") maps to "composition_kmeans"
        _mat_comp, meta_comp = load_bench_colour_matrix(bench_dir, ("composition",))
        assert meta_comp[0]["name"] == "composition_kmeans"
        assert meta_comp[0]["variant"] == "composition_kmeans"
        assert meta_comp[0]["namespace"] == "composition"

        # Manifest parameter & source overrides (kills M01, M02)
        manifest_path = bench_dir / "manifest.yaml"
        manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
        manifest["metametro_version"] = "9.9.9-probe"
        manifest["metametro_commit"] = "deadbeef"
        manifest["features"] = dict(manifest.get("features") or {}, kmer_k=6)
        manifest["composition_n_clusters"] = 5
        manifest["composition_seed"] = 7
        manifest_path.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")

        _mat_c, meta_c = load_bench_colour_matrix(bench_dir, ("composition_kmeans",))
        assert meta_c[0]["source"] == {"tool": "metametro", "version": "9.9.9-probe", "commit": "deadbeef"}
        assert meta_c[0]["parameters"] == {
            "composition_k": 6,
            "composition_n_clusters": 5,
            "composition_seed": 7,
        }
    finally:
        unregister(v1_name)


def test_mixed_bubble_and_bench_colourings_yaml_no_aliases_and_provenance(tmp_path, monkeypatch):
    """Mixed [bubble, bench] runs record per-dataset metadata without contradictions or YAML aliases (blocker 3, M26, M27)."""
    bench_dir = _build_bench_with_colourings(tmp_path, ("composition_kmeans",))
    bench_graph = load_metametro_bench(bench_dir, name="bubble_bench")
    bubble_graph = load_metametro_bubble()

    mod = _load_run_hypothesis()
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    monkeypatch.setattr(mod, "save_charts", lambda rows, dest: None)
    cfg = {
        "max_epochs": 1,
        "patience": 1,
        "lr": 0.05,
        "seeds": [0],
        "amber": "false",
        "vaegbin_data": "",
    }
    csv_path = mod.main("coloring", graphs=[bubble_graph, bench_graph], config=cfg)
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    by_pair = {(r["dataset"], r["arm"]): r["colouring_set"] for r in rows}
    assert by_pair[("metametro_bubble", "cgt_colors")] == "kmeans_raw"
    assert by_pair[("bubble_bench", "cgt_colors")] == "composition_kmeans"

    yaml_path = tmp_path / "benchmark" / "coloring" / "colourings.yaml"
    raw_yaml = yaml_path.read_text(encoding="utf-8")
    assert "&id" not in raw_yaml and "*id" not in raw_yaml

    doc = yaml.safe_load(raw_yaml)
    bubble_entry = doc["datasets"]["metametro_bubble"]["arms"]["cgt_colors"]
    bench_entry = doc["datasets"]["bubble_bench"]["arms"]["cgt_colors"]
    assert bubble_entry["colouring_set"] == "kmeans_raw"
    assert bubble_entry["colourings_used"][0]["source"]["tool"] == "paragvae"
    assert bench_entry["colouring_set"] == "composition_kmeans"
    assert bench_entry["colourings_used"][0]["source"]["tool"] == "metametro"
    assert set(doc["arms"]["cgt_colors"]["by_dataset"]) == {"metametro_bubble", "bubble_bench"}

    prov = (tmp_path / "benchmark" / "coloring" / "provenance.txt").read_text(encoding="utf-8")
    assert "colourings_file: colourings.yaml" in prov


def test_invalid_specs_dedup_and_no_labels_colouring_set(tmp_path):
    """Invalid specs raise ValueError, duplicates collapse (M20), and no_labels keeps colouring_set (M16)."""
    for bad in (["  "], ["+"], [","], 5, {"bad": " + "}):
        with pytest.raises(ValueError):
            arms_for("coloring", 1, 1, colourings=bad)

    dedup = arms_for("coloring", 1, 1, colourings=["composition_kmeans", "composition_kmeans"])
    assert [a.arm for a in dedup] == ["uncoloured", "composition_kmeans"]

    graph = load_metametro_bubble()
    graph.labels = np.full(graph.cgt.num_nodes, -1, dtype=np.int64)
    row = run_arm(
        graph,
        Arm("coloring", "uncoloured", colors=False, max_epochs=1, patience=1),
        seed=0,
        work=tmp_path / "nolab",
        amber="false",
    )
    assert row["status"] == "no_labels"
    assert row["colouring_set"] == "none"
    assert row["coloring_source"] == "none"


def test_metametro_037_cfa_numeric_layer_compatibility(tmp_path):
    """MetaMetro 0.37.0 benches carrying numeric ``cfa`` annotations (#1359) load and train cleanly."""
    ensure_metametro()
    from metametro.bench import load_bench_cdbg

    bench_dir = _build_bench_with_colourings(tmp_path, ("composition_kmeans",))
    cdbg = load_bench_cdbg(bench_dir)
    ann_namespaces = {ann.namespace for ann in (cdbg.annotations or [])}
    assert "cfa" in ann_namespaces

    mat, entries = load_bench_colour_matrix(bench_dir, ("composition_kmeans",))
    assert mat.ndim == 2 and mat.shape[1] > 0 and int(mat.sum()) > 0
    assert entries[0]["name"] == "composition_kmeans"
    assert entries[0]["namespace"] == "composition"

    graph = load_metametro_bench(bench_dir, name="bubble_cfa_037")
    row = run_arm(
        graph,
        Arm("coloring", "comp_only", colourings=("composition_kmeans",), max_epochs=1, patience=1),
        seed=0,
        work=tmp_path / "cfa_run",
        amber="false",
    )
    assert row["status"] == "ok"
    assert row["colouring_set"] == "composition_kmeans"
    assert row["coloring_source"] == "composition_kmeans"
