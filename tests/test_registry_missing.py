"""Mandatory: an unbuilt completion bench becomes status=missing rows, not a crash."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))

from run_registry import (  # noqa: E402
    ARMS,
    _done,
    _missing_load_reason,
    _unloaded_rows,
    _write,
)

from paragvae.completion import load_completion  # noqa: E402

pytestmark = pytest.mark.mandatory


def _contract_only(tmp_path: Path, *, assembly_report: bool = True) -> Path:
    """The layout MetaMetro v0.24.0 writes for a status: contract bench.

    Mirrors bench/build.py::_community with execute=False: contract/, the
    gold abundance, manifest.yaml, and identity.sha256 (contract_identity).
    No cfa/, cdbg/ or cgt/. The real bench carries identity.sha256, so the
    fixture must too (R1 round 4).
    """
    root = tmp_path / "bacteria_species_20_heldout" / "megahit" / "reads100000"
    (root / "contract").mkdir(parents=True)
    (root / "ground_truth").mkdir()
    (root / "contract" / "accessions.tsv").write_text("accession\n", encoding="utf-8")
    (root / "ground_truth" / "abundance.csv").write_text("accession,abundance\n", encoding="utf-8")
    (root / "manifest.yaml").write_text("bench: bacteria_species_20_heldout\nstatus: contract\n", encoding="utf-8")
    (root / "identity.sha256").write_text("1a9018e2563d43dbf6887399fdbde3a75270e023469df7d18a5a578abe52939a\n", encoding="utf-8")
    if assembly_report:
        raw = root.parents[1] / "data" / "raw"
        raw.mkdir(parents=True)
        (raw / "assembly_data_report.jsonl").write_text("", encoding="utf-8")
    return root


def _built_heldout(tmp_path: Path) -> Path:
    """A held-out bench that has cdbg/, ground_truth/, and an assembly report."""
    root = _contract_only(tmp_path, assembly_report=True)
    cdbg = root / "cdbg"
    cdbg.mkdir()
    (cdbg / "metadata.yaml").write_text("kind: cdbg\n", encoding="utf-8")
    (root / "manifest.yaml").write_text(
        "bench: bacteria_species_20_heldout\nstatus: built\n", encoding="utf-8"
    )
    return root


def _tiny_config() -> dict:
    return {"seeds": [0], "max_epochs": 1, "patience": 1, "lr": 0.05}


def _patch_main(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, paths: dict[str, Path]) -> None:
    import run_registry

    monkeypatch.setattr(run_registry, "OUT", tmp_path)
    monkeypatch.setattr(run_registry, "completion_paths", lambda config, bench_root=None: paths)
    monkeypatch.setattr(run_registry, "load_config", _tiny_config)
    monkeypatch.setattr(run_registry, "_chart", lambda rows: None)


def test_contract_only_bench_yields_missing_rows(tmp_path: Path) -> None:
    root = _contract_only(tmp_path)
    with pytest.raises(FileNotFoundError) as caught:
        load_completion("heldout_genera", root)
    assert "CDBG" in str(caught.value) or "cdbg" in str(caught.value).lower()
    reason = _missing_load_reason("heldout_genera", root)
    assert reason == "bench not built: no cdbg"
    rows = _unloaded_rows("heldout_genera", root, [0, 1], reason, set())
    expected = 2 * sum(len(clusterings) for *_rest, clusterings in ARMS)
    assert len(rows) == expected
    assert {row["status"] for row in rows} == {"missing"}
    assert all(row["f1"] == "" and row["ari"] == "" for row in rows)
    assert all(row["note"] == "bench not built: no cdbg" for row in rows)


def test_unloaded_rows_skip_done_keys(tmp_path: Path) -> None:
    root = _contract_only(tmp_path)
    done = {("heldout_genera", 0, "gcn", "kmeans")}
    rows = _unloaded_rows("heldout_genera", root, [0], "bench not built: no cdbg", done)
    keys = {(row["arm"], row["clustering"]) for row in rows}
    assert ("gcn", "kmeans") not in keys
    assert ("gcn", "vamb") in keys


def test_missing_reason_lists_absent_build_artifacts(tmp_path: Path) -> None:
    root = _contract_only(tmp_path, assembly_report=False)
    assert _missing_load_reason("heldout_genera", root) == "bench not built: no cdbg, no assembly report"


def test_missing_reason_no_ground_truth(tmp_path: Path) -> None:
    root = _contract_only(tmp_path)
    for child in (root / "ground_truth").iterdir():
        child.unlink()
    (root / "ground_truth").rmdir()
    # still no cdbg, report is present
    assert _missing_load_reason("heldout_genera", root) == "bench not built: no cdbg, no ground_truth"


def test_done_ignores_missing_rows(tmp_path: Path) -> None:
    destination = tmp_path / "results.csv"
    _write(
        destination,
        [
            {
                "dataset": "heldout_genera",
                "seed": 0,
                "arm": "gcn",
                "architecture": "gcn",
                "n_layers": 2,
                "loss": "standard",
                "clustering": "kmeans",
                "status": "missing",
                "f1": "",
                "ari": "",
                "epochs": "",
                "stopped_early": "",
                "n_nodes": "",
                "n_edges": "",
                "note": "stale",
            },
            {
                "dataset": "phage_x10",
                "seed": 0,
                "arm": "gcn",
                "architecture": "gcn",
                "n_layers": 2,
                "loss": "standard",
                "clustering": "kmeans",
                "status": "ok",
                "f1": "0.304348",
                "ari": "0.100221",
                "epochs": "27",
                "stopped_early": "1",
                "n_nodes": "983",
                "n_edges": "1270",
                "note": "",
            },
        ],
    )
    done = _done(destination)
    assert ("heldout_genera", 0, "gcn", "kmeans") not in done
    assert ("heldout_genera", 0, "gcn") not in done
    assert ("phage_x10", 0, "gcn", "kmeans") in done
    assert ("phage_x10", 0, "gcn") in done


def test_main_unbuilt_bench_writes_missing_rows_with_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """main() must catch FileNotFoundError for an unbuilt bench (R3)."""
    import run_registry

    root = _contract_only(tmp_path / "unbuilt")
    _patch_main(monkeypatch, tmp_path / "out", {"heldout_genera": root})
    run_registry.main()
    destination = tmp_path / "out" / "results.csv"
    rows = list(csv.DictReader(destination.open(encoding="utf-8")))
    expected = sum(len(clusterings) for *_rest, clusterings in ARMS)
    assert len(rows) == expected
    assert {row["status"] for row in rows} == {"missing"}
    assert {row["note"] for row in rows} == {"bench not built: no cdbg"}


def test_main_built_bench_with_lost_file_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A built bench missing a required file must stop, not become missing rows."""
    import run_registry

    root = _built_heldout(tmp_path / "built")
    assert _missing_load_reason("heldout_genera", root) is None
    with pytest.raises(FileNotFoundError, match="contigs.paf"):
        load_completion("heldout_genera", root)
    _patch_main(monkeypatch, tmp_path / "out", {"heldout_genera": root})
    with pytest.raises(FileNotFoundError, match="contigs.paf"):
        run_registry.main()
    destination = tmp_path / "out" / "results.csv"
    assert not destination.is_file()


def test_main_rerun_recomputes_missing_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """status=missing must not count as done, so a rerun rewrites the rows."""
    import run_registry

    root = _contract_only(tmp_path / "unbuilt")
    out = tmp_path / "out"
    destination = out / "results.csv"
    stale = []
    for arm, architecture, n_layers, loss, _flip, clusterings in ARMS:
        for method in clusterings:
            stale.append(
                {
                    "dataset": "heldout_genera",
                    "seed": 0,
                    "arm": arm,
                    "architecture": architecture,
                    "n_layers": n_layers,
                    "loss": loss,
                    "clustering": method,
                    "status": "missing",
                    "f1": "",
                    "ari": "",
                    "epochs": "",
                    "stopped_early": "",
                    "n_nodes": "",
                    "n_edges": "",
                    "note": "stale missing reason",
                }
            )
    out.mkdir()
    _write(destination, stale)
    _patch_main(monkeypatch, out, {"heldout_genera": root})
    run_registry.main()
    rows = list(csv.DictReader(destination.open(encoding="utf-8")))
    assert len(rows) == len(stale)
    assert all(row["note"] == "bench not built: no cdbg" for row in rows)
    assert all(row["status"] == "missing" for row in rows)


def test_main_built_bench_with_deleted_metadata_yaml_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A built bench that loses cdbg/metadata.yaml must stop, not become missing."""
    import run_registry

    root = _built_heldout(tmp_path / "built")
    (root / "cdbg" / "metadata.yaml").unlink()
    assert run_registry._missing_load_reason("heldout_genera", root) is None
    _patch_main(monkeypatch, tmp_path / "out", {"heldout_genera": root})
    with pytest.raises(FileNotFoundError, match="cdbg/metadata.yaml"):
        run_registry.main()
    assert not (tmp_path / "out" / "results.csv").is_file()


def test_main_built_bench_with_deleted_ground_truth_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A built bench that loses ground_truth/ must stop, not become missing."""
    import shutil

    import run_registry

    root = _built_heldout(tmp_path / "built")
    shutil.rmtree(root / "ground_truth")
    assert run_registry._missing_load_reason("heldout_genera", root) is None
    _patch_main(monkeypatch, tmp_path / "out", {"heldout_genera": root})
    with pytest.raises(FileNotFoundError, match="ground_truth"):
        run_registry.main()
    assert not (tmp_path / "out" / "results.csv").is_file()


def test_main_built_bench_with_deleted_assembly_report_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A built bench that loses its assembly report must stop, not become missing."""
    import run_registry

    root = _built_heldout(tmp_path / "built")
    report = root.parents[1] / "data" / "raw" / "assembly_data_report.jsonl"
    report.unlink()
    assert run_registry._missing_load_reason("heldout_genera", root) is None
    _patch_main(monkeypatch, tmp_path / "out", {"heldout_genera": root})
    with pytest.raises(FileNotFoundError, match="is missing assembly report"):
        run_registry.main()
    assert not (tmp_path / "out" / "results.csv").is_file()


def test_unreadable_status_on_a_graph_directory_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If manifest status cannot be read, a directory that still looks built is an error."""
    import run_registry

    root = _built_heldout(tmp_path / "built")
    (root / "manifest.yaml").unlink()
    (root / "cdbg" / "metadata.yaml").unlink()
    assert run_registry._bench_manifest_status(root) is None
    assert not run_registry._bench_allows_missing(root)
    _patch_main(monkeypatch, tmp_path / "out", {"heldout_genera": root})
    with pytest.raises(FileNotFoundError, match="missing row is allowed only"):
        run_registry.main()
    assert not (tmp_path / "out" / "results.csv").is_file()



@pytest.mark.parametrize("status", ["garbage", "Built", "present", "missing", "complete"])
@pytest.mark.parametrize("lost", ["ground_truth", "report"])
def test_non_contract_only_bench_raises_when_an_artifact_is_lost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: str, lost: str
) -> None:
    """Only a clearly contract-only bench may be recorded as missing (R1'')."""
    import shutil

    import run_registry

    root = _contract_only(tmp_path / f"{status}-{lost}")
    (root / "manifest.yaml").write_text(
        f"bench: bacteria_species_20_heldout\nstatus: {status}\n", encoding="utf-8"
    )
    if lost == "ground_truth":
        shutil.rmtree(root / "ground_truth")
    else:
        report = root.parents[1] / "data" / "raw" / "assembly_data_report.jsonl"
        report.unlink()
    assert not run_registry._bench_allows_missing(root)
    _patch_main(monkeypatch, tmp_path / "out", {"heldout_genera": root})
    with pytest.raises(FileNotFoundError, match="missing row is allowed only"):
        run_registry.main()
    assert not (tmp_path / "out" / "results.csv").is_file()


@pytest.mark.parametrize("artifact", ["cfa", "cdbg", "cgt"])
@pytest.mark.parametrize("lost", ["ground_truth", "report"])
def test_contract_with_a_graph_raises_when_an_artifact_is_lost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, artifact: str, lost: str
) -> None:
    import shutil

    import run_registry

    root = _contract_only(tmp_path / f"contract-{artifact}-{lost}")
    (root / artifact).mkdir()
    if lost == "ground_truth":
        shutil.rmtree(root / "ground_truth")
    else:
        (root.parents[1] / "data" / "raw" / "assembly_data_report.jsonl").unlink()
    assert not run_registry._bench_allows_missing(root)
    _patch_main(monkeypatch, tmp_path / "out", {"heldout_genera": root})
    with pytest.raises(FileNotFoundError, match="missing row is allowed only"):
        run_registry.main()
    assert not (tmp_path / "out" / "results.csv").is_file()


def test_unreadable_manifest_without_a_contract_dir_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unreadable or missing status with no contract/ directory must raise (R1c)."""
    import run_registry

    root = tmp_path / "no-status"
    root.mkdir()
    assert run_registry._bench_manifest_status(root) is None
    assert not run_registry._bench_allows_missing(root)
    _patch_main(monkeypatch, tmp_path / "out", {"heldout_genera": root})
    with pytest.raises(FileNotFoundError, match="missing row is allowed only"):
        run_registry.main()
    assert not (tmp_path / "out" / "results.csv").is_file()


def test_contract_bench_with_identity_sha256_writes_missing_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """identity.sha256 is not a graph: MetaMetro writes it into every contract bench (R1 round 4)."""
    import run_registry

    root = _contract_only(tmp_path / "unbuilt")
    assert (root / "identity.sha256").is_file()
    assert run_registry._bench_allows_missing(root)
    assert not run_registry._has_graph_artifacts(root)
    assert run_registry._missing_load_reason("heldout_genera", root) == "bench not built: no cdbg"
    _patch_main(monkeypatch, tmp_path / "out", {"heldout_genera": root})
    run_registry.main()
    rows = list(csv.DictReader((tmp_path / "out" / "results.csv").open(encoding="utf-8")))
    assert rows and {row["status"] for row in rows} == {"missing"}
    assert {row["note"] for row in rows} == {"bench not built: no cdbg"}


def test_contract_status_without_a_contract_dir_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MetaMetro check.py rejects status contract without contract/; so do we."""
    import shutil

    import run_registry

    root = _contract_only(tmp_path / "no-contract-dir")
    shutil.rmtree(root / "contract")
    assert run_registry._bench_manifest_status(root) == "contract"
    assert not run_registry._bench_allows_missing(root)
    _patch_main(monkeypatch, tmp_path / "out", {"heldout_genera": root})
    with pytest.raises(FileNotFoundError, match="missing row is allowed only"):
        run_registry.main()
    assert not (tmp_path / "out" / "results.csv").is_file()


def test_unreadable_status_with_a_contract_dir_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unreadable status never becomes missing rows, even with contract/ (R1c-old)."""
    import run_registry

    root = _contract_only(tmp_path / "unreadable")
    (root / "manifest.yaml").write_text(": : not yaml [\n", encoding="utf-8")
    assert (root / "contract").is_dir()
    assert not any((root / name).exists() for name in ("cfa", "cdbg", "cgt"))
    assert run_registry._bench_manifest_status(root) is None
    assert not run_registry._bench_allows_missing(root)
    _patch_main(monkeypatch, tmp_path / "out", {"heldout_genera": root})
    with pytest.raises(FileNotFoundError, match="missing row is allowed only"):
        run_registry.main()
    assert not (tmp_path / "out" / "results.csv").is_file()
    (root / "manifest.yaml").unlink()
    assert run_registry._bench_manifest_status(root) is None
    assert not run_registry._bench_allows_missing(root)
