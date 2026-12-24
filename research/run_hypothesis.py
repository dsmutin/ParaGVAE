#!/usr/bin/env python3
"""Run one hypothesis folder: ``python research/run_hypothesis.py feature_source``."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from paragvae.cache import save_study  # noqa: E402
from paragvae.colourings_used import write_colourings_yaml  # noqa: E402
from paragvae.plots import save_charts  # noqa: E402
from paragvae.study import Arm, amber_mode, arm_colour_matrix_and_meta, arm_is_redundant, run_arm  # noqa: E402
from paragvae.suite import arms_for, load_config, load_graphs  # noqa: E402


def write_provenance(dest: Path, hypothesis: str, config: dict, *, dirty: str | None = None) -> None:
    """Record the command, package versions, and checkouts next to a benchmark."""
    from paragvae.run_record import write_run_provenance

    payload = dict(config)
    payload.setdefault("amber", "auto")
    footer = [f"vaegbin_data: {config['vaegbin_data']}", "colourings_file: colourings.yaml"]
    write_run_provenance(
        dest,
        command=f"python research/run_hypothesis.py {hypothesis}",
        config=payload,
        header=[f"hypothesis: {hypothesis}"],
        footer=footer,
        repo_root=ROOT,
        dirty=dirty,
    )


def _summarize_arm_metadata(dataset_meta: dict[str, dict]) -> dict[str, dict]:
    """Summarize per-arm colouring metadata without hiding per-dataset differences."""
    per_arm: dict[str, dict[str, dict]] = {}
    for ds_name, ds_info in dataset_meta.items():
        for arm_name, entry in (ds_info.get("arms") or {}).items():
            per_arm.setdefault(arm_name, {})[ds_name] = entry

    summary: dict[str, dict] = {}
    for arm_name, by_ds in per_arm.items():
        values = list(by_ds.values())
        if len(values) == 1 or all(v == values[0] for v in values[1:]):
            summary[arm_name] = dict(values[0])
        else:
            summary[arm_name] = {
                "colouring_set": sorted({str(v["colouring_set"]) for v in values}),
                "by_dataset": dict(by_ds),
            }
    return summary


def main(hypothesis: str, graphs=None, config=None, *, colourings=None) -> Path:
    """Write ``benchmark/<hypothesis>/results.csv`` and ``colourings.yaml``, returning the CSV path."""
    config = dict(config or load_config())
    from paragvae.run_record import working_tree_dirty

    dirty = working_tree_dirty(ROOT)
    if graphs is None:
        graphs = load_graphs(config)
        for graph in graphs:
            save_study(graph)
    chosen_colourings = colourings if colourings is not None else config.get("colourings")
    if hypothesis == "coloring" and chosen_colourings is not None:
        config["colourings"] = chosen_colourings
        arms = arms_for(
            hypothesis,
            int(config["max_epochs"]),
            int(config["patience"]),
            float(config["lr"]),
            colourings=chosen_colourings,
        )
    else:
        arms = arms_for(hypothesis, int(config["max_epochs"]), int(config["patience"]), float(config["lr"]))
    mode = amber_mode(config.get("amber", "auto"))
    rows = []
    bench = ROOT / "benchmark" / hypothesis
    skipped = []
    dataset_colouring_meta: dict[str, dict] = {}
    dataset_origins: dict[str, str] = {}
    for graph in graphs:
        origin: str | None = None
        if hasattr(graph, "bench_dir") and hasattr(graph, "name"):
            origin = f"metametro_bench:{graph.bench_dir}" if graph.bench_dir is not None else "local_non_bench"
            dataset_origins[str(graph.name)] = origin
            dataset_colouring_meta.setdefault(str(graph.name), {"origin": origin, "arms": {}})
        for arm in arms:
            if arm_is_redundant(graph, arm):
                skipped.append({"dataset": graph.name, "arm": arm.arm, "reason": "same features as knn_vae"})
                print(f"{graph.name} {arm.arm} skipped: same features as knn_vae", flush=True)
                continue
            if isinstance(arm, Arm) and hasattr(graph, "bench_dir"):
                _mat, source, entries = arm_colour_matrix_and_meta(graph, arm)
                dataset_colouring_meta[str(graph.name)]["arms"][arm.arm] = {
                    "colouring_set": source,
                    "requested": list(arm.colourings),
                    "colourings_used": entries,
                }
            for seed in config["seeds"]:
                job = bench / "jobs" / f"{graph.name}_{arm.arm}_{seed}"
                row = run_arm(graph, arm, int(seed), work=job, amber=mode)
                rows.append(row)
                print(
                    f"{row['dataset']} {row['arm']} seed={row['seed']} "
                    f"epochs={row['epochs_ran']} f1={row['f1']} ari={row['ari']} amber_f1={row['amber_f1']}",
                    flush=True,
                )
    bench.mkdir(parents=True, exist_ok=True)
    if skipped:
        with (bench / "skipped.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["dataset", "arm", "reason"])
            writer.writeheader()
            writer.writerows(skipped)
    if not rows:
        raise RuntimeError(f"no arms ran for {hypothesis}")
    dest = bench / "results.csv"
    fields = list(rows[0])
    with dest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    write_colourings_yaml(
        bench,
        hypothesis=hypothesis,
        arms=_summarize_arm_metadata(dataset_colouring_meta),
        datasets=dataset_colouring_meta,
        dataset_origins=dataset_origins,
    )
    save_charts(rows, bench)
    write_provenance(bench, hypothesis, config, dirty=dirty)
    return dest


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one ParaGVAE hypothesis benchmark.")
    parser.add_argument("hypothesis", help="Hypothesis name (e.g. feature_source, loss, coloring).")
    parser.add_argument(
        "--colourings",
        action="append",
        default=None,
        help="Colouring set for the coloring hypothesis (repeatable, e.g. --colourings a --colourings a+b).",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = _parse_args()
    print(main(args.hypothesis, colourings=args.colourings))
