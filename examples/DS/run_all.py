#!/usr/bin/env python3
"""Run every error analysis and write the cross-graph index."""

from __future__ import annotations

import csv
import json
import runpy
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXAMPLES = ("strong100", "ont100m", "ont1b", "illumina", "phage", "spb_transit", "roxel")


def _load_associations(folder: Path) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    with (folder / "associations.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            out[row["feature"]] = {
                "n": float(row["n"]) if row["n"] != "" else float("nan"),
                "rho": float(row["rho"]) if row["rho"] != "" else float("nan"),
                "permutation_p": float(row["permutation_p"]) if row["permutation_p"] != "" else float("nan"),
            }
    return out


def _load_node_stats(folder: Path) -> dict[str, object]:
    b0_err: list[float] = []
    b1_err: list[float] = []
    iso_err: list[float] = []
    by_label: dict[str, list[float]] = {}
    n_with_neighbour = 0
    with (folder / "nodes.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            err = float(row["error"])
            label_name = row["label_name"]
            by_label.setdefault(label_name, []).append(err)
            if int(float(row["degree"])) == 0:
                iso_err.append(err)
            b_raw = row.get("boundary", "")
            if b_raw != "":
                b_val = float(b_raw)
                n_with_neighbour += 1
                if b_val == 0.0:
                    b0_err.append(err)
                elif b_val == 1.0:
                    b1_err.append(err)
    mean = lambda vals: (sum(vals) / len(vals)) if vals else float("nan")
    counts = Counter({k: len(v) for k, v in by_label.items()})
    top3_errs = [mean(by_label[k]) for k, _ in counts.most_common(3)]
    return {
        "n_with_neighbour": n_with_neighbour,
        "b0": mean(b0_err),
        "b1": mean(b1_err),
        "iso_err": mean(iso_err),
        "label_err": {k: mean(v) for k, v in by_label.items()},
        "top3_min_err": min(top3_errs) if top3_errs else float("nan"),
        "top3_max_err": max(top3_errs) if top3_errs else float("nan"),
    }


def _load_route_stats(folder: Path) -> dict[str, float]:
    cohesion: list[float] = []
    null_cohesion: list[float] = []
    with (folder / "routes.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            cohesion.append(float(row["cohesion"]))
            null_cohesion.append(float(row["null_cohesion"]))
    n = len(cohesion)
    return {
        "n_routes": n,
        "cohesion": (sum(cohesion) / n) if n else float("nan"),
        "null_cohesion": (sum(null_cohesion) / n) if n else float("nan"),
    }


def _index(root: Path = ROOT) -> str:
    rows = []
    summaries: dict[str, dict] = {}
    assoc: dict[str, dict[str, dict[str, float]]] = {}
    nodes: dict[str, dict[str, object]] = {}
    for name in EXAMPLES:
        folder = root / name
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        rows.append(summary)
        summaries[name] = summary
        assoc[name] = _load_associations(folder)
        nodes[name] = _load_node_stats(folder)
    spb_routes = _load_route_stats(root / "spb_transit")

    s_str = summaries["strong100"]
    s_o100 = summaries["ont100m"]
    s_ill = summaries["illumina"]
    s_spb = summaries["spb_transit"]

    n_str = nodes["strong100"]
    n_rox = nodes["roxel"]
    n_spb = nodes["spb_transit"]
    n_ill = nodes["illumina"]
    n_o100 = nodes["ont100m"]
    n_ph = nodes["phage"]

    a_str = assoc["strong100"]
    a_o100 = assoc["ont100m"]
    a_o1b = assoc["ont1b"]
    a_ill = assoc["illumina"]

    phage_t4_err = n_ph["label_err"].get("T4", float("nan"))

    lines = [
        "# Where the GCN is wrong",
        "",
        "Each folder trains the standard early-stopped GCN used in the benchmarks and marks a node wrong when its class is not the majority class of its cluster. Charts are Altair HTML and PNG.",
        "",
        "| Example | Nodes | Isolated | Error rate | Stable error | Contig F1 | ARI |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| [{row['name']}]({row['name']}/README.md) | {row['n']} | {row['n_isolated']} | "
            f"{row['error_rate']:.3f} | {row['stable_error_rate']:.3f} | {row['f1_seed0']:.3f} | {row['ari_seed0']:.3f} |"
        )
    lines.extend(
        [
            "",
            "Stable error counts nodes that are wrong for both seeds. The per-folder README has the degree bins, the label-boundary bins, and the Spearman table.",
            "",
            "Assembly graphs are Strong100, ONT 100M, ONT 1B, and Illumina. MetaMetro examples are the T-phage graph, the Saint Petersburg ground-transit graph, and the Roxel street graph.",
            "",
            "## What the errors line up with",
            "",
            "Class size is the strongest Spearman row on every graph except the phage graph, where sample colour is stronger and is itself a stand-in for class. Small classes are absorbed into the majority cluster. That is a property of the label frequencies and of k-means, not of degree.",
            "",
            (
                f"A label boundary (a neighbour with a different ground-truth class) raises the error rate on Strong100 "
                f"({n_str['b0']:.3f} if every neighbour agrees, {n_str['b1']:.3f} if every neighbour disagrees; "
                f"{n_str['n_with_neighbour']} nodes have a neighbour), on Roxel ({n_rox['b0']:.3f} vs {n_rox['b1']:.3f}), "
                f"and on the Saint Petersburg stops ({n_spb['b0']:.3f} vs {n_spb['b1']:.3f}). "
                f"On Illumina the boundary bins go the other way ({n_ill['b0']:.3f} vs {n_ill['b1']:.3f}), "
                f"and inside the three largest genomes the error rates sit between {n_ill['top3_min_err']:.3f} and {n_ill['top3_max_err']:.3f}, "
                f"so the boundary is not where that graph fails. ONT 100M has only {n_o100['n_with_neighbour']} nodes with a neighbour, "
                f"and the boundary correlation there does not beat a shuffle (permutation p {a_o100['boundary']['permutation_p']:.3f})."
            ),
            "",
            (
                f"Degree role (isolated, tip, path, branch) does not mark a shared failure mode. "
                f"Strong100 is mostly isolated ({s_str['n_isolated']} of {s_str['n']}) and those contigs are wrong "
                f"{n_str['iso_err']:.3f} of the time, about the same as tips and paths. "
                f"ONT 100M is {s_o100['n_isolated']} isolated nodes out of {s_o100['n']}. "
                f"ONT 1B and Illumina are connected and still wrong on about half or more of every degree bin."
            ),
            "",
            (
                f"Depth is not the failure mode. On Strong100 it is not a model input and rho is "
                f"{a_str['depth']['rho']:.3f} (permutation p {a_str['depth']['permutation_p']:.3f}). "
                f"Where the GCN does see depth, rho is {a_o100['depth']['rho']:.3f} on ONT 100M, "
                f"{a_o1b['depth']['rho']:.3f} on ONT 1B, and {a_ill['depth']['rho']:.3f} on Illumina. "
                f"The Illumina p-value is small because there are {s_ill['n']} nodes; the association is still tiny."
            ),
            "",
            (
                f"K-mer distance to the contig's own genome mean (a diagnostic that uses the labels) has rho "
                f"{a_str['kmer_distance_to_class_mean']['rho']:.3f}, "
                f"{a_o100['kmer_distance_to_class_mean']['rho']:.3f}, "
                f"{a_o1b['kmer_distance_to_class_mean']['rho']:.3f}, and "
                f"{a_ill['kmer_distance_to_class_mean']['rho']:.3f} on Strong100, ONT 100M, ONT 1B, and Illumina. "
                f"Composition outliers of a genome are somewhat harder. On Strong100 the model never sees that k-mer matrix."
            ),
            "",
            (
                f"The phage tensor gives the GCN only `out_degree`. T4 is almost entirely correct "
                f"(error {phage_t4_err:.3f}) and T5 and T7 are entirely wrong, even though T4 and T5 have nearly the same mean degree. "
                f"Coverage, GC, and length correlations follow the genome, which the model cannot see. See `phage/README.md`."
            ),
            "",
            (
                f"Saint Petersburg k-means returns bus and nothing else: the error rate {s_spb['error_rate']:.3f} is the fraction of non-bus stops. "
                f"Those numbers are from 2026-09-24 (commit 3bfbf12), pre-0.23 `data/work` layout, and have not been rerun on `ground_truth/`. "
                f"The current loader reads transport type and route from `ground_truth/` via `load_bench_states` / `load_bench_gold`, not from `colors.tsv` or CGT colours. "
                f"Route gold is not the training target. Across {int(spb_routes['n_routes'])} routes with at least 8 stops, "
                f"the fraction of stops that share one cluster averages {spb_routes['cohesion']:.3f}, "
                f"against {spb_routes['null_cohesion']:.3f} for a size-matched shuffle of the same clusters. "
                f"Routes are tighter than chance and are still split. See `spb_transit/README.md`."
            ),
            "",
            "Roxel predicts road type from longitude and latitude. Those numbers are from 2026-09-24 (commit 3bfbf12), pre-0.23 `data/work` layout, and have not been rerun on `ground_truth/`. The current loader takes road type from `ground_truth/` `type` via `load_bench_states`, not leftover CGT `node_labels`. A default build leaves the node colour matrix empty of gold. Street names are the `name` gold (`edge_targets`), not edge colours, and are not scored. The stored names `unclassified` and `Unclassified` are kept as two classes. Errors concentrate where a vertex meets a different road type.",
            "",
            "A later analyze run will write `provenance.txt` beside the example; the committed 2026-09-24 folders do not include that file.",
            "",
        ]
    )
    rendered = "\n".join(lines)
    (root / "README.md").write_text(rendered, encoding="utf-8")
    return rendered


def main() -> None:
    """Execute each `analyze.py`, then write `examples/DS/README.md`."""
    for name in EXAMPLES:
        print(f"=== {name} ===", flush=True)
        runpy.run_path(str(ROOT / name / "analyze.py"), run_name="__main__")
    _index()


if __name__ == "__main__":
    sys.exit(main())
