#!/usr/bin/env python3
"""Run paragvae end to end on a tiny in-process MetaMetro bench and check the result."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from paragvae.cli import main  # noqa: E402
from paragvae.metametro_path import ensure_metametro  # noqa: E402

BENCH = "bubble_strain_3_n50"


def run() -> int:
    """Build the bench, run the CLI on it with the default gcn arm, and check the JSON."""
    ensure_metametro()
    from metametro.bench import build

    with tempfile.TemporaryDirectory(prefix="paragvae-toy-") as scratch:
        bench = Path(scratch) / BENCH
        bench.mkdir()
        build(BENCH, outdir=bench)
        out = Path(scratch) / "toy_result.json"
        code = main([str(bench), "--arm", "gcn", "--seed", "0", "-o", str(out)])
        if code != 0:
            return code
        payload = json.loads(out.read_text(encoding="utf-8"))
    expected = payload.get("status") == "ok" and payload.get("ok") is True
    expected = expected and payload.get("n_nodes") == 205 and payload.get("n_clusters") == 3
    expected = expected and isinstance(payload.get("metrics"), dict)
    if not expected:
        print("unexpected payload:", json.dumps(payload)[:2000], file=sys.stderr)
        return 1
    summary = {key: payload[key] for key in ("status", "ok", "arm", "clustering", "seed", "n_nodes", "n_edges", "epochs", "n_clusters", "cluster_sizes", "metrics")}
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
