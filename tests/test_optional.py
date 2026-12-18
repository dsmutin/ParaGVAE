"""Optional tests (release / workflow_dispatch)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from paragvae.graphs import load_metametro_bench
from paragvae.metametro_path import ensure_metametro
from paragvae.models.arch import train_architecture

pytestmark = pytest.mark.optional


def test_optional_toy_example_runs_end_to_end(repo_root: Path) -> None:
    """Run examples/toy/run.py end to end and verify its JSON payload."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in [str(repo_root / "src"), env.get("PYTHONPATH", "")] if p
    )
    proc = subprocess.run(
        [sys.executable, str(repo_root / "examples" / "toy" / "run.py")],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["status"] == "ok"
    assert payload["ok"] is True
    assert payload["n_nodes"] == 205
    assert payload["n_clusters"] == 3
    assert isinstance(payload["metrics"]["f1"], float)
    assert 0.0 <= payload["metrics"]["f1"] <= 1.0


@pytest.mark.parametrize("arch", ["mixhop", "jknet", "gps", "unet", "han", "diffpool"])
def test_optional_sota_encoders_train_on_inprocess_bench(tmp_path: Path, arch: str) -> None:
    """Train each SOTA encoder on a real in-process MetaMetro bench."""
    ensure_metametro()
    from metametro.bench import build

    outdir = tmp_path / f"b3_{arch}"
    build("bubble_strain_3_n50", outdir=outdir)
    graph = load_metametro_bench(outdir)
    indptr = np.asarray(graph.cgt.indptr, dtype=np.int64)
    indices = np.asarray(graph.cgt.indices, dtype=np.int64)
    out = train_architecture(
        architecture=arch,
        features=graph.vae_features,
        indptr=indptr,
        indices=indices,
        n_layers=2,
        hidden=16,
        latent=8,
        seed=0,
        max_epochs=5,
        patience=3,
        lr=0.05,
    )
    out0 = train_architecture(
        architecture=arch,
        features=graph.vae_features,
        indptr=indptr,
        indices=indices,
        n_layers=2,
        hidden=16,
        latent=8,
        seed=0,
        max_epochs=0,
        patience=3,
        lr=0.05,
    )
    emb = np.asarray(out.embedding)
    emb0 = np.asarray(out0.embedding)
    assert out.epochs_ran >= 1
    assert emb.shape == (graph.vae_features.shape[0], 8)
    assert np.isfinite(emb).all()
    assert not np.allclose(emb, emb0)
