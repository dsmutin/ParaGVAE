"""Shared pytest fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def repo_root() -> Path:
    """Return the repository root (directory that contains VERSION)."""
    return ROOT


def _build_bench(tmp_path_factory: pytest.TempPathFactory, name: str) -> Path:
    from paragvae.metametro_path import ensure_metametro

    ensure_metametro()
    from metametro.bench import build

    outdir = tmp_path_factory.mktemp("cli-benches") / name
    outdir.mkdir()
    build(name, outdir=outdir)
    return outdir


@pytest.fixture(scope="session")
def mini_bench(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Built in-process MetaMetro bench with gold: 205 unitigs, 3 taxa."""
    return _build_bench(tmp_path_factory, "bubble_strain_3_n50")


@pytest.fixture(scope="session")
def mini_bench_without_gold(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Built in-process MetaMetro bench (3 unitigs) whose ground_truth/ has genome tables but no taxon_nodes.tsv."""
    return _build_bench(tmp_path_factory, "mock_chain")
