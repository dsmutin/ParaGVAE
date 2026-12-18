"""Mandatory: research/run_registry.py has no machine paths and runs without PYTHONPATH (#214)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.mandatory


def test_run_registry_help_without_pythonpath(repo_root: Path) -> None:
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    proc = subprocess.run(
        [sys.executable, str(repo_root / "research" / "run_registry.py"), "--help"],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--bench-root" in proc.stdout


def test_no_conda_pkgs_path_in_research_or_src(repo_root: Path) -> None:
    hits: list[str] = []
    for folder in ("research", "src"):
        for path in (repo_root / folder).rglob("*.py"):
            if "conda-pkgs" in path.read_text(encoding="utf-8"):
                hits.append(str(path.relative_to(repo_root)))
    assert hits == []
