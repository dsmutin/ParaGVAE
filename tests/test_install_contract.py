"""Mandatory: documented install creates the `paragvae` console script (#265)."""

from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

pytestmark = pytest.mark.mandatory


def test_pyproject_declares_paragvae_console_script(repo_root: Path) -> None:
    data = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    assert data["project"]["scripts"]["paragvae"] == "paragvae.cli:main"


def test_ci_install_script_installs_paragvae_editable(repo_root: Path) -> None:
    text = (repo_root / "scripts" / "ci_install_metametro.sh").read_text(encoding="utf-8")
    assert 'pip install -e "${REPO_ROOT}" --no-deps' in text


def test_cli_version_matches_version_file(repo_root: Path) -> None:
    expected = (repo_root / "VERSION").read_text(encoding="utf-8").strip()
    proc = subprocess.run(
        [sys.executable, "-m", "paragvae.cli", "--version"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert expected in proc.stdout
