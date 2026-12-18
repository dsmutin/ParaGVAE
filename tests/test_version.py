"""Mandatory: version is defined once in VERSION."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from paragvae import __version__

pytestmark = pytest.mark.mandatory


def test_version_file_matches_package(repo_root: Path) -> None:
    """Package __version__ must equal the VERSION file and be strict X.Y.Z digits."""
    written = (repo_root / "VERSION").read_text(encoding="utf-8").strip()
    assert written == __version__
    assert re.fullmatch(r"\d+\.\d+\.\d+", written) is not None
