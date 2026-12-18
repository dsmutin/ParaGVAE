"""Mandatory: recipe/meta.yaml stays aligned with environment.yml and README (#311)."""

from __future__ import annotations

from pathlib import Path

import pytest

pytestmark = pytest.mark.mandatory


def test_recipe_meta_yaml_dependencies_and_checkout_policy(repo_root: Path) -> None:
    recipe_path = repo_root / "recipe" / "meta.yaml"
    text = recipe_path.read_text(encoding="utf-8")
    assert 'load_file_contents("../VERSION")' in text
    assert (recipe_path.parent / "../VERSION").resolve() == (repo_root / "VERSION").resolve()
    for pkg in (
        "numpy",
        "scipy",
        "scikit-learn",
        "pyyaml",
        "pandas",
        "altair",
        "vl-convert-python",
        "gxx_linux-64",
        "cami-amber",
        "hdbscan",
    ):
        assert f"- {pkg} " in text, f"missing runtime dependency {pkg} in recipe/meta.yaml"
    assert "metametro" in text.lower()
    assert "checkout" in text.lower()

    readme = (repo_root / "README.md").read_text(encoding="utf-8")
    assert "checkout" in readme.lower()
    assert "recipe/meta.yaml" in readme
