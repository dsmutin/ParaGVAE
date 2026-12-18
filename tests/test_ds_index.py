"""Mandatory: examples/DS/run_all.py computes index numbers from data, not literals (#236)."""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
from pathlib import Path

import pytest

pytestmark = pytest.mark.mandatory


def _load_run_all(repo_root: Path):
    spec = importlib.util.spec_from_file_location("ds_run_all", repo_root / "examples" / "DS" / "run_all.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_run_all_has_no_hardcoded_index_numbers(repo_root: Path) -> None:
    source = (repo_root / "examples" / "DS" / "run_all.py").read_text(encoding="utf-8")
    forbidden = ("0.232", "0.702", "0.370", "0.838", "0.131", "0.641", "0.582", "0.350", "-0.015", "0.632")
    found = [token for token in forbidden if re.search(re.escape(token), source)]
    assert found == []


def test_index_reads_from_summary_and_csvs(repo_root: Path, tmp_path: Path) -> None:
    ds_root = repo_root / "examples" / "DS"
    mod = _load_run_all(repo_root)
    for name in mod.EXAMPLES:
        dest = tmp_path / name
        dest.mkdir()
        for fname in ("summary.json", "associations.csv", "nodes.csv", "routes.csv"):
            src = ds_root / name / fname
            if src.is_file():
                shutil.copy2(src, dest / fname)

    rendered = mod._index(tmp_path)
    assert rendered == (ds_root / "README.md").read_text(encoding="utf-8")

    # Mutate strong100 summary and depth rho to verify dynamic rendering
    s_path = tmp_path / "strong100" / "summary.json"
    summary = json.loads(s_path.read_text(encoding="utf-8"))
    summary["n_isolated"] = 123
    s_path.write_text(json.dumps(summary), encoding="utf-8")

    a_path = tmp_path / "strong100" / "associations.csv"
    a_text = a_path.read_text(encoding="utf-8").replace("-0.01487916631563505", "-0.421")
    a_path.write_text(a_text, encoding="utf-8")

    mutated = mod._index(tmp_path)
    assert "123 of 852" in mutated
    assert "rho is -0.421" in mutated
