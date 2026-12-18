"""Mandatory: every examples/DS script and lib._save_chart imports cleanly (#285)."""

from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.mandatory


def test_ds_lib_exposes_save_chart(repo_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ds_dir = str(repo_root / "examples" / "DS")
    src_dir = str(repo_root / "src")
    monkeypatch.syspath_prepend(src_dir)
    monkeypatch.syspath_prepend(ds_dir)
    sys.modules.pop("lib", None)
    mod = importlib.import_module("lib")
    assert callable(mod.save_chart)
    assert mod._save_chart is mod.save_chart


def test_all_ds_example_scripts_import_cleanly(repo_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ds_root = repo_root / "examples" / "DS"
    monkeypatch.syspath_prepend(str(repo_root / "src"))
    monkeypatch.syspath_prepend(str(ds_root))
    scripts = sorted(ds_root.glob("*/analyze.py")) + [ds_root / "run_all.py"]
    assert len(scripts) == 8
    for script in scripts:
        mod_name = f"ds_import_check_{script.parent.name}_{script.stem}"
        sys.modules.pop("lib", None)
        sys.modules.pop("load", None)
        spec = importlib.util.spec_from_file_location(mod_name, script)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        assert hasattr(module, "main")
