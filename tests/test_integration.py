"""Mandatory: integrative path (CLI -> run_pipeline -> JSON file)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from paragvae.cli import main

pytestmark = pytest.mark.mandatory


def test_cli_writes_output_file(mini_bench: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """-o writes the run's JSON to a file and nothing to stdout."""
    out = tmp_path / "result.json"
    assert main([str(mini_bench), "--max-epochs", "4", "--patience", "4", "-o", str(out)]) == 0
    assert capsys.readouterr().out == ""
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["ok"] is True
    assert payload["status"] == "ok"
    assert payload["input_path"] == str(mini_bench.resolve())
    assert len(payload["clusters"]) == payload["n_nodes"] == 205
    assert payload["metrics"]["f1"] > 0


def test_cli_cgt_vamb_to_file(mini_bench: Path, tmp_path: Path) -> None:
    out = tmp_path / "cgt.json"
    assert main([str(mini_bench / "cgt"), "--clustering", "vamb", "--max-epochs", "4", "-o", str(out)]) == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["input_kind"] == "cgt"
    assert payload["metrics"] is None
