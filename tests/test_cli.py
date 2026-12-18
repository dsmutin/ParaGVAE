"""Mandatory: the paragvae command runs one arm on a bench and prints JSON (#245)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from paragvae import __version__
from paragvae.cli import main

pytestmark = pytest.mark.mandatory

FAST = ["--max-epochs", "4", "--patience", "4"]


def test_cli_version(capsys: pytest.CaptureFixture[str]) -> None:
    """--version prints the package version."""
    assert main(["--version"]) == 0
    assert capsys.readouterr().out.strip() == __version__


def test_cli_requires_an_input(capsys: pytest.CaptureFixture[str]) -> None:
    """Without an input the command is an argument error (exit 2), not a stub result."""
    with pytest.raises(SystemExit) as caught:
        main([])
    assert caught.value.code == 2
    assert "input is required" in capsys.readouterr().err


def test_cli_bench_to_stdout(mini_bench: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main([str(mini_bench), *FAST]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ok"
    assert payload["ok"] is True
    assert payload["arm"] == "gcn" and payload["seed"] == 0 and payload["clustering"] == "kmeans"
    assert payload["n_nodes"] == 205 and payload["n_clusters"] == 3
    assert payload["metrics"]["n_classes"] == 3


def test_cli_input_option_and_flags(mini_bench: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = ["-i", str(mini_bench), "--arm", "sage", "--seed", "1", "--clustering", "kmeans", "--n-clusters", "4", *FAST]
    assert main(args) == 0
    payload = json.loads(capsys.readouterr().out)
    assert (payload["arm"], payload["seed"], payload["n_clusters"]) == ("sage", 1, 4)


def test_cli_rejects_two_different_inputs(mini_bench: Path, tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as caught:
        main([str(mini_bench), "-i", str(tmp_path)])
    assert caught.value.code == 2


def test_cli_bad_input_returns_1(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main([str(tmp_path / "missing")]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "paragvae: error: input path does not exist" in captured.err


def test_cli_unknown_arm_is_an_argument_error(mini_bench: Path) -> None:
    with pytest.raises(SystemExit) as caught:
        main([str(mini_bench), "--arm", "nope"])
    assert caught.value.code == 2
