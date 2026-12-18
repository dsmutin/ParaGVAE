"""Mandatory: bad output paths, bad YAML inputs, and bad run options fail early and cleanly (0.9.1)."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from paragvae import cli
from paragvae.baseline import run_pipeline

pytestmark = pytest.mark.mandatory

FAST = ["--max-epochs", "3", "--patience", "3"]


@pytest.fixture
def no_training(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Replace run_pipeline with a counter, so a call means training would have started."""
    calls: list[int] = []

    def spy(*args, **kwargs):
        calls.append(1)
        raise AssertionError("run_pipeline must not start when -o cannot be written")

    monkeypatch.setattr(cli, "run_pipeline", spy)
    return calls


def test_cli_missing_output_directory_fails_before_training(
    tmp_path: Path, no_training: list[int], capsys: pytest.CaptureFixture[str]
) -> None:
    code = cli.main(["/nonexistent-bench", "-o", str(tmp_path / "no-such-dir" / "out.json")])
    assert code == 1
    assert no_training == []
    err = capsys.readouterr().err
    assert "paragvae: error: output directory does not exist" in err
    assert "Traceback" not in err


def test_cli_output_that_is_a_directory_fails_before_training(
    tmp_path: Path, no_training: list[int], capsys: pytest.CaptureFixture[str]
) -> None:
    code = cli.main(["/nonexistent-bench", "-o", str(tmp_path)])
    assert code == 1
    assert no_training == []
    assert "output path is a directory" in capsys.readouterr().err


def test_cli_good_output_path_still_runs(mini_bench: Path, tmp_path: Path) -> None:
    out = tmp_path / "ok.json"
    assert cli.main([str(mini_bench), *FAST, "-o", str(out)]) == 0
    assert out.is_file()


@pytest.mark.parametrize("which", ["manifest", "metadata"])
@pytest.mark.parametrize("content", ["bench: [unclosed\n  status: : :\n", "- a\n- b\n"])
def test_cli_bad_yaml_input_exits_1_without_traceback(
    mini_bench: Path, tmp_path: Path, which: str, content: str, capsys: pytest.CaptureFixture[str]
) -> None:
    bench = tmp_path / "bench"
    shutil.copytree(mini_bench, bench)
    if which == "manifest":
        target, arg = bench / "manifest.yaml", bench
    else:
        target, arg = bench / "cgt" / "metadata.yaml", bench / "cgt"
    target.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match="YAML"):
        run_pipeline(arg)
    code = cli.main([str(arg), *FAST])
    captured = capsys.readouterr()
    assert code == 1
    assert captured.out == ""
    assert "paragvae: error:" in captured.err and "YAML" in captured.err
    assert "Traceback" not in captured.err


@pytest.mark.parametrize("clustering", ["vamb", "hdbscan"])
def test_n_clusters_is_rejected_for_vamb_and_hdbscan(
    mini_bench: Path, clustering: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(ValueError, match="only applies to kmeans"):
        run_pipeline(mini_bench, clustering=clustering, n_clusters=3)
    assert cli.main([str(mini_bench), "--clustering", clustering, "--n-clusters", "3", *FAST]) == 1
    assert "only applies to kmeans" in capsys.readouterr().err


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"lr": float("nan")}, "lr must be"),
        ({"lr": float("inf")}, "lr must be"),
        ({"lr": 0.0}, "lr must be"),
        ({"lr": -0.1}, "lr must be"),
        ({"max_epochs": 0}, "max_epochs must be"),
        ({"patience": 0}, "patience must be"),
    ],
)
def test_run_options_are_validated(mini_bench: Path, kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        run_pipeline(mini_bench, **kwargs)


def test_cli_lr_nan_and_max_epochs_zero_exit_1(mini_bench: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main([str(mini_bench), "--lr", "nan"]) == 1
    assert "lr must be" in capsys.readouterr().err
    assert cli.main([str(mini_bench), "--max-epochs", "0"]) == 1
    assert "max_epochs must be" in capsys.readouterr().err
