"""Command-line entry for paragvae: one arm on a MetaMetro bench or a CGT."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from paragvae import __version__
from paragvae.baseline import ARMS, CLUSTERINGS, run_pipeline


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="paragvae",
        description=(
            "Train one ParaGVAE arm on a built MetaMetro bench directory or a CGT directory, "
            "cluster the embedding, and write the result as JSON."
        ),
    )
    parser.add_argument("input", nargs="?", help="built MetaMetro bench directory or CGT directory")
    parser.add_argument("-i", "--input", dest="input_option", metavar="INPUT", help="same as the positional INPUT")
    parser.add_argument("--arm", choices=ARMS, default="gcn", help="encoder arm (default: gcn)")
    parser.add_argument("--clustering", choices=CLUSTERINGS, default="kmeans", help="clustering (default: kmeans)")
    parser.add_argument(
        "--n-clusters",
        type=int,
        default=None,
        help="k for kmeans; default is the number of gold classes of a bench",
    )
    parser.add_argument("--seed", type=int, default=0, help="training and clustering seed (default: 0)")
    parser.add_argument("--max-epochs", type=int, default=60, help="training epochs (default: 60)")
    parser.add_argument("--patience", type=int, default=8, help="early-stopping patience (default: 8)")
    parser.add_argument("--lr", type=float, default=0.05, help="learning rate (default: 0.05)")
    parser.add_argument("-o", "--output", default="-", help="output path or - for stdout (default: -)")
    parser.add_argument("--version", action="store_true", help="print version and exit")
    return parser


def _check_output(output: str) -> None:
    """Fail before training when -o/--output cannot be written."""
    if output in {"", "-"}:
        return
    target = Path(output)
    if target.is_dir():
        raise IsADirectoryError(f"output path is a directory: {target}")
    parent = target.parent
    if not parent.is_dir():
        raise FileNotFoundError(f"output directory does not exist: {parent}")


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, run one arm, and write the JSON result.

    Returns 0 on success and 1 when the input or the output path cannot be
    used. Argument
    errors, including a missing input, exit with status 2.
    """
    parser = _parser()
    args = parser.parse_args(argv)
    if args.version:
        print(__version__)
        return 0
    if args.input and args.input_option and args.input != args.input_option:
        parser.error("give the input once, either positionally or with -i/--input")
    input_path = args.input or args.input_option
    if not input_path:
        parser.error("an input is required: a built MetaMetro bench directory or a CGT directory")
    try:
        _check_output(args.output)
        result = run_pipeline(
            input_path,
            arm=args.arm,
            clustering=args.clustering,
            n_clusters=args.n_clusters,
            seed=args.seed,
            max_epochs=args.max_epochs,
            patience=args.patience,
            lr=args.lr,
        )
    except (OSError, ValueError) as exc:
        print(f"paragvae: error: {exc}", file=sys.stderr)
        return 1
    text = json.dumps(result, indent=2)
    if args.output in {"", "-"}:
        print(text)
    else:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
