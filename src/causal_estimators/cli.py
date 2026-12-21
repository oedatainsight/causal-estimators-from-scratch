"""Command line: ``causal-estimators compare``.

Reads a CSV file of numbers with a header row, or simulates a study, runs
every estimator on it and prints the comparison table.

    causal-estimators compare study.csv --treatment treated --outcome spend
    causal-estimators compare --simulate --n 5000 --confounding 1.5 --seed 1
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections.abc import Sequence

import numpy as np

from .compare import METHODS, compare
from .simulate import simulate_confounded


def read_csv(
    path: str, treatment: str, outcome: str, covariates: Sequence[str] | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Load ``X``, ``t`` and ``y`` from a CSV file with a header row.

    Every value must be a number. The covariates default to every column
    other than the treatment and the outcome. Returns the covariate names
    alongside the arrays.
    """
    with open(path, newline="") as handle:
        reader = csv.reader(handle)
        try:
            header = [name.strip() for name in next(reader)]
        except StopIteration:
            raise ValueError(f"{path} is empty") from None
        records = [row for row in reader if row]

    if len(set(header)) != len(header):
        raise ValueError("column names must be unique")
    if covariates is None:
        covariates = [name for name in header if name not in (treatment, outcome)]
    wanted = [treatment, outcome, *covariates]
    missing = [name for name in wanted if name not in header]
    if missing:
        raise ValueError(f"no column named {', '.join(missing)}; the columns are {', '.join(header)}")
    if not covariates:
        raise ValueError("need at least one covariate column")

    values = np.empty((len(records), len(header)))
    for line, record in enumerate(records, start=2):
        if len(record) != len(header):
            raise ValueError(f"line {line} has {len(record)} values, expected {len(header)}")
        for j, cell in enumerate(record):
            try:
                values[line - 2, j] = float(cell)
            except ValueError:
                raise ValueError(
                    f"line {line}, column {header[j]}: {cell!r} is not a number"
                ) from None

    column = {name: j for j, name in enumerate(header)}
    X = values[:, [column[name] for name in covariates]]
    return X, values[:, column[treatment]], values[:, column[outcome]], list(covariates)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="causal-estimators")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser(
        "compare", help="run every estimator on one dataset and print a table"
    )
    run.add_argument("csv", nargs="?", help="CSV file with a header row")
    run.add_argument("--treatment", help="name of the 0/1 treatment column")
    run.add_argument("--outcome", help="name of the outcome column")
    run.add_argument(
        "--covariates", nargs="+", help="covariate columns (default: every other column)"
    )
    run.add_argument(
        "--methods",
        nargs="+",
        choices=list(METHODS),
        metavar="NAME",
        help="estimators to run (default: all): " + ", ".join(METHODS),
    )
    run.add_argument("--truth", type=float, help="true effect, if known")
    sim = run.add_argument_group("simulated data (instead of a CSV file)")
    sim.add_argument("--simulate", action="store_true", help="use simulate_confounded")
    sim.add_argument("--n", type=int, default=5_000)
    sim.add_argument("--ate", type=float, default=1.0)
    sim.add_argument("--confounding", type=float, default=1.0)
    sim.add_argument("--seed", type=int)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)

    truth = args.truth
    try:
        if args.simulate:
            if args.csv is not None:
                parser.error("give a CSV file or --simulate, not both")
            data = simulate_confounded(
                n=args.n, ate=args.ate, confounding=args.confounding, seed=args.seed
            )
            X, t, y = data.X, data.t, data.y
            if truth is None:
                truth = data.true_ate
        else:
            if args.csv is None or args.treatment is None or args.outcome is None:
                parser.error("give a CSV file with --treatment and --outcome, or --simulate")
            X, t, y, _ = read_csv(args.csv, args.treatment, args.outcome, args.covariates)
        table = compare(X, t, y, methods=args.methods, truth=truth)
    except (OSError, ValueError) as exc:
        print(f"causal-estimators: error: {exc}", file=sys.stderr)
        return 1

    print(table)
    return 0
