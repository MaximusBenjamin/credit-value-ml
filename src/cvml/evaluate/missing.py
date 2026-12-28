"""What dropping bonds with missing accounts does to the flexible and the linear model.

:func:`compare_missing` compares M1 with L1 at equal risk in three settings:

* ``all``: trained and scored on every eligible row (arms ``m1``, ``l1``);
* ``complete``: trained and scored only on rows with every input
  (``m1-complete``, ``l1-complete``);
* ``noaccounts``: every row, models without the account inputs
  (``m1-noaccounts``, ``l1-noaccounts``).

Each is also shown on the rows that all three score, those of the ``complete``
arms, so that a difference there comes from the model and not from the universe.

A cell that lacks a portfolio in any return month of the signals, as a small
industry can, keeps its row and counts but has no Sharpe ratios. It never stops
the run.

Every number is a measurement with an interval, not a test of significance::

    table = compare_missing(load_panel(), signals)  # arm name -> cusip, month, signal

``python -m cvml.evaluate.missing [--period development]`` writes ``missing.csv``
from the signals of the long run.
"""

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl

from cvml.config import Config, load_config
from cvml.data.equity import FINANCIAL_FF17
from cvml.data.panel import load_panel
from cvml.evaluate.compare import sharpe_difference
from cvml.evaluate.main_result import return_months, testable
from cvml.portfolio.sorts import UNIVERSES, backtest, prepare
from cvml.run_signals import add_period_argument, load_signals, results_dir

__all__ = ["ARMS", "compare_missing", "main"]

# The arms of each training setting: the flexible model and the linear one.
ARMS = {
    "all": ("m1", "l1"),
    "complete": ("m1-complete", "l1-complete"),
    "noaccounts": ("m1-noaccounts", "l1-noaccounts"),
}
# The setting and the rows it is shown on. ``complete`` scores no other rows.
_CELLS = (
    ("all", "all_rows"),
    ("noaccounts", "all_rows"),
    ("all", "complete_rows"),
    ("complete", "complete_rows"),
    ("noaccounts", "complete_rows"),
)
# Financials are banks, insurers and other financial firms (``ff17num``).
_INDUSTRIES = {
    "all": pl.lit(True),
    "financial": pl.col("ff17num") == FINANCIAL_FF17,
    "other": pl.col("ff17num") != FINANCIAL_FF17,
}
_KEYS = ["cusip", "month"]
_SCHEMA = {
    "model": pl.String,
    "evaluated_on": pl.String,
    "industry": pl.String,
    "universe": pl.String,
    "bond_months": pl.Int64,
    "bond_months_lost": pl.Int64,
    "n_months": pl.Int64,
    **{name: pl.Float64 for name in ("sharpe_m1", "sharpe_l1", "difference", "ci_low", "ci_high")},
}


def compare_missing(
    panel: pl.DataFrame,
    signals: dict[str, pl.DataFrame],
    config: Config | None = None,
    period: str | None = None,
) -> pl.DataFrame:
    """M1 minus L1 in yearly net Sharpe ratio, by setting, rows, industry and universe.

    ``panel`` is the whole table of :func:`cvml.data.panel.load_panel` and
    ``signals`` maps every arm of :data:`ARMS` to a table with ``cusip``, ``month``
    (formation month) and ``signal``. A bond-month with a null signal is not scored.
    ``config`` defaults to the settings file. ``period`` is ``development``,
    ``holdout`` or nothing; with it, the return months of the signals must be all of
    its months.

    One row per cell: ``model`` (the training setting), ``evaluated_on`` (the rows
    shown), ``industry`` and ``universe``. ``bond_months`` counts the eligible
    bond-months scored that have a return month, and ``bond_months_lost`` those that
    the ``all`` arms score on all rows and this cell does not. ``n_months`` counts
    the return months with a portfolio. ``sharpe_m1``, ``sharpe_l1``,
    ``difference``, ``ci_low`` and ``ci_high`` are per year; they are null when those
    months are not all the return months of the signals, or are too few to test.

    Raises :class:`ValueError` on a signal without a bond-month in the panel, when
    the two models of a setting score different bond-months, when ``complete``
    scores a row that ``all`` does not, or when ``noaccounts`` and ``all`` differ.
    """
    config = config or load_config()
    book = prepare(panel, config)
    scored = {
        arm: signals[arm]
        .filter(pl.col("signal").is_not_null())
        .with_columns(pl.col("cusip").cast(pl.String), pl.col("month").cast(pl.Int64))
        for pair in ARMS.values()
        for arm in pair
    }
    industry = panel.select(pl.col("cusip").cast(pl.String), "month", "ff17num")
    _check_rows(scored, industry)
    months = return_months(book, scored.values(), period)
    complete_rows = scored[ARMS["complete"][0]].select(_KEYS)
    eligible = book.rows.filter("eligible").select(*_KEYS, "hy")

    rows: list[dict[str, object]] = []
    for name, wanted in _INDUSTRIES.items():
        members = industry.filter(wanted).select(_KEYS)
        reference = _count(eligible, scored[ARMS["all"][0]].join(members, on=_KEYS, how="semi"))
        for model, evaluated_on in _CELLS:
            tables = [scored[arm].join(members, on=_KEYS, how="semi") for arm in ARMS[model]]
            if evaluated_on == "complete_rows":
                tables = [table.join(complete_rows, on=_KEYS, how="semi") for table in tables]
            counts = _count(eligible, tables[0])
            m1, l1 = (backtest(book, table) for table in tables)
            for universe in UNIVERSES:
                rows.append(
                    {
                        "model": model,
                        "evaluated_on": evaluated_on,
                        "industry": name,
                        "universe": universe,
                        "bond_months": counts[universe],
                        "bond_months_lost": reference[universe] - counts[universe],
                        **_compare(m1.returns(universe), l1.returns(universe), months, config),
                    }
                )
    return pl.DataFrame(rows, schema=_SCHEMA)


def _check_rows(scored: dict[str, pl.DataFrame], panel_keys: pl.DataFrame) -> None:
    """Raise unless each setting scores the bond-months it says it does."""
    # The industry filter would drop such a row before the backtest could refuse it.
    for arm, table in scored.items():
        unknown = table.join(panel_keys, on=_KEYS, how="anti").height
        if unknown:
            raise ValueError(f"{arm}: {unknown} signals have no bond-month in the panel")
    keys = {model: scored[pair[0]].select(_KEYS).sort(_KEYS) for model, pair in ARMS.items()}
    for model, (flexible, linear) in ARMS.items():
        if not scored[linear].select(_KEYS).sort(_KEYS).equals(keys[model]):
            raise ValueError(f"{flexible} and {linear} score different bond-months")
    outside = keys["complete"].join(keys["all"], on=_KEYS, how="anti").height
    if outside:
        raise ValueError(f"{outside} bond-months of the complete arms are not in the all arms")
    if not keys["noaccounts"].equals(keys["all"]):
        raise ValueError("the noaccounts arms and the all arms score different bond-months")


def _count(eligible: pl.DataFrame, table: pl.DataFrame) -> dict[str, int]:
    """Eligible bond-months of ``table`` in each universe."""
    found = eligible.join(table.select(_KEYS), on=_KEYS, how="semi")["hy"]
    return {
        universe: int((found == high_yield).sum()) for universe, high_yield in UNIVERSES.items()
    }


def _compare(
    m1: pl.DataFrame, l1: pl.DataFrame, months: np.ndarray, config: Config
) -> dict[str, object]:
    """The months of the two portfolios and, when they have all, their Sharpe ratios."""
    cell: dict[str, object] = {"n_months": m1.height}
    if testable(m1, months):
        gap = sharpe_difference(m1, l1, config)
        cell |= {
            "sharpe_m1": gap.sharpe_a,
            "sharpe_l1": gap.sharpe_b,
            "difference": gap.difference,
            "ci_low": gap.ci_low,
            "ci_high": gap.ci_high,
        }
    return cell


def main(
    argv: Sequence[str] | None = None,
    *,
    listing_dir: Path | None = None,
    job_dir: Path | None = None,
) -> int:
    """Write ``missing.csv`` from the saved signals of the run.

    ``argv`` are the arguments, ``--period development`` or ``--period holdout``.
    ``listing_dir`` holds the signal listings and ``job_dir`` is the job folder; both
    default to those of the run. Returns the exit code, 0. Raises what
    :func:`compare_missing` and :func:`~cvml.run_signals.load_signals` raise.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(prog="python -m cvml.evaluate.missing")
    add_period_argument(parser)
    period = parser.parse_args(argv).period
    signals = {
        arm: load_signals(arm, "b", period, listing_dir=listing_dir, job_dir=job_dir)
        for pair in ARMS.values()
        for arm in pair
    }
    table = compare_missing(load_panel(), signals, period=period)
    folder = results_dir(period, job_dir)
    folder.mkdir(parents=True, exist_ok=True)
    table.write_csv(folder / "missing.csv", float_precision=10)
    return 0


if __name__ == "__main__":
    sys.exit(main())
