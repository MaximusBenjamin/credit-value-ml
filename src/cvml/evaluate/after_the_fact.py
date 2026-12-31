"""Checks of a result that were chosen after it was seen.

::

    python -m cvml.evaluate.after_the_fact [--period holdout]

reads ``monthly_long_short.csv`` in ``results/dev`` or ``results/holdout`` and
writes ``after_the_fact.csv`` beside it. It needs no data file and no model.
**Nothing here is part of the decision rule, and no p-value is corrected for the
number of rows.**

The checks of the holdout were added on 31 December 2026, after the holdout was
read, so that the two months that carry much of its high-yield gap can be seen as
those of the development period can. They decide nothing. The holdout has no
``from_2010``.

One row per universe, pair of :data:`PAIRS` and check of :data:`CHECKS`, on the
bond-months that all four models score. Sharpe ratios and returns are per year.
``difference`` is the gap in Sharpe ratio, ``return_gap`` the gap in mean return,
which is not at equal risk, and ``summed_return_gap`` the plain sum of the monthly
return gaps. Each gap has its own two-sided p-value. The test needs months without
a hole, so ``without_two_months`` has none.
"""

import argparse
import logging
import math
import sys
from collections.abc import Sequence
from pathlib import Path

import polars as pl

from cvml import run_signals
from cvml.config import Config, load_config
from cvml.evaluate import compare, stats

__all__ = ["CHECKS", "HOLDOUT_TWO_MONTHS", "PAIRS", "TWO_MONTHS", "after_the_fact", "main"]

# The primary comparison, the other flexible model, and what classic least squares does.
PAIRS = (("m1", "l1"), ("m2", "l1"), ("m1", "l0"), ("l1", "l0"))
CHECKS = ("after_costs", "before_costs", "without_two_months", "from_2010")
# The two return months that add most to the gap of M1 over L1 in high yield.
TWO_MONTHS = ("2008-12", "2009-03")
HOLDOUT_TWO_MONTHS = ("2020-05", "2025-09")

_log = logging.getLogger(__name__)


def after_the_fact(
    monthly: pl.DataFrame, config: Config, period: str = "development"
) -> pl.DataFrame:
    """The checks chosen after the result, from the monthly returns of the main result.

    ``monthly`` is ``monthly_long_short.csv``: ``universe``, ``bonds``, ``model``,
    ``month`` (``YYYY-MM``), ``gross`` and ``ret`` (decimals per month). ``config``
    gives the settings of the test. ``period`` is ``development`` or ``holdout``, the
    period of ``monthly``. Returns one row per universe, pair of :data:`PAIRS` and
    check of :data:`CHECKS`, in the holdout all but ``from_2010``: ``universe``,
    ``arm``, ``against``,
    ``check``, ``n_months``, ``sharpe_arm``, ``sharpe_against``, ``difference``,
    ``p_value``, ``ci_low``, ``ci_high``, ``return_gap``, ``return_gap_p_value`` and
    ``summed_return_gap``. Sharpe ratios and return gaps are per year.
    """
    monthly = monthly.filter(bonds="all").sort("month")
    holdout = period == "holdout"
    kept = {
        "without_two_months": ~pl.col("month").is_in(HOLDOUT_TWO_MONTHS if holdout else TWO_MONTHS),
        "from_2010": pl.col("month") >= "2010-01",
    }
    checks = [check for check in CHECKS if not (holdout and check == "from_2010")]
    rows = []
    for universe in run_signals.UNIVERSES:
        for arm, against in PAIRS:
            for check in checks:
                column = "gross" if check == "before_costs" else "ret"
                a, b = (
                    monthly.filter(kept.get(check, pl.lit(True)), universe=universe, model=name)
                    for name in (arm, against)
                )
                rows.append(
                    {"universe": universe, "arm": arm, "against": against, "check": check}
                    | _gaps(a, b, column, config, tested=check != "without_two_months")
                )
    return pl.DataFrame(rows, infer_schema_length=None)


def _gaps(
    a: pl.DataFrame, b: pl.DataFrame, column: str, config: Config, *, tested: bool
) -> dict[str, object]:
    root_year = math.sqrt(stats.MONTHS_PER_YEAR)
    sharpe_a, sharpe_b = (stats.sharpe_ratio(t[column]) * root_year for t in (a, b))
    apart = (a[column] - b[column]).to_numpy()
    row: dict[str, object] = {
        "n_months": a.height,
        "sharpe_arm": sharpe_a,
        "sharpe_against": sharpe_b,
        "difference": sharpe_a - sharpe_b,
        **dict.fromkeys(("p_value", "ci_low", "ci_high")),
        "return_gap": float(apart.mean()) * stats.MONTHS_PER_YEAR,
        "return_gap_p_value": None,
        "summed_return_gap": float(apart.sum()),
    }
    if tested:
        month = pl.col("month").map_elements(run_signals.month_index, return_dtype=pl.Int64)
        net_a, net_b = (table.select(month=month, ret=column) for table in (a, b))
        gap = compare.sharpe_difference(net_a, net_b, config)
        row |= {name: getattr(gap, name) for name in ("p_value", "ci_low", "ci_high")}
        row["return_gap_p_value"] = stats.ewc(apart, config.statistics.ewc_scale).p_value
    return row


def main(argv: Sequence[str] | None = None, *, folder: Path | None = None) -> int:
    """Write ``after_the_fact.csv`` beside ``monthly_long_short.csv``.

    ``argv`` are the arguments, ``--period development`` (the default) or
    ``--period holdout``. ``folder`` holds that file and receives the table, by
    default the results of the period. Returns the exit code, 0. Raises
    :class:`OSError` without the file.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(prog="python -m cvml.evaluate.after_the_fact")
    run_signals.add_period_argument(parser)
    period = parser.parse_args(argv).period
    folder = folder or run_signals.results_dir(period)
    monthly = pl.read_csv(folder / "monthly_long_short.csv")
    table = after_the_fact(monthly, load_config(), period)
    table.write_csv(folder / "after_the_fact.csv", float_precision=10)
    _log.info("wrote %s (%d rows)", folder / "after_the_fact.csv", table.height)
    return 0


if __name__ == "__main__":
    sys.exit(main())
