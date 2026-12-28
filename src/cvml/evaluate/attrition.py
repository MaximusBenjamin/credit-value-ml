"""What leaving out the returns of bonds that vanish does to the comparison.

The main table has no return for a bond without a row in the next month.
:func:`compare_attrition` repeats M1 minus L1 with two ways of filling it in from
the daily panel:

* ``next_price``: the return to the bond's next price, if that comes within six
  months, all of it in the first month;
* ``never_back``: that too, and a bond with no later price at all earns nothing
  over Treasuries if it is investment grade or near maturity, and -30% otherwise.
  This is an assumption for a bound, not an estimate and not a result.

Only the return over Treasuries (``ret``) and the drift of the weights are filled
in; the other return measures stay as in the main table. ::

    table = compare_attrition(load_panel(), signals)  # arm name -> cusip, month, signal
    attrition_note(table, "hy")  # None, or what to say beside the verdict

``python -m cvml.evaluate.attrition [--period development]`` writes
``attrition.csv`` from the signals of the long run.
"""

import argparse
import logging
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray

from cvml.config import Config, Period, load_config
from cvml.data.calendar import GAP, GONE, account, month_index, next_month_status, returns_locked
from cvml.data.daily import next_prices
from cvml.data.panel import load_panel
from cvml.evaluate import stats
from cvml.evaluate.compare import sharpe_difference
from cvml.evaluate.decompose_report import beside_verdict
from cvml.portfolio.sorts import CARRY_MONTHS, UNIVERSES, Backtest, Book, backtest, prepare
from cvml.run_signals import add_period_argument, load_signals, results_dir

__all__ = [
    "ARMS",
    "VARIANTS",
    "attrition_counts",
    "attrition_note",
    "compare_attrition",
    "main",
    "vanished_returns",
]

# The flexible model and the linear one: the primary comparison.
ARMS = ("m1", "l1")
# The main table first.
VARIANTS = ("main", "next_price", "never_back")

# A bond's next price counts when it comes within this many calendar months.
NEXT_PRICE_MONTHS = 6
# The Treasury return to set it against is the median of bonds whose duration is
# at most this many years from the bond's own.
DURATION_WINDOW_YEARS = 0.5
# The excess return assumed for a bond that is never priced again, unless it is
# investment grade or has at most this many years left, when it is 0.
NEVER_BACK_EXCESS = -0.30
NEAR_MATURITY_YEARS = 1.15

_KEYS = ["cusip", "month"]


def vanished_returns(
    panel: pl.DataFrame, path: Path | None = None, config: Config | None = None
) -> pl.DataFrame:
    """The bond-months without a row in the next month, and the returns to fill in.

    ``panel`` is the whole table of :func:`cvml.data.panel.load_panel`, ``path`` a
    daily panel file (by default the pinned one) and ``config`` defaults to the
    settings file. Months whose next return is locked are left out.

    Returns ``cusip``, ``month``, ``hy``, ``eligible``, ``cs``, ``outcome``,
    ``excess`` and ``total``. ``outcome`` is that of
    :func:`cvml.data.daily.next_prices`, or ``no_return`` for a price that was found
    but gives no excess return: there is no price on ``dt_e``, or the bond has no
    duration to match a Treasury return to. ``excess`` (over Treasuries) and
    ``total`` are decimals, not per month: a found price can be several months later.
    They are filled for ``found`` and ``never`` rows, else null.

    The duration matched is the bond's newest of the row's month and the
    :data:`~cvml.portfolio.sorts.CARRY_MONTHS` months before it.
    """
    config = config or load_config()
    rows = panel.select(
        pl.col("cusip").cast(pl.String), "month", "hy", "eligible", "cs", "md_dur", "tmat", "dt_e"
    )
    # A bond without a duration this month is often one in trouble, which the bound
    # is there for: take its last known one.
    dated = pl.when(pl.col("md_dur").is_not_null()).then("month").forward_fill()
    rows = rows.with_columns(
        md_dur=pl.when(
            pl.col("month") - dated.over("cusip", order_by="month") <= CARRY_MONTHS
        ).then(pl.col("md_dur").forward_fill().over("cusip", order_by="month"))
    )
    status = next_month_status(panel).select("cusip", "month", "status")
    joined = rows.join(status, on=_KEYS, how="left", validate="1:1")
    account("vanished bonds: statuses", rows.height, joined.height)
    gone = joined.filter(
        pl.col("status").is_in([GAP, GONE]) & ~returns_locked(pl.col("month") + 1, config)
    )
    prices = next_prices(gone.select("cusip", "month", "dt_e"), NEXT_PRICE_MONTHS, path, config)
    found = gone.join(prices, on=_KEYS, how="left", validate="1:1", maintain_order="left")
    account("vanished bonds: next prices", gone.height, found.height)

    # A bond that is never priced again is set against the first month alone.
    end = found.select(
        pl.when(pl.col("outcome") == "found")
        .then(month_index("price_day"))
        .when(pl.col("outcome") == "never")
        .then(pl.col("month") + 1)
        .otherwise("month")
    ).to_series()
    treasury = _treasury_returns(
        panel,
        found["month"].to_numpy(),
        end.to_numpy(),
        found["md_dur"].cast(pl.Float64).to_numpy(),
    )
    priced = pl.col("outcome") == "found"
    never = pl.col("outcome") == "never"
    near = (pl.col("tmat") <= NEAR_MATURITY_YEARS).fill_null(False)
    assumed = pl.when(pl.col("hy").fill_null(False) & ~near).then(NEVER_BACK_EXCESS).otherwise(0.0)
    result = found.with_columns(treasury=pl.Series(treasury, nan_to_null=True)).with_columns(
        excess=pl.when(priced).then(pl.col("ret") - pl.col("treasury")).when(never).then(assumed)
    )
    result = result.with_columns(
        # Without a duration the assumed return stands in for the total one.
        total=pl.when(priced & pl.col("excess").is_not_null())
        .then("ret")
        .when(never)
        .then(pl.col("excess") + pl.col("treasury").fill_null(0.0)),
        outcome=pl.when(priced & pl.col("excess").is_null())
        .then(pl.lit("no_return"))
        .otherwise("outcome"),
    )
    return result.select(*_KEYS, "hy", "eligible", "cs", "outcome", "excess", "total")


def compare_attrition(
    panel: pl.DataFrame,
    signals: dict[str, pl.DataFrame],
    path: Path | None = None,
    config: Config | None = None,
) -> pl.DataFrame:
    """M1 minus L1 in yearly net Sharpe ratio, by variant and universe, with its test.

    ``panel`` is the whole table of :func:`cvml.data.panel.load_panel`, ``signals``
    maps the arms of :data:`ARMS` to tables with ``cusip``, ``month`` (formation
    month) and ``signal``, ``path`` is a daily panel file and ``config`` defaults to
    the settings file.

    One row per variant of :data:`VARIANTS` and universe. ``returns_m1`` and
    ``returns_l1`` count the bond-month returns the two portfolios use.
    ``n_months``, ``sharpe_m1``, ``sharpe_l1``, ``difference``, ``ci_low``,
    ``ci_high`` and ``p_value`` are those of
    :func:`cvml.evaluate.compare.sharpe_difference`, per year. ``adjusted_p_value``
    is after Holm over the universes of one variant, as in the decision rule.
    ``sign_changed`` says that the gap is positive here and not in ``main``, or the
    other way round; ``significance_changed`` the same of an adjusted p-value at most
    the significance level.
    """
    config = config or load_config()
    book = prepare(panel, config)
    vanished = vanished_returns(panel, path, config)
    fills = {
        "main": vanished.clear(),
        "next_price": vanished.filter(outcome="found"),
        "never_back": vanished,
    }
    rows: list[dict[str, object]] = []
    for variant in VARIANTS:
        filled = _filled(book, fills[variant])
        m1, l1 = (backtest(filled, signals[arm]) for arm in ARMS)
        gaps = [
            sharpe_difference(m1.returns(universe), l1.returns(universe), config)
            for universe in UNIVERSES
        ]
        adjusted = stats.holm([gap.p_value for gap in gaps])
        for universe, gap, p_value in zip(UNIVERSES, gaps, adjusted, strict=True):
            rows.append(
                {
                    "variant": variant,
                    "universe": universe,
                    "returns_m1": _returns_used(m1, universe),
                    "returns_l1": _returns_used(l1, universe),
                    "n_months": gap.n_months,
                    "sharpe_m1": gap.sharpe_a,
                    "sharpe_l1": gap.sharpe_b,
                    "difference": gap.difference,
                    "ci_low": gap.ci_low,
                    "ci_high": gap.ci_high,
                    "p_value": gap.p_value,
                    "adjusted_p_value": float(p_value),
                }
            )
    table = pl.DataFrame(rows)
    positive = pl.col("difference") > 0
    significant = pl.col("adjusted_p_value") <= config.decision.significance
    # The main table's rows come first, so the first of a universe is its own.
    return table.with_columns(
        sign_changed=positive != positive.first().over("universe"),
        significance_changed=significant != significant.first().over("universe"),
    )


def attrition_note(table: pl.DataFrame, universe: str) -> str | None:
    """What the verdict of one universe must say about vanished bonds, or None.

    ``table`` is that of :func:`compare_attrition` and ``universe`` is ``ig`` or
    ``hy``. The text is a clause for the sentence of the verdict, given when the sign
    or the significance of the gap changes under a variant.
    """
    rows = {row["variant"]: row for row in table.filter(universe=universe).to_dicts()}
    changes = []
    for variant in VARIANTS[1:]:
        row = rows[variant]
        what = [name for name in ("sign", "significance") if row[f"{name}_changed"]]
        if what:
            changes.append(
                f"the {' and the '.join(what)} under {variant} "
                f"({row['difference']:+.2f}, adjusted p {row['adjusted_p_value']:.3f})"
            )
    if not changes:
        return None
    main = rows["main"]
    return (
        f"filling in the returns of vanished bonds changes {' and '.join(changes)}, against "
        f"{main['difference']:+.2f}, adjusted p {main['adjusted_p_value']:.3f}, in the main table"
    )


def attrition_counts(
    panel: pl.DataFrame, vanished: pl.DataFrame, period: Period, config: Config | None = None
) -> pl.DataFrame:
    """Eligible bond-months that vanish, and those right after a default.

    ``panel`` is the whole table of :func:`cvml.data.panel.load_panel`, ``vanished``
    that of :func:`vanished_returns`, ``period`` the return months to count (the
    month after the row) and ``config`` defaults to the settings file.

    Returns ``universe``, ``rows``, ``kind``, ``bond_months`` and ``median_spread``
    (of the row's ``cs``, a decimal; null where it is locked). ``rows`` is
    ``vanished``, with the outcome as ``kind``, or ``after_default``: the month
    before the row is in default, and ``kind`` is that row's ``ret_type``.
    """
    standard = (config or load_config()).universe.eligible_ret_type
    keys = panel.select(
        pl.col("cusip").cast(pl.String), "month", "hy", "eligible", "cs", "ret_type"
    )
    before = keys.filter(pl.col("ret_type") != standard).select(
        "cusip", month=pl.col("month") + 1, kind="ret_type"
    )
    after = keys.join(before, on=_KEYS, how="inner", validate="1:1")
    parts = {"vanished": vanished.rename({"outcome": "kind"}), "after_default": after}
    month = pl.col("month") + 1
    counted = [
        table.filter(
            pl.col("eligible") & month.is_between(period.first.index, period.last.index)
        ).select(
            universe=pl.when("hy").then(pl.lit("hy")).otherwise(pl.lit("ig")),
            rows=pl.lit(name),
            kind="kind",
            cs=pl.col("cs").cast(pl.Float64),
        )
        for name, table in parts.items()
    ]
    return (
        pl.concat(counted)
        .group_by("universe", "rows", "kind")
        .agg(bond_months=pl.len(), median_spread=pl.col("cs").median())
        .sort("universe", "rows", "kind")
    )


def _treasury_returns(
    panel: pl.DataFrame,
    start: NDArray[np.int64],
    end: NDArray[np.int64],
    duration: NDArray[np.float64],
) -> NDArray[np.float64]:
    """The Treasury return of the months after ``start`` up to ``end``, per bond.

    Each month's is the median ``tret`` of the bonds whose duration at the start of
    that month (their row before) is within :data:`DURATION_WINDOW_YEARS` of
    ``duration``. NaN when a month has no such bond or ``duration`` is NaN.
    """
    rows = panel.select(pl.col("cusip").cast(pl.String), "month", "md_dur", "tret")
    before = rows.select("cusip", month=pl.col("month") + 1, before="md_dur")
    known = (
        rows.join(before, on=_KEYS, how="inner", validate="1:1")
        .select(
            "month",
            duration=pl.col("before").cast(pl.Float64),
            tret=pl.col("tret").cast(pl.Float64),
        )
        .drop_nulls()
        .sort("month", "duration")
    )
    months = {month: bonds for (month,), bonds in known.partition_by("month", as_dict=True).items()}
    growth = np.ones(len(start))
    for month in range(int(start.min(initial=0)) + 1, int(end.max(initial=0)) + 1):
        wanted = np.flatnonzero((start < month) & (month <= end))
        if not wanted.size:
            continue
        median = np.full(wanted.size, np.nan)
        if month in months:
            durations = months[month]["duration"].to_numpy()
            returns = months[month]["tret"].to_numpy()
            low = np.searchsorted(durations, duration[wanted] - DURATION_WINDOW_YEARS, "left")
            high = np.searchsorted(durations, duration[wanted] + DURATION_WINDOW_YEARS, "right")
            for i, (first, last) in enumerate(zip(low, high, strict=True)):
                if last > first:
                    median[i] = np.median(returns[first:last])
        growth[wanted] *= 1 + median
    result: NDArray[np.float64] = growth - 1
    return result


def _filled(book: Book, vanished: pl.DataFrame) -> Book:
    """``book`` with the returns of ``vanished`` where it has none."""
    fill = vanished.select("cusip", "month", fill="excess", fill_total="total")
    rows = book.rows.join(fill, on=_KEYS, how="left", validate="1:1", maintain_order="left")
    account("vanished bonds: filled returns", book.rows.height, rows.height)
    rows = rows.with_columns(
        excess=pl.coalesce("excess", "fill"), total=pl.coalesce("total", "fill_total")
    )
    return replace(book, rows=rows.drop("fill", "fill_total"))


def _returns_used(result: Backtest, universe: str) -> int:
    legs = result.legs.filter(universe=universe)
    return int((legs["n_bonds"] - legs["n_missing_return"]).sum())


def main(
    argv: Sequence[str] | None = None,
    *,
    listing_dir: Path | None = None,
    job_dir: Path | None = None,
) -> int:
    """Write ``attrition.csv``: the repeated comparisons and the counts.

    The column ``table`` tells the two apart. Where vanished bonds change the
    reading, the verdict and that change are written as one sentence in the column
    ``note_vanished_bonds`` of ``comparison.csv``.

    ``argv`` are the arguments, ``--period development`` or ``--period holdout``.
    ``listing_dir`` holds the signal listings and ``comparison.csv``, and
    ``job_dir`` is the job folder; both default to those of the run. Returns the exit
    code, 0. Raises what :func:`compare_attrition` and
    :func:`~cvml.evaluate.decompose_report.beside_verdict` raise.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(prog="python -m cvml.evaluate.attrition")
    add_period_argument(parser)
    period = parser.parse_args(argv).period
    config = load_config()
    signals = {
        arm: load_signals(arm, "b", period, listing_dir=listing_dir, job_dir=job_dir)
        for arm in ARMS
    }
    panel = load_panel()
    table = compare_attrition(panel, signals)
    counts = attrition_counts(panel, vanished_returns(panel), getattr(config.periods, period))

    def note(universe: str, verdict: str | None) -> str | None:
        change = attrition_note(table, universe)
        return None if change is None else "; ".join(filter(None, (verdict, change))) + "."

    main_rows = table.filter(variant=VARIANTS[0])
    beside_verdict(
        period,
        "note_vanished_bonds",
        dict(main_rows.select("universe", "difference").iter_rows()),
        note,
        listing_dir=listing_dir,
        job_dir=job_dir,
    )
    pl.concat(
        [
            part.select(pl.lit(name).alias("table"), pl.all())
            for name, part in (("comparison", table), ("counts", counts))
        ],
        how="diagonal",
    ).write_csv(results_dir(period, job_dir) / "attrition.csv", float_precision=10)
    return 0


if __name__ == "__main__":
    sys.exit(main())
