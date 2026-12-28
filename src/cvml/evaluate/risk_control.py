"""Duration-times-spread (DTS) against duration plus spread as a control of risk.

Two measurements, each per universe::

    book = sorts.prepare(panel)
    cells = volatility_cells(book, panel)
    volatility_forecasts(cells, config.periods.development)
    dts_elasticity(cells, config.periods.development, config)
    control_table(panel, {"l1": signal, "m1": other}, config.periods.development, config)

**Volatility.** Every month the eligible bonds are sorted into duration quintiles
and, within each, spread quintiles. A cell's volatility in a calendar year is the
standard deviation of the next-month returns over Treasuries of all its
bond-months that year. Each year is forecast by least squares of cell volatility
on the cells of all earlier years, once on DTS and once on duration and spread
as two separate terms.

**Neutralisation.** A signal has the mean of its group taken off before the sort
of :func:`cvml.portfolio.sorts.backtest`. The group is, within month x universe:
the DTS quintile (``dts``, as in the backtest), the duration quintile and within
it the spread tercile (``duration_spread``), or the duration quintile
(``duration``). What a portfolio still carries of DTS, duration and the universe
return says how good the control is; its return does not.

``python -m cvml.evaluate.risk_control [--period development]`` writes
``risk_control.csv`` from the signals of the long run.
"""

import argparse
import logging
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant

from cvml.config import Config, Period, load_config
from cvml.data.calendar import account
from cvml.data.panel import load_panel
from cvml.evaluate import stats
from cvml.portfolio import sorts
from cvml.portfolio.neutralise import demean, equal_groups
from cvml.run_signals import add_period_argument, load_signals, results_dir

__all__ = [
    "PREDICTORS",
    "SCHEMES",
    "control_table",
    "dts_elasticity",
    "main",
    "neutral_quintiles",
    "volatility_cells",
    "volatility_forecasts",
]

# Volatility cells: duration groups, and spread groups within each.
DURATION_CELLS = 5
SPREAD_CELLS = 5
# The two forecasts of cell volatility and the columns each one uses.
PREDICTORS = {"dts": ("dts",), "duration_plus_spread": ("md_dur", "cs")}
# The three neutralisation schemes and, for each, the columns it sorts on in turn.
SCHEMES = {"dts": ("dts",), "duration_spread": ("md_dur", "cs"), "duration": ("md_dur",)}
# Their group counts. The DTS count is the backtest's own, from the settings.
DURATION_GROUPS = 5
SPREAD_GROUPS = 3
# The linear and the flexible model whose portfolios are neutralised each way.
_ARMS = ("l1", "m1")


def volatility_cells(book: sorts.Book, panel: pl.DataFrame) -> pl.DataFrame:
    """The return volatility of each duration x spread cell, by universe and year.

    ``book`` is :func:`cvml.portfolio.sorts.prepare` of ``panel``, and ``panel`` the
    table of :func:`cvml.data.panel.load_panel` (``md_dur`` is read from it).
    Returns ``universe``, ``year`` (of the returns), ``duration_cell``,
    ``spread_cell``, ``rows`` (bond-months), ``md_dur`` (years), ``cs`` and ``dts``
    (their means at formation) and ``volatility`` (monthly, decimal). Months with
    fewer than ``min_bonds_per_month`` eligible bonds in a universe are left out.
    """
    minimum = book.config.portfolio.min_bonds_per_month
    rows = _bonds(book, panel).filter(pl.len().over("month", "hy") >= minimum)
    rows = equal_groups(rows, ("month", "hy"), "md_dur", DURATION_CELLS, "duration_cell")
    rows = equal_groups(rows, ("month", "hy", "duration_cell"), "cs", SPREAD_CELLS, "spread_cell")
    # Cut first and drop after: a cell may use only what is known at formation.
    held = rows.filter(pl.col("excess").is_not_null())
    keys = ("universe", "year", "duration_cell", "spread_cell")
    return (
        held.with_columns(
            universe=pl.when("hy").then(pl.lit("hy")).otherwise(pl.lit("ig")),
            # The year of month t + 1, with month = year * 12 + 1..12.
            year=pl.col("month") // 12,
        )
        .group_by(keys)
        .agg(
            rows=pl.len(),
            md_dur=pl.col("md_dur").mean(),
            cs=pl.col("cs").mean(),
            dts=pl.col("dts").mean(),
            volatility=pl.col("excess").std(),
        )
        .filter(pl.col("rows") > 1)
        .sort(keys)
    )


def volatility_forecasts(cells: pl.DataFrame, period: Period) -> pl.DataFrame:
    """How far each forecast of cell volatility is from what happened.

    ``cells`` is the output of :func:`volatility_cells`. Every year of ``period``
    that has an earlier year is forecast from a fit on all earlier years. Returns
    ``universe``, ``predictor`` (a key of :data:`PREDICTORS`), ``year`` (null: all
    forecast years together), ``cells`` and ``rmse`` (of the monthly volatility).
    """
    rows: list[tuple[str, str, int | None, int, float]] = []
    for universe in sorts.UNIVERSES:
        own = cells.filter(universe=universe)
        for predictor, columns in PREDICTORS.items():
            errors = []
            for year in range(period.first.year, period.last.year + 1):
                train = own.filter(pl.col("year") < year)
                test = own.filter(year=year)
                if not train.height or not test.height:
                    continue
                fit = OLS(
                    train["volatility"].to_numpy(),
                    add_constant(train.select(columns).to_numpy(), has_constant="add"),
                ).fit()
                design = add_constant(test.select(columns).to_numpy(), has_constant="add")
                error = test["volatility"].to_numpy() - fit.predict(design)
                errors.append(error)
                rows.append((universe, predictor, year, len(error), _root_mean_square(error)))
            if errors:
                pooled = np.concatenate(errors)
                rows.append((universe, predictor, None, len(pooled), _root_mean_square(pooled)))
    schema = {
        "universe": pl.String,
        "predictor": pl.String,
        "year": pl.Int64,
        "cells": pl.Int64,
        "rmse": pl.Float64,
    }
    return pl.DataFrame(rows, schema=schema, orient="row")


def dts_elasticity(cells: pl.DataFrame, period: Period, config: Config) -> pl.DataFrame:
    """The slope of log cell volatility on log DTS: 1 when volatility scales with DTS.

    Over all cells of :func:`volatility_cells` in the years of ``period``, per
    universe, with an interval at the significance of ``config`` from standard errors
    clustered by year. Returns ``universe``, ``elasticity``, ``ci_low``, ``ci_high``
    and ``cells``.
    """
    rows = []
    years = pl.col("year").is_between(period.first.year, period.last.year)
    for universe in sorts.UNIVERSES:
        own = cells.filter((pl.col("universe") == universe) & years)
        fit = OLS(
            np.log(own["volatility"].to_numpy()),
            add_constant(np.log(own["dts"].to_numpy())),
        ).fit(cov_type="cluster", cov_kwds={"groups": own["year"].to_numpy()}, use_t=True)
        low, high = fit.conf_int(config.decision.significance)[1]
        rows.append((universe, float(fit.params[1]), float(low), float(high), own.height))
    schema = {
        "universe": pl.String,
        "elasticity": pl.Float64,
        "ci_low": pl.Float64,
        "ci_high": pl.Float64,
        "cells": pl.Int64,
    }
    return pl.DataFrame(rows, schema=schema, orient="row")


def neutral_quintiles(
    book: sorts.Book, panel: pl.DataFrame, signal: pl.DataFrame, scheme: str
) -> pl.DataFrame:
    """``cusip``, ``month`` and ``signal``: the quintile of the neutralised signal.

    ``book`` is :func:`cvml.portfolio.sorts.prepare` of ``panel``, which gives
    ``md_dur``. ``signal`` is as for :func:`cvml.portfolio.sorts.backtest`; sorting
    on the result with ``neutral=False`` holds exactly these quintiles. ``scheme`` is
    a key of :data:`SCHEMES`. Raises :class:`ValueError` for a NaN or infinite
    signal and :class:`KeyError` for another scheme.
    """
    if signal.filter(pl.col("signal").is_nan() | pl.col("signal").is_infinite()).height:
        raise ValueError("a signal is NaN or infinite")
    bonds = _bonds(book, panel)
    own = signal.select(
        pl.col("cusip").cast(pl.String),
        pl.col("month").cast(pl.Int64),
        pl.col("signal").cast(pl.Float64),
    ).drop_nulls("signal")
    ranked = bonds.join(own, on=["cusip", "month"], how="inner", validate="1:1")
    account(
        "risk control: signals of eligible bonds",
        own.height,
        ranked.height,
        {"not_eligible_or_no_return_month": own.height - ranked.height},
    )
    portfolio = book.config.portfolio
    counts = {"dts": portfolio.neutral_dts_groups, "md_dur": DURATION_GROUPS, "cs": SPREAD_GROUPS}
    groups = ["month", "hy"]
    for value in SCHEMES[scheme]:
        ranked = equal_groups(ranked, groups, value, counts[value], f"{value}_group")
        groups.append(f"{value}_group")
    ranked = ranked.with_columns(
        neutral=demean("signal", groups),
        # Lets the ranking tell rounding from a difference, as neutralise() does.
        neutral_scale=pl.col("signal").abs().max().over("month", "hy"),
    )
    ranked = equal_groups(ranked, ("month", "hy"), "neutral", portfolio.quantiles, "quintile")
    return ranked.select("cusip", "month", signal=pl.col("quintile").cast(pl.Float64))


def control_table(
    panel: pl.DataFrame,
    signals: Mapping[str, pl.DataFrame],
    period: Period,
    config: Config,
) -> pl.DataFrame:
    """What each signal's portfolio is still exposed to under each scheme.

    ``panel`` is every row of :func:`cvml.data.panel.load_panel`; ``signals`` maps an
    arm to its signal table. The portfolios earn their returns in the months of
    ``period``; ``config`` is the settings. Returns ``arm``, ``universe``,
    ``scheme``, ``measure``, ``value``, ``ci_low``, ``ci_high`` and ``months``.

    Measures: ``dts_net`` and ``duration_net``, the mean over months of the long
    leg's weighted average minus the short leg's (a carried bond that cannot be
    ranked has no current value and is left out); ``dts_abs`` and ``duration_abs``,
    the mean of its absolute value (durations in years); ``market_beta``, the slope
    of the gross return on the universe's market factor; ``sharpe_net``, yearly,
    after costs, without an interval. The intervals are those of the EWC test.
    """
    book = sorts.prepare(panel, config)
    bonds = _bonds(book, panel)
    market = sorts.factors(book).filter(factor="market")
    formed = pl.col("month").is_between(period.first.index - 1, period.last.index - 1)
    rows: list[tuple[str, str, str, str, float, float | None, float | None, int]] = []
    for arm, signal in signals.items():
        for scheme in SCHEMES:
            quintiles = neutral_quintiles(book, panel, signal.filter(formed), scheme)
            result = sorts.backtest(book, quintiles, neutral=False)
            exposures = _net_exposures(result, bonds)
            for universe in sorts.UNIVERSES:
                monthly = (
                    result.monthly.filter(universe=universe)
                    .join(exposures, on=["universe", "month"], how="left", validate="1:1")
                    .join(
                        market.select("universe", "month", market="ret"),
                        on=["universe", "month"],
                        how="left",
                        validate="1:1",
                    )
                    .sort("month")
                )
                for measure, value, low, high in _measures(monthly, config):
                    rows.append((arm, universe, scheme, measure, value, low, high, monthly.height))
    schema = {
        "arm": pl.String,
        "universe": pl.String,
        "scheme": pl.String,
        "measure": pl.String,
        "value": pl.Float64,
        "ci_low": pl.Float64,
        "ci_high": pl.Float64,
        "months": pl.Int64,
    }
    return pl.DataFrame(rows, schema=schema, orient="row")


def _bonds(book: sorts.Book, panel: pl.DataFrame) -> pl.DataFrame:
    """The eligible rows of the book with their duration."""
    duration = panel.select(
        pl.col("cusip").cast(pl.String), "month", pl.col("md_dur").cast(pl.Float64)
    )
    return book.rows.filter("eligible").join(
        duration, on=["cusip", "month"], how="left", validate="1:1"
    )


def _net_exposures(result: sorts.Backtest, bonds: pl.DataFrame) -> pl.DataFrame:
    """``universe``, ``month`` (of the return), ``dts`` and ``duration``: long minus short."""
    held = result.weights.filter(pl.col("leg") != 0).join(
        bonds.select("cusip", "dts", "md_dur", month=pl.col("month") + 1),
        on=["cusip", "month"],
        how="left",
        validate="m:1",
    )
    size = pl.col("weight").abs()

    def average(value: str) -> pl.Expr:
        known = size.filter(pl.col(value).is_not_null())
        return (size * pl.col(value)).sum() / known.sum()

    legs = held.group_by("universe", "month", "leg").agg(
        dts=average("dts"), duration=average("md_dur")
    )
    return legs.group_by("universe", "month").agg(
        (pl.col("dts") * pl.col("leg")).sum(), (pl.col("duration") * pl.col("leg")).sum()
    )


def _measures(
    monthly: pl.DataFrame, config: Config
) -> list[tuple[str, float, float | None, float | None]]:
    """Every measure of one portfolio: name, value and interval."""
    scale, significance = config.statistics.ewc_scale, config.decision.significance
    measures: list[tuple[str, float, float | None, float | None]] = []
    for name in ("dts", "duration"):
        values = monthly[name].to_numpy()
        for suffix, series in (("net", values), ("abs", np.abs(values))):
            test = stats.ewc(series, scale)
            measures.append((f"{name}_{suffix}", test.mean, *test.interval(significance)))
    measures.append(("market_beta", *_beta(monthly, config)))
    sharpe = stats.sharpe_ratio(monthly["ret"].to_numpy()) * np.sqrt(stats.MONTHS_PER_YEAR)
    measures.append(("sharpe_net", float(sharpe), None, None))
    return measures


def _beta(monthly: pl.DataFrame, config: Config) -> tuple[float, float, float]:
    """Slope of the gross return on the market, with the EWC interval of its influence."""
    market = monthly["market"].to_numpy()
    fit = OLS(monthly["gross"].to_numpy(), add_constant(market)).fit()
    centred = market - market.mean()
    influence = centred * fit.resid / np.mean(centred**2)
    test = stats.ewc(influence, config.statistics.ewc_scale)
    beta = float(fit.params[1])
    half = test.interval(config.decision.significance)[1] - test.mean
    return beta, beta - half, beta + half


def _root_mean_square(values: NDArray[np.float64]) -> float:
    return float(np.sqrt(np.mean(values**2)))


def main(
    argv: Sequence[str] | None = None,
    *,
    listing_dir: Path | None = None,
    job_dir: Path | None = None,
) -> int:
    """Write ``risk_control.csv``: the three tables of this module, told apart by ``table``.

    ``argv`` are the arguments, ``--period development`` or ``--period holdout``.
    ``listing_dir`` holds the signal listings and ``job_dir`` is the job folder; both
    default to those of the run. Returns the exit code, 0.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(prog="python -m cvml.evaluate.risk_control")
    add_period_argument(parser)
    period = parser.parse_args(argv).period
    config = load_config()
    signals = {
        arm: load_signals(arm, "b", period, listing_dir=listing_dir, job_dir=job_dir)
        for arm in _ARMS
    }
    panel = load_panel()
    months: Period = getattr(config.periods, period)
    cells = volatility_cells(sorts.prepare(panel, config), panel)
    tables = {
        "volatility_forecasts": volatility_forecasts(cells, months),
        "dts_elasticity": dts_elasticity(cells, months, config),
        "exposures": control_table(panel, signals, months, config),
    }
    folder = results_dir(period, job_dir)
    folder.mkdir(parents=True, exist_ok=True)
    pl.concat(
        [table.select(pl.lit(name).alias("table"), pl.all()) for name, table in tables.items()],
        how="diagonal",
    ).write_csv(folder / "risk_control.csv", float_precision=10)
    return 0


if __name__ == "__main__":
    sys.exit(main())
