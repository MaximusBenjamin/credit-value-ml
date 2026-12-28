"""How much of each model's value return is carry, and how much is spread change.

Secondary question 2 of the study::

    parts = {limit: decompose.bond_parts(panel, large_move=limit) for limit in LIMITS}
    report = decomposition_report(book, signals, parts, config.periods.development)

Every number is a measurement, not a test. The parts are those of
:mod:`cvml.evaluate.decompose` plus ``costs``, which is zero or negative, and
they add up to ``total``, the net return.

**Windows.** Each portfolio is shown over all its months, over 2008-09 and 2020
on their own, and over the remaining months (``other``). The intervals are those
of the EWC test, which needs at least 24 months: a shorter window, 2020 among
them, has values and no interval. ``other`` can have a hole where a crisis was
cut out; the test then treats the months on both sides as neighbours.

**Shares** of the total are given only where its interval excludes zero.

**The large-move limit.** Condition 3 of the decision rule asks for a positive
gap, M1 minus L1, in ``spread_change + default_missing``, without and with
``unexplained``. Only the first of the two sums depends on the limit.
The condition is one of the development period, so ``notes`` mean something only
for a report over that period.

``python -m cvml.evaluate.decompose_report [--period development]`` writes the
tables from the signals of the long run.
"""

import argparse
import logging
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray

from cvml.config import Config, Month, Period, load_config
from cvml.data.calendar import account
from cvml.data.panel import load_panel
from cvml.evaluate import compare, decompose, stats
from cvml.portfolio import sorts
from cvml.run_signals import add_period_argument, load_signals, results_dir

__all__ = [
    "CRISES",
    "LIMITS",
    "PRIMARY",
    "Decomposition",
    "beside_verdict",
    "decomposition_report",
    "main",
    "split_backtests",
]

# The large-move limits the primary comparison is shown at; the middle one is the study's.
LIMITS = (0.3, decompose.LARGE_MOVE, 1.0)
# The two arms of the primary comparison: flexible model and linear one.
PRIMARY = ("m1", "l1")
# Return months, both ends included.
CRISES = {
    "2008-09": (Month(2008, 1), Month(2009, 12)),
    "2020": (Month(2020, 1), Month(2020, 12)),
}

_REASONS = ("default", "missing_spread", "large_move")
_SHARED = (*compare.PARTS, "costs")
_COLUMNS = (*_SHARED, "total")
# As in the decision rule: a sign condition needs more than rounding error.
_ZERO = 1e-12
# The models of the table.
_ARMS = ("l0", "l1", "m1", "m2")
# The primary number, computed again from the same signals, may differ by this much.
_SAME_NUMBER = 1e-9
_REPOSITORY = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class Decomposition:
    """``month`` is the return month throughout.

    ``periods``: per universe, arm and window, ``n_months``, each of the parts,
    ``costs`` and ``total`` as a mean return per year, its ``_ci_low`` and
    ``_ci_high``, and for all but ``total`` its ``_share`` of the total.

    ``third``: per universe, arm, year and ``reason``, the ``bond_months`` held
    whose return is in ``default_missing`` for that reason, ``held_bond_months``
    in all, and ``weight_share``: that reason's share of the absolute weight held
    over the year, long and short together.

    ``limits``: per universe and limit, the parts of the yearly net Sharpe ratio
    of every arm (``against`` null) and of the primary gap (``arm`` minus
    ``against``), which alone has ``condition_3``.

    ``notes``: for each universe where condition 3 is not the same at every
    limit, the sentence that belongs beside its verdict.
    """

    periods: pl.DataFrame
    third: pl.DataFrame
    limits: pl.DataFrame
    notes: dict[str, str]


def decomposition_report(
    book: sorts.Book,
    signals: Mapping[str, pl.DataFrame],
    parts: Mapping[float, pl.DataFrame],
    period: Period,
) -> Decomposition:
    """Put every arm through the backtest and split its return over a period.

    ``book`` comes from :func:`cvml.portfolio.sorts.prepare`. ``signals`` maps an arm
    to its ``cusip``, ``month`` (formation month) and ``signal``, and must hold the
    arms of :data:`PRIMARY`. ``parts`` maps each limit of :data:`LIMITS` to
    :func:`cvml.evaluate.decompose.bond_parts` at that limit. The portfolios earn
    their returns in the months of ``period``. Returns a :class:`Decomposition`.
    """
    formed = pl.col("month").is_between(period.first.index - 1, period.last.index - 1)
    results = {arm: sorts.backtest(book, table.filter(formed)) for arm, table in signals.items()}
    return split_backtests(results, parts, book.config)


def split_backtests(
    results: Mapping[str, sorts.Backtest],
    parts: Mapping[float, pl.DataFrame],
    config: Config,
) -> Decomposition:
    """The tables of :func:`decomposition_report`, from the backtests of the arms.

    ``results`` maps an arm to its :class:`~cvml.portfolio.sorts.Backtest`,
    ``parts`` is as for :func:`decomposition_report` and ``config`` the settings.
    Returns a :class:`Decomposition`.
    """
    limits, notes = _limits(results, parts)
    main = parts[decompose.LARGE_MOVE]
    return Decomposition(
        periods=_periods(results, main, config),
        third=_third(results, main),
        limits=limits,
        notes=notes,
    )


def _periods(
    results: Mapping[str, sorts.Backtest], parts: pl.DataFrame, config: Config
) -> pl.DataFrame:
    rows = []
    for universe in sorts.UNIVERSES:
        for arm, result in results.items():
            monthly = result.monthly.filter(universe=universe).select("month", "cost", "ret")
            joined = monthly.join(
                decompose.portfolio_parts(result.weights, parts, universe),
                on="month",
                how="left",
                validate="1:1",
            )
            account("decomposition report: months", monthly.height, joined.height)
            joined = joined.with_columns(costs=-pl.col("cost"), total=pl.col("ret"))
            values = {name: joined[name].to_numpy() for name in _COLUMNS}
            for window, mask in _windows(joined["month"].to_numpy()).items():
                row: dict[str, object] = {
                    "universe": universe,
                    "arm": arm,
                    "period": window,
                    "n_months": int(mask.sum()),
                }
                found = {name: _per_year(values[name][mask], config) for name in _COLUMNS}
                for name, (mean, low, high) in found.items():
                    row |= {name: mean, f"{name}_ci_low": low, f"{name}_ci_high": high}
                total, low, high = found["total"]
                clear = low is not None and high is not None and (low > 0 or high < 0)
                for name in _SHARED:
                    row[f"{name}_share"] = found[name][0] / total if clear else None
                rows.append(row)
    schema = {
        "universe": pl.String,
        "arm": pl.String,
        "period": pl.String,
        "n_months": pl.Int64,
        **{
            f"{name}{suffix}": pl.Float64
            for name in _COLUMNS
            for suffix in ("", "_ci_low", "_ci_high")
        },
        **{f"{name}_share": pl.Float64 for name in _SHARED},
    }
    return pl.DataFrame(rows, schema=schema)


def _windows(months: NDArray[np.int64]) -> dict[str, NDArray[np.bool_]]:
    """Which of ``months`` belong to each window that holds any."""
    windows = {"all": np.ones(len(months), np.bool_)}
    in_crisis = np.zeros(len(months), np.bool_)
    for name, (first, last) in CRISES.items():
        mask = (months >= first.index) & (months <= last.index)
        if mask.any():
            windows[name] = mask
            in_crisis |= mask
    if in_crisis.any() and not in_crisis.all():
        windows["other"] = ~in_crisis
    return windows


def _per_year(
    values: NDArray[np.float64], config: Config
) -> tuple[float, float | None, float | None]:
    """Mean per year of a monthly series and the two ends of its interval."""
    mean = float(values.mean())
    low = high = None
    if len(values) >= stats.MIN_MONTHS:
        # A part that never moves, often one that is always zero, has nothing to test.
        if np.ptp(values) == 0:
            low = high = mean
        else:
            test = stats.ewc(values, config.statistics.ewc_scale)
            low, high = test.interval(config.decision.significance)
    year = stats.MONTHS_PER_YEAR
    return mean * year, None if low is None else low * year, None if high is None else high * year


def _third(results: Mapping[str, sorts.Backtest], parts: pl.DataFrame) -> pl.DataFrame:
    tables = []
    for arm, result in results.items():
        held = result.weights.filter(pl.col("return_weight") != 0)
        # Every held bond has parts: portfolio_parts has raised otherwise.
        joined = held.join(
            parts.select("cusip", "month", "reason"),
            on=["cusip", "month"],
            how="left",
            validate="m:1",
        ).with_columns(year=(pl.col("month") - 1) // 12, size=pl.col("return_weight").abs())
        account("decomposition report: holdings", held.height, joined.height)
        keys = ["universe", "year"]
        totals = joined.group_by(keys).agg(held_bond_months=pl.len(), held=pl.col("size").sum())
        found = (
            joined.drop_nulls("reason")
            .group_by(*keys, "reason")
            .agg(bond_months=pl.len(), size=pl.col("size").sum())
        )
        table = totals.join(pl.DataFrame({"reason": _REASONS}), how="cross").join(
            found, on=[*keys, "reason"], how="left", validate="1:1"
        )
        tables.append(
            table.select(
                "universe",
                arm=pl.lit(arm),
                year="year",
                reason="reason",
                bond_months=pl.col("bond_months").fill_null(0).cast(pl.Int64),
                held_bond_months=pl.col("held_bond_months").cast(pl.Int64),
                weight_share=pl.col("size").fill_null(0.0) / pl.col("held"),
            )
        )
    return pl.concat(tables).sort("universe", "arm", "year", "reason")


def _limits(
    results: Mapping[str, sorts.Backtest], parts: Mapping[float, pl.DataFrame]
) -> tuple[pl.DataFrame, dict[str, str]]:
    flexible, linear = PRIMARY
    rows: list[dict[str, object]] = []
    notes = {}
    for universe in sorts.UNIVERSES:
        costs = {arm: result.costs(universe) for arm, result in results.items()}
        holds = {}
        for limit in LIMITS:
            gross = {
                arm: decompose.portfolio_parts(result.weights, parts[limit], universe)
                for arm, result in results.items()
            }
            key = {"universe": universe, "limit": limit}
            for arm in results:
                split = compare.equal_risk_parts(gross[arm], gross[arm], costs[arm], costs[arm]).a
                rows.append(key | {"arm": arm} | asdict(split))
            gap = compare.equal_risk_parts(
                gross[flexible], gross[linear], costs[flexible], costs[linear]
            ).gap
            from_prices = gap.spread_change + gap.default_missing
            holds[limit] = from_prices > _ZERO and from_prices + gap.unexplained > _ZERO
            rows.append(
                key
                | {"arm": flexible, "against": linear}
                | asdict(gap)
                | {"condition_3": holds[limit]}
            )
        primary = holds[decompose.LARGE_MOVE]
        others = [str(limit) for limit in LIMITS if holds[limit] != primary]
        if others:
            here, there = ("holds", "fails") if primary else ("fails", "holds")
            notes[universe] = (
                f"Condition 3 (not just carry) {here} at the large-move limit of "
                f"{decompose.LARGE_MOVE} but {there} at {' and '.join(others)}."
            )
    schema = {
        "universe": pl.String,
        "limit": pl.Float64,
        "arm": pl.String,
        "against": pl.String,
        **{name: pl.Float64 for name in _COLUMNS},
        "condition_3": pl.Boolean,
    }
    return pl.DataFrame(rows, schema=schema), notes


def beside_verdict(
    period: str,
    column: str,
    primary: Mapping[str, float],
    note: Callable[[str, str | None], str | None],
    *,
    listing_dir: Path | None = None,
    job_dir: Path | None = None,
) -> None:
    """Check a table's primary number, then write a note beside the verdict.

    ``period`` is ``development`` or ``holdout``. ``column`` is the name of the note
    column. ``primary`` is M1's yearly net Sharpe ratio minus L1's by universe, as
    the caller computed it. ``comparison.csv`` of the main result must agree within
    1e-9, or this raises :class:`ValueError` and writes nothing.
    ``note(universe, verdict)`` gives the text of ``column`` in the primary
    comparison's row, or None. The file is read from the results folder of this run
    (``job_dir``), or else from ``listing_dir`` (by default that of the repository),
    and written to the former.
    """
    folder = results_dir(period, job_dir)
    target = folder / "comparison.csv"
    committed = listing_dir or results_dir(period, _REPOSITORY)
    # As text, so that every other value is written back as it was.
    table = pl.read_csv(target if target.exists() else committed / target.name, infer_schema=False)
    flexible, linear = PRIMARY
    is_primary = (
        (pl.col("arm") == flexible)
        & (pl.col("against") == linear)
        & (pl.col("setting") == "main")
        & (pl.col("bonds") == "all")
    )
    notes = {}
    for universe in sorts.UNIVERSES:
        row = table.filter(is_primary, universe=universe)
        expected = float(row["difference"].item())
        if not abs(primary[universe] - expected) <= _SAME_NUMBER:
            raise ValueError(
                f"{universe}: the primary number is {primary[universe]} here and {expected} "
                "in comparison.csv"
            )
        notes[universe] = note(universe, row["verdict"].item())
    values = [
        notes.get(universe) if marked else None
        for universe, marked in table.select("universe", marked=is_primary).iter_rows()
    ]
    folder.mkdir(parents=True, exist_ok=True)
    table.with_columns(pl.Series(column, values, dtype=pl.String)).write_csv(
        target, float_precision=10
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    listing_dir: Path | None = None,
    job_dir: Path | None = None,
) -> int:
    """Write the three tables of the decomposition, and any note beside the verdict.

    The files are ``decomposition.csv``, ``decomposition_third.csv`` and
    ``decomposition_limits.csv``; the note goes into ``note_large_move`` of
    ``comparison.csv``. ``argv`` are the arguments, ``--period development`` or
    ``--period holdout``. ``listing_dir`` holds the signal listings and
    ``comparison.csv``, and ``job_dir`` is the job folder; both default to those of
    the run. Returns the exit code, 0. Raises what :func:`decomposition_report` and
    :func:`beside_verdict` raise.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(prog="python -m cvml.evaluate.decompose_report")
    add_period_argument(parser)
    period = parser.parse_args(argv).period
    config = load_config()
    signals = {
        arm: load_signals(arm, "b", period, listing_dir=listing_dir, job_dir=job_dir)
        for arm in _ARMS
    }
    panel = load_panel()
    parts = {limit: decompose.bond_parts(panel, large_move=limit) for limit in LIMITS}
    report = decomposition_report(
        sorts.prepare(panel, config), signals, parts, getattr(config.periods, period)
    )

    gaps = report.limits.filter(pl.col("against").is_not_null(), limit=decompose.LARGE_MOVE)
    # The notes are about condition 3, which is one of the development period.
    notes = report.notes if period == "development" else {}
    beside_verdict(
        period,
        "note_large_move",
        dict(gaps.select("universe", "total").iter_rows()),
        lambda universe, _: notes.get(universe),
        listing_dir=listing_dir,
        job_dir=job_dir,
    )
    folder = results_dir(period, job_dir)
    report.periods.write_csv(folder / "decomposition.csv", float_precision=10)
    report.third.write_csv(folder / "decomposition_third.csv", float_precision=10)
    report.limits.write_csv(folder / "decomposition_limits.csv", float_precision=10)
    return 0


if __name__ == "__main__":
    sys.exit(main())
