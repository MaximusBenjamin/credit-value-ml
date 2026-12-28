"""The main result: is the flexible model's portfolio better than the linear one's?

::

    python -m cvml.evaluate.main_result [--period holdout]

writes the tables from the saved signals of the run, in a box job (see
:func:`main`). The same from tables in memory::

    book = sorts.prepare(panel)
    result = main_result(book, panel, signals, decompose.bond_parts(panel))

Each model of :data:`MODELS` and each published signal of :data:`REFERENCES` goes
through the one path to a return (:func:`cvml.portfolio.sorts.backtest`). Two
signals are only ever compared on the same bond-months, one of two sets:

* ``all``: every eligible bond-month that the four models score. The primary
  number, the verdict and the four models come from this set.
* ``published``: those of ``all`` that have both published signals. The published
  signals are compared with the models here.

**Months without a portfolio** (too few ranked bonds). The main rows, every model
on ``all`` and the settings ``main``, ``next_month`` and ``equal_weights``, need
every return month of the signals: a short one is an error. A side row, those of
``published``, ``non_callable`` and ``same_rating_flag``, stays when it is short,
with its true months and bonds and nothing calculated from returns.

A signal is missing outside its set. Returns, volatilities and Sharpe ratios are
stated per year, and are net of the measured costs unless the name says
otherwise. The verdict is that of :func:`cvml.evaluate.compare.verdict`.

The ``note_...`` columns found in the result files ``main.csv`` and
``comparison.csv`` are not made here: later commands add them, and an empty cell
means there is nothing to note.
"""

import argparse
import hashlib
import logging
import math
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl

from cvml import run_signals
from cvml.config import Config
from cvml.data import manifest
from cvml.data.calendar import account
from cvml.data.panel import load_panel
from cvml.evaluate import compare, decompose, stats
from cvml.portfolio import sorts
from cvml.portfolio.costs import break_even_multiplier

__all__ = [
    "COMPARISONS",
    "MODELS",
    "PRIMARY",
    "REFERENCES",
    "SETS",
    "SETTINGS",
    "TARGET_VOLATILITY",
    "TRAILING_MONTHS",
    "MainResult",
    "main",
    "main_result",
    "return_months",
    "testable",
]

MODELS = ("l0", "l1", "m1", "m2")
# Signals the publisher of the panel built with rating notches: benchmarks only.
REFERENCES = ("val_ipr_dts", "val_hz_dts")
# The two sets of bond-months and the signals shown on each.
SETS = {"all": MODELS, "published": (*MODELS, *REFERENCES)}
# Each comparison is the first name's Sharpe ratio minus the second's. The primary
# one is repeated on ``published`` as a check that decides nothing.
PRIMARY = ("m1", "l1")
COMPARISONS = {
    "all": (PRIMARY, ("m2", "l1")),
    "published": (("m1", "val_ipr_dts"), PRIMARY),
}
# The primary comparison, and what it is repeated with: the return that starts a
# month later, equal weights, non-callable bonds only, and without the bond-months
# whose IG or HY flag differs from the month before.
SETTINGS = ("main", "next_month", "equal_weights", "non_callable", "same_rating_flag")
TARGET_VOLATILITY = 0.05
# The window of the check that scales each month by the volatility before it.
TRAILING_MONTHS = 36

# The protocol of the primary comparison: fit on other issuers, the same information.
_PROTOCOL = "b"
# Sums over holdings are added in no fixed order: rounded files repeat exactly.
_DECIMALS = 10

_KEYS = ["cusip", "month"]
_YEAR = stats.MONTHS_PER_YEAR
_ROOT_YEAR = math.sqrt(_YEAR)
_GAP = (
    "difference",
    "standard_error",
    "t_stat",
    "p_value",
    "ci_low",
    "ci_high",
    "smallest_detectable_edge",
)
_SPLIT = (*compare.PARTS, "costs")
_CONDITIONS = tuple(condition.name.lower() for condition in compare.Condition)
_SET = {"bond_months": pl.Int64, "keys_sha256": pl.String}
_COMPARISON = {
    **dict.fromkeys(("universe", "arm", "against", "setting", "bonds"), pl.String),
    **_SET,
    **dict.fromkeys(("ranked_bond_months", "n_months"), pl.Int64),
    **dict.fromkeys(("sharpe_arm", "sharpe_against", *_GAP), pl.Float64),
    "raw_return_gap_not_at_equal_risk": pl.Float64,
    **dict.fromkeys(_SPLIT, pl.Float64),
    **dict.fromkeys(("intercept", "intercept_ci_low", "intercept_ci_high"), pl.Float64),
    **dict.fromkeys(("market_exposure", "carry_exposure"), pl.Float64),
    "trailing_months": pl.Int64,
    **dict.fromkeys(("trailing_difference", "trailing_ci_low", "trailing_ci_high"), pl.Float64),
    "verdict": pl.String,
    "p_value_holm": pl.Float64,
    **dict.fromkeys(_CONDITIONS, pl.Boolean),
    **dict.fromkeys(("failed_conditions", "verdict_whatever_the_holdout"), pl.String),
}

_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class MainResult:
    """The tables of the main result, per universe.

    Every row of ``main`` and ``comparison`` names its set of bond-months in
    ``bonds``, with ``bond_months`` and ``keys_sha256`` of that set.

    ``main``: one row per set and name of :data:`SETS`. ``unscored_bond_months``
    counts eligible bond-months that no model scores. Sharpe ratios are of the
    net return: ``sharpe_adjusted`` allows for autocorrelation, ``sharpe_ci_low``
    and ``sharpe_ci_high`` bound ``sharpe``. ``break_even_cost`` is the multiple
    of the measured costs at which the mean net return is 0.
    ``long_minus_universe`` and ``short_minus_universe`` are the mean return of a
    leg less that of all eligible bonds, before costs. ``not_bought`` counts
    ranked bond-months without a market value and ``without_return`` held ones
    without a return. ``carry``, ``spread_change``, ``default_missing``,
    ``unexplained`` and ``costs`` add up to ``sharpe``.

    ``comparison``: the gaps of :data:`COMPARISONS`, ``arm`` minus ``against``.
    The ``main`` setting also splits the gap into the parts of the return, gives
    what is left of it after the credit market and carry factors (``intercept``),
    and repeats it with each month scaled by the volatility of the
    :data:`TRAILING_MONTHS` before it. The other settings of :data:`SETTINGS`
    repeat the primary comparison, with ``ranked_bond_months`` of the set left to
    sort. The row of the primary comparison on ``all`` holds the verdict, the
    conditions it rests on and the names of those that fail.
    ``verdict_whatever_the_holdout`` is filled when the holdout cannot change the
    verdict. ``not_just_exposure`` asks for the sign of ``intercept`` only: read it
    with ``intercept_ci_low`` and ``intercept_ci_high``.
    ``smallest_detectable_edge`` is null when the sample cannot promise the power
    of the settings file for any gap.

    ``monthly``: every portfolio of ``main``, month by month of the return.

    A row whose ``n_months`` is below the return months of the signals, or too few
    to test, has no statistics. No main row is.

    ``evidence``: what the verdict reads, per universe, without the holdout.
    """

    main: pl.DataFrame
    comparison: pl.DataFrame
    monthly: pl.DataFrame
    evidence: dict[str, compare.UniverseEvidence]


def main_result(
    book: sorts.Book,
    panel: pl.DataFrame,
    signals: Mapping[str, pl.DataFrame],
    parts: pl.DataFrame,
    period: str | None = None,
) -> MainResult:
    """Compare the models and judge the primary comparison, M1 against L1.

    ``panel`` is the whole table of :func:`cvml.data.panel.load_panel` and ``book``
    what :func:`cvml.portfolio.sorts.prepare` makes of it. ``signals`` maps each of
    :data:`MODELS` to its ``cusip``, ``month`` (formation month) and ``signal``; the
    published signals are the columns :data:`REFERENCES` of ``panel``, which also
    needs ``hy`` and ``call``. ``parts`` comes from
    :func:`cvml.evaluate.decompose.bond_parts`. ``period`` is ``development``,
    ``holdout`` or nothing; with it, the return months of the signals must be all of
    its months.

    Returns a :class:`MainResult`. It has no ``note_...`` columns: the later
    commands of the secondary questions add them to the files, and empty means
    nothing to note.

    Raises :class:`ValueError` when ``signals`` holds other names, a signal has no
    bond-month in the panel, a model misses an eligible bond-month that another one
    scores, a main row is short of months, or those months cannot be tested.
    """
    config = book.config
    by_set, sets, unscored = _bond_sets(book, panel, signals)
    months = return_months(book, signals.values(), period)
    results = {key: sorts.backtest(book, table) for key, table in by_set.items()}
    # The four models rank the same bonds, and so do equal weights and the later
    # return: one series per universe tells the months of all the main rows.
    short = [
        f"{universe}: {held} of {len(months)} months"
        for universe in sorts.UNIVERSES
        if (held := results["all", PRIMARY[0]].returns(universe).height) < len(months)
    ]
    if short:
        raise ValueError(f"too few bonds for a portfolio of all bonds, {'; '.join(short)}")
    factors = sorts.factors(book)
    found = {
        (universe, bonds, pair): _evidence(
            universe, [results[bonds, name] for name in pair], parts, factors, config
        )
        for universe in sorts.UNIVERSES
        for bonds, pairs in COMPARISONS.items()
        for pair in pairs
        if bonds == "all"
        or all(testable(results[bonds, name].returns(universe), months) for name in pair)
    }
    primary = {universe: found[universe, "all", PRIMARY] for universe in sorts.UNIVERSES}
    verdicts = compare.verdict(primary, config)

    main, monthly = [], []
    for universe in sorts.UNIVERSES:
        market = factors.filter(universe=universe, factor="market").select("month", market="ret")
        for (bonds, name), result in results.items():
            main.append(
                {
                    "universe": universe,
                    "bonds": bonds,
                    "model": name,
                    **sets[universe, bonds],
                    "unscored_bond_months": unscored[universe],
                    **_portfolio(universe, result, months, parts, market, config),
                }
            )
            monthly.append(
                result.monthly.filter(universe=universe).select(
                    "universe",
                    pl.lit(bonds).alias("bonds"),
                    pl.lit(name).alias("model"),
                    "month",
                    *("long", "short", "gross", "cost", "turnover", "ret", "ret_bgn"),
                )
            )

    repeats = _repeats(book, panel, {name: by_set["all", name] for name in PRIMARY})
    comparison = []
    for universe in sorts.UNIVERSES:
        for bonds, pairs in COMPARISONS.items():
            for pair in pairs:
                a, b = (results[bonds, name].returns(universe) for name in pair)
                evidence = found.get((universe, bonds, pair))
                row = {
                    "universe": universe,
                    "arm": pair[0],
                    "against": pair[1],
                    "setting": "main",
                    "bonds": bonds,
                    **sets[universe, bonds],
                    "ranked_bond_months": sets[universe, bonds]["bond_months"],
                    **_gap(a, b, evidence.development if evidence else None),
                }
                if evidence:
                    row |= {
                        **{name: getattr(evidence.parts.gap, name) for name in _SPLIT},
                        "intercept": evidence.adjusted.intercept,
                        "intercept_ci_low": evidence.adjusted.ci_low,
                        "intercept_ci_high": evidence.adjusted.ci_high,
                        "market_exposure": evidence.adjusted.market_exposure,
                        "carry_exposure": evidence.adjusted.carry_exposure,
                        **_trailing(a, b, config),
                    }
                if bonds == "all" and pair == PRIMARY:
                    row |= _judged(verdicts[universe])
                comparison.append(row)

        for setting in SETTINGS[1:]:
            if setting == "next_month":
                measure = "ret_bgn"
                tables = {name: results["all", name] for name in PRIMARY}
                ranked = sets[universe, "all"]["bond_months"]
            else:
                measure = "ret"
                tables, counts = repeats[setting]
                ranked = counts[universe]
            a, b = (tables[name].returns(universe, measure) for name in PRIMARY)
            comparison.append(
                {
                    "universe": universe,
                    "arm": PRIMARY[0],
                    "against": PRIMARY[1],
                    "setting": setting,
                    "bonds": "all",
                    **sets[universe, "all"],
                    "ranked_bond_months": ranked,
                    **_gap(a, b, _sharpe_gap(a, b, config) if testable(a, months) else None),
                }
            )
    return MainResult(
        main=pl.DataFrame(main, schema_overrides=_SET, infer_schema_length=None),
        comparison=pl.DataFrame(comparison, schema=_COMPARISON),
        monthly=pl.concat(monthly),
        evidence=primary,
    )


def _bond_sets(
    book: sorts.Book, panel: pl.DataFrame, signals: Mapping[str, pl.DataFrame]
) -> tuple[
    dict[tuple[str, str], pl.DataFrame],
    dict[tuple[str, str], dict[str, object]],
    dict[str, int],
]:
    """The signals of each set of :data:`SETS`, missing outside it.

    By (set, name). Also the size and a digest of the keys of each (universe,
    set), and per universe the eligible bond-months that no model scores, in the
    formation months that any model scores.
    """
    if set(signals) != set(MODELS):
        raise ValueError(f"expected the models {sorted(MODELS)}, got {sorted(signals)}")
    tables = {
        name: signals[name].select(
            pl.col("cusip").cast(pl.String),
            pl.col("month").cast(pl.Int64),
            pl.col("signal").cast(pl.Float64).alias(name),
        )
        for name in MODELS
    }
    for name, table in tables.items():
        unknown = table.join(book.keys, on=_KEYS, how="anti").height
        if unknown:
            raise ValueError(f"{name}: {unknown} signals have no bond-month in the panel")
    published = panel.select(
        pl.col("cusip").cast(pl.String),
        "month",
        *(pl.col(name).cast(pl.Float64).fill_nan(None) for name in REFERENCES),
    )

    months = pl.concat([table["month"] for table in tables.values()]).unique()
    wide = book.rows.filter(pl.col("eligible") & pl.col("month").is_in(months.implode()))
    wide = wide.select(*_KEYS, "hy")
    for table in (*tables.values(), published):
        wide = wide.join(table, on=_KEYS, how="left", validate="1:1", maintain_order="left")

    scored = wide.filter(pl.any_horizontal(pl.col(MODELS).is_not_null()))
    for name in MODELS:
        missed = scored[name].null_count()
        if missed:
            raise ValueError(
                f"{name} misses {missed} eligible bond-months that another model scores"
            )
    rows = {"all": scored, "published": scored.drop_nulls(REFERENCES)}
    account(
        "main result: scored",
        wide.height,
        scored.height,
        {"no_model": wide.height - scored.height},
    )
    account(
        "main result: published signals",
        scored.height,
        rows["published"].height,
        {"no_published_signal": scored.height - rows["published"].height},
    )

    sets: dict[tuple[str, str], dict[str, object]] = {}
    unscored = {}
    for universe, high_yield in sorts.UNIVERSES.items():
        unscored[universe] = wide.filter(hy=high_yield).height - scored.filter(hy=high_yield).height
        for bonds, members in rows.items():
            compared = members.filter(hy=high_yield).select(_KEYS).sort(_KEYS)
            text = "\n".join(f"{cusip},{month}" for cusip, month in compared.iter_rows())
            sets[universe, bonds] = {
                "bond_months": compared.height,
                "keys_sha256": hashlib.sha256(text.encode()).hexdigest(),
            }
    by_set = {
        (bonds, name): rows[bonds].select(*_KEYS, signal=name)
        for bonds, names in SETS.items()
        for name in names
    }
    return by_set, sets, unscored


def _repeats(
    book: sorts.Book, panel: pl.DataFrame, signals: Mapping[str, pl.DataFrame]
) -> dict[str, tuple[dict[str, sorts.Backtest], dict[str, int]]]:
    """The portfolios of the primary pair in each repeated setting that needs its own.

    Also the bond-months each one ranks, per universe.
    """
    flags = panel.select(pl.col("cusip").cast(pl.String), "month", "hy", "call")
    before = flags.select("cusip", pl.col("month") + 1, before="hy")
    changed = flags.join(before, on=_KEYS, validate="1:1").filter(pl.col("hy") != pl.col("before"))
    kept = {
        "equal_weights": signals,
        "non_callable": {
            name: table.join(flags.filter(call=0), on=_KEYS, how="semi", maintain_order="left")
            for name, table in signals.items()
        },
        "same_rating_flag": {
            name: table.join(changed, on=_KEYS, how="anti", maintain_order="left")
            for name, table in signals.items()
        },
    }

    found = {}
    for setting, tables in kept.items():
        weighting: Literal["value", "equal"] = "equal" if setting == "equal_weights" else "value"
        results = {
            name: sorts.backtest(book, table, weighting=weighting) for name, table in tables.items()
        }
        ranked = tables[PRIMARY[0]].join(book.rows.select(*_KEYS, "hy"), on=_KEYS)
        counts = {u: ranked.filter(hy=high).height for u, high in sorts.UNIVERSES.items()}
        found[setting] = (results, counts)
    return found


def _portfolio(
    universe: str,
    result: sorts.Backtest,
    months: np.ndarray,
    parts: pl.DataFrame,
    market: pl.DataFrame,
    config: Config,
) -> dict[str, object]:
    """The columns of ``main`` that describe one portfolio."""
    monthly = result.monthly.filter(universe=universe)
    if not testable(result.returns(universe), months):
        return {"n_months": monthly.height}
    gross, net, cost = (monthly[name].to_numpy() for name in ("gross", "ret", "cost"))
    volatility = float(np.std(net, ddof=1)) * _ROOT_YEAR
    sharpe = stats.sharpe_ratio(net)

    # The standard error of a Sharpe ratio, as in the test of a gap: from the series
    # that carries the uncertainty of both the mean and the volatility.
    z = (net - net.mean()) / net.std(ddof=1)
    test = stats.ewc(z - sharpe / 2 * (z**2 - 1), config.statistics.ewc_scale)
    low, high = test.interval(config.decision.significance)
    half_width = (high - low) / 2

    legs = monthly.join(market, on="month", how="left", validate="1:1")
    if legs["market"].null_count():
        raise ValueError(f"{universe}: a month of the portfolio has no market return")
    held = decompose.portfolio_parts(result.weights, parts, universe)
    costs = result.costs(universe)
    split = compare.equal_risk_parts(held, held, costs, costs).a
    return {
        "n_months": monthly.height,
        "gross_return": float(gross.mean()) * _YEAR,
        **{
            f"net_return_{m:g}x": float(
                result.returns(universe, multiplier=m)["ret"].to_numpy().mean()
            )
            * _YEAR
            for m in config.portfolio.cost_multipliers
        },
        "volatility": volatility,
        "sharpe": sharpe * _ROOT_YEAR,
        "sharpe_adjusted": stats.adjusted_sharpe_ratio(net, config.statistics.ewc_scale)
        * _ROOT_YEAR,
        "sharpe_ci_low": (sharpe - half_width) * _ROOT_YEAR,
        "sharpe_ci_high": (sharpe + half_width) * _ROOT_YEAR,
        "newey_west_t": stats.newey_west(net, config.statistics.hac_lags).t_stat,
        "turnover": float(monthly["turnover"].to_numpy().mean()),
        "break_even_cost": break_even_multiplier(gross, cost),
        "leverage_for_target_volatility": TARGET_VOLATILITY / volatility,
        "long_minus_universe": float((legs["long"] - legs["market"]).to_numpy().mean()) * _YEAR,
        "short_minus_universe": float((legs["short"] - legs["market"]).to_numpy().mean()) * _YEAR,
        "not_bought": int(result.quintiles.filter(universe=universe)["n_no_weight"].sum()),
        "without_return": int(result.legs.filter(universe=universe)["n_missing_return"].sum()),
        **{name: getattr(split, name) for name in _SPLIT},
    }


def _evidence(
    universe: str,
    pair: Sequence[sorts.Backtest],
    parts: pl.DataFrame,
    factors: pl.DataFrame,
    config: Config,
) -> compare.UniverseEvidence:
    """Everything the decision rule reads about two portfolios, without the holdout."""
    a, b = pair
    net_a, net_b = a.returns(universe), b.returns(universe)
    development = _sharpe_gap(net_a, net_b, config)
    held_a, held_b = (decompose.portfolio_parts(r.weights, parts, universe) for r in pair)
    split = compare.equal_risk_parts(held_a, held_b, a.costs(universe), b.costs(universe))
    market, carry = (
        factors.filter(universe=universe, factor=factor)
        .join(net_a, on="month", how="semi")
        .select("month", "ret")
        .sort("month")
        for factor in ("market", "carry")
    )
    if net_a.equals(net_b):
        adjusted = compare.FactorAdjusted(
            *(0.0,) * 7, degrees_of_freedom=development.degrees_of_freedom
        )
    else:
        adjusted = compare.factor_adjusted(net_a, net_b, market, carry, config)
    next_month = _sharpe_gap(a.returns(universe, "ret_bgn"), b.returns(universe, "ret_bgn"), config)
    return compare.UniverseEvidence(development, split, adjusted, next_month)


def _judged(judged: compare.UniverseVerdict) -> dict[str, object]:
    """The columns of the verdict and the conditions it rests on."""
    return {
        "verdict": str(judged.verdict),
        "p_value_holm": judged.adjusted_p_value,
        **{c.name.lower(): holds for c, holds in judged.conditions.items()},
        "failed_conditions": "; ".join(c.name.lower() for c in judged.failed) or None,
        "verdict_whatever_the_holdout": judged.settled and str(judged.settled),
    }


def _sharpe_gap(a: pl.DataFrame, b: pl.DataFrame, config: Config) -> compare.SharpeDifference:
    """:func:`cvml.evaluate.compare.sharpe_difference`, also for one series twice.

    Two portfolios with the same returns have a gap of exactly 0, which has no
    test to run: its interval is that point and its p-value 1.
    """
    if not a.equals(b):
        return compare.sharpe_difference(a, b, config)
    returns = a["ret"].to_numpy()
    sharpe = stats.sharpe_ratio(returns) * _ROOT_YEAR
    return compare.SharpeDifference(
        n_months=a.height,
        sharpe_a=sharpe,
        sharpe_b=sharpe,
        difference=0.0,
        standard_error=0.0,
        t_stat=0.0,
        p_value=1.0,
        ci_low=0.0,
        ci_high=0.0,
        smallest_detectable_edge=None,
        degrees_of_freedom=stats.ewc(returns, config.statistics.ewc_scale).degrees_of_freedom,
    )


def return_months(
    book: sorts.Book, signals: Iterable[pl.DataFrame], period: str | None = None
) -> np.ndarray:
    """The return months of the signals, as an array of month indices.

    ``book`` is of :func:`cvml.portfolio.sorts.prepare` and ``signals`` are tables
    with ``month`` (formation month). The result is the month after each of theirs
    that has a return month. ``period`` is ``development``, ``holdout`` or nothing;
    with it, raises :class:`ValueError` unless they are all the months of that
    period.
    """
    formed = pl.concat([table["month"].cast(pl.Int64) for table in signals]).unique()
    rows = book.rows.filter(pl.col("month").is_in(formed.implode()))
    months: np.ndarray = rows["month"].unique().sort().to_numpy() + 1
    if period is not None:
        wanted = getattr(book.config.periods, period)
        every = np.arange(wanted.first.index, wanted.last.index + 1)
        if not np.array_equal(months, every):
            raise ValueError(
                f"the signals have {len(months)} return months, not the {len(every)} of {period}"
            )
    return months


def testable(returns: pl.DataFrame, expected: np.ndarray | None = None) -> bool:
    """Whether the months of a return series are enough for a test and have no hole.

    ``returns`` has ``month`` (month index). ``expected``, if given, is the array of
    months they must also be.
    """
    months = returns["month"].to_numpy()
    if expected is not None and not np.array_equal(months, expected):
        return False
    return len(months) >= stats.MIN_MONTHS and bool(np.all(np.diff(months) == 1))


def _gap(
    a: pl.DataFrame, b: pl.DataFrame, gap: compare.SharpeDifference | None
) -> dict[str, object]:
    """The columns of one gap: only ``n_months`` when there is no test."""
    if not a["month"].equals(b["month"]):
        raise ValueError("the two portfolios of a comparison cover different months")
    row: dict[str, object] = {"n_months": a.height}
    if gap is not None:
        raw = (a["ret"] - b["ret"]).to_numpy().mean()
        row["raw_return_gap_not_at_equal_risk"] = float(raw) * _YEAR
        row |= {"sharpe_arm": gap.sharpe_a, "sharpe_against": gap.sharpe_b}
        row |= {name: getattr(gap, name) for name in _GAP}
    return row


def _trailing(a: pl.DataFrame, b: pl.DataFrame, config: Config) -> dict[str, object]:
    """The gap when each month is divided by the volatility of the months before it."""
    volatility = pl.col("ret").rolling_std(TRAILING_MONTHS).shift(1)
    scaled_a, scaled_b = (
        table.select("month", ret=pl.col("ret") / volatility).slice(TRAILING_MONTHS)
        for table in (a, b)
    )
    row: dict[str, object] = {"trailing_months": scaled_a.height}
    if testable(scaled_a):
        gap = _sharpe_gap(scaled_a, scaled_b, config)
        row |= {
            "trailing_difference": gap.difference,
            "trailing_ci_low": gap.ci_low,
            "trailing_ci_high": gap.ci_high,
        }
    return row


# --- the tables of a run -----------------------------------------------------


def main(
    argv: Sequence[str] | None = None,
    *,
    panel_file: Path | None = None,
    derived: Path | None = None,
    daily_path: Path | None = None,
    listing_dir: Path | None = None,
    job_dir: Path | None = None,
) -> int:
    """Write ``main.csv``, ``comparison.csv`` and ``monthly_long_short.csv``.

    ``argv`` are the arguments, ``--period development`` or ``--period holdout``.
    The signals are those of protocol B that ``signals.json`` names. The tables go to
    :func:`cvml.run_signals.results_dir`, and the verdict to the log. With
    ``--period holdout``, refused while the holdout is locked, the tables describe
    the holdout months, and the verdict is that of the development period with the
    holdout's gap added.

    The keyword arguments are for tests. ``panel_file``, ``derived`` and
    ``daily_path`` name other tables than the raw ones. ``listing_dir`` is the folder
    with the period's ``signals.json``; the holdout also reads the development one,
    in ``dev`` beside it. For ``job_dir`` see :func:`cvml.run_signals.stage`.

    Returns the exit code: 0, or 1 when the raw files do not verify. Raises what
    :func:`main_result` and :func:`~cvml.run_signals.load_signals` raise.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(prog="python -m cvml.evaluate.main_result")
    run_signals.add_period_argument(parser)
    period = parser.parse_args(argv).period
    if panel_file is None and manifest.main(["verify"]):
        return 1

    panel = load_panel(panel_file, derived)
    book = sorts.prepare(panel)
    parts = decompose.bond_parts(panel, daily_path=daily_path)

    def result_of(months_of: str, listings: Path | None) -> MainResult:
        signals = {
            name: run_signals.load_signals(
                name, _PROTOCOL, months_of, listing_dir=listings, job_dir=job_dir
            )
            for name in MODELS
        }
        return main_result(book, panel, signals, parts, months_of)

    result = result_of(period, listing_dir)
    comparison = result.comparison
    if period == "holdout":
        before = None if listing_dir is None else listing_dir.parent / "dev"
        development = result_of("development", before).evidence
        comparison = _with_holdout(comparison, development, result.evidence, book.config)

    month = pl.col("month").map_elements(run_signals.month_text, return_dtype=pl.String)
    tables = {
        "main.csv": result.main,
        "comparison.csv": comparison,
        "monthly_long_short.csv": result.monthly.with_columns(month),
    }
    folder = run_signals.results_dir(period, job_dir)
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.write_csv(folder / name, float_precision=_DECIMALS)
        _log.info("wrote %s (%d rows)", folder / name, table.height)
    for row in comparison.filter(pl.col("verdict").is_not_null()).iter_rows(named=True):
        _log.info("verdict %s: %s", row["universe"], row["verdict"])
    return 0


def _with_holdout(
    comparison: pl.DataFrame,
    development: Mapping[str, compare.UniverseEvidence],
    holdout: Mapping[str, compare.UniverseEvidence],
    config: Config,
) -> pl.DataFrame:
    """``comparison`` of the holdout months, with the verdict of the whole rule.

    The rule reads the development period and only the sign of the holdout's gap.
    """
    evidence = {
        universe: replace(found, holdout=holdout[universe].development)
        for universe, found in development.items()
    }
    verdicts = compare.verdict(evidence, config)
    rows = comparison.to_dicts()
    for row in rows:
        if row["verdict"] is not None:  # the primary comparison on ``all``
            row |= _judged(verdicts[row["universe"]])
    return pl.DataFrame(rows, schema=comparison.schema)


if __name__ == "__main__":
    sys.exit(main())
