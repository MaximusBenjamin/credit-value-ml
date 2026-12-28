"""Does retuning, or a longer training window, help?

::

    fit_rows = fit_gap(fit, "m1-fixed", config.periods.development, config)
    by_date = advantage_by_date(issuers, swap, own, config)
    advantage = advantage_summary(by_date, config)

Functions take tables and give tables. A retuning ``date``, and the ``month`` of a
fit table or a signal, is a month index ``year * 12 + month``; a fit table and a
signal state formation months. ``universe`` is ``ig`` or ``hy``. Losses are
squared errors.

The tables of the tuning:

``trials``
    ``universe``, ``date``, ``run``, ``trial``, ``loss`` and one column per
    setting. Run 0 is the tuning whose settings are used; runs 1 and 2 repeat it
    at a few dates with other folds and another search seed.
``issuers``
    The loss of every trial of run 0 by issuer group: ``universe``, ``date``,
    ``trial``, ``issuer_group``, ``loss_sum``, ``rows``.
``swap``
    The settings chosen at date ``source``, scored at another ``date``, by issuer
    group: ``universe``, ``date``, ``source``, ``issuer_group``, ``loss_sum``,
    ``rows``. A missing ``source`` marks the settings of M1-fixed, which are
    scored at every date.
``own``
    The new fits of a date's own settings, with new random draws, by issuer
    group: ``universe``, ``date``, ``trial``, ``issuer_group``, ``loss_sum``,
    ``rows``. It holds the trials that :func:`own_fits` names.

Every summary has the columns :data:`COLUMNS`, so that they stack into one file.

``python -m cvml.evaluate.adapting [--period development]`` reads these tables
from the units of the long runs and writes ``adapting.csv`` and
``chosen_settings.csv``. Repeats and swaps are not run in the holdout, so there
it leaves out the own-date advantage, the mean losses and the noise shares.
"""

import argparse
import hashlib
import json
import logging
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray

from cvml.checkpoint import Key, load_unit
from cvml.config import Config, Month, Period, load_config
from cvml.data.panel import load_panel
from cvml.evaluate import stats
from cvml.evaluate.compare import MONTH, SharpeDifference, sharpe_difference
from cvml.models import tune
from cvml.models.xgb import SPACE
from cvml.portfolio.sorts import UNIVERSES, Book, backtest, prepare
from cvml.run_signals import (
    LISTINGS,
    add_period_argument,
    load_signals,
    month_text,
    results_dir,
    stage,
    studies,
)

# Random halvings of the issuers behind the own-date advantage.
SPLITS = 100
# Tunings of a date that has repeats: run 0 and two more.
RUNS = 3
# A drawn (not whole-number) setting is on the edge within this share of its range.
EDGE_TOLERANCE = 0.01
# Return years over which the fit gap is also shown, as description only.
DESCRIPTION_YEARS = {"2008-09": (2008, 2009), "2010-14": (2010, 2014), "2015-18": (2015, 2018)}
# The pairs ``(a, b)`` of the Sharpe tests, ``a`` minus ``b``, by secondary question.
SHARPE_PAIRS = {5: ("m1", "m1-fixed"), 6: ("m1-long", "m1")}
# The variant of each question's fit test: its error minus that of M1.
FIT_VARIANTS = {5: "m1-fixed", 6: "m1-long"}

HINDSIGHT = "hindsight (bound, not usable in practice)"
# The date in the unit names of the one study of M1-fixed.
_FIXED_DATE = Month(2008, 1).index
_REPOSITORY = Path(__file__).resolve().parents[3]
COLUMNS = {
    "universe": pl.String,
    "measure": pl.String,
    "of": pl.String,
    "period": pl.String,
    "value": pl.Float64,
    "ci_low": pl.Float64,
    "ci_high": pl.Float64,
    "p_value": pl.Float64,
    "n": pl.Int64,
}

# Setting name to (low, high, kind), kind ``int``, ``log_int``, ``float`` or ``log``.
Space = Mapping[str, tuple[float, float, str]]
Floats = NDArray[np.float64]


@dataclass(frozen=True)
class _Date:
    """The losses at one retuning date, all over the same issuer groups."""

    date: int
    groups: pl.Series
    rows: Floats
    trials: NDArray[np.int64]
    # Sums of losses: (trials, issuers), then one vector per source date.
    own: Floats
    others: dict[int, Floats]
    fixed: Floats


def fit_gap(fit: pl.DataFrame, variant: str, period: Period, config: Config) -> pl.DataFrame:
    """Mean monthly error of ``variant`` minus that of M1, with its EWC test.

    ``fit`` has ``arm``, ``protocol``, ``universe``, ``month`` (formation month) and
    ``mse``; only protocol ``b`` is read. ``variant`` is an arm, ``period`` the return
    months, and ``config`` gives the test's settings. Both arms must hold exactly the
    formation months of the return months of ``period``, else :class:`ValueError`.

    Returns rows of :data:`COLUMNS`, measure ``fit_gap``, per universe. A positive
    gap says M1 fits better. The rows of :data:`DESCRIPTION_YEARS` that lie inside
    ``period`` carry the mean alone.
    """
    months = list(range(period.first.index - 1, period.last.index))
    out = []
    for universe in UNIVERSES:
        errors = []
        for arm in (variant, "m1"):
            series = fit.filter(arm=arm, protocol="b", universe=universe).sort(MONTH)
            if series[MONTH].to_list() != months:
                raise ValueError(f"{arm} {universe}: the fit table does not hold each month once")
            errors.append(series["mse"].to_numpy())
        gap = errors[0] - errors[1]
        test = stats.ewc(gap, config.statistics.ewc_scale)
        low, high = test.interval(config.decision.significance)
        out.append(
            _row(universe, "fit_gap", variant, "all", test.mean, len(gap), low, high, test.p_value)
        )
        years = (np.array(months)) // 12  # the year of the return month, t + 1
        for label, (first, last) in DESCRIPTION_YEARS.items():
            inside = (years >= first) & (years <= last)
            if first >= period.first.year and last <= period.last.year:
                mean = float(gap[inside].mean())
                out.append(_row(universe, "fit_gap", variant, label, mean, int(inside.sum())))
    return _table(out)


def sharpe_gaps(
    book: Book, signals: Mapping[str, pl.DataFrame], config: Config
) -> dict[tuple[int, str], SharpeDifference]:
    """The Sharpe test of questions 5 and 6, by question and universe.

    ``book`` comes from :func:`cvml.portfolio.sorts.prepare`, ``signals`` holds the
    protocol B signals of the arms of :data:`SHARPE_PAIRS` and ``config`` the
    settings. Returns a :class:`~cvml.evaluate.compare.SharpeDifference` for each
    (question, universe).
    """
    arms = sorted({arm for pair in SHARPE_PAIRS.values() for arm in pair})
    results = {arm: backtest(book, signals[arm]) for arm in arms}
    return {
        (question, universe): sharpe_difference(
            results[a].returns(universe), results[b].returns(universe), config
        )
        for question, (a, b) in SHARPE_PAIRS.items()
        for universe in UNIVERSES
    }


def sharpe_rows(gaps: Mapping[tuple[int, str], SharpeDifference]) -> pl.DataFrame:
    """The Sharpe gaps of :func:`sharpe_gaps`, as rows of :data:`COLUMNS`.

    ``gaps`` is the output of that function. ``value`` and the interval are per year.
    """
    return _table(
        [
            _row(
                universe,
                "sharpe_gap",
                " minus ".join(SHARPE_PAIRS[question]),
                "all",
                gap.difference,
                gap.n_months,
                gap.ci_low,
                gap.ci_high,
                gap.p_value,
            )
            for (question, universe), gap in gaps.items()
        ]
    )


def secondary_inputs(summaries: pl.DataFrame) -> pl.DataFrame:
    """The tests of questions 5 and 6, as the table of secondary tests reads them.

    ``summaries`` holds the rows of :func:`fit_gap` of both variants and those of
    :func:`sharpe_rows`, as ``adapting.csv`` does. Returns ``question``, ``test``
    (``fit`` or ``sharpe``), ``universe``, ``estimate`` and ``p_value``, the input of
    :func:`cvml.evaluate.secondary.secondary_table`.
    """
    out = []
    for question, variant in FIT_VARIANTS.items():
        pair = " minus ".join(SHARPE_PAIRS[question])
        for universe in UNIVERSES:
            for test, measure, of in (("fit", "fit_gap", variant), ("sharpe", "sharpe_gap", pair)):
                rows = summaries.filter(universe=universe, measure=measure, of=of, period="all")
                out.append((question, test, universe, *rows.select("value", "p_value").row(0)))
    return pl.DataFrame(
        out, schema=["question", "test", "universe", "estimate", "p_value"], orient="row"
    )


def chosen(trials: pl.DataFrame) -> pl.DataFrame:
    """The best trial of every universe, date and run: lowest loss, then lowest number.

    ``trials`` is the table described above; the result has the same columns.
    """
    return (
        trials.sort("universe", "date", "run", "loss", "trial")
        .group_by("universe", "date", "run", maintain_order=True)
        .first()
    )


def issuer_halves(issuers: int, splits: int, seed_text: str) -> NDArray[np.bool_]:
    """Random halvings of ``issuers`` groups, shaped (splits, issuers).

    ``splits`` is the number of halvings. True marks half A, the rest is half B. The
    same ``seed_text`` gives the same halves in every process.
    """
    digest = hashlib.sha256(seed_text.encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
    halves = np.zeros((splits, issuers), dtype=np.bool_)
    for split in halves:
        split[rng.permutation(issuers)[: issuers // 2]] = True
    return halves


def half_a_winners(
    issuers: pl.DataFrame, universe: str, date: int, config: Config
) -> tuple[NDArray[np.bool_], NDArray[np.int64]]:
    """The halvings of one date and the trial that wins each of them.

    ``issuers`` is the table described above, ``universe`` is ``ig`` or ``hy``,
    ``date`` a retuning month index and ``config`` gives the seed. Returns
    :func:`issuer_halves` over the sorted issuer groups of the date, and for each
    halving the number of the trial with the lowest loss on half A; of equal losses,
    the lowest number. Raises :class:`ValueError` unless every trial has a loss on
    every group.
    """
    here = issuers.filter(universe=universe, date=date)
    _, trials, rows, losses = _trial_losses(here, f"{universe} {_month_name(date)}")
    halves = issuer_halves(len(rows), SPLITS, f"swap|{universe}|{date}|{config.base_seed}")
    first = halves.astype(np.float64).T
    return halves, trials[np.argmin((losses @ first) / (rows @ first), axis=0)]


def own_fits(issuers: pl.DataFrame, config: Config) -> dict[str, tuple[str, int, int]]:
    """The new fits that the own-date advantage needs.

    ``issuers`` is the table described above and ``config`` gives the seed. Every
    trial that wins on half A in at least one halving of its date is fitted again, as
    ``swap/<universe>/<date>/own-<trial>``. Returns a map from each such unit name to
    (universe, date, trial).
    """
    found = {}
    for universe in UNIVERSES:
        for date in sorted(issuers.filter(universe=universe)["date"].unique().to_list()):
            winners = half_a_winners(issuers, universe, date, config)[1]
            for trial in np.unique(winners).tolist():
                name = f"swap/{universe}/{month_text(date)}/own-{trial:03d}"
                found[name] = (universe, date, trial)
    return found


def advantage_by_date(
    issuers: pl.DataFrame, swap: pl.DataFrame, own: pl.DataFrame, config: Config
) -> pl.DataFrame:
    """The own-date advantage of every universe and date.

    ``issuers``, ``swap`` and ``own`` are the tables described above, and ``config``
    gives the seed. On each of :data:`SPLITS` halvings of the issuers, the date's own
    settings are those of its trial that is best on half A, and their loss on half B
    is that of their new fit in ``own``. The saved trial is never scored: its random
    draws helped it win on half A and would help it on half B too. ``advantage`` is
    the mean loss on half B of the settings chosen at every other date, minus that of
    the own settings, averaged over the halvings.

    Returns ``universe``, ``date`` and ``advantage`` (a squared error; positive means
    the own settings are better). Raises :class:`ValueError` if a winner has no new
    fit or the losses are incomplete.
    """
    out = []
    for universe in UNIVERSES:
        for at in _losses(issuers, swap, universe):
            halves, winners = half_a_winners(issuers, universe, at.date, config)
            second = (~halves).astype(np.float64).T
            rows_b = at.rows @ second
            fitted = np.unique(winners)
            new = own.filter(
                (pl.col("universe") == universe)
                & (pl.col("date") == at.date)
                & pl.col("trial").is_in(fitted.tolist())
            ).sort("trial", "issuer_group")
            label = f"{universe} {_month_name(at.date)}, new fits"
            _complete(new, fitted.tolist(), "trial", at.groups, at.rows, label)
            sums = new["loss_sum"].to_numpy().reshape(len(fitted), len(at.groups))
            mine = (sums @ second)[np.searchsorted(fitted, winners), np.arange(SPLITS)] / rows_b
            others = (np.stack(list(at.others.values())) @ second).mean(axis=0) / rows_b
            out.append((universe, at.date, float((others - mine).mean())))
    return pl.DataFrame(out, schema=["universe", "date", "advantage"], orient="row")


def advantage_summary(by_date: pl.DataFrame, config: Config) -> pl.DataFrame:
    """Mean own-date advantage over all dates, with its EWC interval.

    ``by_date`` is the output of :func:`advantage_by_date` and ``config`` gives the
    test's settings. Returns rows of :data:`COLUMNS`: ``own_date_advantage`` and
    ``regime_word_allowed``, 1 when the whole interval lies above zero.

    ``regime_word_allowed`` is only the first rule for saying "market regime". The
    text also asks that the retuned settings fit significantly better, see
    ``docs/PROTOCOL.md``.
    """
    out = []
    for universe in UNIVERSES:
        values = by_date.filter(universe=universe).sort("date")["advantage"].to_numpy()
        test = stats.ewc(values, config.statistics.ewc_scale)
        low, high = test.interval(config.decision.significance)
        out.append(
            _row(
                universe,
                "own_date_advantage",
                "retuned",
                "all",
                test.mean,
                len(values),
                low,
                high,
                test.p_value,
            )
        )
        out.append(
            _row(universe, "regime_word_allowed", "retuned", "all", float(low > 0), len(values))
        )
    return _table(out)


def mean_losses(
    trials: pl.DataFrame, issuers: pl.DataFrame, swap: pl.DataFrame, space: Space
) -> pl.DataFrame:
    """Loss averaged over the dates: retuned, fixed, and the best in hindsight.

    ``trials``, ``issuers`` and ``swap`` are the tables described above and ``space``
    the settings and their ranges. Returns rows of :data:`COLUMNS`, measure
    ``mean_loss``.

    Hindsight is the single setting with the lowest mean loss among those scored at
    every date: the settings chosen at each date, those of M1-fixed, and the trials
    whose settings every date shares. ``of`` names it. It bounds what any constant
    choice could reach and is not usable in practice.
    """
    out = []
    best = chosen(trials).filter(run=0)
    for universe in UNIVERSES:
        dates = _losses(issuers, swap, universe)
        picked = dict(best.filter(universe=universe).select("date", "trial").iter_rows())
        retuned = [_loss(_own(at, picked[at.date]), at) for at in dates]
        candidates = {"fixed": [_loss(at.fixed, at) for at in dates]}
        for source, trial in picked.items():
            candidates[f"chosen {_month_name(source)}"] = [
                _loss(_own(at, trial) if at.date == source else at.others[source], at)
                for at in dates
            ]
        shared = (
            trials.filter(universe=universe, run=0)
            .group_by(list(space), maintain_order=True)
            .agg("date", "trial")
            .filter(pl.col("date").list.n_unique() == len(dates))
        )
        for group in shared.iter_rows(named=True):
            trial_at = dict(zip(group["date"], group["trial"], strict=True))
            candidates[f"shared trial {min(group['trial'])}"] = [
                _loss(_own(at, trial_at[at.date]), at) for at in dates
            ]
        name = min(candidates, key=lambda key: float(np.mean(candidates[key])))
        for of, losses in (
            ("retuned", retuned),
            ("fixed", candidates["fixed"]),
            (f"{HINDSIGHT}: {name}", candidates[name]),
        ):
            out.append(_row(universe, "mean_loss", of, "all", float(np.mean(losses)), len(dates)))
    return _table(out)


def noise_shares(choices: pl.DataFrame, space: Space) -> pl.DataFrame:
    """Share of the movement of a chosen setting that is beyond noise.

    ``choices`` is the output of :func:`chosen` and ``space`` the settings and their
    ranges. Only dates with repeats count. The variance within a date is that of its
    :data:`RUNS` choices; the variance across dates that of one run's choices over
    the dates, averaged over the runs, so that it holds the same noise once. The
    share is ``1 - within / across``, floored at 0, and missing when the setting
    never moves. Settings drawn on a log scale are compared in logs; of the others
    only ``depth`` is shown.

    Returns rows of :data:`COLUMNS`, measure ``noise_share``. Raises
    :class:`ValueError` without all runs at two dates or more.
    """
    out = []
    for universe in UNIVERSES:
        mine = choices.filter(universe=universe)
        repeated = mine.filter(pl.col("run") > 0)["date"].unique()
        mine = mine.filter(pl.col("date").is_in(repeated.implode())).sort("date", "run")
        if mine["run"].to_list() != list(range(RUNS)) * len(repeated) or len(repeated) < 2:
            raise ValueError(f"{universe}: need runs 0 to {RUNS - 1} at two dates or more")
        for name, (_, _, kind) in space.items():
            if name != "depth" and not kind.startswith("log"):
                continue
            values = mine[name].to_numpy().astype(np.float64).reshape(-1, RUNS)
            if kind.startswith("log"):
                values = np.log(values)
            within = float(np.var(values, axis=1, ddof=1).mean())
            across = float(np.var(values, axis=0, ddof=1).mean())
            share = max(0.0, 1.0 - within / across) if np.ptp(values) > 0 and across else None
            out.append(_row(universe, "noise_share", name, "all", share, len(repeated)))
    return _table(out)


def edge_shares(choices: pl.DataFrame, space: Space) -> pl.DataFrame:
    """Share of the dates whose chosen setting (run 0) sits on an end of its range.

    ``choices`` is the output of :func:`chosen` and ``space`` the settings and their
    ranges. Returns rows of :data:`COLUMNS`, measure ``edge_share``.
    """
    out = []
    for universe in UNIVERSES:
        mine = choices.filter(universe=universe, run=0)
        for name, bounds in space.items():
            on_edge = _on_edge(mine[name].to_numpy(), bounds)
            out.append(
                _row(universe, "edge_share", name, "all", float(on_edge.mean()), mine.height)
            )
    return _table(out)


def chosen_table(
    trials: pl.DataFrame, fixed: pl.DataFrame, spreads: pl.DataFrame, space: Space
) -> pl.DataFrame:
    """Every chosen setting, beside the median spread: the figure's numbers.

    ``trials`` is the table described above. ``fixed`` has ``universe`` and one
    column per setting, one row per universe. ``spreads`` has ``universe``, ``date``
    and ``median_cs`` (a decimal). ``space`` is the settings and their ranges.

    Returns ``universe``, ``date`` (``YYYY-MM``), ``run``, ``loss``, the settings,
    ``on_edge`` and ``median_cs``. ``run`` is ``retuned``, ``repeat-1``, ``repeat-2``
    or ``fixed``; a fixed row has no date, loss or spread. ``on_edge`` names the
    settings that sit on an end of their range. Raises :class:`ValueError` when a
    retuning date has no median spread.
    """
    names = list(space)
    best = chosen(trials).select(
        "universe",
        "date",
        pl.when(pl.col("run") == 0)
        .then(pl.lit("retuned"))
        .otherwise(pl.format("repeat-{}", "run"))
        .alias("run"),
        "loss",
        *names,
    )
    table = pl.concat(
        [best, fixed.select("universe", pl.lit("fixed").alias("run"), *names)],
        how="diagonal_relaxed",
    )
    flags = [_on_edge(table[name].to_numpy(), space[name]) for name in names]
    on_edge = [
        " ".join(name for name, hit in zip(names, row, strict=True) if hit)
        for row in zip(*flags, strict=True)
    ]
    joined = table.with_columns(on_edge=pl.Series(on_edge, dtype=pl.String)).join(
        spreads, on=["universe", "date"], how="left", validate="m:1", maintain_order="left"
    )
    if joined.filter(pl.col("date").is_not_null() & pl.col("median_cs").is_null()).height:
        raise ValueError("a retuning date has no median spread")
    return joined.with_columns(
        date=pl.col("date").map_elements(_month_name, return_dtype=pl.String)
    )


def _losses(issuers: pl.DataFrame, swap: pl.DataFrame, universe: str) -> list[_Date]:
    """The loss sums of one universe by date, checked to be complete and comparable."""
    own = issuers.filter(universe=universe)
    other = swap.filter(universe=universe)
    dates = sorted(own["date"].unique().to_list())
    if sorted(other["date"].unique().to_list()) != dates:
        raise ValueError(f"{universe}: the swap table and the trials have other dates")
    out = []
    for date in dates:
        label = f"{universe} {_month_name(date)}"
        groups, trials, rows, matrix = _trial_losses(own.filter(date=date), label)

        swapped = other.filter(date=date).sort("source", "issuer_group", nulls_last=True)
        elsewhere = [source for source in dates if source != date]
        sources = [*elsewhere, None]
        _complete(swapped, sources, "source", groups, rows, label)
        sums = swapped["loss_sum"].to_numpy().reshape(len(sources), len(groups))
        out.append(
            _Date(
                date=date,
                groups=groups,
                rows=rows,
                trials=trials,
                own=matrix,
                others={source: sums[i] for i, source in enumerate(elsewhere)},
                fixed=sums[-1],
            )
        )
    return out


def _trial_losses(
    here: pl.DataFrame, label: str
) -> tuple[pl.Series, NDArray[np.int64], Floats, Floats]:
    """The trials of one date, from their rows in ``issuers``.

    Gives the sorted issuer groups, the sorted trial numbers, the rows of each
    group, and the loss sums shaped (trials, groups).
    """
    here = here.sort("trial", "issuer_group")
    groups = here["issuer_group"].unique().sort()
    trials = here["trial"].unique().sort()
    rows = _complete(here, trials.to_list(), "trial", groups, None, label)
    matrix = here["loss_sum"].to_numpy().reshape(len(trials), len(groups))
    return groups, trials.to_numpy(), rows, matrix


def _complete(
    table: pl.DataFrame,
    entries: list[int] | list[int | None],
    by: str,
    groups: pl.Series,
    rows: Floats | None,
    label: str,
) -> Floats:
    """Check that every entry covers every issuer group once, with the same rows.

    ``table`` is sorted by ``by`` and ``issuer_group``; ``entries`` in that order.
    Gives back the rows of each issuer group.
    """
    expected_entries = [entry for entry in entries for _ in range(len(groups))]
    if (
        table[by].to_list() != expected_entries
        or table["issuer_group"].to_list() != groups.to_list() * len(entries)
        or table["loss_sum"].null_count()
    ):
        raise ValueError(f"{label}: not one loss for every {by} and issuer group")
    counts = table["rows"].to_numpy().astype(np.float64).reshape(len(entries), len(groups))
    expected = counts[0] if rows is None else rows
    if not np.all(counts == expected) or not np.all(expected > 0):
        raise ValueError(f"{label}: the settings were not scored on the same rows")
    return expected


def _own(at: _Date, trial: int) -> Floats:
    sums: Floats = at.own[np.searchsorted(at.trials, trial)]
    return sums


def _loss(sums: Floats, at: _Date) -> float:
    return float(sums.sum() / at.rows.sum())


def _on_edge(values: NDArray[np.generic], bounds: tuple[float, float, str]) -> NDArray[np.bool_]:
    low, high, kind = bounds
    numbers = values.astype(np.float64)
    if kind.endswith("int"):
        return (numbers <= low) | (numbers >= high)
    if kind == "log":
        numbers, low, high = np.log(numbers), float(np.log(low)), float(np.log(high))
    margin = EDGE_TOLERANCE * (high - low)
    return (numbers <= low + margin) | (numbers >= high - margin)


def _month_name(index: int) -> str:
    return f"{(index - 1) // 12}-{(index - 1) % 12 + 1:02d}"


def _row(
    universe: str,
    measure: str,
    of: str,
    period: str,
    value: float | None,
    n: int,
    ci_low: float | None = None,
    ci_high: float | None = None,
    p_value: float | None = None,
) -> tuple[object, ...]:
    return (universe, measure, of, period, value, ci_low, ci_high, p_value, n)


def _table(rows: list[tuple[object, ...]]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=COLUMNS, orient="row")


def main(
    argv: Sequence[str] | None = None,
    *,
    listing_dir: Path | None = None,
    job_dir: Path | None = None,
) -> int:
    """Write ``adapting.csv`` and ``chosen_settings.csv``.

    The trials of a study and the swaps are read from the stage that ``trials`` of
    ``signals.json`` or ``variants.json`` names for them: ``m1``, ``m1-fixed``,
    ``m1-repeat-1``, ``m1-repeat-2`` and ``swap``. The fit tables ``fit.csv`` and
    ``fit_variants.csv`` are read beside those listings.

    ``argv`` are the arguments, ``--period development`` or ``--period holdout``.
    ``listing_dir`` holds those files, by default the results folder of the
    repository, and ``job_dir`` is the job folder. Returns the exit code, 0. Raises
    what the functions above and :func:`~cvml.run_signals.load_signals` raise.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(prog="python -m cvml.evaluate.adapting")
    add_period_argument(parser)
    period = parser.parse_args(argv).period
    config = load_config()
    months: Period = getattr(config.periods, period)
    committed = listing_dir or results_dir(period, _REPOSITORY)

    dates = sorted({study.month for study in studies("m1", period, config)})
    stages: dict[str, str] = {}
    # signals.json last, so that it comes first, as in ``stage``.
    for name in reversed(LISTINGS):
        if (committed / name).exists():
            stages |= json.loads((committed / name).read_text())["trials"]
    where = {
        arm: stage(name, period, listing_dir=listing_dir, job_dir=job_dir)
        for arm, name in stages.items()
    }

    trials, issuers = study_tables(where["m1"], "m1", dates, 0, config)
    fixed, _ = study_tables(where["m1-fixed"], "m1-fixed", [_FIXED_DATE], 0, config)
    repeated = period == "development"  # repeats and swaps are not run in the holdout
    if repeated:
        for run in range(1, RUNS):
            arm = f"m1-repeat-{run}"
            at = [month.index for month in config.models.repeat_dates]
            trials = pl.concat([trials, study_tables(where[arm], arm, at, run, config)[0]])

    fit = pl.concat(
        pl.read_csv(
            committed / name,
            columns=["arm", "protocol", "universe", MONTH, "mse"],
            schema_overrides={"mse": pl.Float64},
        )
        for name in ("fit.csv", "fit_variants.csv")
    )
    arms = sorted({arm for pair in SHARPE_PAIRS.values() for arm in pair})
    signals = {
        arm: load_signals(arm, "b", period, listing_dir=listing_dir, job_dir=job_dir)
        for arm in arms
    }
    panel = load_panel()
    choices = chosen(trials)
    fit_rows = [fit_gap(fit, variant, months, config) for variant in FIT_VARIANTS.values()]
    summaries = [
        *fit_rows,
        sharpe_rows(sharpe_gaps(prepare(panel, config), signals, config)),
        edge_shares(choices, SPACE),
    ]
    if repeated:
        swap = _swap_table(where["swap"], dates)
        own = _own_table(where["swap"], issuers, config)
        summaries += [
            advantage_summary(advantage_by_date(issuers, swap, own, config), config),
            mean_losses(trials, issuers, swap, SPACE),
            noise_shares(choices, SPACE),
        ]

    spreads = (
        panel.filter(pl.col("eligible") & pl.col(MONTH).is_in(dates))
        .group_by(
            universe=pl.when("hy").then(pl.lit("hy")).otherwise(pl.lit("ig")),
            date=pl.col(MONTH).cast(pl.Int64),
        )
        .agg(median_cs=pl.col("cs").cast(pl.Float64).median())
    )
    table = chosen_table(trials, chosen(fixed), spreads, SPACE)
    folder = results_dir(period, job_dir)
    folder.mkdir(parents=True, exist_ok=True)
    pl.concat(summaries).write_csv(folder / "adapting.csv", float_precision=10)
    table.write_csv(folder / "chosen_settings.csv", float_precision=10)
    return 0


def study_tables(
    where: tuple[Path, Key], arm: str, dates: Iterable[int], run: int, config: Config
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """``trials`` and ``issuers`` of the studies of one XGBoost arm, both universes.

    ``where`` is the root folder and key of the stage that tuned ``arm``, as
    :func:`cvml.run_signals.stage` gives them. ``dates`` are retuning month indices,
    ``run`` is the number written into ``trials`` and ``config`` the settings.
    Returns the two tables described above. Raises what
    :func:`cvml.checkpoint.load_unit` raises for a missing or altered unit.
    """
    root, key = where
    trials, issuers = [], []
    for universe in UNIVERSES:
        for date in dates:
            at = {"universe": pl.lit(universe), "date": pl.lit(date, pl.Int64)}
            for unit in tune.Study(arm, "m1", universe, date).units(key, config):
                tables = load_unit(root / unit.name, key)
                trial = tables["trial"]
                trials.append(
                    trial.select(**at, run=pl.lit(run), trial="trial", loss="loss").hstack(
                        trial.select(list(SPACE))
                    )
                )
                issuers.append(
                    tables["issuer_loss"].select(
                        **at,
                        trial=pl.lit(trial["trial"].item()),
                        issuer_group="issuer_group",
                        loss_sum="loss_sum",
                        rows="rows",
                    )
                )
    return pl.concat(trials), pl.concat(issuers)


def _swap_table(where: tuple[Path, Key], dates: Sequence[int]) -> pl.DataFrame:
    """``swap``: every date's chosen setting and the fixed one, scored at the other dates."""
    root, key = where
    tables = []
    for universe in UNIVERSES:
        for date in dates:
            for source in [*(other for other in dates if other != date), None]:
                of = "fixed" if source is None else month_text(source)
                unit = root / f"swap/{universe}/{month_text(date)}/{of}"
                tables.append(
                    load_unit(unit, key)["issuer_loss"].select(
                        universe=pl.lit(universe),
                        date=pl.lit(date, pl.Int64),
                        source=pl.lit(source, pl.Int64),
                        issuer_group="issuer_group",
                        loss_sum="loss_sum",
                        rows="rows",
                    )
                )
    return pl.concat(tables)


def _own_table(where: tuple[Path, Key], issuers: pl.DataFrame, config: Config) -> pl.DataFrame:
    """``own``: the new fits of every date's winners on half A."""
    root, key = where
    return pl.concat(
        load_unit(root / name, key)["issuer_loss"].select(
            universe=pl.lit(universe),
            date=pl.lit(date, pl.Int64),
            trial=pl.lit(trial, pl.Int64),
            issuer_group="issuer_group",
            loss_sum="loss_sum",
            rows="rows",
        )
        for name, (universe, date, trial) in own_fits(issuers, config).items()
    )


if __name__ == "__main__":
    sys.exit(main())
