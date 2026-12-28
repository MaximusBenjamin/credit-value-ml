"""Does predicting the spread quintile beat predicting the spread itself?

Secondary question 7 of the study. :func:`compare_arms` puts the signal of every
arm through the one path to a return (:func:`cvml.portfolio.sorts.backtest`) and
reads the gaps in Sharpe ratio against the readings of :data:`READINGS`, fixed
before any result. All Sharpe ratios are net of costs and per year.

M1-class against M1 is the only gap that is tested, and the correction over the
family of secondary tests is not made here. The other gaps explain it: they come
with their interval and no p-value.

"Beats" means that the 95% interval of the gap lies above zero. One arm "is
matched by" another when it does not beat it.

``python -m cvml.evaluate.classification [--period development]`` writes
``classification.csv`` from the signals of the long run.
"""

import argparse
import logging
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import polars as pl

from cvml.config import load_config
from cvml.data.calendar import account
from cvml.data.panel import load_panel
from cvml.evaluate import compare, decompose
from cvml.models import ordinal
from cvml.portfolio import sorts
from cvml.run_signals import add_period_argument, load_inputs, load_signals, results_dir

__all__ = [
    "ARMS",
    "GAPS",
    "READINGS",
    "TESTED",
    "Classification",
    "compare_arms",
    "m1_rank",
    "main",
    "reading",
    "sentence",
]

ARMS = ("m1", "m1-rank", "m1-huber", "m1-class", "m2", "m2-squared", "m2-class")
TESTED = ("m1-class", "m1")
# Each gap is the first arm's Sharpe ratio minus the second's. The last is the neural
# net's counterpart of the tested one; its sign is read beside it.
GAPS = (
    TESTED,
    ("m1-huber", "m1"),
    ("m1-rank", "m1"),
    ("m1-class", "m1-huber"),
    ("m1-class", "m1-rank"),
    ("m2-class", "m2-squared"),
)
# The lines of the reading table; exactly one fits.
READINGS = {
    "no_evidence": (
        "No evidence that classes help. A gain of up to {upper:.2f} in yearly Sharpe ratio "
        "cannot be ruled out."
    ),
    "either": (
        "Less weight on large errors, or the form of the signal: each could explain the gain, "
        "and the data do not separate them."
    ),
    "loss": "Less weight on large errors is enough to explain the gain, not classes.",
    "form": "The form of the signal is enough to explain the gain, not the training.",
    "classes": "Something about training on classes helps.",
    "unclear": "Classes help here, but the intervals are too wide to say why.",
}
# What "no_evidence" says instead when the whole tested interval lies below zero.
_WORSE = (
    "Classes do worse here: the whole 95% interval of the gap lies below zero, "
    "from {lower:.2f} to {upper:.2f}."
)

_KEYS = ["cusip", "month"]


@dataclass(frozen=True)
class Classification:
    """The tables of the comparison, each per universe.

    ``arms``: per arm, the months, the net Sharpe ratio, the mean monthly turnover
    and the parts of the Sharpe ratio (:data:`cvml.evaluate.compare.PARTS` and
    ``costs``, which add up to it).

    ``gaps``: per gap of :data:`GAPS`, ``arm`` minus ``against`` with its
    interval and the smallest edge the sample could have found; ``p_value`` for
    the tested gap only.

    ``pairs``: per pair of arms, the rank correlation of their signals, averaged
    over months, and the share of long and of short bonds they have in common.

    ``readings``: the ``line`` of the reading table that fits (a key of
    :data:`READINGS`) and its ``reading``, as found: whether the tested gap holds
    up among the other secondary tests is not known here.
    """

    arms: pl.DataFrame
    gaps: pl.DataFrame
    pairs: pl.DataFrame
    readings: pl.DataFrame


def m1_rank(signal: pl.DataFrame, target: pl.DataFrame, seed: int) -> pl.DataFrame:
    """The signal of M1-rank, from that of M1.

    ``signal`` is M1's (``cusip``, ``month``, ``signal`` = actual minus predicted)
    and ``target`` has ``cusip``, ``month``, ``hy`` and ``y``, what M1 was fitted to.
    The residual is ranked among the bonds of the same fifth of predicted spread
    (:func:`cvml.models.ordinal.conditional_rank`), with ``seed`` for ties. Returns
    ``cusip``, ``month`` and ``signal``, between 0 and 1.
    """
    wanted = _text_keys(target.select(*_KEYS, "hy", "y"))
    rows = _text_keys(signal).join(
        wanted, on=_KEYS, how="left", validate="1:1", maintain_order="left"
    )
    account("M1-rank: target", signal.height, rows.height)
    rows = rows.with_columns(predicted=pl.col("y") - pl.col("signal"), residual=pl.col("signal"))
    ranked = ordinal.conditional_rank(rows, seed)
    return rows.select(_KEYS).with_columns(signal=pl.Series(ranked))


def reading(intervals: Mapping[tuple[str, str], tuple[float, float]]) -> str:
    """The line of the reading table that fits: a key of :data:`READINGS`.

    ``intervals`` maps each gap of :data:`GAPS`, a pair of arms, to the two ends of
    its interval in yearly Sharpe ratio.
    """

    def beats(arm: str, against: str) -> bool:
        return intervals[arm, against][0] > 0

    if not beats("m1-class", "m1"):
        return "no_evidence"
    by_loss = beats("m1-huber", "m1") and not beats("m1-class", "m1-huber")
    by_form = beats("m1-rank", "m1") and not beats("m1-class", "m1-rank")
    if by_loss or by_form:
        return "either" if by_loss and by_form else "loss" if by_loss else "form"
    if beats("m1-class", "m1-huber") and beats("m1-class", "m1-rank"):
        return "classes"
    return "unclear"


def sentence(line: str, intervals: Mapping[tuple[str, str], tuple[float, float]]) -> str:
    """The text of one line of the reading table, for the same intervals.

    ``line`` is a key of :data:`READINGS` and ``intervals`` is as for
    :func:`reading`. ``no_evidence`` states the upper end of the tested gap, or, if
    the whole interval lies below zero, that classes do worse and both its ends. It
    names M1-huber and M1-rank if they beat M1.
    """
    if line != "no_evidence":
        return READINGS[line]
    lower, upper = intervals[TESTED]
    text = (_WORSE if upper < 0 else READINGS[line]).format(lower=lower, upper=upper)
    better = [a.capitalize() for a in ("m1-huber", "m1-rank") if intervals[a, "m1"][0] > 0]
    if better:
        text += f" {' and '.join(better)} {'beats' if len(better) == 1 else 'beat'} M1."
    return text


def compare_arms(
    book: sorts.Book, signals: Mapping[str, pl.DataFrame], parts: pl.DataFrame
) -> Classification:
    """Compare the arms of :data:`ARMS` in both universes.

    ``book`` comes from :func:`cvml.portfolio.sorts.prepare`. ``signals`` maps each
    arm to its ``cusip``, ``month`` (formation month) and ``signal``; every arm must
    cover the same bond-months, with no missing signal, else :class:`ValueError`.
    ``parts`` comes from :func:`cvml.evaluate.decompose.bond_parts`. Returns a
    :class:`Classification`.
    """
    signals = _same_bond_months(signals)
    results = {arm: sorts.backtest(book, signals[arm]) for arm in ARMS}
    arms, gaps, readings = [], [], []
    for universe in sorts.UNIVERSES:
        returns = {arm: result.returns(universe) for arm, result in results.items()}
        for arm, result in results.items():
            gross = decompose.portfolio_parts(result.weights, parts, universe)
            cost = result.costs(universe)
            split = compare.equal_risk_parts(gross, gross, cost, cost).a
            arms.append(
                {
                    "universe": universe,
                    "arm": arm,
                    "n_months": gross.height,
                    "sharpe": split.total,
                    "turnover": result.monthly.filter(universe=universe)["turnover"].mean(),
                    **{name: getattr(split, name) for name in (*compare.PARTS, "costs")},
                }
            )
        intervals = {}
        for arm, against in GAPS:
            gap = compare.sharpe_difference(returns[arm], returns[against], book.config)
            intervals[arm, against] = (gap.ci_low, gap.ci_high)
            tested = (arm, against) == TESTED
            gaps.append(
                {
                    "universe": universe,
                    "arm": arm,
                    "against": against,
                    "n_months": gap.n_months,
                    "difference": gap.difference,
                    "standard_error": gap.standard_error,
                    "ci_low": gap.ci_low,
                    "ci_high": gap.ci_high,
                    "p_value": gap.p_value if tested else None,
                    "smallest_detectable_edge": gap.smallest_detectable_edge,
                }
            )
        line = reading(intervals)
        readings.append({"universe": universe, "line": line, "reading": sentence(line, intervals)})
    return Classification(
        arms=pl.DataFrame(arms),
        gaps=pl.DataFrame(gaps),
        pairs=_pairs(book, signals, results),
        readings=pl.DataFrame(readings),
    )


def _text_keys(table: pl.DataFrame) -> pl.DataFrame:
    return table.with_columns(pl.col("cusip").cast(pl.String), pl.col("month").cast(pl.Int64))


def _same_bond_months(signals: Mapping[str, pl.DataFrame]) -> dict[str, pl.DataFrame]:
    """The signals with the same keys in each, or an error."""
    if set(signals) != set(ARMS):
        raise ValueError(f"expected the arms {sorted(ARMS)}, got {sorted(signals)}")
    tables = {arm: _text_keys(signals[arm]).sort(_KEYS) for arm in ARMS}
    expected = tables[ARMS[0]].select(_KEYS)
    for arm, table in tables.items():
        if table["signal"].null_count() or not table.select(_KEYS).equals(expected):
            raise ValueError(f"{arm} does not cover the same bond-months as {ARMS[0]}")
    return tables


def _pairs(
    book: sorts.Book,
    signals: Mapping[str, pl.DataFrame],
    results: Mapping[str, sorts.Backtest],
) -> pl.DataFrame:
    """How alike the arms are: their signals and the bonds they hold."""
    # Every arm has the same keys in the same order: see _same_bond_months.
    side_by_side = signals[ARMS[0]].select(_KEYS)
    side_by_side = side_by_side.with_columns(signals[arm]["signal"].alias(arm) for arm in ARMS)
    wide = side_by_side.join(
        book.rows.filter("eligible").select(*_KEYS, "hy"), on=_KEYS, validate="1:1"
    )
    account(
        "classification: signals",
        side_by_side.height,
        wide.height,
        {"not_eligible_or_no_return_month": side_by_side.height - wide.height},
    )
    pairs = list(combinations(ARMS, 2))
    by_month = wide.group_by("month", "hy").agg(
        pl.corr(a, b, method="spearman").alias(f"{a}/{b}") for a, b in pairs
    )
    correlations = by_month.group_by("hy").agg(pl.exclude("month").fill_nan(None).mean())

    held = {
        arm: result.weights.filter(pl.col("leg") != 0).select("universe", "month", "leg", "cusip")
        for arm, result in results.items()
    }
    group = ["universe", "month", "leg"]
    rows = []
    for a, b in pairs:
        sizes = held[a].group_by(group).len("a").join(held[b].group_by(group).len("b"), on=group)
        common = held[a].join(held[b], on=[*group, "cusip"]).group_by(group).len("common")
        shares = (
            sizes.join(common, on=group, how="left")
            .with_columns(share=pl.col("common").fill_null(0) * 2 / (pl.col("a") + pl.col("b")))
            .group_by("universe", "leg")
            .agg(pl.col("share").mean())
        )
        for universe, high_yield in sorts.UNIVERSES.items():
            share = dict(shares.filter(universe=universe).select("leg", "share").iter_rows())
            rows.append(
                {
                    "universe": universe,
                    "arm": a,
                    "other": b,
                    "rank_correlation": correlations.filter(hy=high_yield)[f"{a}/{b}"].item(),
                    # The legs as the weights number them: 1 long, -1 short.
                    "long_in_common": share[1],
                    "short_in_common": share[-1],
                }
            )
    return pl.DataFrame(rows).sort("universe", maintain_order=True)


def main(
    argv: Sequence[str] | None = None,
    *,
    listing_dir: Path | None = None,
    job_dir: Path | None = None,
) -> int:
    """Write ``classification.csv``: the four tables, told apart by ``table``.

    M1-rank is made here from M1's saved signal and the target of the run. ``argv``
    are the arguments, ``--period development`` or ``--period holdout``.
    ``listing_dir`` holds the signal listings and ``job_dir`` is the job folder; both
    default to those of the run. Returns the exit code, 0. Raises what
    :func:`compare_arms` and :func:`~cvml.run_signals.load_signals` raise.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(prog="python -m cvml.evaluate.classification")
    add_period_argument(parser)
    period = parser.parse_args(argv).period
    config = load_config()
    signals = {
        arm: load_signals(arm, "b", period, listing_dir=listing_dir, job_dir=job_dir)
        for arm in ARMS
        if arm != "m1-rank"
    }
    inputs = load_inputs(period, listing_dir=listing_dir, job_dir=job_dir)
    target = inputs.keys.select(*_KEYS, "hy").with_columns(inputs.target["y"])
    signals["m1-rank"] = m1_rank(signals["m1"], target, config.base_seed)
    panel = load_panel()
    result = compare_arms(sorts.prepare(panel, config), signals, decompose.bond_parts(panel))
    tables = {
        "arms": result.arms,
        "gaps": result.gaps,
        "pairs": result.pairs,
        "readings": result.readings,
    }
    folder = results_dir(period, job_dir)
    folder.mkdir(parents=True, exist_ok=True)
    pl.concat(
        [table.select(pl.lit(name).alias("table"), pl.all()) for name, table in tables.items()],
        how="diagonal",
    ).write_csv(folder / "classification.csv", float_precision=10)
    return 0


if __name__ == "__main__":
    sys.exit(main())
