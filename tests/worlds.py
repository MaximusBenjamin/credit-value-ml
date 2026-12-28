"""The artificial world of the tests that run the whole path, for any model.

Artificial panel, features, a model, portfolio. A model takes part with what it
predicts for every row of :class:`World`; :func:`protocol_b_predictions` makes
that for a model fitted split by split.

The test on a world without mispricing needs two adjustments, both said where they are made
(:func:`world` and :func:`long_short`).
"""

import dataclasses
from collections.abc import Callable, Sequence
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal, NamedTuple

import numpy as np
import numpy.typing as npt
import polars as pl
import pytest
from scipy import stats

from cvml import synthetic
from cvml.config import Config, load_config
from cvml.data import calendar, equity, panel
from cvml.features import build
from cvml.models.protocol import Model, fit_predict, protocol_b
from cvml.portfolio import sorts
from cvml.synthetic import SyntheticSettings, generate

CONFIG = load_config()
UNIVERSES = ("ig", "hy")
# Independent panels for the test of a zero mean, which is across them.
NULL_SEEDS = tuple(range(100, 120))
# The planted mispricing that a model must find. L0 sees no issuer equity or accounts, which drive
# fair spreads in the artificial world, so they stay in its residual. At the
# world's default mispricing (0.15) its correlation with the planted one is 0.44
# in IG.
PLANTED_SD = 0.3

Floats = npt.NDArray[np.float64]


class World(NamedTuple):
    """One artificial panel, ready to fit on and to build portfolios from."""

    bonds: pl.DataFrame  # the panel, as the study loads it
    features: pl.DataFrame
    y: Floats  # log spread less its month and universe mean; NaN if not eligible
    months: list[int]  # the months to score: all after the first year
    truth: pl.DataFrame  # cusip, month, mispricing, carry, fair
    rolldown: pl.DataFrame  # cusip, month (of the return), rolldown
    book: sorts.Book


def _held_still(original: Callable[..., Any]) -> Callable[..., Any]:
    """The world's issuers with every value kept at its first month's."""

    def issuers(s: SyntheticSettings, rng: np.random.Generator) -> Any:
        walked = original(s, rng)
        held = {}
        for name in ("vol", "leverage", "roe"):
            path = getattr(walked, name)
            held[name] = np.repeat(path[:, :1], path.shape[1], axis=1)
        return dataclasses.replace(walked, **held)

    return issuers


@cache
def world(
    seed: int, mispricing_sd: float, fair_value: Literal["linear", "interactions"] = "linear"
) -> World:
    """Build the panel and what every model needs of it.

    Without mispricing, the issuers' volatility and accounts are also held still.
    The artificial world walks them inside a band, so a value near an edge tends
    back: a return that can be forecast and is not mispricing, which a world
    without mispricing must not have.
    """
    chosen = SyntheticSettings(n_months=48, mispricing_sd=mispricing_sd, fair_value=fair_value)
    with pytest.MonkeyPatch.context() as patch:
        if mispricing_sd == 0:
            patch.setattr(synthetic, "_issuers", _held_still(synthetic._issuers))
        made = generate(chosen, seed=seed)
    with TemporaryDirectory() as folder:
        made.panel.write_parquet(Path(folder) / "panel.parquet")
        made.stock.write_parquet(Path(folder) / "stock.parquet")
        bonds = panel.build_panel(Path(folder) / "panel.parquet")
        stock = equity.load_stock(Path(folder) / "stock.parquet")
    features = build.build_features(bonds, stock)

    group = ["month", "hy", "eligible"]
    spread = pl.col("cs").cast(pl.Float64).log()
    y = bonds.select(y=pl.when("eligible").then(spread - spread.mean().over(group)))["y"].to_numpy()
    months = np.unique(bonds["month"].to_numpy())[12:].tolist()

    truth = made.truth.select(
        pl.col("cusip").cast(pl.String),
        month=calendar.month_index("date"),
        mispricing="mispricing",
        carry="carry",
        fair="fair_log_spread",
    )
    # The slope of fair log spread in log maturity, as the artificial world sets it.
    tmat = pl.col("tmat").cast(pl.Float64)
    change = ((tmat - 1 / 12).clip(lower_bound=1.0) / tmat) ** 0.2 - 1
    rolldown = bonds.select(
        pl.col("cusip").cast(pl.String),
        month=pl.col("month") + 1,
        rolldown=-pl.col("md_dur").cast(pl.Float64) * pl.col("cs").cast(pl.Float64) * change,
    )
    return World(bonds, features, y, months, truth, rolldown, sorts.prepare(bonds))


def rows_of(data: World, universe: str) -> npt.NDArray[np.bool_]:
    """The eligible rows of one universe."""
    rows: npt.NDArray[np.bool_] = data.bonds["eligible"].to_numpy() & (
        data.bonds["hy"].to_numpy() == (universe == "hy")
    )
    return rows


def protocol_b_predictions(
    data: World,
    X: Floats,
    make: Callable[[], Model],
    config: Config = CONFIG,
    months: Sequence[int] | None = None,
) -> Floats:
    """The average out-of-fold prediction of every scored row, NaN elsewhere.

    ``months`` are those to score, by default all of :attr:`World.months`.
    """
    months = data.months if months is None else months
    predicted = np.full(data.bonds.height, np.nan)
    for universe in UNIVERSES:
        total, count = np.zeros(data.bonds.height), np.zeros(data.bonds.height)
        for split in protocol_b(data.bonds, rows_of(data, universe), months, config):
            total[split.score] += fit_predict(make(), X, data.y, split)
            count[split.score] += 1
        scored = count > 0
        assert set(count[scored]) == {config.protocol.fold_assignments}
        predicted[scored] = total[scored] / count[scored]
    return predicted


def next_log_spread(data: World) -> Floats:
    """Each bond's log spread a month later: a planted look-ahead for a model to see."""
    spread = pl.col("cs").cast(pl.Float64).log()
    following = data.bonds.select("cusip", month=pl.col("month") - 1, after=spread)
    joined = data.bonds.select("cusip", "month").join(
        following, on=["cusip", "month"], how="left", validate="1:1", maintain_order="left"
    )
    after: Floats = joined["after"].fill_null(float(np.log(0.012))).to_numpy()
    return after


def signals(data: World, predicted: Floats) -> pl.DataFrame:
    """``cusip``, ``month``, ``hy`` and ``signal``, for every row with a prediction."""
    keys = data.bonds.select(pl.col("cusip").cast(pl.String), "month", "hy")
    return keys.with_columns(signal=pl.Series(data.y - predicted, nan_to_null=True)).drop_nulls(
        "signal"
    )


def long_short(data: World, signal: pl.DataFrame) -> dict[str, dict[str, float]]:
    """Mean monthly long-short return of each universe, and its parts.

    ``ex_carry`` takes each bond's carry out. ``ex_rolldown`` also takes out the
    tightening that comes from the bond getting shorter: the artificial world
    has it (spread rises with maturity), it can be forecast, and it is neither
    carry nor mispricing.
    """
    result = sorts.backtest(data.book, signal.select("cusip", "month", "signal"))
    means = {}
    for universe in UNIVERSES:
        held = result.weights.filter(universe=universe)
        for table, column in ((data.truth, "carry"), (data.rolldown, "rolldown")):
            held = held.join(
                table.select("cusip", "month", column), on=["cusip", "month"], how="left"
            )
        parts = held.group_by("month").agg(
            (pl.col("return_weight") * pl.col(column).fill_null(0)).sum().alias(column)
            for column in ("carry", "rolldown")
        )
        monthly = result.monthly.filter(universe=universe).join(parts, on="month")
        assert monthly.height > 30
        means[universe] = monthly.select(
            gross=pl.col("gross").mean(),
            ex_carry=(pl.col("gross") - pl.col("carry")).mean(),
            ex_rolldown=(pl.col("gross") - pl.col("carry") - pl.col("rolldown")).mean(),
        ).row(0, named=True)
    return means


def month_correlation(data: World, signal: pl.DataFrame) -> dict[str, float]:
    """The average monthly correlation of the signal with the planted mispricing."""
    joined = signal.join(data.truth, on=["cusip", "month"], validate="1:1")
    by_universe = dict(
        joined.group_by("month", "hy")
        .agg(pl.corr("signal", "mispricing"))
        .group_by("hy")
        .agg(pl.col("signal").mean())
        .iter_rows()
    )
    return {"ig": by_universe[False], "hy": by_universe[True]}


def null_test(label: str, means: Sequence[dict[str, dict[str, float]]]) -> dict[str, float]:
    """Two-sided p-value of "the long-short return without carry has mean 0".

    ``means`` holds :func:`long_short` of independent panels without mispricing.
    """
    result = {}
    for universe in UNIVERSES:
        values = np.array([m[universe]["ex_rolldown"] for m in means])
        result[universe] = float(stats.ttest_1samp(values, 0.0).pvalue)
        print(
            f"\n{label} {universe}: {len(means)} panels, mean {values.mean():.6f}, "
            f"p {result[universe]:.3g}; before roll-down is taken out "
            f"{np.mean([m[universe]['ex_carry'] for m in means]):.6f}"
        )
    return result
