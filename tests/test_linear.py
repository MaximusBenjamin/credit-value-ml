"""L0 and L1 on invented tables: their columns, their fits, and C43 and C46.

C43 and C46 run the whole path: artificial panel, features, model, portfolio.
The artificial world needs two adjustments for them, both said where they are
made (:data:`PLANTED_SD`, :func:`_world` and :func:`_long_short`). C44 compares
M1 with L1 and is not covered here: M1 is not part of this module.
"""

import dataclasses
import logging
from collections.abc import Callable, Iterator
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
import polars as pl
import pytest
import statsmodels.api as sm
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import stats

from cvml import synthetic
from cvml.config import load_config
from cvml.data import calendar, equity, panel
from cvml.features import build
from cvml.features.registry import REGISTRY
from cvml.models import linear
from cvml.models.protocol import Model, fit_predict, protocol_b
from cvml.portfolio import sorts
from cvml.synthetic import SyntheticSettings, generate

CONFIG = load_config()
NAMES = [entry.name for entry in REGISTRY]
# Any fixed value will do: the penalty is tuned elsewhere, never on a return.
PENALTY = 1e-3
MODELS = ("L0", "L1")
UNIVERSES = ("ig", "hy")

# L0 sees no issuer equity or accounts, which drive fair spreads in the
# artificial world, so they stay in its residual. At the world's default
# mispricing (0.15) its correlation with the planted one is 0.44 in IG.
PLANTED_SD = 0.3

Floats = npt.NDArray[np.float64]


@pytest.fixture(autouse=True)
def closed_holdout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(calendar, "HOLDOUT_RECORD", tmp_path / "HOLDOUT_OPENED.json")


@pytest.fixture(autouse=True)
def quiet() -> Iterator[None]:
    """The first year has no signal, and each such month logs a warning."""
    logging.disable(logging.WARNING)
    yield
    logging.disable(logging.NOTSET)


# The columns.


def _features(rows: list[dict[str, object]]) -> pl.DataFrame:
    """A hand-made feature table: what :func:`linear.l0_design` reads."""
    default: dict[str, object] = {
        "month": 24121,
        "hy": False,
        "eligible": True,
        "spc_rat": 1.0,
        "mdc_rat": 1.0,
        "call": 0.0,
        "log_tmat": 2.0,
        "vol12": 0.02,
        "ff17num": 3,
    }
    full = [default | row for row in rows]
    return pl.DataFrame({name: [row[name] for row in full] for name in default})


def _column(design: Floats, names: tuple[str, ...], name: str) -> Floats:
    column: Floats = design[:, names.index(name)]
    return column


def test_l0_fills_a_missing_vol12_with_the_median_of_its_month_and_universe() -> None:
    features = _features(
        [
            {"vol12": 0.01},
            {"vol12": 0.02},
            {"vol12": 0.09},
            {"vol12": None},
            {"vol12": 0.5, "eligible": False},  # in no median
            {"vol12": 0.4, "hy": True},
            {"vol12": None, "hy": True},
            {"vol12": 0.3, "month": 24122},
            {"vol12": None, "month": 24123},  # no value at all in the month
        ]
    )
    design = linear.l0_design(features)
    assert design.shape == (9, len(linear.L0_COLUMNS))
    vol = _column(design, linear.L0_COLUMNS, "vol12")
    flag = _column(design, linear.L0_COLUMNS, "vol12_missing")
    np.testing.assert_allclose(vol[[3, 6, 8]], [0.02, 0.4, 0.0])
    np.testing.assert_array_equal(flag[[0, 3, 6, 8]], [0, 1, 1, 1])
    assert np.isnan(design[4]).all()
    assert np.isfinite(np.delete(design, 4, axis=0)).all()


def test_l0_makes_industry_dummies_and_refuses_gaps() -> None:
    design = linear.l0_design(_features([{"ff17num": 1}, {"ff17num": 17}]))
    dummies = design[:, linear.L0_COLUMNS.index("ff17num_1") :]
    assert dummies.shape == (2, 17)
    np.testing.assert_array_equal(dummies.argmax(axis=1), [0, 16])
    np.testing.assert_array_equal(dummies.sum(axis=1), [1, 1])
    with pytest.raises(ValueError, match="eligible rows without mdc_rat"):
        linear.l0_design(_features([{"mdc_rat": None}, {}]))
    with pytest.raises(ValueError, match="industry code"):
        linear.l0_design(_features([{"ff17num": 18}]))
    # A row that is not eligible may lack anything.
    linear.l0_design(_features([{"mdc_rat": None, "eligible": False}, {}]))


def _linear_table(rows: int, seed: int) -> pl.DataFrame:
    """A table shaped as :func:`build.linear_inputs` returns it, without gaps."""
    rng = np.random.default_rng(seed)
    columns = {name: rng.uniform(-0.5, 0.5, rows) for name in NAMES}
    columns["ff17num"] = rng.integers(0, 18, rows).astype(np.float64)
    columns |= {f"{name}_missing": rng.integers(0, 2, rows).astype(np.float64) for name in NAMES}
    return pl.DataFrame(columns)


def test_l1_has_every_input_the_splines_and_the_flag_interactions_only() -> None:
    splines = [f"{name}_spline{k}" for name in ("log_tmat", "vol12") for k in (1, 2, 3, 4)]
    flags = ("call", "144a", "spc_rat", "mdc_rat")
    plain = [n for n in NAMES if n not in ("ff17num", "log_tmat", "vol12")]
    expected = [
        *plain,
        *(f"{n}_missing" for n in NAMES),
        *(f"ff17num_{code}" for code in range(1, 18)),
        *splines,
        *(f"{flag}*{spline}" for flag in flags for spline in splines),
    ]
    assert list(linear.L1_COLUMNS) == expected

    # Changing one input changes its own columns and nothing else.
    table = _linear_table(50, seed=1)
    before = linear.l1_design(table)
    assert before.shape == (50, len(linear.L1_COLUMNS))
    for name in table.columns:
        other = (pl.col(name) + 1) % 18 if name == "ff17num" else pl.col(name) * 0.5 + 0.1
        after = linear.l1_design(table.with_columns(other.alias(name)))
        changed = {linear.L1_COLUMNS[i] for i in np.flatnonzero((after != before).any(axis=0))}
        if name == "ff17num":
            own = {f"ff17num_{code}" for code in range(1, 18)}
        elif name in ("log_tmat", "vol12"):
            own = {s for s in splines if s.startswith(name)}
            own |= {f"{flag}*{s}" for flag in flags for s in own}
        else:
            own = {name}
            if name in flags:
                own |= {f"{name}*{s}" for s in splines}
        assert changed == own, name


def test_l1_interaction_of_a_flag_is_twice_its_rank_times_the_spline() -> None:
    table = _linear_table(20, seed=2)
    design = linear.l1_design(table)
    spline = _column(design, linear.L1_COLUMNS, "vol12_spline3")
    np.testing.assert_allclose(
        _column(design, linear.L1_COLUMNS, "call*vol12_spline3"),
        2 * table["call"].to_numpy() * spline,
    )


def test_l1_rows_that_are_not_eligible_are_all_nan_and_code_zero_is_no_industry() -> None:
    table = _linear_table(6, seed=3).with_columns(ff17num=pl.lit(0.0))
    hole = pl.lit(pl.Series([True, False, True, True, True, True]))
    design = linear.l1_design(table.select(pl.when(hole).then(c).alias(c) for c in table.columns))
    assert np.isnan(design[1]).all()
    assert np.isfinite(np.delete(design, 1, axis=0)).all()
    start = linear.L1_COLUMNS.index("ff17num_1")
    assert (np.delete(design, 1, axis=0)[:, start : start + 17] == 0).all()


def test_natural_spline_is_linear_outside_the_knots_and_orthogonal_on_ranks() -> None:
    # Midpoints of equal cells, so that a plain mean is the integral.
    x = (np.arange(200_000) + 0.5) / 200_000 - 0.5
    basis = linear.natural_spline(x)
    np.testing.assert_allclose(basis[:, 0], x, atol=1e-12)
    np.testing.assert_allclose(basis.mean(axis=0), 0, atol=1e-6)
    np.testing.assert_allclose(np.cov(basis.T), np.eye(4) / 12, atol=1e-5)
    for low, high in ((-0.5, linear.KNOTS[0]), (linear.KNOTS[-1], 0.5)):
        outside = linear.natural_spline(np.linspace(low, high, 11))
        np.testing.assert_allclose(np.diff(outside, n=2, axis=0), 0, atol=1e-10)
    inside = linear.natural_spline(np.linspace(-0.45, 0.45, 11))
    assert np.abs(np.diff(inside, n=2, axis=0)[:, 1:]).max() > 1e-3
    # With a constant, the columns span every natural cubic spline on these knots:
    # as many functions as knots, so none is lost.
    assert np.linalg.matrix_rank(np.column_stack([np.ones_like(x), basis])) == len(linear.KNOTS)


@settings(max_examples=25, deadline=None)
@given(rows=st.integers(2, 40), seed=st.integers(0, 2**32 - 1))
def test_designs_follow_their_rows_when_these_are_shuffled(rows: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    order = rng.permutation(rows)
    features = _features(
        [
            {
                "month": int(rng.integers(24121, 24124)),
                "hy": bool(rng.random() < 0.5),
                "eligible": bool(rng.random() < 0.8),
                "vol12": None if rng.random() < 0.4 else float(rng.random()),
                "ff17num": int(rng.integers(1, 18)),
            }
            for _ in range(rows)
        ]
    )
    np.testing.assert_array_equal(
        linear.l0_design(features[order]), linear.l0_design(features)[order]
    )
    table = _linear_table(rows, seed)
    np.testing.assert_array_equal(linear.l1_design(table[order]), linear.l1_design(table)[order])


# The fits.


def _problem(seed: int, rows: int = 300, columns: int = 8) -> tuple[Floats, Floats, Floats]:
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 1, (rows, columns))
    X[:, -1] = X[:, 0] + X[:, 1]  # collinear
    X[:, -2] = 1.0  # constant
    y = X[:, :3] @ np.array([1.0, -2.0, 0.5]) + rng.normal(0, 1, rows) + 3.0
    return X, y, rng.uniform(0.1, 2.0, rows)


@settings(max_examples=25, deadline=None)
@given(seed=st.integers(0, 2**32 - 1), penalty=st.floats(1e-4, 10.0))
def test_l1_is_weighted_ridge_by_a_second_method(seed: int, penalty: float) -> None:
    """The same minimum as least squares with one extra row per penalised column."""
    X, y, w = _problem(seed)
    root = np.sqrt(w / w.sum())[:, None]
    columns = X.shape[1]
    design = np.vstack(
        [
            np.column_stack([np.ones(len(X)), X]) * root,
            np.column_stack([np.zeros(columns), np.sqrt(penalty) * np.eye(columns)]),
        ]
    )
    target = np.concatenate([y * root[:, 0], np.zeros(columns)])
    expected = np.linalg.lstsq(design, target, rcond=None)[0]
    model = linear.L1(penalty).fit(X, y, w)
    np.testing.assert_allclose(model.intercept_, expected[0], rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(model.coefficients_, expected[1:], rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(model.predict(X), expected[0] + X @ expected[1:], rtol=1e-8)
    # The scale of the weights does not matter.
    np.testing.assert_allclose(linear.L1(penalty).fit(X, y, 7 * w).predict(X), model.predict(X))


def test_l1_penalty_shrinks_the_slopes_and_not_the_level() -> None:
    X, y, w = _problem(5)
    sizes = [np.linalg.norm(linear.L1(p).fit(X, y, w).coefficients_) for p in (1e-4, 1.0, 100.0)]
    assert sizes[0] > sizes[1] > sizes[2]
    flat = linear.L1(1e12).fit(X, y, w)
    np.testing.assert_allclose(flat.predict(X), np.average(y, weights=w))


@pytest.mark.parametrize("penalty", [0.0, -1.0, float("nan"), float("inf")])
def test_l1_needs_a_positive_penalty(penalty: float) -> None:
    with pytest.raises(ValueError, match="penalty"):
        linear.L1(penalty)


def test_l1_search_space_works_at_both_ends() -> None:
    """On inputs as L1 gets them, with the columns that are constant in one universe."""
    X = linear.l1_design(_linear_table(500, seed=8).with_columns(spc_rat=pl.lit(0.0)))
    y = X[:, linear.L1_COLUMNS.index("call")] + np.random.default_rng(8).normal(0, 0.1, len(X))
    w = np.ones(len(X))
    assert set(linear.SPACE) == {"penalty"}
    low, high, kind = linear.SPACE["penalty"]
    assert (low, high, kind) == (1e-6, 10.0, "log")
    spread = {}
    for end in (low, high):
        settings_ = {"penalty": end}
        predicted = linear.L1(**settings_).fit(X, y, w).predict(X)
        assert np.isfinite(predicted).all()
        spread[end] = predicted.std() / y.std()
    # Almost no shrinkage at one end, almost only the mean at the other.
    assert spread[low] > 0.9
    assert spread[high] < 0.02


def test_l0_is_ols_by_statsmodels() -> None:
    rng = np.random.default_rng(4)
    features = _features(
        [
            {
                "mdc_rat": float(rng.choice([1.0, 11.0])),
                "call": float(rng.integers(0, 2)),
                "log_tmat": float(rng.uniform(0, 3)),
                "vol12": None if rng.random() < 0.2 else float(rng.random()),
                "ff17num": int(rng.integers(1, 6)),
            }
            for _ in range(200)
        ]
    )
    X = linear.l0_design(features)
    y = rng.normal(0, 1, len(X)) + X[:, linear.L0_COLUMNS.index("log_tmat")]
    # statsmodels, with the constant column spc_rat and one industry left out.
    drop = [linear.L0_COLUMNS.index(name) for name in ("spc_rat", "ff17num_1")]
    drop += [linear.L0_COLUMNS.index(f"ff17num_{code}") for code in range(6, 18)]
    reference = sm.OLS(y, sm.add_constant(np.delete(X, drop, axis=1))).fit()
    predicted = linear.L0().fit(X, y, np.ones(len(X))).predict(X)
    np.testing.assert_allclose(predicted, reference.fittedvalues, atol=1e-10)


@pytest.mark.parametrize("make", [linear.L0, lambda: linear.L1(PENALTY)], ids=MODELS)
def test_models_refuse_rows_that_are_not_eligible(make: Callable[[], Model]) -> None:
    X, y, w = _problem(6)
    model = make()
    with pytest.raises(ValueError, match="not been fitted"):
        model.predict(X)
    holed_X, holed_y = X.copy(), y.copy()
    holed_X[3], holed_y[3] = np.nan, np.nan
    for inputs, target in ((holed_X, y), (X, holed_y)):
        with pytest.raises(ValueError, match="eligible rows only"):
            model.fit(inputs, target, w)
    for weights in (-w, 0 * w):
        with pytest.raises(ValueError, match="w must be"):
            model.fit(X, y, weights)
    with pytest.raises(ValueError, match="one value per row"):
        model.fit(X, y[:-1], w)
    model.fit(X, y, w)
    with pytest.raises(ValueError, match="columns"):
        model.predict(X[:, :-1])
    with pytest.raises(ValueError, match="eligible rows only"):
        model.predict(holed_X)


# C43 and C46: the whole path on the artificial panel.


class _World(NamedTuple):
    """The signals of both models on one artificial panel, and the truth."""

    signals: dict[str, pl.DataFrame]  # cusip, month, hy, signal
    truth: pl.DataFrame  # cusip, month, mispricing, carry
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
def _world(seed: int, mispricing_sd: float, leak: bool = False) -> _World:
    """Build the panel and both signals for every month after the first year.

    Without mispricing, the issuers' volatility and accounts are also held still.
    The artificial world walks them inside a band, so a value near an edge tends
    back: a return that can be forecast and is not mispricing, which the premise
    of C46 excludes. With ``leak``, L1 also gets next month's log spread.
    """
    settings_ = SyntheticSettings(n_months=48, mispricing_sd=mispricing_sd)
    with pytest.MonkeyPatch.context() as patch:
        if mispricing_sd == 0:
            patch.setattr(synthetic, "_issuers", _held_still(synthetic._issuers))
        world = generate(settings_, seed=seed)
    with TemporaryDirectory() as folder:
        world.panel.write_parquet(Path(folder) / "panel.parquet")
        world.stock.write_parquet(Path(folder) / "stock.parquet")
        bonds = panel.build_panel(Path(folder) / "panel.parquet")
        stock = equity.load_stock(Path(folder) / "stock.parquet")
    features = build.build_features(bonds, stock)

    group = ["month", "hy", "eligible"]
    spread = pl.col("cs").cast(pl.Float64).log()
    y = bonds.select(y=pl.when("eligible").then(spread - spread.mean().over(group)))["y"].to_numpy()
    eligible, high_yield = bonds["eligible"].to_numpy(), bonds["hy"].to_numpy()
    month = bonds["month"].to_numpy()
    months = np.unique(month)[12:].tolist()
    x0 = linear.l0_design(features)
    x1 = linear.l1_design(build.linear_inputs(features))
    if leak:
        following = bonds.select("cusip", month=pl.col("month") - 1, after=spread)
        joined = bonds.select("cusip", "month").join(
            following, on=["cusip", "month"], how="left", validate="1:1", maintain_order="left"
        )
        after = joined["after"].fill_null(float(np.log(0.012))).to_numpy()
        x1 = np.column_stack([x1, after])

    predicted = {name: np.full(bonds.height, np.nan) for name in MODELS}
    for universe in (False, True):
        rows = eligible & (high_yield == universe)
        for t in months:
            now = np.flatnonzero(rows & (month == t))
            model = linear.L0().fit(x0[now], y[now], np.ones(now.size))
            predicted["L0"][now] = model.predict(x0[now])
        total, count = np.zeros(bonds.height), np.zeros(bonds.height)
        for split in protocol_b(bonds, rows, months, CONFIG):
            total[split.score] += fit_predict(linear.L1(PENALTY), x1, y, split)
            count[split.score] += 1
        scored = count > 0
        assert set(count[scored]) == {CONFIG.protocol.fold_assignments}
        predicted["L1"][scored] = total[scored] / count[scored]

    keys = bonds.select(pl.col("cusip").cast(pl.String), "month", "hy")
    signals = {
        name: keys.with_columns(signal=pl.Series(y - values, nan_to_null=True)).drop_nulls("signal")
        for name, values in predicted.items()
    }
    truth = world.truth.select(
        pl.col("cusip").cast(pl.String),
        month=calendar.month_index("date"),
        mispricing="mispricing",
        carry="carry",
    )
    # The slope of fair log spread in log maturity, as the artificial world sets it.
    tmat = pl.col("tmat").cast(pl.Float64)
    change = ((tmat - 1 / 12).clip(lower_bound=1.0) / tmat) ** 0.2 - 1
    rolldown = bonds.select(
        pl.col("cusip").cast(pl.String),
        month=pl.col("month") + 1,
        rolldown=-pl.col("md_dur").cast(pl.Float64) * pl.col("cs").cast(pl.Float64) * change,
    )
    return _World(signals, truth, rolldown, sorts.prepare(bonds))


def _long_short(world: _World, model: str) -> dict[str, dict[str, float]]:
    """Mean monthly long-short return of each universe, and its parts.

    ``ex_carry`` takes each bond's carry out. ``ex_rolldown`` also takes out the
    tightening that comes from the bond getting shorter: the artificial world
    has it (spread rises with maturity), it can be forecast, and it is neither
    carry nor mispricing.
    """
    result = sorts.backtest(world.book, world.signals[model].select("cusip", "month", "signal"))
    means = {}
    for universe in UNIVERSES:
        held = result.weights.filter(universe=universe)
        for table, column in ((world.truth, "carry"), (world.rolldown, "rolldown")):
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


@pytest.mark.parametrize("model", MODELS)
def test_C43_planted_mispricing_is_found_and_earns(model: str) -> None:
    world = _world(CONFIG.base_seed, PLANTED_SD)
    joined = world.signals[model].join(world.truth, on=["cusip", "month"], validate="1:1")
    correlation = dict(
        joined.group_by("month", "hy")
        .agg(pl.corr("signal", "mispricing"))
        .group_by("hy")
        .agg(pl.col("signal").mean())
        .iter_rows()
    )
    returns = _long_short(world, model)
    print(f"\n{model}: correlation IG {correlation[False]:.3f}, HY {correlation[True]:.3f}")
    print(f"{model}: mean monthly long-short {returns}")
    assert min(correlation.values()) >= 0.5
    for universe in UNIVERSES:
        assert returns[universe]["gross"] > 0
        assert returns[universe]["ex_rolldown"] > 0


# Independent panels: the test of a zero mean is across them.
_NULL_SEEDS = tuple(range(100, 120))


def _null_test(model: str, seeds: tuple[int, ...], leak: bool = False) -> dict[str, float]:
    """Two-sided p-value of "the long-short return without carry has mean 0"."""
    means = [_long_short(_world(seed, 0.0, leak), model) for seed in seeds]
    result = {}
    for universe in UNIVERSES:
        values = np.array([m[universe]["ex_rolldown"] for m in means])
        result[universe] = float(stats.ttest_1samp(values, 0.0).pvalue)
        print(
            f"\n{model} {universe}: {len(seeds)} panels, mean {values.mean():.6f}, "
            f"p {result[universe]:.3g}; before roll-down is taken out "
            f"{np.mean([m[universe]['ex_carry'] for m in means]):.6f}"
        )
    return result


@pytest.mark.parametrize("model", MODELS)
def test_C46_without_mispricing_there_is_no_return_but_carry(model: str) -> None:
    for universe, p_value in _null_test(model, _NULL_SEEDS).items():
        assert p_value > 0.05, universe


def test_C46_a_model_that_sees_next_months_spread_is_caught() -> None:
    """The check has teeth: a planted look-ahead does not pass it."""
    assert min(_null_test("L1", _NULL_SEEDS[:5], leak=True).values()) < 0.01
