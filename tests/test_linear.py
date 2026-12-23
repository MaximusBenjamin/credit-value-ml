"""L0 and L1 on invented tables: their columns, their fits, and C43 and C46.

C43 and C46 run the whole path in the shared artificial world of ``worlds``.
The planted mispricing is stronger than the world's default for L0
(:data:`worlds.PLANTED_SD`). C44 compares M1 with L1 and is with M1's tests.
"""

import logging
from collections.abc import Callable, Iterator
from functools import cache, partial
from pathlib import Path

import numpy as np
import numpy.typing as npt
import polars as pl
import pytest
import statsmodels.api as sm
import worlds
from hypothesis import given, settings
from hypothesis import strategies as st

from cvml.config import load_config
from cvml.data import calendar
from cvml.features import build
from cvml.features.registry import REGISTRY
from cvml.models import linear
from cvml.models.protocol import Model

CONFIG = load_config()
NAMES = [entry.name for entry in REGISTRY]
# Any fixed value will do: the penalty is tuned elsewhere, never on a return.
PENALTY = 1e-3
MODELS = ("L0", "L1")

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


@cache
def _signals(seed: int, mispricing_sd: float, leak: bool = False) -> dict[str, pl.DataFrame]:
    """Both models' signals. With ``leak``, L1 also gets next month's log spread."""
    world = worlds.world(seed, mispricing_sd)
    x0 = linear.l0_design(world.features)
    x1 = linear.l1_design(build.linear_inputs(world.features))
    if leak:
        x1 = np.column_stack([x1, worlds.next_log_spread(world)])

    # L0 is fitted within the month, so it has no folds.
    month = world.bonds["month"].to_numpy()
    in_month = np.full(world.bonds.height, np.nan)
    for universe in worlds.UNIVERSES:
        rows = worlds.rows_of(world, universe)
        for t in world.months:
            now = np.flatnonzero(rows & (month == t))
            model = linear.L0().fit(x0[now], world.y[now], np.ones(now.size))
            in_month[now] = model.predict(x0[now])
    out_of_fold = worlds.protocol_b_predictions(world, x1, partial(linear.L1, PENALTY))
    return {
        "L0": worlds.signals(world, in_month),
        "L1": worlds.signals(world, out_of_fold),
    }


@pytest.mark.parametrize("model", MODELS)
def test_C43_planted_mispricing_is_found_and_earns(model: str) -> None:
    world = worlds.world(CONFIG.base_seed, worlds.PLANTED_SD)
    signal = _signals(CONFIG.base_seed, worlds.PLANTED_SD)[model]
    correlation = worlds.month_correlation(world, signal)
    returns = worlds.long_short(world, signal)
    print(f"\n{model}: correlation IG {correlation['ig']:.3f}, HY {correlation['hy']:.3f}")
    print(f"{model}: mean monthly long-short {returns}")
    assert min(correlation.values()) >= 0.5
    for universe in worlds.UNIVERSES:
        assert returns[universe]["gross"] > 0
        assert returns[universe]["ex_rolldown"] > 0


def _null_test(model: str, seeds: tuple[int, ...], leak: bool = False) -> dict[str, float]:
    means = [
        worlds.long_short(worlds.world(seed, 0.0), _signals(seed, 0.0, leak)[model])
        for seed in seeds
    ]
    return worlds.null_test(model, means)


@pytest.mark.parametrize("model", MODELS)
def test_C46_without_mispricing_there_is_no_return_but_carry(model: str) -> None:
    for universe, p_value in _null_test(model, worlds.NULL_SEEDS).items():
        assert p_value > 0.05, universe


def test_C46_a_model_that_sees_next_months_spread_is_caught() -> None:
    """The check has teeth: a planted look-ahead does not pass it."""
    assert min(_null_test("L1", worlds.NULL_SEEDS[:5], leak=True).values()) < 0.01
