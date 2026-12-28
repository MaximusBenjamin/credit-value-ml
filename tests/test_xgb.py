"""M1 on invented tables: its settings, columns, losses, repeatability and the whole path.

The whole path runs in the shared artificial world of ``worlds``. Both M1
and L1 there have fixed settings, chosen by their own out-of-fold loss on a
separate panel, never by a return. Their comparison where inputs do not
interact takes minutes on 14 processes: set
``CVML_C44`` to run it.
"""

import dataclasses
import json
import logging
import os
import subprocess
import sys
import warnings
from collections.abc import Callable, Iterator, Sequence
from functools import cache, partial
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl
import pytest
import worlds
import xgboost

from cvml.config import load_config
from cvml.data import calendar
from cvml.evaluate.compare import sharpe_difference
from cvml.features import build
from cvml.features.registry import REGISTRY
from cvml.models import linear
from cvml.models.protocol import Model
from cvml.models.xgb import COLUMNS, CUTS, M1, SPACE
from cvml.portfolio import sorts
from cvml.supervise import pool_map

Floats = npt.NDArray[np.float64]

SETTINGS: dict[str, Any] = {
    "depth": 3,
    "learning_rate": 0.1,
    "trees": 20,
    "row_share": 0.8,
    "column_share": 0.8,
    "min_child_weight": 2.0,
    "l2": 1.0,
}


def make(**changes: Any) -> M1:
    return M1(**{**SETTINGS, "seed": 7, "columns": ("a", "b", "c"), **changes})


def data(rows: int = 400, seed: int = 0) -> tuple[Floats, Floats, Floats]:
    """Three numbers with gaps, a target that needs their product, and uneven weights."""
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 1, (rows, 3))
    y = X[:, 0] * X[:, 1] + 0.3 * X[:, 2] + rng.normal(0, 0.2, rows)
    X[rng.random(X.shape) < 0.1] = np.nan
    return X, y, rng.uniform(0.2, 1.0, rows)


def above(y: Floats) -> Floats:
    """Four yes/no columns: is ``y`` above its 20th, 40th, 60th, 80th percentile?"""
    return (y[:, None] > np.quantile(y, [0.2, 0.4, 0.6, 0.8])).astype(np.float64)


def base_score(model: M1) -> float:
    learner = json.loads(model.booster_.save_config())["learner"]
    return float(learner["learner_model_param"]["base_score"].strip("[]"))


def test_space_names_every_setting_with_the_ranges_of_the_study() -> None:
    assert SPACE == {
        "depth": (2, 8, "int"),
        "learning_rate": (0.02, 0.2, "log"),
        "trees": (100, 800, "int"),
        "row_share": (0.5, 1.0, "float"),
        "column_share": (0.5, 1.0, "float"),
        "min_child_weight": (1.0, 100.0, "log"),
        "l2": (0.1, 100.0, "log"),
    }


@pytest.mark.parametrize("end", [0, 1], ids=["lowest", "highest"])
def test_every_setting_works_at_both_ends_of_its_range(end: int) -> None:
    X, y, w = data()
    settings_ = {name: bounds[end] for name, bounds in SPACE.items()}
    for name, (_, _, kind) in SPACE.items():
        settings_[name] = int(settings_[name]) if kind == "int" else settings_[name]
    model = M1(**settings_, seed=1, columns=("a", "b", "c")).fit(X, y, w)
    assert np.isfinite(model.predict(X)).all()
    assert model.booster_.num_boosted_rounds() == settings_["trees"]


def test_it_is_a_model_of_the_study_and_runs_on_one_thread() -> None:
    model: Model = make()
    X, y, w = data()
    model.fit(X, y, w)
    assert model.predict(X).dtype == np.float64
    config = json.loads(model.booster_.save_config())["learner"]  # type: ignore[attr-defined]
    assert config["generic_param"]["nthread"] == "1"
    assert config["gradient_booster"]["gbtree_train_param"]["tree_method"] == "hist"
    assert np.corrcoef(model.predict(X), y)[0, 1] > 0.5


def test_the_columns_are_those_of_the_registry_and_ff17num_is_a_category() -> None:
    assert [entry.name for entry in REGISTRY] == list(COLUMNS)
    model = M1(**SETTINGS, seed=1)
    assert model.columns == COLUMNS
    assert [name for name, kind in zip(COLUMNS, model.types, strict=True) if kind == "c"] == [
        "ff17num"
    ]


@pytest.mark.parametrize("position", [0, 1, 2])
def test_ff17num_is_split_as_a_code_wherever_it_stands(position: int) -> None:
    """One split picks out industry 9: impossible for an ordered number."""
    rng = np.random.default_rng(3)
    columns = ["x0", "x1"]
    columns.insert(position, "ff17num")
    X = rng.normal(0, 1, (1700, 3))
    X[:, position] = rng.integers(1, 18, len(X))
    y = (X[:, position] == 9).astype(np.float64)
    stump = {**SETTINGS, "depth": 1, "trees": 1, "learning_rate": 1.0, "l2": 0.0}
    stump |= {"row_share": 1.0, "column_share": 1.0}
    model = M1(**stump, seed=1, columns=columns).fit(X, y, np.ones(len(X)))
    np.testing.assert_allclose(model.predict(X), y, atol=1e-6)
    ordered = M1(**stump, seed=1, columns=["x0", "x1", "x2"]).fit(X, y, np.ones(len(X)))
    assert np.abs(ordered.predict(X) - y).max() > 0.5


def test_fewer_columns_without_the_industry_can_be_passed() -> None:
    X, y, w = data()
    model = M1(**SETTINGS, seed=1, columns=["log_tmat", "vol12"]).fit(X[:, :2], y, w)
    assert model.types == ["q", "q"]
    with pytest.raises(ValueError, match="columns"):
        model.predict(X)
    with pytest.raises(ValueError, match="columns"):
        model.fit(X, y, w)


def test_a_missing_value_is_something_a_tree_learns_from() -> None:
    rng = np.random.default_rng(5)
    X = rng.uniform(0, 1, (600, 3))
    gone = rng.random(len(X)) < 0.3
    X[gone, 0] = np.nan
    y = np.where(gone, 5.0, 0.0)
    model = make(depth=2, trees=60, row_share=1.0, column_share=1.0, l2=0.0)
    predicted = model.fit(X, y, np.ones(len(X))).predict(X)
    np.testing.assert_allclose(predicted[gone], 5.0, atol=0.02)
    np.testing.assert_allclose(predicted[~gone], 0.0, atol=0.02)


@pytest.mark.parametrize("loss", ["squared", "huber", "ordinal"])
def test_a_whole_weight_counts_like_that_many_rows(loss: str) -> None:
    rng = np.random.default_rng(8)
    X = rng.integers(0, 6, (300, 3)).astype(np.float64)  # few values: binned exactly
    y = X[:, 0] - X[:, 1] * 0.5 + rng.normal(0, 1, len(X))
    target = above(y) if loss == "ordinal" else y
    repeats = rng.integers(1, 4, len(X))
    kind: dict[str, Any] = {"loss": loss, "row_share": 1.0, "column_share": 1.0}
    if loss == "huber":
        kind["huber_slope"] = 1.0
    weighted = make(**kind).fit(X, target, repeats.astype(np.float64))
    repeated = make(**kind).fit(
        np.repeat(X, repeats, axis=0), np.repeat(target, repeats, axis=0), np.ones(repeats.sum())
    )
    np.testing.assert_allclose(weighted.predict(X), repeated.predict(X), rtol=1e-5, atol=1e-6)
    even = make(**kind).fit(X, target, np.ones(len(X)))
    assert np.abs(weighted.predict(X) - even.predict(X)).max() > 1e-3


def test_the_pseudo_huber_value_and_gradient_are_those_of_the_formula() -> None:
    """``δ² (√(1 + (r/δ)²) - 1)``: what XGBoost reports and steps along.

    One tree without a split moves every prediction from the starting score by
    ``-sum(w g) / sum(w h)``, with g the formula's derivative in r. XGBoost 3.5.0
    takes ``1 / √(1 + (r/δ)²)`` for h, not the second derivative.
    """
    rng = np.random.default_rng(2)
    y = rng.standard_t(3, 500) + 0.3
    w = rng.uniform(0.1, 1.0, len(y))
    X = np.zeros((len(y), 1))
    delta = 0.5
    model = M1(
        **{**SETTINGS, "trees": 1, "learning_rate": 1.0, "l2": 0.0, "row_share": 1.0},
        loss="huber",
        huber_slope=delta,
        seed=1,
        columns=["x"],
    ).fit(X, y, w)
    start = base_score(model)
    r = start - y
    gradient = r / np.sqrt(1 + (r / delta) ** 2)
    curvature = 1 / np.sqrt(1 + (r / delta) ** 2)
    step = -np.sum(w * gradient) / np.sum(w * curvature)
    np.testing.assert_allclose(model.predict(X), start + step, rtol=1e-6)
    assert abs(step) > 0.01

    loss = delta**2 * (np.sqrt(1 + ((model.predict(X) - y) / delta) ** 2) - 1)
    model.booster_.set_param("eval_metric", "mphe")
    said = model.booster_.eval(xgboost.DMatrix(X, label=y, weight=w, feature_types=["q"]))
    assert float(said.split("mphe:")[1]) == pytest.approx(np.average(loss, weights=w), rel=1e-5)


def test_huber_moves_less_than_squared_error_for_a_gross_error() -> None:
    X, y, w = data(seed=4)
    spoiled = y.copy()
    spoiled[::100] += 30.0
    moved = {}
    for loss, extra in (("squared", {}), ("huber", {"huber_slope": 0.3})):
        clean = make(loss=loss, **extra).fit(X, y, w).predict(X)
        dirty = make(loss=loss, **extra).fit(X, spoiled, w).predict(X)
        moved[loss] = np.abs(dirty - clean).mean()
    assert moved["huber"] < 0.3 * moved["squared"]


def test_the_ordinal_loss_grows_one_tree_per_question_and_gives_four_probabilities() -> None:
    X, y, w = data()
    target = above(y)
    exact: dict[str, Any] = {"row_share": 1.0, "column_share": 1.0}
    model = make(loss="ordinal", **exact).fit(X, target, w)
    predicted = model.predict(X)
    assert predicted.shape == (len(X), CUTS) and predicted.dtype == np.float64
    assert ((predicted > 0) & (predicted < 1)).all()
    assert len(model.booster_.get_dump()) == CUTS * SETTINGS["trees"]
    # Above, not below: a higher cut is passed less often.
    assert (np.diff(predicted.mean(axis=0)) < 0).all()
    for cut in range(CUTS):
        assert np.corrcoef(predicted[:, cut], target[:, cut])[0, 1] > 0.5
    # Each column is its own binary model: they share nothing but the rows.
    for cut in range(CUTS):
        alone = xgboost.train(
            {k: v for k, v in model.params.items() if k != "multi_strategy"},
            xgboost.QuantileDMatrix(X, label=target[:, cut], weight=w, nthread=1),
            SETTINGS["trees"],
        )
        np.testing.assert_allclose(
            alone.predict(xgboost.DMatrix(X)), predicted[:, cut], rtol=1e-6, atol=1e-7
        )


def test_a_question_that_every_training_row_answers_alike_still_works() -> None:
    X, y, w = data()
    target = above(y)
    target[:, 3] = 0.0
    predicted = make(loss="ordinal").fit(X, target, w).predict(X)
    assert np.isfinite(predicted).all() and predicted[:, 3].max() < 1e-3


@pytest.mark.parametrize(
    ("changes", "says"),
    [
        ({"loss": "absolute"}, "unknown loss"),
        ({"loss": "huber"}, "huber_slope"),
        ({"huber_slope": 1.0}, "huber_slope"),
        ({"loss": "ordinal", "huber_slope": 1.0}, "huber_slope"),
        ({"loss": "huber", "huber_slope": 0.0}, "positive"),
        ({"loss": "huber", "huber_slope": float("nan")}, "positive"),
        ({"depth": 0}, "depth"),
        ({"trees": 0}, "trees"),
        ({"learning_rate": 0.0}, "learning_rate"),
        ({"row_share": 1.5}, "row_share"),
        ({"column_share": 0.0}, "column_share"),
        ({"min_child_weight": -1.0}, "min_child_weight"),
        ({"l2": float("inf")}, "l2"),
        ({"seed": -1}, "seed"),
        ({"seed": 2**31}, "seed"),
        ({"device": "gpu"}, "device"),
        ({"columns": []}, "columns"),
        ({"columns": ["a", "a", "b"]}, "columns"),
    ],
)
def test_impossible_settings_are_refused(changes: dict[str, Any], says: str) -> None:
    with pytest.raises(ValueError, match=says):
        make(**changes)


def test_rows_that_cannot_be_used_are_refused() -> None:
    X, y, w = data()
    with pytest.raises(ValueError, match="not been fitted"):
        make().predict(X)
    infinite = X.copy()
    infinite[0, 0] = np.inf
    missing_y = y.copy()
    missing_y[0] = np.nan
    for inputs, target, weights, says in (
        (infinite, y, w, "infinite"),
        (X, missing_y, w, "eligible rows only"),
        (X, y[:-1], w, "shape"),
        (X, above(y), w, "shape"),
        (X, y, w[:-1], "one value per row"),
        (X, y, -w, "w must be"),
        (X, y, 0 * w, "w must be"),
        (X[:0], y[:0], w[:0], "w must be"),
    ):
        with pytest.raises(ValueError, match=says):
            make().fit(inputs, target, weights)
    with pytest.raises(ValueError, match="only 0 and 1"):
        make(loss="ordinal").fit(X, above(y) * 0.5, w)
    with pytest.raises(ValueError, match="shape"):
        make(loss="ordinal").fit(X, above(y)[:, :3], w)
    coded = M1(**SETTINGS, seed=1, columns=["a", "ff17num", "c"])
    for code in (-1.0, 2.5):
        bad = np.nan_to_num(X)
        bad[:, 1] = 3.0
        bad[5, 1] = code
        with pytest.raises(ValueError, match="ff17num holds a code"):
            coded.fit(bad, y, w)


def test_a_gpu_fit_without_a_gpu_is_refused_and_not_run_on_the_cpu() -> None:
    X, y, w = data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if xgboost.build_info()["USE_CUDA"]:
            pytest.skip("this machine can run on a GPU")
        with pytest.raises(RuntimeError, match="no GPU"):
            make(device="cuda").fit(X, y, w)


@pytest.mark.parametrize("loss", ["squared", "huber", "ordinal"])
def test_a_refit_repeats_to_the_bit_and_the_seed_draws_the_rows(loss: str) -> None:
    X, y, w = data()
    target = above(y) if loss == "ordinal" else y
    kind: dict[str, Any] = {"loss": loss}
    if loss == "huber":
        kind["huber_slope"] = 0.5
    first = make(**kind).fit(X, target, w).predict(X)
    np.testing.assert_array_equal(make(**kind).fit(X, target, w).predict(X), first)
    assert (make(**kind, seed=8).fit(X, target, w).predict(X) != first).any()


_UNIT = """
import sys
import numpy as np
from cvml.models.xgb import M1

X, y, w = (np.load(sys.argv[1])[name] for name in ("X", "y", "w"))
settings = dict(depth=4, learning_rate=0.1, trees=50, row_share=0.7, column_share=0.7,
                min_child_weight=2.0, l2=1.0, seed=7, columns=("a", "b", "c"))
for other in range(int(sys.argv[3])):
    M1(**{**settings, "seed": other}).fit(X[::2], y[::2], w[::2])
np.save(sys.argv[2], M1(**settings).fit(X, y, w).predict(X))
"""


def test_C97_a_unit_repeats_in_new_processes_and_after_other_units(tmp_path: Path) -> None:
    X, y, w = data(rows=3000)
    np.savez(tmp_path / "unit.npz", X=X, y=y, w=w)
    results = []
    for number, others in enumerate((0, 0, 0, 3)):
        out = tmp_path / f"{number}.npy"
        command = [sys.executable, "-c", _UNIT, str(tmp_path / "unit.npz"), str(out), str(others)]
        subprocess.run(command, check=True)
        results.append(np.load(out))
    largest = max(np.abs(result - results[0]).max() for result in results)
    print(f"\nlargest difference between four runs of one unit: {largest}")
    assert largest == 0.0


# The whole path: artificial panel, features, model, portfolio.

CONFIG = load_config()
ONE_ASSIGNMENT = dataclasses.replace(
    CONFIG, protocol=dataclasses.replace(CONFIG.protocol, fold_assignments=1)
)
# The panel the fixed settings are chosen on, and those of the comparison: the first
# C44_PANELS of C44_SEEDS that have a portfolio in every month.
CHOICE_SEED = 999
C44_PANELS = 200
C44_SEEDS = tuple(range(1000, 1000 + C44_PANELS + 10))
# What is compared on that panel: M1 settings drawn from SPACE, and L1 penalties.
DRAWS = 40
PENALTIES = tuple(float(p) for p in np.geomspace(*linear.SPACE["penalty"][:2], 15))

# A world is named by the arguments of worlds.world: seed, mispricing, fair value.
Key = tuple[int, float, str]


@pytest.fixture
def closed_world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The holdout stays closed, and the warnings of the first year are not shown."""
    monkeypatch.setattr(calendar, "HOLDOUT_RECORD", tmp_path / "HOLDOUT_OPENED.json")
    logging.disable(logging.WARNING)
    yield
    logging.disable(logging.NOTSET)


def pooled(function: Callable[[Any], Any], items: Sequence[Any]) -> list[Any]:
    """``function`` of every item, one thread a process."""
    with pytest.MonkeyPatch.context() as patch:
        for name in ("OMP_NUM", "OPENBLAS_NUM", "VECLIB_MAXIMUM", "POLARS_MAX"):
            patch.setenv(f"{name}_THREADS", "1")
        processes = int(os.environ.get("CVML_THREADS") or os.cpu_count() or 1)
        return pool_map(function, items, processes=min(processes, 14, len(items)))


@cache
def design(key: Key, name: str) -> Floats:
    features = worlds.world(*key).features
    if name == "M1":
        return build.tree_inputs(features).to_numpy()
    return linear.l1_design(build.linear_inputs(features))


def maker(name: str, settings_: dict[str, Any]) -> Callable[[], Model]:
    if name == "M1":
        return partial(M1, **settings_, seed=1)
    return partial(linear.L1, **settings_)


def month_predictions(item: tuple[Key, str, dict[str, Any], int]) -> tuple[Any, Floats]:
    """In a pool child: the out-of-fold predictions of one month, every assignment."""
    key, name, settings_, month = item
    logging.disable(logging.WARNING)
    predicted = worlds.protocol_b_predictions(
        worlds.world(*key), design(key, name), maker(name, settings_), months=[month]
    )
    rows = np.flatnonzero(~np.isnan(predicted))
    return rows, predicted[rows]


def predictions(key: Key, name: str, settings_: dict[str, Any]) -> Floats:
    data = worlds.world(*key)
    predicted = np.full(data.bonds.height, np.nan)
    for rows, values in pooled(
        month_predictions, [(key, name, settings_, month) for month in data.months]
    ):
        predicted[rows] = values
    return predicted


def draw_settings(rng: np.random.Generator) -> dict[str, Any]:
    drawn: dict[str, Any] = {}
    for name, (low, high, kind) in SPACE.items():
        if kind == "int":
            drawn[name] = int(rng.integers(int(low), int(high) + 1))
        elif kind == "log":
            drawn[name] = float(np.exp(rng.uniform(np.log(low), np.log(high))))
        else:
            drawn[name] = float(rng.uniform(low, high))
    return drawn


def choice_loss(item: tuple[Key, str, dict[str, Any]]) -> float:
    """In a pool child: the out-of-fold squared error of one setting, on three months."""
    key, name, settings_ = item
    logging.disable(logging.WARNING)
    data = worlds.world(*key)
    predicted = worlds.protocol_b_predictions(
        data, design(key, name), maker(name, settings_), ONE_ASSIGNMENT, data.months[5::12]
    )
    return float(np.nanmean((data.y - predicted) ** 2))


@cache
def chosen(fair_value: str) -> dict[str, dict[str, Any]]:
    """The fixed settings of both models for a world with this fair value."""
    key: Key = (CHOICE_SEED, 0.15, fair_value)
    rng = np.random.default_rng(CHOICE_SEED)
    candidates = {
        "M1": [draw_settings(rng) for _ in range(DRAWS)],
        "L1": [{"penalty": penalty} for penalty in PENALTIES],
    }
    best = {}
    for name, settings_ in candidates.items():
        losses = pooled(choice_loss, [(key, name, one) for one in settings_])
        best[name] = settings_[int(np.argmin(losses))]
        print(f"\n{fair_value} {name}: best of {len(losses)}, loss {min(losses):.5f}: {best[name]}")
    return best


def test_C43_M1_finds_the_planted_mispricing_and_earns(closed_world: None) -> None:
    key: Key = (CONFIG.base_seed, worlds.PLANTED_SD, "linear")
    data = worlds.world(*key)
    signal = worlds.signals(data, predictions(key, "M1", chosen("linear")["M1"]))
    correlation = worlds.month_correlation(data, signal)
    returns = worlds.long_short(data, signal)
    print(f"\nM1: correlation IG {correlation['ig']:.3f}, HY {correlation['hy']:.3f}")
    print(f"M1: mean monthly long-short {returns}")
    assert min(correlation.values()) >= 0.5
    for universe in worlds.UNIVERSES:
        assert returns[universe]["gross"] > 0
        assert returns[universe]["ex_rolldown"] > 0


def fair_error(data: worlds.World, predicted: Floats) -> dict[str, float]:
    """Root mean squared error of the predicted fair spread against the true one."""
    keys = data.bonds.select(pl.col("cusip").cast(pl.String), "month", "hy", "eligible")
    table = keys.join(
        data.truth.select("cusip", "month", "fair"),
        on=["cusip", "month"],
        how="left",
        validate="1:1",
        maintain_order="left",
    ).with_columns(predicted=pl.Series(predicted, nan_to_null=True))
    demeaned = table.filter("eligible").with_columns(
        fair=pl.col("fair") - pl.col("fair").mean().over("month", "hy")
    )
    errors = dict(
        demeaned.drop_nulls("predicted")
        .group_by("hy")
        .agg(((pl.col("predicted") - pl.col("fair")) ** 2).mean().sqrt())
        .iter_rows()
    )
    return {"ig": errors[False], "hy": errors[True]}


def test_C45_with_strong_interactions_M1_fits_better_than_L1(closed_world: None) -> None:
    key: Key = (CONFIG.base_seed, worlds.PLANTED_SD, "interactions")
    data = worlds.world(*key)
    found: dict[str, dict[str, dict[str, float]]] = {}
    for name in ("L1", "M1"):
        predicted = predictions(key, name, chosen("interactions")[name])
        error = (data.y - predicted) ** 2
        found[name] = {
            "out-of-fold mse": {
                u: float(np.nanmean(error[worlds.rows_of(data, u)])) for u in worlds.UNIVERSES
            },
            "correlation": worlds.month_correlation(data, worlds.signals(data, predicted)),
            "fair rmse": fair_error(data, predicted),
        }
        print(f"\n{name}: {found[name]}")
    for universe in worlds.UNIVERSES:
        ridge, trees = found["L1"], found["M1"]
        assert trees["out-of-fold mse"][universe] < ridge["out-of-fold mse"][universe]
        assert trees["fair rmse"][universe] < ridge["fair rmse"][universe]
        assert trees["correlation"][universe] > ridge["correlation"][universe]


def null_panel(item: tuple[int, dict[str, Any]]) -> dict[str, dict[str, float]]:
    """In a pool child: M1's long-short on one panel without mispricing."""
    seed, settings_ = item
    logging.disable(logging.WARNING)
    key: Key = (seed, 0.0, "linear")
    data = worlds.world(*key)
    predicted = worlds.protocol_b_predictions(
        data, design(key, "M1"), maker("M1", settings_), ONE_ASSIGNMENT
    )
    return worlds.long_short(data, worlds.signals(data, predicted))


def test_C46_M1_earns_nothing_but_carry_without_mispricing(closed_world: None) -> None:
    """One fold assignment a panel: the test of a zero mean is across the panels."""
    settings_ = chosen("linear")["M1"]
    means = pooled(null_panel, [(seed, settings_) for seed in worlds.NULL_SEEDS])
    for universe, p_value in worlds.null_test("M1", means).items():
        assert p_value > 0.05, universe


def sharpe_panel(
    item: tuple[int, dict[str, dict[str, Any]]],
) -> dict[str, tuple[float, float]] | None:
    """In a pool child: M1 against L1 on one panel; per universe the gap and its p-value.

    None if a month has too few bonds of a universe to sort (the artificial HY
    universe is small): the Sharpe test needs consecutive months. That depends on
    the panel alone, not on a signal.
    """
    seed, settings_ = item
    logging.disable(logging.WARNING)
    key: Key = (seed, 0.15, "linear")
    data = worlds.world(*key)
    results = {}
    for name in ("M1", "L1"):
        predicted = worlds.protocol_b_predictions(
            data, design(key, name), maker(name, settings_[name]), ONE_ASSIGNMENT
        )
        signal = worlds.signals(data, predicted).select("cusip", "month", "signal")
        results[name] = sorts.backtest(data.book, signal)
    # Each panel is its own world: nothing to keep for the next one.
    worlds.world.cache_clear()
    design.cache_clear()
    gaps = {}
    for universe in worlds.UNIVERSES:
        if (np.diff(results["L1"].returns(universe)["month"].to_numpy()) != 1).any():
            return None
        gap = sharpe_difference(
            results["M1"].returns(universe), results["L1"].returns(universe), CONFIG
        )
        gaps[universe] = (gap.difference, gap.p_value)
    return gaps


@pytest.mark.skipif("CVML_C44" not in os.environ, reason=f"set CVML_C44: {C44_PANELS} panels")
def test_C44_M1_does_not_win_falsely_when_the_truth_is_linear(closed_world: None) -> None:
    settings_ = chosen("linear")
    found = pooled(sharpe_panel, [(seed, settings_) for seed in C44_SEEDS])
    complete = [(seed, gap) for seed, gap in zip(C44_SEEDS, found, strict=True) if gap]
    assert len(complete) >= C44_PANELS
    complete = complete[:C44_PANELS]
    left_out = sorted(set(range(C44_SEEDS[0], complete[-1][0] + 1)) - {s for s, _ in complete})
    print(f"\nC44: panels without a portfolio in every month, left out: {left_out}")
    gaps = [gap for _, gap in complete]
    significance = CONFIG.decision.significance
    shares = {}
    for universe in worlds.UNIVERSES:
        difference = np.array([g[universe][0] for g in gaps])
        p_value = np.array([g[universe][1] for g in gaps])
        winner = (difference > 0) & (p_value <= significance)
        loser = (difference < 0) & (p_value <= significance)
        shares[universe] = 1 - winner.mean()
        print(
            f"\nC44 {universe}: {len(gaps)} panels, M1 - L1 not significantly positive in "
            f"{shares[universe]:.1%} (significantly positive {winner.sum()}, significantly "
            f"negative {loser.sum()}); yearly Sharpe gap mean {difference.mean():+.3f}, "
            f"median {np.median(difference):+.3f}, quartiles "
            f"{np.quantile(difference, 0.25):+.3f} and {np.quantile(difference, 0.75):+.3f}"
        )
    assert min(shares.values()) >= 0.94
