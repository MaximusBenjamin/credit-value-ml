"""C84 and C86, the quintile labels, probabilities and signal, on invented tables."""

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl
import pytest
import worlds
from hypothesis import given, settings
from hypothesis import strategies as st

from cvml.config import load_config
from cvml.data import calendar
from cvml.features import build
from cvml.models import mlp, ordinal, protocol
from cvml.models.xgb import M1

CONFIG = load_config()
SEED = CONFIG.base_seed
CUTS = np.arange(1, 5)


@pytest.fixture(autouse=True)
def closed_holdout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(calendar, "HOLDOUT_RECORD", tmp_path / "HOLDOUT_OPENED.json")


def _bonds(spreads: list[float | None], **values: object) -> pl.DataFrame:
    """One month of one universe, a bond per spread."""
    columns = {"month": 24121, "hy": False, "eligible": True} | values
    return pl.DataFrame(
        {"cusip": [f"B{i:02d}" for i in range(len(spreads))], "cs": spreads},
        schema={"cusip": pl.String, "cs": pl.Float64},
    ).with_columns(**{name: pl.lit(value) for name, value in columns.items()})


def _hash_order(cusips: list[str]) -> list[str]:
    return sorted(cusips, key=lambda c: hashlib.sha256(f"{SEED}:{c}".encode()).hexdigest())


def test_C84_hand_example() -> None:
    spreads = [0.07, 0.01, 0.10, 0.02, 0.09, 0.03, 0.05, 0.04, 0.08, 0.06]
    table = _bonds(spreads)

    above = ordinal.labels(table, SEED)
    u = ordinal.spread_ranks(table, SEED)

    place = np.argsort(np.argsort(spreads))  # 0 for the tightest
    quintile = 1 + place // 2
    np.testing.assert_array_equal(above, quintile[:, None] > CUTS)
    np.testing.assert_array_equal(np.bincount(quintile)[1:], [2, 2, 2, 2, 2])
    np.testing.assert_allclose(u, (place + 0.5) / 10, rtol=0, atol=1e-15)

    # Below the cuts: 0.1, 0.4, 0.3, 0.9, which cross.
    predicted = np.tile([0.9, 0.6, 0.7, 0.1], (1, 10, 1))
    np.testing.assert_allclose(ordinal.cumulative(predicted[0, 0]), [0.1, 0.3, 0.4, 0.9])
    by_place = [0.025, 0.075, 0.15, 0.25, 0.325, 0.375, 0.525, 0.775, 0.925, 0.975]
    result = ordinal.signal(predicted, u)
    np.testing.assert_allclose(result, np.array(by_place)[place], rtol=0, atol=1e-12)
    assert ((result >= 0) & (result <= 1)).all()
    assert (np.diff(result[np.argsort(spreads)]) > 0).all()


def test_C84_each_month_and_universe_is_ranked_on_its_own() -> None:
    spreads = [0.01, 0.02, 0.03, 0.04, 0.05]
    table = pl.concat(
        [
            _bonds(spreads),
            _bonds([10 * s for s in spreads], hy=True),
            _bonds([100 * s for s in spreads], month=24122),
            _bonds([0.5], eligible=False),
            _bonds([None]),  # a holdout row while the holdout is closed
        ]
    )

    above = ordinal.labels(table, SEED)
    u = ordinal.spread_ranks(table, SEED)

    np.testing.assert_array_equal(above[:15].sum(axis=1) + 1, [1, 2, 3, 4, 5] * 3)
    np.testing.assert_allclose(u[:15], [0.1, 0.3, 0.5, 0.7, 0.9] * 3)
    assert np.isnan(above[15:]).all()
    assert np.isnan(u[15:]).all()


def test_C84_equal_spreads_are_ordered_by_the_cusip_hash() -> None:
    table = _bonds([0.02] * 10).with_columns(pl.col("cusip").cast(pl.Categorical))

    u = ordinal.spread_ranks(table, SEED)

    cusips = table["cusip"].cast(pl.String).to_list()
    assert [cusips[i] for i in np.argsort(u)] == _hash_order(cusips)


@given(
    st.lists(st.integers(1, 6), min_size=1, max_size=40).flatmap(
        lambda values: st.tuples(st.just(values), st.permutations(range(len(values))))
    )
)
def test_C84_labels_do_not_depend_on_row_order(case: tuple[list[int], list[int]]) -> None:
    values, order = case
    table = _bonds([v / 100 for v in values])

    above, u = ordinal.labels(table, SEED), ordinal.spread_ranks(table, SEED)
    shuffled = table[order]

    np.testing.assert_array_equal(ordinal.labels(shuffled, SEED), above[order])
    np.testing.assert_array_equal(ordinal.spread_ranks(shuffled, SEED), u[order])
    quintile = 1 + above.sum(axis=1).astype(int)
    assert (np.diff(quintile[np.argsort(u)]) >= 0).all()
    assert (np.diff(np.array(values)[np.argsort(u)]) >= 0).all()
    if len(values) >= 5:
        counts = np.bincount(quintile, minlength=6)[1:]
        assert counts.max() - counts.min() <= 1


_probability = st.floats(0, 1)


@settings(max_examples=200)
@given(
    st.lists(st.tuples(*[_probability] * 4), min_size=1, max_size=3),
    st.lists(_probability, min_size=2, max_size=30),
)
def test_C84_signal_stays_in_range_and_rises_with_u(
    runs: list[tuple[float, ...]], places: list[float]
) -> None:
    u = np.sort(places)
    above = np.repeat(np.array(runs)[:, None, :], len(u), axis=1)

    result = ordinal.signal(above, u)

    assert ((result >= 0) & (result <= 1)).all()
    assert (np.diff(result) >= -1e-12).all()
    ends = ordinal.signal(above[:, :2], np.array([0.0, 1.0]))
    np.testing.assert_array_equal(ends, [0.0, 1.0])


def test_probabilities_are_sorted_in_each_run_before_they_are_averaged() -> None:
    above = np.array([[[0.9, 0.1, 0.5, 0.5]], [[0.1, 0.9, 0.5, 0.5]]])

    # Sorted runs both give 0.1 below the first cut; averaging first would give 0.5.
    np.testing.assert_allclose(ordinal.signal(above, np.array([0.2])), [0.1])


@pytest.mark.parametrize(
    "above",
    [
        np.full((1, 2, 4), np.nan),
        np.full((1, 2, 4), 1.5),
        np.full((1, 2, 5), 0.5),
        np.full((2, 4), 0.5),
        np.full((1, 3, 4), 0.5),
    ],
)
def test_signal_refuses_what_is_not_four_probabilities_a_row(
    above: npt.NDArray[np.float64],
) -> None:
    with pytest.raises(ValueError):
        ordinal.signal(above, np.array([0.3, 0.6]))


def test_conditional_rank_by_hand() -> None:
    # Ten bonds in one universe: fifths of two by the predicted spread.
    predicted = [5, 1, 9, 3, 7, 2, 10, 4, 8, 6]
    residual = [0.3, 0.2, -0.1, 0.9, 0.0, 0.1, -0.2, 0.8, 0.0, 0.4]
    table = _bonds([0.0] * 10).with_columns(
        predicted=pl.Series(predicted, dtype=pl.Float64), residual=pl.Series(residual)
    )
    # The same bonds as high yield, with the residuals turned round.
    other = table.with_columns(hy=pl.lit(True), residual=-pl.col("residual"))

    result = ordinal.conditional_rank(pl.concat([table, other]), SEED)

    # Pairs by predicted: rows (1, 5), (3, 7), (0, 9), (4, 8), (2, 6).
    by_hand = np.array([0.25, 0.75, 0.75, 0.75, 0.25, 0.25, 0.25, 0.25, 0.25, 0.75])
    by_hand[[4, 8]] = [
        0.25 if c == _hash_order(["B04", "B08"])[0] else 0.75 for c in ("B04", "B08")
    ]
    np.testing.assert_allclose(result[:10], by_hand)
    turned = 1 - by_hand
    turned[[4, 8]] = by_hand[[4, 8]]  # still tied, still the hash order
    np.testing.assert_allclose(result[10:], turned)


@pytest.mark.parametrize("column", ["predicted", "residual"])
@pytest.mark.parametrize("value", [None, float("nan"), float("inf")])
def test_conditional_rank_refuses_a_value_it_cannot_rank(column: str, value: float | None) -> None:
    table = _bonds([0.0] * 3).with_columns(predicted=pl.lit(1.0), residual=pl.lit(0.0))
    table = table.with_columns(pl.lit(value, dtype=pl.Float64).alias(column))

    with pytest.raises(ValueError, match=column):
        ordinal.conditional_rank(table, SEED)


# C86: the two classifiers of the study on the shared artificial world, with C43's planted
# mispricing and fixed settings. Not tuned.
M1_SETTINGS: dict[str, Any] = {
    "depth": 3,
    "learning_rate": 0.1,
    "trees": 100,
    "row_share": 1.0,
    "column_share": 1.0,
    "min_child_weight": 1.0,
    "l2": 1.0,
}
M2_SETTINGS = mlp.Settings(
    layers=2, width=64, dropout=0.1, learning_rate=3e-3, weight_decay=1e-2, epochs=20
)


def _scored_months(data: worlds.World) -> list[int]:
    """Every sixth month the world scores."""
    return data.months[::6]


def _check_class_signal(data: worlds.World, name: str, above: npt.NDArray[np.float64]) -> None:
    """``above`` is (runs, rows, 4), filled on the eligible rows of the scored months."""
    months = np.isin(data.bonds["month"].to_numpy(), _scored_months(data))
    scored = data.bonds["eligible"].to_numpy() & months
    quintile = 1 + ordinal.labels(data.bonds, SEED)[scored].sum(axis=1)
    by_place = ordinal.signal(above[:, scored], ordinal.spread_ranks(data.bonds, SEED)[scored])
    by_class = quintile - (1 + above[:, scored].mean(axis=0).sum(axis=1))
    keys = data.bonds.filter(pl.Series(scored)).select(
        pl.col("cusip").cast(pl.String), "month", "hy"
    )
    widest = pl.Series(quintile == 5)
    found = {}
    for label, value in (("by_place", by_place), ("by_class", by_class)):
        table = keys.with_columns(signal=pl.Series(value))
        found[label] = worlds.month_correlation(data, table)
        found[f"widest {label}"] = worlds.month_correlation(data, table.filter(widest))
    print(f"\n{name}: {found}")
    for universe in worlds.UNIVERSES:
        assert found["by_place"][universe] >= 0.5
        assert found["by_place"][universe] > found["by_class"][universe]
        assert found["widest by_place"][universe] > found["widest by_class"][universe]


def test_C86_M1_class_finds_the_planted_mispricing() -> None:
    data = worlds.world(SEED, worlds.PLANTED_SD)
    X = build.tree_inputs(data.features).to_numpy()
    y = ordinal.labels(data.bonds, SEED)
    above = np.full((CONFIG.protocol.fold_assignments, data.bonds.height, 4), np.nan)
    for universe in worlds.UNIVERSES:
        rows = worlds.rows_of(data, universe)
        for split in protocol.protocol_b(data.bonds, rows, _scored_months(data), CONFIG):
            model = M1(**M1_SETTINGS, loss="ordinal", seed=1)
            above[split.assignment, split.score] = protocol.fit_predict(model, X, y, split)

    _check_class_signal(data, "M1-class", above)


def test_C86_M2_class_finds_the_planted_mispricing() -> None:
    torch = pytest.importorskip("torch")
    data = worlds.world(SEED, worlds.PLANTED_SD)
    X = mlp.design(build.linear_inputs(data.features))
    y = ordinal.labels(data.bonds, SEED)
    seeds = CONFIG.models.net_seeds_per_assignment
    above = np.full((CONFIG.protocol.fold_assignments * seeds, data.bonds.height, 4), np.nan)
    for universe in worlds.UNIVERSES:
        rows = worlds.rows_of(data, universe)
        for month in _scored_months(data):
            fitted = mlp.fit_predict_splits(
                X,
                y,
                list(protocol.protocol_b(data.bonds, rows, [month], CONFIG)),
                M2_SETTINGS,
                loss="ordinal",
                unit=f"C86/{universe}/{month}",
                seeds=seeds,
                base_seed=SEED,
                device="cuda" if torch.cuda.is_available() else "cpu",
            )
            run = (fitted["assignment"] * seeds + fitted["seed"]).to_numpy()
            above[run, fitted["row"].to_numpy()] = fitted.select("p1", "p2", "p3", "p4").to_numpy()

    _check_class_signal(data, "M2-class", above)
