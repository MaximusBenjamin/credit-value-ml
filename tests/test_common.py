"""The shared pieces of tuning and the long runs, on invented tables."""

import datetime as dt
import subprocess
import sys

import numpy as np
import numpy.typing as npt
import polars as pl
import pytest

from cvml.config import load_config
from cvml.models import common, linear, xgb
from cvml.models.protocol import Split, assign_folds, fit_predict, protocol_a, protocol_b

CONFIG = load_config()


def _month(year: int, month: int) -> int:
    return year * 12 + month


# --- target and rows ---------------------------------------------------------


def _panel() -> pl.DataFrame:
    """Two months, both universes, one row that is not eligible."""
    return pl.DataFrame(
        {
            "month": [1, 1, 1, 1, 1, 2, 2],
            "hy": [False, False, True, True, False, False, False],
            "eligible": [True, True, True, True, False, True, True],
            "cs": [0.01, 0.04, 0.08, 0.02, 5.0, 0.03, 0.03],
        }
    )


def test_target_is_the_log_spread_minus_the_mean_of_month_and_universe() -> None:
    y = common.target(_panel())
    half = np.log(4.0) / 2
    assert y.name == "y"
    assert y[4] is None
    np.testing.assert_allclose(
        y.drop_nulls().to_numpy(), [-half, half, half, -half, 0.0, 0.0], atol=1e-15
    )


def test_in_play_is_the_eligible_rows_of_one_universe() -> None:
    panel = _panel()
    assert common.in_play(panel, "ig").tolist() == [True, True, False, False, False, True, True]
    assert common.in_play(panel, "hy").tolist() == [False, False, True, True, False, False, False]
    with pytest.raises(ValueError, match="unknown universe"):
        common.in_play(panel, "IG")


# --- seeds and digests -------------------------------------------------------


def test_unit_seed_depends_on_the_text_and_the_base_seed_alone() -> None:
    # Pinned: a seed may not change between runs, machines or versions.
    assert common.unit_seed("ig/2008-01/trial-007", 1) == 1_050_948_031
    seeds = {
        common.unit_seed(text, base)
        for text in ("ig/2008-01/trial-007", "ig/2008-01/trial-008", "hy/2008-01/trial-007")
        for base in (1, 2)
    }
    assert len(seeds) == 6
    assert all(0 <= seed < 2**31 for seed in seeds)


def test_unit_seed_is_the_same_in_a_new_process() -> None:
    code = "from cvml.models.common import unit_seed; print(unit_seed('ig/2008-01/trial-007', 1))"
    printed = subprocess.run([sys.executable, "-c", code], capture_output=True, check=True).stdout
    assert int(printed) == common.unit_seed("ig/2008-01/trial-007", 1)


def _keys() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "cusip": ["a", "b", "c", "d", "a", "b", "c", "d"],
            "month": [_month(2010, 1)] * 4 + [_month(2010, 2)] * 4,
            "date": [dt.datetime(2010, 1, 29)] * 4 + [dt.datetime(2010, 2, 26)] * 4,
            "permno": [1, 2, 3, 4] * 2,
            "issuer_cusip": ["A", "B", "C", "D"] * 2,
        }
    )


def test_folds_digest_covers_the_bonds_the_months_and_the_folds() -> None:
    keys = _keys()
    digest = common.folds_digest(keys, CONFIG)
    assert len(digest) == 64
    assert common.folds_digest(keys.with_columns(pl.col("cusip").cast(pl.Categorical)), CONFIG) == (
        digest
    )
    changed = [
        keys.with_columns(cusip=pl.col("cusip").replace("a", "e")),
        keys.with_columns(month=pl.col("month") + 1),
        keys.with_columns(permno=pl.col("permno") + 100),
        keys.reverse(),
        keys.head(4),  # a panel cut at a month
        keys.filter(pl.int_range(pl.len()) != 2),  # one row removed
    ]
    assert (assign_folds(changed[2], CONFIG) != assign_folds(keys, CONFIG)).any()
    assert digest not in [common.folds_digest(other, CONFIG) for other in changed]


# --- the calendar ------------------------------------------------------------


def test_C47_formation_months_use_the_dates_of_the_test_plan() -> None:
    months = (_month(2007, 12), _month(2008, 1), _month(2008, 6), _month(2008, 7))
    assert [common.retuning_date(month, "b", CONFIG) for month in months] == [
        _month(2007, 7),
        _month(2008, 1),
        _month(2008, 1),
        _month(2008, 7),
    ]
    assert [common.retuning_date(month, "a", CONFIG) for month in months] == [
        _month(2007, 1),
        *[_month(2008, 1)] * 3,
    ]


def test_every_formation_month_has_a_retuning_date() -> None:
    """Formation months 2007-12 to 2018-11, whose returns are the development months."""
    formation = range(_month(2007, 12), _month(2018, 11) + 1)
    assert len(formation) == CONFIG.periods.development.last.index - (
        CONFIG.periods.development.first.index - 1
    )
    b = {month: common.retuning_date(month, "b", CONFIG) for month in formation}
    a = {month: common.retuning_date(month, "a", CONFIG) for month in formation}
    assert b[_month(2007, 12)] == _month(2007, 7)
    assert b[_month(2008, 1)] == b[_month(2008, 6)] == _month(2008, 1)
    assert b[_month(2008, 7)] == b[_month(2008, 12)] == _month(2008, 7)
    assert a[_month(2007, 12)] == _month(2007, 1)
    assert a[_month(2008, 12)] == _month(2008, 1)
    assert (
        sorted(set(b.values()))
        == [_month(year, month) for year in range(2007, 2019) for month in (1, 7)][1:]
    )
    assert len(set(a.values()) | set(b.values())) == 24
    # Never later than the month it serves.
    assert all(date <= month for dates in (a, b) for month, date in dates.items())
    with pytest.raises(ValueError, match="unknown protocol"):
        common.retuning_date(_month(2008, 1), "c", CONFIG)  # type: ignore[arg-type]


# --- one way to fit ----------------------------------------------------------


def _world() -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], pl.DataFrame]:
    rng = np.random.default_rng(1)
    months = [_month(2009, 1) + i for i in range(14)]
    n = 40
    keys = pl.DataFrame(
        {
            "date": [
                dt.datetime((m - 1) // 12, (m - 1) % 12 + 1, 28) for m in months for _ in range(n)
            ],
            "permno": list(range(n)) * len(months),
            "issuer_cusip": [f"I{i}" for i in range(n)] * len(months),
        }
    )
    X = rng.standard_normal((keys.height, 5))
    y = X @ np.array([0.5, -0.2, 0.1, 0.0, 0.3]) + rng.standard_normal(keys.height) * 0.1
    return X, y, keys


def _splits(keys: pl.DataFrame, past_only: bool = False) -> list[Split]:
    protocol = protocol_a if past_only else protocol_b
    last = int((keys["date"].dt.year() * 12 + keys["date"].dt.month()).max())  # type: ignore[arg-type]
    return list(protocol(keys, np.ones(keys.height, dtype=bool), [last], CONFIG))[:5]


def test_fit_splits_returns_one_row_per_split_and_scored_row() -> None:
    X, y, keys = _world()
    splits = _splits(keys)
    table = common.fit_splits("l1", X, y, splits, {"penalty": 0.1}, unit="u", base_seed=1)
    assert table.columns == ["row", "assignment", "fold", "seed", "predicted"]
    assert table["row"].to_list() == np.concatenate([s.score for s in splits]).tolist()
    assert table["fold"].to_list() == [s.fold for s in splits for _ in s.score]
    assert table["assignment"].to_list() == [s.assignment for s in splits for _ in s.score]
    assert table["seed"].unique().to_list() == [0]
    by_hand = np.concatenate([fit_predict(linear.L1(0.1), X, y, s) for s in splits])
    np.testing.assert_array_equal(table["predicted"].to_numpy(), by_hand)

    past = common.fit_splits(
        "l1", X, y, _splits(keys, past_only=True), {"penalty": 0.1}, unit="u", base_seed=1
    )
    assert past["assignment"].null_count() == past["fold"].null_count() == past.height > 0


def test_fit_splits_gives_the_trees_one_column_per_cut() -> None:
    _, y, keys = _world()
    X = np.random.default_rng(2).integers(0, 5, (keys.height, len(xgb.COLUMNS))).astype(np.float64)
    splits = _splits(keys)[:2]
    labels = (y[:, None] > np.quantile(y, [0.2, 0.4, 0.6, 0.8])).astype(np.float64)
    settings = {name: low for name, (low, _, _) in xgb.SPACE.items()}
    fit = {"unit": "ig/2010-02/trial-000", "base_seed": 1, "loss": "ordinal", "seeds": 2}
    table = common.fit_splits("m1", X, labels, splits, settings, **fit)  # type: ignore[arg-type]
    assert table.columns == ["row", "assignment", "fold", "seed", "p1", "p2", "p3", "p4"]
    assert table.height == 2 * sum(s.score.size for s in splits)
    assert table.select(pl.col("^p[1-4]$").is_between(0, 1).all()).row(0) == (True,) * 4
    again = common.fit_splits("m1", X, labels, splits, settings, **fit)  # type: ignore[arg-type]
    assert table.equals(again)
    fewer = common.fit_splits(
        "m1",
        X[:, :3],
        labels,
        splits,
        settings,
        columns=xgb.COLUMNS[:3],
        **fit,  # type: ignore[arg-type]
    )
    assert fewer.height == table.height and not fewer.equals(table)


@pytest.mark.parametrize(
    ("model", "more"), [("l1", {"loss": "huber"}), ("l1", {"seeds": 2}), ("l0", {})]
)
def test_fit_splits_refuses_what_it_cannot_fit(model: str, more: dict[str, object]) -> None:
    X, y, keys = _world()
    with pytest.raises(ValueError, match=r"l1 has the squared loss|unknown model"):
        common.fit_splits(
            model,  # type: ignore[arg-type]
            X,
            y,
            _splits(keys),
            {"penalty": 0.1},
            unit="u",
            base_seed=1,
            **more,  # type: ignore[arg-type]
        )
