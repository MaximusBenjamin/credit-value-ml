"""The feature table on the real panel and stock file.

Runs in a box job, where ``CVML_ROOT`` is set; without it these tests are
skipped. The holdout stays closed and no return is printed.
"""

import os
import resource
import statistics
import time
from pathlib import Path

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from cvml.config import load_config
from cvml.data import equity, panel
from cvml.features import build
from cvml.features.registry import REGISTRY

CONFIG = load_config()
NAMES = [entry.name for entry in REGISTRY]
NUMBERS = [entry.name for entry in REGISTRY if not entry.categorical]
pytestmark = pytest.mark.skipif(not os.environ.get("CVML_ROOT"), reason="CVML_ROOT is not set")


@pytest.fixture(scope="module")
def bonds(tmp_path_factory: pytest.TempPathFactory) -> pl.DataFrame:
    derived: Path = tmp_path_factory.mktemp("derived")
    return panel.load_panel(derived=derived, commit=os.environ.get("CVML_COMMIT", "test"))


@pytest.fixture(scope="module")
def stock() -> pl.DataFrame:
    return equity.load_stock()


@pytest.fixture(scope="module")
def features(bonds: pl.DataFrame, stock: pl.DataFrame) -> pl.DataFrame:
    start = time.monotonic()
    table = build.build_features(bonds, stock)
    print(f"\nbuild_features: {time.monotonic() - start:.1f} s")
    return table


def test_real_table_has_one_row_per_panel_row(
    bonds: pl.DataFrame, stock: pl.DataFrame, features: pl.DataFrame
) -> None:
    assert features.height == bonds.height == 1_950_002
    assert features.columns == [*build.KEYS, *NAMES]
    assert_frame_equal(features.select(build.KEYS), bonds.select(build.KEYS))

    eligible = features.filter("eligible")
    print(f"\n{eligible.height} eligible rows; share with a value:")
    for name in NAMES:
        print(f"  {name:16} {1 - eligible[name].null_count() / eligible.height:.4f}")
    for name in NUMBERS:
        assert eligible[name].drop_nulls().is_finite().all(), name

    infinite = equity.attach_equity(bonds.select("date", "permno", "eligible"), stock).filter(
        "eligible"
    )
    counts = {n: int(infinite[n].is_infinite().sum()) for n in equity.SIGNALS}
    print(f"infinite stock values on eligible rows, taken as missing: {counts}")


def test_real_linear_inputs_are_ranks_within_month_and_universe(features: pl.DataFrame) -> None:
    start = time.monotonic()
    linear = build.linear_inputs(features)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
    print(f"\nlinear_inputs: {time.monotonic() - start:.1f} s; peak memory {peak:.1f} GB")
    assert linear.height == features.height
    assert linear.filter(features["eligible"]).null_count().sum_horizontal().item() == 0
    assert linear.filter(~features["eligible"]).count().sum_horizontal().item() == 0

    ranked = pl.concat([features.select("month", "hy", "eligible"), linear], how="horizontal")
    ranges = (
        ranked.filter("eligible")
        .group_by("month", "hy")
        .agg(
            *(pl.col(n).min().alias(f"{n}_min") for n in NUMBERS),
            *(pl.col(n).max().alias(f"{n}_max") for n in NUMBERS),
        )
    )
    low = ranges.select(pl.col(f"{n}_min" for n in NUMBERS).min()).row(0)
    high = ranges.select(pl.col(f"{n}_max" for n in NUMBERS).max()).row(0)
    print(f"{ranges.height} month x universe groups; ranks from {min(low)} to {max(high)}")
    assert min(low) == -0.5
    assert max(high) == 0.5


def test_real_vol12_agrees_with_a_lookup(bonds: pl.DataFrame, features: pl.DataFrame) -> None:
    """A second route: collect each sampled bond's months in plain Python.

    Rows are sampled up to the end of development: later windows reach into the
    closed holdout, whose returns are null.
    """
    last = CONFIG.periods.development.last.index
    by_period = features.filter("eligible").group_by(
        period=pl.when(pl.col("month") < CONFIG.periods.development.first.index)
        .then(pl.lit("1 warm-up"))
        .when(pl.col("month") <= last)
        .then(pl.lit("2 development"))
        .otherwise(pl.lit("3 holdout, closed"))
    )
    print()
    for period, share, rows in (
        by_period.agg(pl.col("vol12").is_not_null().mean(), pl.len()).sort("period").iter_rows()
    ):
        print(f"  vol12 on {share:.4f} of {rows} eligible rows, {period[2:]}")
    sample = features.filter(pl.col("eligible") & (pl.col("month") <= last)).sample(
        3000, seed=CONFIG.base_seed
    )
    history: dict[str, dict[int, float]] = {}
    for cusip, month, value in (
        bonds.filter(pl.col("cusip").is_in(sample["cusip"].unique().implode()))
        .select(
            "cusip", "month", pl.col("ret_vw").cast(pl.Float64) - pl.col("tret").cast(pl.Float64)
        )
        .iter_rows()
    ):
        if value is not None:
            history.setdefault(cusip, {})[month] = value
    checked = missing = 0
    for cusip, month, got in sample.select("cusip", "month", "vol12").iter_rows():
        months = history.get(cusip, {})
        window = [months[m] for m in range(month - 12, month) if m in months]
        if len(window) < CONFIG.inputs.vol12_min_values:
            assert got is None
            missing += 1
        else:
            assert got == pytest.approx(statistics.stdev(window), rel=1e-9, abs=1e-12)
            checked += 1
    print(f"\nvol12: {checked} values and {missing} missing agree")
    assert checked > 2000


def test_C21_real_inputs_do_not_change_when_the_future_is_removed(
    bonds: pl.DataFrame, stock: pl.DataFrame, features: pl.DataFrame
) -> None:
    linear = build.linear_inputs(features)
    for year, month in ((2007, 12), (2012, 6), (2017, 3)):
        t = year * 12 + month
        cut = build.build_features(
            bonds.filter(pl.col("month") <= t), stock.filter(pl.col("month") < t)
        )
        past = features["month"] <= t
        assert_frame_equal(cut, features.filter(past), check_exact=True)
        assert_frame_equal(build.linear_inputs(cut), linear.filter(past), check_exact=True)
        print(f"\nup to {year}-{month:02d}: {cut.height} rows identical")
