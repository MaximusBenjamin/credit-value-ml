"""C17-C20 and C52 on the real panels.

Runs in a box job, where ``CVML_ROOT`` is set; without it these tests are
skipped. The holdout stays closed: per bond, no test here reads a value of the
daily panel after 2018-12-31. The counts and yearly medians cover every year.
"""

import os
import resource
from datetime import date
from pathlib import Path

import polars as pl
import pytest

from cvml.data import calendar, daily, panel

LAST_OPEN_DAY = date(2018, 12, 31)
pytestmark = pytest.mark.skipif(not os.environ.get("CVML_ROOT"), reason="CVML_ROOT is not set")


@pytest.fixture(scope="module")
def table(tmp_path_factory: pytest.TempPathFactory) -> pl.DataFrame:
    derived: Path = tmp_path_factory.mktemp("derived")
    return panel.load_panel(derived=derived, commit=os.environ.get("CVML_COMMIT", "test"))


@pytest.fixture(scope="module")
def check(table: pl.DataFrame) -> pl.DataFrame:
    return daily.convexity_check(table)


def test_C17_real_half_spreads(table: pl.DataFrame) -> None:
    costs = daily.half_spreads(table)
    counts = dict(costs.group_by("cost_rule").len().sort("cost_rule").iter_rows())
    print(f"\n{costs.height} rows by rule: {counts}")
    print(costs["half_spread"].describe())
    assert costs.height == table.height
    assert costs["half_spread"].null_count() == 0
    assert costs["half_spread"].min() >= 0
    # The face amount is never missing, so no row needs a coarser group.
    assert set(counts) <= {"own", "cell"}


def test_C18_real_dealer_spread_by_year() -> None:
    result = daily.dealer_spread_by_year()
    by_year = dict(result.select("year", "dealer_spread_bp").iter_rows())
    print("\n" + "\n".join(f"{year}: {value:.1f} bp" for year, value in by_year.items()))
    assert by_year[2002] == pytest.approx(100, rel=0.1)
    assert by_year[2025] == pytest.approx(14, rel=0.1)
    assert max(by_year[2008], by_year[2009]) == pytest.approx(130, rel=0.1)


def test_C19_real_spread_found_at_both_ends(table: pl.DataFrame) -> None:
    counts = daily.spread_coverage(table)
    total = counts.select(pl.col("bond_months", "found_start", "found_end", "found_both").sum())
    rows, start, end, both = total.row(0)
    print(f"\n{rows} rows: start {start / rows:.4f}, end {end / rows:.4f}, both {both / rows:.4f}")
    assert rows == table.height
    assert 0.95 <= both / rows <= 0.98


def test_C20_real_no_value_of_a_locked_day(table: pl.DataFrame, check: pl.DataFrame) -> None:
    assert not calendar.holdout_opened()
    result = daily.period_spreads(table)
    for end in "se":
        locked = result.filter(pl.col(f"dt_{end}") > LAST_OPEN_DAY)
        print(f"\ndt_{end}: {locked.height} rows on locked days, all values null")
        for name in (f"cs_{end}", f"mod_dur_{end}", f"convexity_{end}"):
            assert locked[name].null_count() == locked.height > 0, name
    assert check["day"].max() <= LAST_OPEN_DAY


def test_C52_real_convexity_is_in_years_squared(check: pl.DataFrame) -> None:
    ratio = check["estimated_convexity"] / check["convexity"]
    to_duration = (check["convexity"] / check["mod_dur"] ** 2).median()
    off = check.filter((ratio - 1).abs() > 0.05)
    print(f"\n{check.height} bonds: median estimate/column {ratio.median():.4f}")
    print(f"median convexity / mod_dur^2 {to_duration:.4f}")
    print(f"off by more than 5%: {off.height}\n{off}")
    assert check.height == 1000
    assert ratio.median() == pytest.approx(1.0, abs=0.01)
    assert off.height <= 0.02 * check.height
    assert 1.1 <= to_duration <= 1.3


def test_peak_memory_is_under_16_gb() -> None:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024  # kilobytes on Linux
    print(f"\npeak memory of this test process: {peak / 1e9:.2f} GB")
    assert peak < 16e9
