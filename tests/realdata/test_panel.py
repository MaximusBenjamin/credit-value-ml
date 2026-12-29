"""C03-C06, C08, C09, C11 and C20 on the real panel.

Runs in a box job, where ``CVML_ROOT`` is set; without it these tests are
skipped. The holdout stays closed: no test here reads a return of this study
after 2018-12, and C04 takes its medians over the development period.
"""

import logging
import os
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

import polars as pl
import pytest

from cvml.config import load_config
from cvml.data import calendar, panel

CONFIG = load_config()
DEVELOPMENT_END = CONFIG.periods.development.last.index
pytestmark = pytest.mark.skipif(not os.environ.get("CVML_ROOT"), reason="CVML_ROOT is not set")


@pytest.fixture(scope="module", autouse=True)
def closed_holdout(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """Closed whatever the repository holds, from before the panel is built."""
    record = tmp_path_factory.mktemp("lock") / "HOLDOUT_OPENED.json"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(calendar, "HOLDOUT_RECORD", record)
        yield


@pytest.fixture(scope="module")
def table(tmp_path_factory: pytest.TempPathFactory) -> pl.DataFrame:
    derived: Path = tmp_path_factory.mktemp("derived")
    return panel.load_panel(derived=derived, commit=os.environ.get("CVML_COMMIT", "test"))


@pytest.fixture(scope="module")
def forward(table: pl.DataFrame) -> pl.DataFrame:
    return calendar.forward_returns(table)


def test_C03_real_panel_keys(table: pl.DataFrame) -> None:
    print(f"\n{table.height} rows, {table['cusip'].n_unique()} bonds")
    print(f"{table['date'].min():%Y-%m} to {table['date'].max():%Y-%m}")
    assert table.select("cusip", "date").n_unique() == table.height == 1_950_002
    assert table["cusip"].n_unique() == 55_422
    assert table["date"].min() == datetime(2002, 8, 31)
    assert table["date"].max() == datetime(2025, 11, 30)


def test_C04_real_panel_units(table: pl.DataFrame) -> None:
    development = table.filter(pl.col("month") <= DEVELOPMENT_END)
    cs = development["cs"].median()
    duration = development["md_dur"].median()
    ret = development["ret_vw"].median()
    # sze is in million and fce_val in thousand dollars, so their ratio is price over par.
    price = development.select((pl.col("sze") / (pl.col("fce_val") / 1000)).median()).item()
    print(f"\nmedian cs {cs:.5f}, md_dur {duration:.3f}, ret_vw {ret:.5f}, price/par {price:.3f}")
    assert cs == pytest.approx(0.0162, abs=0.0005)
    assert 5.0 <= duration <= 5.5
    assert round(ret, 4) == 0.0037
    assert 0.8 < price < 1.25


def test_C05_real_panel_prices_chain(table: pl.DataFrame) -> None:
    later = table.select("cusip", month=pl.col("month") - 1, next_dt_s="dt_s")
    adjacent = table.join(later, on=["cusip", "month"], validate="1:1")
    same = (adjacent["dt_e"] == adjacent["next_dt_s"]).sum()
    print(f"\n{adjacent.height} adjacent pairs, {same} with dt_e == next dt_s")
    assert same == adjacent.height > 1_700_000


def test_C06_real_panel_signals_precede_the_end_price(table: pl.DataFrame) -> None:
    late = table.filter(pl.col("sig_dt") >= pl.col("dt_e")).height
    missing = table["sig_dt"].null_count() / table.height
    print(f"\nsig_dt >= dt_e: {late} rows; sig_dt missing: {missing:.4f}")
    assert late == 0
    assert round(100 * missing, 1) == 3.4


def test_C08_real_panel_status_shares(table: pl.DataFrame) -> None:
    status = calendar.next_month_status(table).join(
        table.select("cusip", "month", "hy"), on=["cusip", "month"], validate="1:1"
    )
    before_last = status.filter(pl.col("month") < status["month"].max())
    expected = {
        False: {"next_month": 89.3, "gap": 8.5, "gone": 2.2},
        True: {"next_month": 91.4, "gap": 5.9, "gone": 2.6},
    }
    for hy, shares in expected.items():
        universe = before_last.filter(hy=hy)
        got = {name: 100 * universe.filter(status=name).height / universe.height for name in shares}
        print(f"\n{'HY' if hy else 'IG'}: {universe.height} rows, {got}")
        assert got == pytest.approx(shares, abs=0.1)
        assert sum(got.values()) == pytest.approx(100.0)


def test_C09_real_panel_defaults(table: pl.DataFrame, forward: pl.DataFrame) -> None:
    events = calendar.default_events(table)
    counts = dict(events.group_by("reason").len().sort("reason").iter_rows())
    print(f"\n{events.height} default events: {counts}")
    assert events.height == 1530
    assert counts["reached"] == 1106
    assert events.height - counts["reached"] == 424

    # Whether the row one month before a reached default is in the universe (no returns).
    keys = ["cusip", "month"]
    month_before = events.filter(reason="reached").select("cusip", month=pl.col("month") - 1)
    flagged = month_before.join(
        table.select(*keys, "eligible", "ineligible_reason"), on=keys, validate="1:1"
    )
    whole = dict(flagged.group_by("ineligible_reason").len().iter_rows())
    print(f"all months: flags the month before {whole}")
    # None is in default already. Some have no spread, so section 4.2 keeps them out.
    assert flagged.height == 1106
    assert set(whole) <= {None, "no_spread"}

    # In development months every reached default is in the return of the month before.
    reached = events.filter((pl.col("reason") == "reached") & (pl.col("month") <= DEVELOPMENT_END))
    before = reached.select("cusip", month=pl.col("month") - 1).join(forward, on=keys)
    with_flags = before.join(flagged, on=keys, validate="1:1")
    flags = dict(with_flags.group_by("ineligible_reason").len().iter_rows())
    print(f"development: {before.height} reached, flags the month before {flags}")
    print(f"missing next return: {before['next_ret_vw'].null_count()}")
    assert with_flags.height == before.height == reached.height > 0
    assert set(before["status"]) == {"next_month"}
    assert set(before["next_ret_type"]) == {"default_evnt"}
    assert before["next_ret_vw"].null_count() == 0


def test_C11_real_panel_row_accounting(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO):
        built = panel.build_panel()
        result = calendar.forward_returns(built)
    print("\n" + caplog.text)
    assert built.height == result.height == 1_950_002


def test_C20_real_panel_holdout_is_locked(table: pl.DataFrame, forward: pl.DataFrame) -> None:
    assert not calendar.holdout_opened()
    late = table.filter(pl.col("month") > DEVELOPMENT_END)
    closed = forward.filter(pl.col("month") >= DEVELOPMENT_END)
    print(f"\nholdout rows {late.height}; rows with a locked forward return {closed.height}")
    for name in calendar.RETURN_COLUMNS:
        assert late[name].null_count() == late.height, name
    assert set(closed["status"]) == {"locked"}
    for name in (c for c in forward.columns if c.startswith("next_")):
        assert closed[name].null_count() == closed.height, name
    assert "locked" not in set(forward.filter(pl.col("month") < DEVELOPMENT_END)["status"])
    with pytest.raises(ValueError, match="distinct names among"):
        calendar.published_signal_returns("md_dur")
