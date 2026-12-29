"""The two measurements of risk control on the real panel.

Runs in a box job, where ``CVML_ROOT`` is set; without it these tests are
skipped. The holdout stays closed: spreads and durations are read for months up
to the end of the development period only. No model signal of this study exists
here, so the publisher's two value signals stand in for the linear and the
flexible model; of their portfolios only the exposures are printed, never a
return.
"""

import os
import resource
import time
from collections.abc import Iterator
from pathlib import Path

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from cvml.config import load_config
from cvml.data import calendar, panel
from cvml.evaluate import risk_control
from cvml.portfolio import sorts

CONFIG = load_config()
PERIOD = CONFIG.periods.development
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
def book(table: pl.DataFrame) -> sorts.Book:
    return sorts.prepare(table)


def _stand_in(table: pl.DataFrame, column: str) -> pl.DataFrame:
    formed = pl.col("month").is_between(PERIOD.first.index - 1, PERIOD.last.index - 1)
    return table.filter(formed, "eligible").select(
        "cusip", "month", signal=pl.col(column).cast(pl.Float64)
    )


def test_real_volatility_by_cell(table: pl.DataFrame, book: sorts.Book) -> None:
    start = time.monotonic()
    cells = risk_control.volatility_cells(book, table)
    forecasts = risk_control.volatility_forecasts(cells, PERIOD)
    elasticity = risk_control.dts_elasticity(cells, PERIOD, CONFIG)
    print(f"\nvolatility by cell: {time.monotonic() - start:.1f} s")
    assert cells["year"].max() == PERIOD.last.year
    years = PERIOD.last.year - cells["year"].min() + 1
    assert cells.height == 2 * years * 25
    with pl.Config(tbl_rows=100, float_precision=6):
        print(cells.group_by("universe").agg(pl.col("rows").min()).sort("universe"))
        print(forecasts.filter(pl.col("year").is_null()))
        print(
            forecasts.drop_nulls("year").pivot(
                on="predictor", index=["universe", "year"], values="rmse"
            )
        )
        print(elasticity)


def test_real_exposures_under_the_three_schemes(table: pl.DataFrame, book: sorts.Book) -> None:
    signals = {name: _stand_in(table, name) for name in ("val_ipr", "val_hz")}

    # The DTS scheme holds exactly what the backtest holds by itself.
    quintiles = risk_control.neutral_quintiles(book, table, signals["val_ipr"], "dts")
    assert_frame_equal(
        sorts.backtest(book, quintiles, neutral=False).weights,
        sorts.backtest(book, signals["val_ipr"]).weights,
    )

    start = time.monotonic()
    result = risk_control.control_table(table, signals, PERIOD, CONFIG)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print(f"\ncontrol table: {time.monotonic() - start:.1f} s, peak memory {peak:.1f} GB")
    assert result.height == 2 * 2 * 3 * 6
    assert result["months"].unique().to_list() == [132]
    assert result["value"].is_finite().all()
    with pl.Config(tbl_rows=100, float_precision=5):
        print(result.filter(pl.col("measure") != "sharpe_net").drop("months"))
