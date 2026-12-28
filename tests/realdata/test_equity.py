"""The link to the stock file, on the real panel and stock file.

Runs in a box job, where ``CVML_ROOT`` is set; without it these tests are
skipped. No test here reads a return.
"""

import os
from pathlib import Path

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from cvml.config import load_config
from cvml.data import equity, panel

CONFIG = load_config()
pytestmark = pytest.mark.skipif(not os.environ.get("CVML_ROOT"), reason="CVML_ROOT is not set")


@pytest.fixture(scope="module")
def bonds(tmp_path_factory: pytest.TempPathFactory) -> pl.DataFrame:
    derived: Path = tmp_path_factory.mktemp("derived")
    return panel.load_panel(derived=derived, commit=os.environ.get("CVML_COMMIT", "test"))


@pytest.fixture(scope="module")
def stock() -> pl.DataFrame:
    return equity.load_stock()


@pytest.fixture(scope="module")
def joined(bonds: pl.DataFrame, stock: pl.DataFrame) -> pl.DataFrame:
    return equity.attach_equity(bonds, stock)


def test_C13_real_rows_carry_the_raw_values_of_the_month_before(joined: pl.DataFrame) -> None:
    """A second route to the same values: look them up in the raw file by ``yyyymm``."""
    sample = joined.filter("stock_row").sample(5000, seed=CONFIG.base_seed)
    before = pl.col("date").dt.month_start().dt.offset_by("-1mo")
    wanted = sample.select(
        pl.col("permno").cast(pl.Int32),
        yyyymm=(before.dt.year() * 100 + before.dt.month().cast(pl.Int32)).cast(pl.Int32),
    )
    raw = (
        pl.scan_parquet(equity.stock_path())
        .select("permno", "yyyymm", *equity.SIGNALS)
        .join(wanted.lazy().unique(), on=["permno", "yyyymm"], how="semi")
        .with_columns(pl.col(equity.SIGNALS).fill_nan(None))
        .collect()
    )
    looked_up = wanted.join(raw, on=["permno", "yyyymm"], how="left", maintain_order="left")
    assert_frame_equal(sample.select(equity.SIGNALS), looked_up.select(equity.SIGNALS))
    # The same month's row would differ, so the check can tell the two apart.
    same_month = sample.select(
        pl.col("permno").cast(pl.Int32),
        yyyymm=(pl.col("date").dt.year() * 100 + pl.col("date").dt.month().cast(pl.Int32)).cast(
            pl.Int32
        ),
    ).join(
        pl.scan_parquet(equity.stock_path()).select("permno", "yyyymm", "RealizedVol").collect(),
        on=["permno", "yyyymm"],
        how="left",
        maintain_order="left",
    )
    differ = (same_month["RealizedVol"] != sample["RealizedVol"]).sum()
    print(f"\n{sample.height} rows equal the raw values of t-1; {differ} differ from those of t")
    assert differ > 0.9 * sample.height


def test_C14_real_join_is_many_to_one(
    bonds: pl.DataFrame, stock: pl.DataFrame, joined: pl.DataFrame
) -> None:
    print(f"\n{bonds.height} rows before, {joined.height} after")
    assert joined.height == bonds.height == 1_950_002
    assert_frame_equal(joined.select(bonds.columns), bonds)
    used = joined.filter("stock_row").head(1)
    month = used["date"].dt.year()[0] * 12 + used["date"].dt.month()[0] - 1
    repeated = stock.filter(permno=int(used["permno"][0]), month=month)
    assert repeated.height == 1
    with pytest.raises(pl.exceptions.ComputeError, match="m:1"):
        equity.attach_equity(bonds, pl.concat([stock, repeated]))


def test_C15_real_coverage(joined: pl.DataFrame) -> None:
    table = equity.coverage(joined)
    linked = joined["permno"].count()
    share = 100 * linked / joined.height
    found = 100 * joined["stock_row"].sum() / linked
    financial = table.filter(universe="ig", financial=True).select(pl.sum("GP", "with_permno"))
    gp = 100 * financial["GP"][0] / financial["with_permno"][0]
    print(f"\npermno on {share:.2f}% of rows; stock row for {found:.2f}% of those")
    print(f"GP for linked IG financials: {gp:.2f}%")
    by_universe = table.group_by("universe", "financial").agg(
        pl.sum("rows", "with_permno", "with_stock_row", *equity.SIGNALS)
    )
    shares = by_universe.sort("universe", "financial").select(
        "universe",
        "financial",
        "rows",
        *(
            (100 * pl.col(name) / pl.col("with_permno")).round(1).alias(name)
            for name in ("with_stock_row", *equity.SIGNALS)
        ),
    )
    with pl.Config(tbl_cols=-1, tbl_rows=-1, tbl_width_chars=250):
        print("coverage in % of linked rows")
        print(shares)
    assert share == pytest.approx(88.8, abs=0.2)
    assert 95 <= found <= 99
    assert 20 <= gp <= 26
    assert table["rows"].sum() == joined.height


def test_C16_real_stock_rows_after_2025_12_are_gone(stock: pl.DataFrame) -> None:
    raw = pl.scan_parquet(equity.stock_path())
    total = raw.select(pl.len()).collect().item()
    late = raw.filter(pl.col("yyyymm") > 202512).select(pl.len()).collect().item()
    last = stock["month"].max()
    print(f"\nraw {total} rows, {late} after 2025-12; loaded {stock.height}, last month {last}")
    assert late == 91_119
    assert stock.height == total - late
    assert last == CONFIG.inputs.stock_last_month.index


def test_the_committed_coverage_table_is_this_one(joined: pl.DataFrame) -> None:
    committed = pl.read_csv(equity.COVERAGE_PATH)
    assert_frame_equal(committed, equity.coverage(joined), check_dtypes=False)
