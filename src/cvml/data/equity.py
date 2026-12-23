"""Equity and account signals of each bond's issuer, as known one month earlier.

A bond row of month ``t`` gets the stock row of its ``permno`` in month ``t-1``,
never of month ``t``: the bond's return can start before the month ends, so a
signal dated the end of ``t`` may not have been known yet (plan section 4.1).

The join is many-to-one and keeps every bond row in its order. A bond without
``permno``, or without a stock row, keeps missing values; nothing is filled in
and nothing is matched by name.

Run as a box job to write the coverage table::

    python -m cvml.data.equity
"""

import logging
from pathlib import Path

import polars as pl

from cvml.config import Config, load_config
from cvml.data.calendar import account, month_index
from cvml.data.manifest import check_pinned, default_dir, load_manifest
from cvml.data.panel import load_panel

__all__ = [
    "ACCOUNT_SIGNALS",
    "EQUITY_SIGNALS",
    "FINANCIAL_FF17",
    "SIGNALS",
    "attach_equity",
    "coverage",
    "load_stock",
    "stock_path",
]

# The columns of plan section 4.3 that come from the stock file.
EQUITY_SIGNALS = (
    "RealizedVol",
    "IdioVol3F",
    "Beta",
    "High52",
    "MaxRet",
    "Mom12m",
    "DolVol",
)
ACCOUNT_SIGNALS = (
    "BMdec",
    "BookLeverage",
    "RoE",
    "AssetGrowth",
    "GP",
    "NOA",
    "ShareIss1Y",
    "NetDebtFinance",
    "Accruals",
)
SIGNALS = EQUITY_SIGNALS + ACCOUNT_SIGNALS

# Fama-French 17 industry of financial firms.
FINANCIAL_FF17 = 16

COVERAGE_PATH = Path(__file__).resolve().parents[3] / "results" / "equity_coverage.csv"

_log = logging.getLogger(__name__)


def stock_path() -> Path:
    """The stock-signal file in the raw data folder."""
    return default_dir() / load_manifest()["Predictors.parquet"].path


def load_stock(path: Path | None = None, config: Config | None = None) -> pl.DataFrame:
    """``permno``, ``month`` (the month index) and :data:`SIGNALS`, one row per stock-month.

    Rows after ``inputs.stock_last_month`` are dropped: the file runs further
    because yearly accounts are carried forward. Raises on a repeated stock-month.
    """
    config = config or load_config()
    if path is None:
        path = stock_path()
        check_pinned(path)
    rows = pl.scan_parquet(path)
    raw_rows = rows.select(pl.len()).collect().item()
    month = (pl.col("yyyymm") // 100 * 12 + pl.col("yyyymm") % 100).cast(pl.Int64)
    last = config.inputs.stock_last_month.index
    table = (
        rows.select("permno", month.alias("month"), *SIGNALS)
        .filter(pl.col("month") <= last)
        .with_columns(pl.col(SIGNALS).fill_nan(None))
        .collect()
    )
    late = rows.filter(month > last).select(pl.len()).collect().item()
    account("read stock signals", raw_rows, table.height, {"after_last_month": late})
    repeated = table.height - table.select("permno", "month").n_unique()
    if repeated:
        raise ValueError(f"{path}: {repeated} rows repeat a stock-month")
    return table


def attach_equity(panel: pl.DataFrame, stock: pl.DataFrame) -> pl.DataFrame:
    """``panel`` with each row's stock signals of the month before.

    ``panel`` needs ``date`` and ``permno``; ``stock`` is a table of
    :func:`load_stock`. Adds :data:`SIGNALS` and ``stock_row``, true where a stock
    row was found (its signals can still be missing). Rows and their order stay.
    Raises if ``stock`` repeats a stock-month.
    """
    taken = [name for name in (*SIGNALS, "stock_row") if name in panel.columns]
    if taken:
        raise ValueError(f"the panel already has the columns {', '.join(taken)}")
    later = stock.select(
        pl.col("permno").cast(pl.Float64),
        pl.col("month").alias("signal_month"),
        *SIGNALS,
        pl.lit(True).alias("stock_row"),
    )
    joined = (
        panel.with_columns(pl.col("permno").cast(pl.Float64), signal_month=month_index("date") - 1)
        .join(
            later,
            on=["permno", "signal_month"],
            how="left",
            validate="m:1",
            maintain_order="left",
        )
        .with_columns(pl.col("stock_row").fill_null(False))
        .drop("signal_month")
    )
    account("attach stock signals", panel.height, joined.height)
    found = int(joined["stock_row"].sum())
    unlinked = joined["permno"].null_count()
    _log.info(
        "stock signals: %d rows matched, %d unmatched (%d of them without permno)",
        found,
        joined.height - found,
        unlinked,
    )
    return joined


def coverage(table: pl.DataFrame) -> pl.DataFrame:
    """How many bond-months carry each signal, by universe, financial or not, and year.

    ``table`` is a panel after :func:`attach_equity`, with ``hy`` and ``ff17num``.
    Counts every row, eligible or not: ``rows``, ``with_permno``,
    ``with_stock_row`` and, under each signal's name, the rows that have a value.
    Divide by ``with_permno`` for the coverage among linked bonds.
    """
    keys = ["universe", "financial", "year"]
    result = (
        table.with_columns(
            universe=pl.when(pl.col("hy"))
            .then(pl.lit("hy"))
            .when(~pl.col("hy"))
            .then(pl.lit("ig")),
            financial=pl.col("ff17num") == FINANCIAL_FF17,
            year=pl.col("date").dt.year(),
        )
        .group_by(keys)
        .agg(
            pl.len().alias("rows"),
            pl.col("permno").count().alias("with_permno"),
            pl.col("stock_row").sum().alias("with_stock_row"),
            pl.col(SIGNALS).count(),
        )
        .sort(keys, descending=[True, False, False])
    )
    unknown = result.filter(pl.any_horizontal(pl.col(keys).is_null()))
    if unknown.height:
        raise ValueError("some rows have no rating flag, industry or date")
    account("coverage table", table.height, int(result["rows"].sum()))
    return result


def main() -> None:
    """Attach the signals to the real panel and write the coverage table."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    table = coverage(attach_equity(load_panel(), load_stock()))
    COVERAGE_PATH.parent.mkdir(parents=True, exist_ok=True)
    table.write_csv(COVERAGE_PATH)
    _log.info("wrote %d rows to %s", table.height, COVERAGE_PATH)


if __name__ == "__main__":
    main()
