"""The link to the stock file and the coverage table, on invented tables."""

import logging
from datetime import datetime
from pathlib import Path

import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from polars.testing import assert_frame_equal

from cvml.data import equity
from cvml.data.calendar import month_index
from cvml.synthetic import STOCK_SCHEMA, SyntheticSettings, generate

WORLD = generate(SyntheticSettings(n_issuers=30, n_months=18), seed=8)


def _stock(rows: list[tuple[int, int, float | None]]) -> pl.DataFrame:
    """Stock rows ``(permno, yyyymm, value)``; every signal holds ``value``."""
    return pl.DataFrame(
        {
            "permno": [row[0] for row in rows],
            "yyyymm": [row[1] for row in rows],
            **{name: [row[2] for row in rows] for name in equity.SIGNALS},
        },
        schema=STOCK_SCHEMA,
    )


def _load(table: pl.DataFrame, folder: Path) -> pl.DataFrame:
    path = folder / "stock.parquet"
    table.write_parquet(path)
    return equity.load_stock(path)


def _bonds(rows: list[tuple[str, int, int, float | None]]) -> pl.DataFrame:
    """Bond rows ``(cusip, year, month, permno)``."""
    return pl.DataFrame(
        {
            "cusip": [row[0] for row in rows],
            "date": [datetime(row[1], row[2], 28) for row in rows],
            "permno": [row[3] for row in rows],
        },
        schema={"cusip": pl.String, "date": pl.Datetime("us"), "permno": pl.Float64},
    )


def test_the_sixteen_columns_of_the_plan_and_no_other(tmp_path: Path) -> None:
    assert len(equity.SIGNALS) == len(set(equity.SIGNALS)) == 16
    assert list(STOCK_SCHEMA) == ["permno", "yyyymm", *equity.SIGNALS]
    extra = _stock([(1, 202001, 1.0)]).with_columns(Price=pl.lit(2.0))
    assert _load(extra, tmp_path).columns == ["permno", "month", *equity.SIGNALS]


def test_C13_a_signal_of_month_t_reaches_bonds_at_t_plus_1_only(tmp_path: Path) -> None:
    t = 2010 * 12 + 6
    permno = WORLD.panel.filter(month_index("date") == t)["permno"].drop_nulls()[0]
    extreme = WORLD.stock.with_columns(
        RealizedVol=pl.when((pl.col("permno") == int(permno)) & (pl.col("yyyymm") == 201006))
        .then(1e9)
        .otherwise("RealizedVol")
    )
    joined = equity.attach_equity(WORLD.panel, _load(extreme, tmp_path))
    hit = joined.filter(pl.col("RealizedVol") == 1e9)
    expected = WORLD.panel.filter((pl.col("permno") == permno) & (month_index("date") == t + 1))
    assert expected.height > 0
    assert_frame_equal(hit.select("cusip", "date"), expected.select("cusip", "date"))


def test_C13_january_takes_december_and_never_its_own_month(tmp_path: Path) -> None:
    stock = _load(_stock([(7, 201912, 1.0), (7, 202001, 2.0), (7, 201911, 3.0)]), tmp_path)
    joined = equity.attach_equity(_bonds([("a", 2020, 1, 7.0), ("a", 2019, 12, 7.0)]), stock)
    assert joined["RoE"].to_list() == [1.0, 3.0]


def test_a_missing_month_is_not_replaced_by_an_older_one(tmp_path: Path) -> None:
    stock = _load(_stock([(7, 202001, 1.0)]), tmp_path)
    joined = equity.attach_equity(_bonds([("a", 2020, 3, 7.0)]), stock)
    assert joined["stock_row"].to_list() == [False]
    assert joined.select(pl.col(equity.SIGNALS).null_count()).row(0) == (1,) * 16


def test_nothing_is_filled_and_an_unlinked_bond_keeps_its_row(tmp_path: Path) -> None:
    table = _stock([(7, 202001, None), (8, 202001, float("nan"))])
    stock = _load(table, tmp_path)
    bonds = _bonds([("a", 2020, 2, 7.0), ("b", 2020, 2, 8.0), ("c", 2020, 2, None)])
    joined = equity.attach_equity(bonds, stock)
    assert joined["stock_row"].to_list() == [True, True, False]
    for name in equity.SIGNALS:
        assert joined[name].to_list() == [None, None, None], name


def test_C14_many_bonds_share_a_stock_row(tmp_path: Path) -> None:
    stock = _load(_stock([(7, 202001, 4.0)]), tmp_path)
    joined = equity.attach_equity(_bonds([("b", 2020, 2, 7.0), ("a", 2020, 2, 7.0)]), stock)
    assert joined["cusip"].to_list() == ["b", "a"]
    assert joined["Beta"].to_list() == [4.0, 4.0]


def test_C14_a_repeated_stock_month_raises(tmp_path: Path) -> None:
    repeated = _stock([(7, 202001, 4.0), (7, 202001, 5.0)])
    with pytest.raises(ValueError, match="repeat a stock-month"):
        _load(repeated, tmp_path)
    stock = _load(repeated.head(1), tmp_path)
    with pytest.raises(pl.exceptions.ComputeError, match="m:1"):
        equity.attach_equity(_bonds([("a", 2020, 2, 7.0)]), pl.concat([stock, stock]))


def test_attaching_twice_raises(tmp_path: Path) -> None:
    stock = _load(WORLD.stock, tmp_path)
    once = equity.attach_equity(WORLD.panel, stock)
    with pytest.raises(ValueError, match="already has the columns"):
        equity.attach_equity(once, stock)


def test_C16_rows_after_2025_12_are_dropped_and_logged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    table = _stock([(7, 202512, 1.0), (7, 202601, 2.0), (7, 202711, 3.0)])
    with caplog.at_level(logging.INFO):
        stock = _load(table, tmp_path)
    assert stock["month"].to_list() == [2025 * 12 + 12]
    assert "rows in 3, out 1, dropped {'after_last_month': 2}" in caplog.text


def test_the_join_logs_matched_and_unmatched(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    stock = _load(_stock([(7, 202001, 4.0)]), tmp_path)
    bonds = _bonds([("a", 2020, 2, 7.0), ("b", 2020, 2, 9.0), ("c", 2020, 2, None)])
    with caplog.at_level(logging.INFO):
        equity.attach_equity(bonds, stock)
    assert "attach stock signals: rows in 3, out 3" in caplog.text
    assert "1 rows matched, 2 unmatched (1 of them without permno)" in caplog.text


_PERMNO = st.sampled_from([1, 2, 3])
# A year and a half around a new year.
_MONTH = st.integers(2019 * 12 + 7, 2021 * 12)


def _stamp(month: int) -> int:
    return (month - 1) // 12 * 100 + (month - 1) % 12 + 1


@given(
    bonds=st.lists(st.tuples(st.sampled_from("abcd"), _MONTH, st.none() | _PERMNO), max_size=30),
    stock=st.dictionaries(
        st.tuples(_PERMNO, _MONTH), st.none() | st.floats(-1e6, 1e6), max_size=30
    ),
)
@settings(max_examples=200, deadline=None)
def test_C13_C14_join_agrees_with_a_lookup(
    bonds: list[tuple[str, int, int | None]], stock: dict[tuple[int, int], float | None]
) -> None:
    panel = _bonds(
        [
            (c, _stamp(m) // 100, _stamp(m) % 100, None if p is None else float(p))
            for c, m, p in bonds
        ]
    )
    table = _stock([(permno, _stamp(month), value) for (permno, month), value in stock.items()])
    loaded = table.select(
        "permno",
        (pl.col("yyyymm") // 100 * 12 + pl.col("yyyymm") % 100).cast(pl.Int64).alias("month"),
        *equity.SIGNALS,
    )
    joined = equity.attach_equity(panel, loaded)
    assert_frame_equal(joined.select(panel.columns), panel)
    assert joined["DolVol"].to_list() == [stock.get((p, m - 1)) for _, m, p in bonds]
    assert joined["stock_row"].to_list() == [(p, m - 1) in stock for _, m, p in bonds]
    # Changing everything from month t on leaves the rows up to t as they were.
    cut = 2020 * 12 + 3
    noisy = loaded.with_columns(
        DolVol=pl.when(pl.col("month") >= cut).then(123.0).otherwise("DolVol")
    )
    before = month_index("date") <= cut
    assert_frame_equal(equity.attach_equity(panel, noisy).filter(before), joined.filter(before))


def test_coverage_counts_by_hand(tmp_path: Path) -> None:
    stock = _stock([(1, 201912, 1.0), (2, 201912, 1.0), (1, 202001, 1.0)]).with_columns(
        GP=pl.when(pl.col("permno") == 1).then("GP")
    )
    bonds = _bonds(
        [
            ("a", 2020, 1, 1.0),  # IG, financial, stock row with every signal
            ("b", 2020, 1, 2.0),  # IG, financial, stock row without GP
            ("c", 2020, 1, None),  # IG, financial, not linked
            ("d", 2020, 1, 3.0),  # IG, other industry, linked without a stock row
            ("e", 2020, 2, 1.0),  # HY, other industry
        ]
    ).with_columns(
        hy=pl.Series([False, False, False, False, True]),
        ff17num=pl.Series([16, 16, 16, 5, 5], dtype=pl.Int8),
    )
    table = equity.coverage(equity.attach_equity(bonds, _load(stock, tmp_path)))
    keys = ["universe", "financial", "year", "rows", "with_permno", "with_stock_row"]
    assert table.columns == [*keys, *equity.SIGNALS]
    assert table.select(*keys, "RoE", "GP").rows() == [
        ("ig", False, 2020, 1, 1, 0, 0, 0),
        ("ig", True, 2020, 3, 2, 2, 2, 1),
        ("hy", False, 2020, 1, 1, 1, 1, 1),
    ]


def test_coverage_refuses_a_row_without_a_group(tmp_path: Path) -> None:
    bonds = _bonds([("a", 2020, 1, 1.0)]).with_columns(
        hy=pl.lit(None, dtype=pl.Boolean), ff17num=pl.lit(5)
    )
    joined = equity.attach_equity(bonds, _load(_stock([(1, 201912, 1.0)]), tmp_path))
    with pytest.raises(ValueError, match="no rating flag"):
        equity.coverage(joined)


def test_the_stock_file_is_the_pinned_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CVML_ROOT", str(tmp_path))
    assert equity.stock_path().name == "Predictors.parquet"
    assert equity.stock_path().is_relative_to(tmp_path / "data" / "raw")
