import json
from dataclasses import replace
from datetime import date, datetime
from functools import cache
from pathlib import Path
from random import Random

import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from polars.testing import assert_frame_equal

from cvml.config import Month, load_config
from cvml.data import calendar, daily, panel
from cvml.synthetic import SyntheticSettings, generate

CONFIG = load_config()
LAST_OPEN_DAY = date(2018, 12, 31)
VALUE_COLUMNS = [f"{name}_{end}" for end in "se" for name in ("cs", "mod_dur", "convexity")]


@pytest.fixture(autouse=True)
def closed_holdout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    record = tmp_path / "HOLDOUT_OPENED.json"
    monkeypatch.setattr(calendar, "HOLDOUT_RECORD", record)
    return record


def _complete_record() -> str:
    """A record that opens the holdout, matching the settings as they are."""
    return json.dumps(
        {
            "commit": "test",
            "opened_at": "2026-12-23T00:00:00+00:00",
            "approved_by": "test",
            "settings_hash": calendar.settings_hash(),
        }
    )


@cache
def _world():
    """An artificial world of 2018 and 2019."""
    world = SyntheticSettings(n_issuers=40, n_months=24, first_month=Month(2018, 1))
    return generate(world, seed=9)


@cache
def _built(folder: Path) -> pl.DataFrame:
    _world().panel.write_parquet(folder / "panel.parquet")
    return panel.build_panel(folder / "panel.parquet")


@pytest.fixture(scope="module")
def files(tmp_path_factory: pytest.TempPathFactory) -> tuple[pl.DataFrame, Path]:
    folder = tmp_path_factory.mktemp("world")
    _world().daily.write_parquet(folder / "daily.parquet")
    return _built(folder), folder / "daily.parquet"


def _cost_rows(*rows: tuple[str, float | None, float | None, float, bool]) -> pl.DataFrame:
    """Panel rows of one month from (cusip, spd_rel, fce_val, tmat, hy).

    ``sze``, the market value, runs the other way, so that using it would show.
    """
    return pl.DataFrame(
        rows,
        schema={
            "cusip": pl.String,
            "spd_rel": pl.Float64,
            "fce_val": pl.Int64,
            "tmat": pl.Float64,
            "hy": pl.Boolean,
        },
        orient="row",
    ).with_columns(
        sze=(100_000 - pl.col("fce_val")).cast(pl.Float64),
        date=pl.lit(datetime(2010, 1, 31)),
        month=pl.lit(2010 * 12 + 1),
    )


def test_C17_costs_and_fallback() -> None:
    rows = _cost_rows(
        # Sizes 1-9 make three terciles of three; all but the last row mature within 5 years.
        ("a", 0.004, 100, 2.0, False),
        ("b", None, 200, 2.0, False),
        ("c", 0.008, 300, 2.0, False),
        ("d", -0.5, 400, 2.0, False),
        ("e", 0.010, 500, 2.0, False),
        ("f", 3.0, 600, 2.0, False),
        ("g", 0.0, 700, 2.0, False),
        # No valid spread in its cell (large, long): the maturity bucket across sizes.
        ("h", None, 800, 20.0, False),
        ("i", 0.020, 50, 20.0, False),
        # No face amount (the real panel always has one).
        ("j", None, None, 2.0, False),
        # Nothing at this maturity: the month and universe.
        ("k", None, None, 7.0, False),
        # Another universe is not mixed in.
        ("z", 0.5, 100, 2.0, True),
        ("y", -1.0, 200, 30.0, True),
    )
    # A bond that did not trade has no market value: it still gets its full group.
    rows = rows.with_columns(sze=pl.when(pl.col("cusip") != "b").then("sze"))
    result = daily.half_spreads(rows)
    half = dict(zip(result["cusip"], result["half_spread"], strict=True))
    rule = dict(zip(result["cusip"], result["cost_rule"], strict=True))
    assert half["a"] == 0.002 and rule["a"] == "own"
    assert half["f"] == 1.5 and rule["f"] == "own"  # huge: still half, nothing capped
    assert half["g"] == 0.0 and rule["g"] == "own"
    # IG terciles by size: {i, a, b}, {c, d, e}, {f, g, h}.
    assert rule["b"] == "cell" and half["b"] == 0.002  # a alone; i is of another maturity
    assert rule["d"] == "cell" and half["d"] == pytest.approx(0.009 / 2)  # median of c, e
    assert rule["h"] == "month_universe_maturity" and half["h"] == 0.010
    assert rule["j"] == "month_universe_maturity"
    assert half["j"] == pytest.approx(0.008 / 2)  # median of a, c, e, f, g
    assert rule["k"] == "month_universe"
    assert half["k"] == pytest.approx(0.009 / 2)  # median of a, c, e, f, g, i
    assert rule["y"] == "month_universe" and half["y"] == 0.25
    assert result["cusip"].to_list() == rows["cusip"].to_list()


def test_C17_a_month_without_any_spread_raises() -> None:
    with pytest.raises(ValueError, match="without any valid spread"):
        daily.half_spreads(_cost_rows(("a", None, 100, 2.0, False)))


_spread = st.one_of(st.none(), st.floats(-2, 2, allow_nan=False))
_row = st.tuples(
    _spread,
    st.one_of(st.none(), st.integers(1, 10_000)),
    st.floats(1, 100),
    st.booleans(),
)


@settings(deadline=None, max_examples=100)
@given(st.lists(_row, max_size=30), st.randoms(use_true_random=False))
def test_C17_never_negative_or_missing_and_order_free(rows, random) -> None:
    # One valid spread per universe, so that every row can be priced.
    rows = [*rows, (0.01, 100, 2.0, False), (0.01, 100, 2.0, True)]
    table = _cost_rows(*((f"c{i:03d}", *row) for i, row in enumerate(rows)))
    result = daily.half_spreads(table)
    assert result["half_spread"].null_count() == 0
    assert (result["half_spread"] >= 0).all()
    own = (table["spd_rel"] >= 0).fill_null(False)
    assert (result["cost_rule"] == "own").to_list() == own.to_list()
    assert (
        result.filter(own)["half_spread"].to_list() == (table.filter(own)["spd_rel"] / 2).to_list()
    )
    order = list(range(table.height))
    random.shuffle(order)
    assert_frame_equal(daily.half_spreads(table[order]).sort("cusip"), result)


def test_C19_spreads_join_both_ends_and_missing_stays_missing(files, closed_holdout) -> None:
    table, path = files
    closed_holdout.write_text(_complete_record())
    result = daily.period_spreads(table, path)
    assert_frame_equal(result.select("cusip", "date"), table.select("cusip", "date"))
    # The artificial panel's own spread is the daily spread on dt_e. The panel was built with
    # the holdout closed, so it holds spreads of development months only.
    development = table["month"] <= load_config().periods.development.last.index
    ours = result.filter(development)["cs_e"].cast(pl.Float32).to_list()
    assert ours == pytest.approx(table.filter(development)["cs"].to_list())
    assert result.select(VALUE_COLUMNS).null_count().sum_horizontal().item() == 0

    later = result.filter(pl.col("dt_e") > date(2019, 6, 1)).row(0, named=True)
    gone = (pl.col("cusip_id") == later["cusip"]) & (
        pl.col("trd_exctn_dt").dt.date() == later["dt_e"]
    )
    holed = path.parent / "holed.parquet"
    _world().daily.filter(~gone).write_parquet(holed)
    again = daily.period_spreads(table, holed)
    missing = again.filter((pl.col("cusip") == later["cusip"]) & (pl.col("dt_e") == later["dt_e"]))
    assert missing.select("cs_e", "mod_dur_e", "convexity_e").row(0) == (None, None, None)
    assert again["cs_e"].null_count() == 1
    counts = daily.spread_coverage(table, holed)
    assert counts["bond_months"].sum() == table.height
    assert counts["found_end"].sum() == table.height - 1
    assert counts["found_both"].sum() < counts["found_start"].sum()


def test_a_repeated_bond_day_raises(files, tmp_path: Path) -> None:
    table, path = files
    days = pl.read_parquet(path)
    pl.concat([days, days]).write_parquet(tmp_path / "twice.parquet")
    with pytest.raises(ValueError, match="repeat a bond-day"):
        daily.period_spreads(table, tmp_path / "twice.parquet")


@settings(deadline=None, max_examples=15)
@given(st.integers(0, 2**32))
def test_the_join_does_not_depend_on_row_order(tmp_path_factory, seed: int) -> None:
    random = Random(seed)
    folder = tmp_path_factory.mktemp("order")
    table = _built(folder).head(300)
    days = _world().daily
    order = list(range(table.height))
    random.shuffle(order)
    rows = list(range(days.height))
    random.shuffle(rows)
    days.write_parquet(folder / "daily.parquet")
    days[rows].write_parquet(folder / "shuffled.parquet")
    expected = daily.period_spreads(table, folder / "daily.parquet")
    got = daily.period_spreads(table[order], folder / "shuffled.parquet")
    assert_frame_equal(got, expected[order])


def test_C20_no_value_of_a_locked_day_leaves(files) -> None:
    table, path = files
    result = daily.period_spreads(table, path)
    assert result.filter(pl.col("dt_e") > LAST_OPEN_DAY).height > 100
    for end in "se":
        locked = result.filter(pl.col(f"dt_{end}") > LAST_OPEN_DAY)
        open_ = result.filter(pl.col(f"dt_{end}") <= LAST_OPEN_DAY)
        for name in (f"cs_{end}", f"mod_dur_{end}", f"convexity_{end}"):
            assert locked[name].null_count() == locked.height > 0, name
            assert open_[name].null_count() == 0, name
    check = daily.convexity_check(table, path, bonds=10_000)
    assert check.height > 0 and check["day"].max() <= LAST_OPEN_DAY


@pytest.mark.parametrize("name", ["period_spreads", "convexity_check"])
def test_C20_settings_cannot_unlock_the_daily_values(files, name: str) -> None:
    table, path = files
    later = replace(CONFIG.periods.development, last=Month(2019, 12))
    moved = replace(CONFIG, periods=replace(CONFIG.periods, development=later))
    with pytest.raises(calendar.HoldoutRecordError, match="cannot end in"):
        getattr(daily, name)(table, path, config=moved)


def _days(*rows: tuple[str, date, float, float, float]) -> pl.DataFrame:
    """Daily panel rows from (cusip, day, pr, prfull, accall)."""
    return pl.DataFrame(
        rows,
        schema={
            "cusip_id": pl.String,
            "trd_exctn_dt": pl.Date,
            "pr": pl.Float32,
            "prfull": pl.Float32,
            "accall": pl.Float32,
        },
        orient="row",
    )


def _asked(*rows: tuple[str, int, int, date]) -> pl.DataFrame:
    """(cusip, year, month, dt_e) as the rows next_prices takes."""
    return pl.DataFrame(
        [(cusip, year * 12 + month, day) for cusip, year, month, day in rows],
        schema={"cusip": pl.String, "month": pl.Int64, "dt_e": pl.Date},
        orient="row",
    )


def test_C57_the_next_price_and_its_return(tmp_path: Path) -> None:
    end = date(2018, 1, 30)
    days = _days(
        # Back after three months: the clean price fell and a coupon of 3 was paid.
        ("coupon", end, 100.0, 101.0, 1.0),
        ("coupon", date(2018, 4, 2), 90.0, 90.5, 3.5),
        ("coupon", date(2018, 5, 2), 50.0, 50.0, 3.5),  # only the first later price counts
        ("sixth", end, 100.0, 100.0, 0.0),
        ("sixth", date(2018, 7, 31), 80.0, 80.0, 0.0),
        ("late", end, 100.0, 100.0, 0.0),
        ("late", date(2018, 9, 3), 100.0, 100.0, 0.0),  # the eighth month
        ("never", end, 100.0, 100.0, 0.0),
        ("never", date(2018, 1, 29), 70.0, 70.0, 0.0),  # before dt_e
        ("no_start", date(2018, 2, 15), 100.0, 100.0, 0.0),
        ("end", date(2018, 12, 31), 100.0, 100.0, 0.0),  # the daily panel reaches December 2018
        # Six months after July 2018 are not over at the end of 2018 ...
        ("open", date(2018, 7, 30), 100.0, 100.0, 0.0),
        ("open", date(2019, 1, 2), 60.0, 60.0, 0.0),  # ... and this price is locked
        ("over", date(2018, 6, 29), 100.0, 100.0, 0.0),  # after June they are
        ("over", date(2019, 1, 2), 60.0, 60.0, 0.0),
    )
    days.write_parquet(tmp_path / "days.parquet")
    rows = _asked(
        *((name, 2018, 1, end) for name in ("coupon", "sixth", "late", "never", "no_start")),
        ("open", 2018, 7, date(2018, 7, 30)),
        ("over", 2018, 6, date(2018, 6, 29)),
    )
    result = daily.next_prices(rows, 6, tmp_path / "days.parquet")
    assert_frame_equal(result.select("cusip", "month"), rows.select("cusip", "month"))
    outcome = dict(zip(result["cusip"], result["outcome"], strict=True))
    assert outcome == {
        "coupon": "found",
        "sixth": "found",
        "late": "late",
        "never": "never",
        "no_start": "found",
        "open": "open_end",
        "over": "never",
    }
    ret = dict(zip(result["cusip"], result["ret"], strict=True))
    assert ret["coupon"] == pytest.approx((93.5 - 101.0) / 101.0)  # without it: -10.5 / 101
    assert ret["sixth"] == pytest.approx(-0.2)
    assert [name for name, value in ret.items() if value is not None] == ["coupon", "sixth"]
    assert result.filter(cusip="open")["price_day"].item() is None


_LAST_DAY = date(2019, 12, 31)
_day = st.dates(date(2018, 1, 1), _LAST_DAY)


@settings(deadline=None, max_examples=100)
@given(
    days=st.sets(st.tuples(st.sampled_from("abc"), _day), max_size=25),
    rows=st.lists(
        st.tuples(st.sampled_from("abcd"), _day),
        min_size=1,
        max_size=10,
        unique_by=lambda row: (row[0], row[1].year, row[1].month),
    ),
    months=st.integers(1, 8),
    opened=st.booleans(),
)
def test_C57_next_price_against_a_plain_search(
    tmp_path_factory, days, rows, months: int, opened: bool
) -> None:
    folder = tmp_path_factory.mktemp("search")
    record = folder / "record.json"
    if opened:
        record.write_text(_complete_record())
    # Some row of the daily panel fixes how far it reaches.
    days = sorted(days | {("z", date(2018, 1, 1)), ("z", _LAST_DAY)})
    _days(*((cusip, day, 100.0, 100.0, float(day.month)) for cusip, day in days)).write_parquet(
        folder / "days.parquet"
    )
    readable = [(cusip, day) for cusip, day in days if opened or day <= LAST_OPEN_DAY]
    last = max(day.year * 12 + day.month for _, day in readable)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(calendar, "HOLDOUT_RECORD", record)
        asked = _asked(*((cusip, day.year, day.month, day) for cusip, day in rows))
        result = daily.next_prices(asked, months, folder / "days.parquet")
    for (cusip, start), got in zip(rows, result.to_dicts(), strict=True):
        month = start.year * 12 + start.month
        later = [day for other, day in readable if other == cusip and day > start]
        if later:
            first = min(later)
            expected = "found" if first.year * 12 + first.month - month <= months else "late"
        else:
            first = None
            expected = "never" if month + months <= last else "open_end"
        assert (got["outcome"], got["price_day"]) == (expected, first)
        if expected == "found" and (cusip, start) in readable:
            assert got["ret"] == pytest.approx((first.month - start.month) / 100.0)
        else:
            assert got["ret"] is None


def test_C20_no_price_of_a_locked_day_leaves(files, tmp_path: Path) -> None:
    table, path = files
    # The artificial daily panel has no coupon column; its bonds pay none.
    pl.read_parquet(path).with_columns(accall=pl.lit(0.0)).write_parquet(
        tmp_path / "coupon.parquet"
    )
    path = tmp_path / "coupon.parquet"
    days = table.select("cusip", "month", "dt_e").with_columns(pl.col("cusip").cast(pl.String))
    result = daily.next_prices(days, 6, path)
    assert result["price_day"].max() <= LAST_OPEN_DAY
    after = result.filter(days["dt_e"].cast(pl.Date) >= LAST_OPEN_DAY)
    assert after.height > 100
    assert after["price_day"].null_count() == after["ret"].null_count() == after.height
    later = replace(CONFIG.periods.development, last=Month(2019, 12))
    moved = replace(CONFIG, periods=replace(CONFIG.periods, development=later))
    with pytest.raises(calendar.HoldoutRecordError, match="cannot end in"):
        daily.next_prices(days, 6, path, moved)


def test_C20_every_public_function_is_covered() -> None:
    """A new public function must be looked at here before it can pass."""
    by_bond = {"period_spreads", "convexity_check", "next_prices"}  # tested above
    no_daily_value = {"half_spreads", "estimate_convexity", "raw_daily_path"}
    aggregates = {"spread_coverage", "dealer_spread_by_year", "cost_summary", "main"}
    constants = {"COST_RULES", "MATURITY_EDGES_YEARS", "SIZE_GROUPS"}
    assert set(daily.__all__) == by_bond | no_daily_value | aggregates | constants


def test_C20_run_script_writes_only_aggregates(
    files, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    table, path = files
    monkeypatch.setattr(daily, "load_panel", lambda: table)
    monkeypatch.setattr(daily, "raw_daily_path", lambda: path)
    # The invented file is not the pinned one; test_manifest covers the check.
    monkeypatch.setattr(daily, "check_pinned", lambda _: "")
    monkeypatch.setenv("CVML_OUT", str(tmp_path))
    daily.main()
    written = pl.read_csv(tmp_path / "results" / "cost_summary.csv")
    assert written["year"].to_list() == [2018, 2019]
    assert "cusip" not in written.columns
    out = capsys.readouterr().out
    assert not any(cusip in out for cusip in table["cusip"].unique())
    assert "peak memory" in out


def test_C18_dealer_spread_needs_both_sides(tmp_path: Path) -> None:
    days = pl.DataFrame(
        {
            "trd_exctn_dt": [datetime(2002, 1, 2)] * 3 + [datetime(2025, 1, 2)] * 2,
            "prc_bid": [99.0, 98.0, None, 99.9, float("nan")],
            "prc_ask": [101.0, 102.0, 100.0, 100.1, 100.0],
        }
    )
    days.write_parquet(tmp_path / "days.parquet")
    result = daily.dealer_spread_by_year(tmp_path / "days.parquet")
    assert result["year"].to_list() == [2002, 2025]
    assert result["bond_days"].to_list() == [2, 1]
    assert result["dealer_spread_bp"].to_list() == pytest.approx([300.0, 20.0])


@pytest.mark.parametrize("payments", [1, 2, 4, 12])
def test_C52_estimate_against_the_closed_form_of_a_zero(payments: int) -> None:
    years, y = 4.0, 0.06
    price = 100 * (1 + y / payments) ** (-payments * years)
    modified = years / (1 + y / payments)
    duration, convexity = daily.estimate_convexity(price, y, years, modified, years)
    assert duration == pytest.approx(modified, rel=1e-6)
    # A zero is a bond whose solved coupon is nothing, at any payment frequency.
    exact = years * (years + 1 / payments) / (1 + y / payments) ** 2
    assert convexity == pytest.approx(exact, rel=1e-5)


def test_C52_estimate_agrees_on_the_artificial_panel(files) -> None:
    table, path = files
    days = pl.read_parquet(path)
    modified = days["mod_dur"].cast(pl.Float64)
    days.with_columns(mac_dur=modified * (1 + days["ytm"] / 2)).write_parquet(
        path.parent / "mac.parquet"
    )
    check = daily.convexity_check(table, path.parent / "mac.parquet", bonds=1000)
    assert check.height > 20
    assert (table.filter(pl.col("cusip").is_in(check["cusip"].implode()))["call"] == 0).all()
    ratio = check["estimated_convexity"] / check["convexity"]
    assert ((ratio - 1).abs() < 0.05).all()
