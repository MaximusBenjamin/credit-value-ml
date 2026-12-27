"""C57: bonds that vanish, their filled-in returns and the comparison repeated with them."""

import os
from dataclasses import replace
from datetime import date, datetime
from functools import cache
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from cvml.config import Config, load_config
from cvml.data import calendar, daily, panel
from cvml.evaluate import attrition

CONFIG = load_config()
LAST_OPEN_DAY = date(2018, 12, 31)


@pytest.fixture(autouse=True)
def closed_holdout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    record = tmp_path / "HOLDOUT_OPENED.json"
    monkeypatch.setattr(calendar, "HOLDOUT_RECORD", record)
    return record


def _date(month: int, day: int = 28) -> date:
    """A day of month index ``month``."""
    return date((month - 1) // 12, (month - 1) % 12 + 1, day)


def _row(cusip: str, month: int, **values: object) -> dict[str, object]:
    """One bond-month of a hand-made panel; its price day is the 28th."""
    row: dict[str, object] = {
        "cusip": cusip,
        "date": datetime.combine(_date(month), datetime.min.time()),
        "month": month,
        "hy": False,
        "eligible": True,
        "ret_type": "standard",
        "cs": 0.01,
        "md_dur": 5.0,
        "mcap_e": 100.0,
        "sze": 100.0,
        "fce_val": 500_000,
        "tmat": 7.0,
        "spd_rel": 0.01,
        "ret_vw": 0.0,
        "ret_vw_bgn": 0.0,
        "tret": 0.0,
        "rfret": 0.0,
        "dt_e": _date(month),
    }
    assert not set(values) - set(row)
    return row | values


def _daily_file(folder: Path, *prices: tuple[str, date, float, float]) -> Path:
    """A daily panel from (cusip, day, price, accumulated coupons); no accrued interest."""
    pl.DataFrame(
        [(cusip, day, price, price, coupons) for cusip, day, price, coupons in prices],
        schema={
            "cusip_id": pl.String,
            "trd_exctn_dt": pl.Date,
            "pr": pl.Float64,
            "prfull": pl.Float64,
            "accall": pl.Float64,
        },
        orient="row",
    ).write_parquet(folder / "daily.parquet")
    return folder / "daily.parquet"


# --- the returns filled in, by hand ----------------------------------------------

JAN = 2018 * 12 + 1
# The Treasury return of the bonds that do not vanish, by duration and month after January.
_NEAR = {1: 0.010, 2: 0.020, 3: -0.010}


def _by_hand(folder: Path) -> tuple[pl.DataFrame, Path]:
    """Bonds with their last row in January 2018, among three that stay.

    ``x``, ``y`` and ``z`` have durations 4.6, 5.4 and 6.0: the first two are within
    half a year of 5, the third is not. Their durations at the end of a month differ
    from those at its start, which are the ones to match.
    """
    rows = []
    for name, duration, extra in (("x", 4.6, -0.001), ("y", 5.4, 0.001), ("z", 6.0, 0.5)):
        for ahead in range(13):
            rows.append(
                _row(name, JAN + ahead, md_dur=duration, tret=_NEAR.get(ahead, 0.0) + extra)
            )
    gone = {
        "found": {},
        "found_hy": {"hy": True},
        "returns": {},
        "late": {},
        "never_ig": {},
        "never_hy": {"hy": True},
        "never_near": {"hy": True, "tmat": 1.15},
        "never_no_dur": {"hy": True, "md_dur": None, "eligible": False},
        "no_start": {},
        "no_dur": {"md_dur": None, "eligible": False},
        "dur_3_back": {"md_dur": None, "eligible": False},
        "dur_4_back": {"md_dur": None, "eligible": False},
    }
    rows += [_row(cusip, JAN, **values) for cusip, values in gone.items()]
    # The same two in the months before: their last duration is 3 and 4 months old.
    for cusip, durations in (
        ("dur_3_back", (6.0, 5.0, None, None)),
        ("dur_4_back", (5.0, None, None, None)),
    ):
        rows += [
            _row(cusip, JAN - 4 + step, md_dur=duration, eligible=False)
            for step, duration in enumerate(durations)
        ]
    rows.append(_row("returns", JAN + 3, ret_vw=0.3))  # a row again, three months on
    rows.append(_row("open", JAN + 8))  # six months on lies beyond the open period
    start = [(cusip, _date(JAN), 100.0, 1.0) for cusip in gone if cusip != "no_start"]
    start.append(("open", _date(JAN + 8), 100.0, 1.0))
    path = _daily_file(
        folder,
        *start,
        ("found", _date(JAN + 1, 5), 60.0, 1.0),
        ("found_hy", _date(JAN + 1, 5), 60.0, 1.0),
        ("returns", _date(JAN + 3), 90.0, 4.0),  # a coupon of 3 was paid in between
        ("late", _date(JAN + 8), 90.0, 4.0),
        ("no_start", _date(JAN + 1), 90.0, 1.0),
        ("no_dur", _date(JAN + 1), 90.0, 1.0),
        ("dur_3_back", _date(JAN + 1), 90.0, 1.0),
        ("dur_4_back", _date(JAN + 1), 90.0, 1.0),
        ("x", _date(JAN + 11), 100.0, 0.0),  # the daily panel reaches December 2018
    )
    return pl.DataFrame(rows, infer_schema_length=None), path


def test_C57_filled_returns_by_hand(tmp_path: Path) -> None:
    table, path = _by_hand(tmp_path)
    result = attrition.vanished_returns(table, path)
    january = result.filter(month=JAN)
    outcome = dict(zip(january["cusip"], january["outcome"], strict=True))
    assert outcome == {
        "found": "found",
        "found_hy": "found",
        "returns": "found",
        "late": "late",
        "never_ig": "never",
        "never_hy": "never",
        "never_near": "never",
        "never_no_dur": "never",
        "no_start": "no_return",
        "no_dur": "no_return",
        "dur_3_back": "found",
        "dur_4_back": "no_return",
    }
    excess = dict(zip(january["cusip"], january["excess"], strict=True))
    total = dict(zip(january["cusip"], january["total"], strict=True))
    # The median of x and y is the month's value; z is outside the window.
    one, three = 0.010, 1.010 * 1.020 * 0.990 - 1
    assert total["found"] == pytest.approx((61 - 101) / 100)
    assert excess["found"] == pytest.approx(-0.40 - one)
    # Priced again in time: its own return, also in HY, not the loss assumed for bonds that are not.
    assert excess["found_hy"] == pytest.approx(-0.40 - one)
    assert total["returns"] == pytest.approx((94 - 101) / 100)  # without the coupon: -0.10
    assert excess["returns"] == pytest.approx(-0.07 - three)
    for name, assumed in (("never_ig", 0.0), ("never_hy", -0.30), ("never_near", 0.0)):
        assert excess[name] == assumed
        assert total[name] == pytest.approx(assumed + one)
    assert excess["never_no_dur"] == total["never_no_dur"] == -0.30
    # The newest duration, 5, not the 6 of the month before it.
    assert excess["dur_3_back"] == pytest.approx(-0.10 - one)
    for name in ("late", "no_start", "no_dur", "dur_4_back"):
        assert excess[name] is total[name] is None
    last = result.filter(cusip="open").row(0, named=True)
    assert (last["outcome"], last["excess"], last["total"]) == ("open_end", None, None)
    # The last rows of x, y and z are in the last month before the lock: nothing later is read.
    assert result.filter(pl.col("month") >= JAN + 11).height == 0


def test_C57_counts_of_vanished_bonds_and_of_rows_after_a_default(tmp_path: Path) -> None:
    table, path = _by_hand(tmp_path)
    defaulted = [
        _row("d", JAN, ret_type="default_evnt", eligible=False),
        _row("d", JAN + 1, hy=True, cs=0.20),
        _row("e", JAN, ret_type="trad_in_def", eligible=False),
        _row("e", JAN + 1, hy=True, cs=0.30),
        _row("e", JAN + 2, hy=True, cs=0.50),  # two months after: not counted
        _row("f", JAN, ret_type="trad_in_def", eligible=False),
        _row("f", JAN + 1, hy=True, eligible=False),  # not eligible: not counted
    ]
    table = pl.concat([table, pl.DataFrame(defaulted, schema=table.schema)])
    vanished = attrition.vanished_returns(table, path)
    result = attrition.attrition_counts(table, vanished, CONFIG.periods.development)
    after = result.filter(rows="after_default").to_dicts()
    assert [(row["universe"], row["kind"], row["bond_months"]) for row in after] == [
        ("hy", "default_evnt", 1),
        ("hy", "trad_in_def", 1),
    ]
    assert [row["median_spread"] for row in after] == pytest.approx([0.20, 0.30])
    gone = result.filter(rows="vanished")
    ig = dict(gone.filter(universe="ig").select("kind", "bond_months").iter_rows())
    hy = dict(gone.filter(universe="hy").select("kind", "bond_months").iter_rows())
    # Rows that are not eligible are left out: the four without a duration.
    assert ig == {"found": 2, "late": 1, "never": 2, "no_return": 1, "open_end": 1}
    # "never": never_ig, and "returns" at its row three months on.
    assert hy == {"found": 1, "never": 4}  # found_hy; never_hy, never_near, d and e


# --- the comparison repeated ------------------------------------------------------

FIRST = 2010 * 12 + 1
MONTHS = 30
LAST_SIGNAL_MONTH = FIRST + MONTHS - 1


def _config() -> Config:
    portfolio = replace(CONFIG.portfolio, quantiles=2, min_bonds_per_month=2, neutral_dts_groups=1)
    return replace(CONFIG, portfolio=portfolio)


@cache
def _world(folder: Path) -> tuple[pl.DataFrame, dict[str, pl.DataFrame], Path]:
    """Both universes: four bonds that stay, and two new ones a month that vanish.

    ``a`` earns 2% a month and the others nothing, so M1, long ``a``, beats L1. But
    M1 is also long ``v`` (down by half at its next price, two months on) and ``w``
    (never priced again), and L1 is short them.
    """
    random = np.random.default_rng(1)
    rows, prices = [], [("end", _date(LAST_SIGNAL_MONTH + 12), 100.0, 0.0)]
    signals: dict[str, list[tuple[str, int, float]]] = {"m1": [], "l1": []}
    for universe, high_yield in (("ig", False), ("hy", True)):
        for step in range(MONTHS + 2):  # as far as the last next price
            month = FIRST + step
            for name in "abcd":
                ret = (0.02 if name == "a" else 0.0) + random.normal(0, 0.01)
                rows.append(_row(universe + name, month, hy=high_yield, ret_vw=ret))
        for step in range(MONTHS):
            month = FIRST + step
            v, w = f"{universe}v{step}", f"{universe}w{step}"
            rows += [_row(v, month, hy=high_yield), _row(w, month, hy=high_yield)]
            prices += [
                (v, _date(month), 100.0, 0.0),
                (v, _date(month + 2), 50.0, 0.0),
                (w, _date(month), 100.0, 0.0),
            ]
            for arm, order in (("m1", ("a", v, w, "b", "c", "d")), ("l1", ("a", "b", "c", "d"))):
                for rank, name in enumerate(order):
                    cusip = name if name in (v, w) else universe + name
                    signals[arm].append((cusip, month, float(-rank)))
            signals["l1"] += [(v, month, -10.0), (w, month, -11.0)]
    tables = {
        arm: pl.DataFrame(values, schema=["cusip", "month", "signal"], orient="row")
        for arm, values in signals.items()
    }
    return pl.DataFrame(rows), tables, _daily_file(folder, *prices)


def test_C57_the_comparison_under_each_variant(tmp_path_factory: pytest.TempPathFactory) -> None:
    table, signals, path = _world(tmp_path_factory.mktemp("world"))
    result = attrition.compare_attrition(table, signals, path, _config())
    assert result["variant"].to_list() == [v for v in attrition.VARIANTS for _ in ["ig", "hy"]]
    for universe in ("ig", "hy"):
        rows = result.filter(universe=universe)
        for arm in ("m1", "l1"):
            used = rows[f"returns_{arm}"].to_list()
            # Both arms hold every bond that vanishes, in one leg or the other.
            assert used[1] - used[0] == used[2] - used[1] == MONTHS
        main, next_price, never_back = rows.to_dicts()
        assert main["difference"] > 0 > next_price["difference"]
        assert never_back["difference"] < 0
        assert [row["sign_changed"] for row in rows.to_dicts()] == [False, True, True]
        assert main["n_months"] == MONTHS
        note = attrition.attrition_note(result, universe)
        assert note is not None and "sign" in note
        assert "under next_price" in note and "under never_back" in note
        assert f"{next_price['difference']:+.2f}" in note and f"{main['difference']:+.2f}" in note

    unchanged = result.with_columns(sign_changed=pl.lit(False), significance_changed=pl.lit(False))
    assert attrition.attrition_note(unchanged, "ig") is None


def test_C57_without_a_later_price_only_never_back_differs(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    table, signals, path = _world(tmp_path_factory.mktemp("world"))
    nothing = _daily_file(path.parent, ("end", _date(LAST_SIGNAL_MONTH + 12), 100.0, 0.0))
    result = attrition.compare_attrition(table, signals, nothing, _config())
    main = result.filter(variant="main").drop("variant")
    assert_frame_equal(result.filter(variant="next_price").drop("variant"), main)
    # Never priced again: nothing over Treasuries in IG, which is not the same as no return.
    ig = result.filter(universe="ig")
    assert ig["returns_m1"][2] - ig["returns_m1"][0] == 2 * MONTHS
    hy = result.filter(universe="hy")
    assert hy["difference"][2] < hy["difference"][0]


# --- on the real panel ------------------------------------------------------------

real = pytest.mark.skipif(not os.environ.get("CVML_ROOT"), reason="CVML_ROOT is not set")


@pytest.fixture(scope="module")
def table(tmp_path_factory: pytest.TempPathFactory) -> pl.DataFrame:
    derived = tmp_path_factory.mktemp("derived")
    return panel.load_panel(derived=derived, commit=os.environ.get("CVML_COMMIT", "test"))


@real
def test_C57_real_published_return_from_daily_prices(table: pl.DataFrame, tmp_path: Path) -> None:
    rows = table.select(
        pl.col("cusip").cast(pl.String),
        "month",
        "ret_type",
        "ret_vw",
        dt_e=pl.col("dt_e").dt.date(),
    )
    # A daily panel of the price days of the monthly one, so that the next price is next month's.
    wanted = rows.select("cusip", day="dt_e").filter(pl.col("day") <= LAST_OPEN_DAY).unique()
    pl.scan_parquet(daily.raw_daily_path()).select(
        "cusip_id", "trd_exctn_dt", "pr", "prfull", "accall"
    ).join(
        wanted.lazy(),
        left_on=["cusip_id", pl.col("trd_exctn_dt").dt.date()],
        right_on=["cusip", "day"],
        how="semi",
    ).collect(engine="streaming").write_parquet(tmp_path / "ends.parquet")

    after = rows.select(
        "cusip",
        month=pl.col("month") - 1,
        published=pl.col("ret_vw").cast(pl.Float64),
        next_day="dt_e",
        next_type="ret_type",
    )
    pairs = rows.join(after, on=["cusip", "month"], how="inner", validate="1:1").filter(
        pl.col("ret_type") == "standard",
        pl.col("next_type") == "standard",
        pl.col("next_day") <= LAST_OPEN_DAY,
    )
    result = daily.next_prices(pairs.select("cusip", "month", "dt_e"), 1, tmp_path / "ends.parquet")
    close = ((result["ret"] - pairs["published"]).abs() <= 1e-4).fill_null(False)
    print(f"\n{pairs.height} ordinary bond-months, within 0.0001: {close.mean():.6f}")
    assert pairs.height > 500_000
    assert close.mean() >= 0.999


@real
def test_C57_real_vanished_bonds(table: pl.DataFrame) -> None:
    """Single bonds up to 2018-12: counts and checks of the rules, no portfolio return."""
    result = attrition.vanished_returns(table)
    counts = attrition.attrition_counts(table, result, CONFIG.periods.development)
    with pl.Config(tbl_rows=-1):
        print(f"\n{counts}")
        print(result.group_by("outcome", "eligible").len().sort("outcome", "eligible"))
    assert result["month"].max() < CONFIG.periods.development.last.index
    priced = result.filter(pl.col("outcome").is_in(["found", "never"]))
    assert priced["excess"].null_count() == priced["total"].null_count() == 0
    others = result.filter(~pl.col("outcome").is_in(["found", "never"]))
    assert others["excess"].null_count() == others["total"].null_count() == others.height
    never = result.filter(outcome="never")
    assert set(never["excess"]) == {0.0, -0.30}
    assert never.filter(~pl.col("hy"))["excess"].abs().max() == 0


@real
def test_C57_real_matched_treasury_return_is_close_to_the_bonds_own(table: pl.DataFrame) -> None:
    rows = table.select(
        pl.col("cusip").cast(pl.String), "month", "md_dur", pl.col("tret").cast(pl.Float64)
    )
    after = rows.select("cusip", month=pl.col("month") - 1, own="tret")
    sample = (
        rows.join(after, on=["cusip", "month"], how="inner", validate="1:1")
        .filter(pl.col("month") < CONFIG.periods.development.last.index)
        .drop_nulls(["md_dur", "own"])
        .sample(40_000, seed=1)
    )
    matched = attrition._treasury_returns(
        table,
        sample["month"].to_numpy(),
        sample["month"].to_numpy() + 1,
        sample["md_dur"].cast(pl.Float64).to_numpy(),
    )
    share = np.mean(np.abs(matched - sample["own"].to_numpy()) <= 0.0007)
    print(f"\nmatched within 0.0007 of the bond's own Treasury return: {share:.4f}")
    assert share >= 0.95
