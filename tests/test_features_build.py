"""The input registry, what it refuses and both model forms, on invented tables."""

import copy
import math
import statistics
from collections.abc import Sequence
from datetime import datetime
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from polars.testing import assert_frame_equal

from cvml.config import load_config
from cvml.data import calendar, equity, panel
from cvml.features import build, registry
from cvml.synthetic import SyntheticSettings, generate

CONFIG = load_config()
NAMES = [entry.name for entry in registry.REGISTRY]
FLAGS = [f"{name}_missing" for name in NAMES]


@pytest.fixture(autouse=True)
def closed_holdout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(calendar, "HOLDOUT_RECORD", tmp_path / "HOLDOUT_OPENED.json")


# The artificial data has no gaps in these, and a fill would then change nothing.
HOLED_BOND = ("dvol", "rvol")
HOLED_STOCK = ("RealizedVol", "Beta")


@cache
def _world() -> tuple[pl.DataFrame, pl.DataFrame]:
    """The raw artificial panel and stock file, with random holes in four inputs."""
    world = generate(SyntheticSettings(n_issuers=40, n_months=30, gap_rate=0.1), seed=11)
    rng = np.random.default_rng(CONFIG.base_seed)

    def holed(table: pl.DataFrame, names: Sequence[str]) -> pl.DataFrame:
        return table.with_columns(
            pl.when(pl.lit(pl.Series(rng.random(table.height) >= 0.25))).then(name).alias(name)
            for name in names
        )

    return holed(world.panel, HOLED_BOND), holed(world.stock, HOLED_STOCK)


def _load(raw_panel: pl.DataFrame, raw_stock: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Both tables as the study reads them from the files."""
    with TemporaryDirectory() as folder:
        raw_panel.write_parquet(Path(folder) / "panel.parquet")
        raw_stock.write_parquet(Path(folder) / "stock.parquet")
        return (
            panel.build_panel(Path(folder) / "panel.parquet"),
            equity.load_stock(Path(folder) / "stock.parquet"),
        )


def _build(raw_panel: pl.DataFrame, raw_stock: pl.DataFrame) -> pl.DataFrame:
    return build.build_features(*_load(raw_panel, raw_stock))


def _month(t: int) -> datetime:
    """A date in month ``t``, counted from January 2010 as 1."""
    return datetime(2010 + (t - 1) // 12, (t - 1) % 12 + 1, 28)


def _panel(rows: Sequence[dict[str, Any]]) -> pl.DataFrame:
    """A hand-made panel. Each row gives ``cusip``, ``t`` and what differs from the default."""
    default: dict[str, Any] = {
        "hy": False,
        "eligible": True,
        "permno": None,
        "tmat": 8.0,
        "age": 2.0,
        "fce_val": 500_000,
        "call": 0,
        "144a": 0,
        "spc_rat": 1.0,
        "mdc_rat": 1.0,
        "ff17num": 3,
        "dvol": 0.01,
        "rvol": 0.02,
        "ret_vw": 0.01,
        "tret": 0.0,
    }
    full = [default | row for row in rows]
    columns: dict[str, pl.DataType | type[pl.DataType]] = {
        name: pl.Float64 for name in default | {"tret": 0.0}
    }
    columns |= {"hy": pl.Boolean, "eligible": pl.Boolean, "fce_val": pl.Int64}
    columns |= {"call": pl.Int8, "144a": pl.Int8, "ff17num": pl.Int8}
    return pl.DataFrame(
        {name: [row[name] for row in full] for name in columns}, schema=columns
    ).with_columns(
        cusip=pl.Series([row["cusip"] for row in full], dtype=pl.String),
        date=pl.Series([_month(row["t"]) for row in full]),
        month=pl.Series([2010 * 12 + row["t"] for row in full], dtype=pl.Int64),
    )


def _no_stock(rows: Sequence[tuple[int, int, float | None]] = ()) -> pl.DataFrame:
    """Stock rows ``(permno, t, value)`` as :func:`equity.load_stock` returns them."""
    schema = {"permno": pl.Int32, "month": pl.Int64} | {n: pl.Float64 for n in equity.SIGNALS}
    return pl.DataFrame(
        {
            "permno": [r[0] for r in rows],
            "month": [2010 * 12 + r[1] for r in rows],
            **{name: [r[2] for r in rows] for name in equity.SIGNALS},
        },
        schema=schema,
    )


# The registry.


def test_the_registry_is_section_4_3_and_nothing_else() -> None:
    bond = ["log_tmat", "log_age", "log_fce_val", "call", "144a"]
    bond += ["spc_rat", "mdc_rat", "ff17num"]
    risk = ["dvol", "rvol", "vol12"]
    assert bond + risk + list(equity.EQUITY_SIGNALS) + list(equity.ACCOUNT_SIGNALS) == NAMES
    for entry in registry.REGISTRY:
        assert (entry.table == "stock") == (entry.name in equity.SIGNALS), entry.name
        assert entry.lag == (1 if entry.name in (*equity.SIGNALS, "vol12") else 0), entry.name
    sources = {name for e in registry.REGISTRY if e.table == "panel" for name in e.source}
    assert len(NAMES) == 27
    assert sources == {
        "tmat",
        "age",
        "fce_val",
        "call",
        "144a",
        "spc_rat",
        "mdc_rat",
        "ff17num",
        "dvol",
        "rvol",
        "ret_vw",
        "tret",
    }
    assert [e.name for e in registry.REGISTRY if e.categorical] == ["ff17num"]


BANNED_NAMES = [
    "ytm",
    "bbtm",
    "cs",
    "cs_mu12_1",
    "CS_SPRD",
    "dcs6",
    "val_ipr",
    "val_hz_dts",
    "log_dts",
    "lib",
    "libd",
    "str_mmn",
    "price",
    "prc_bid",
    "prfull",
    "pr",
    "sze",
    "mcap_e",
    "spd_abs",
    "spd_rel",
    "md_dur",
    "log_md_dur",
    "mac_dur",
    "mod_dur",
    "md_dur_raw",
    "convx",
    "convexity",
    "credit_spread",
    "Spread",
    "yield",
    "ytm_yield",
    "oas",
    "oas_bp",
    "log_cs",
    "next_ret_vw",
    "next_ret_type",
    "ret_type",
    "status",
]


@pytest.mark.parametrize("name", BANNED_NAMES)
def test_C23_a_banned_name_cannot_be_registered(name: str) -> None:
    registry.Input("harmless", "panel", ("tmat",))  # so that only the name below can be refused
    with pytest.raises(registry.BannedInput):
        registry.Input(name, "panel", ("tmat",))
    with pytest.raises(registry.BannedInput):
        registry.Input("harmless", "panel", (name,))
    with pytest.raises(registry.BannedInput):
        registry.Input("harmless", "panel", ("tret", name), "vol12", lag=1)


@pytest.mark.parametrize("name", ["ret_vw", "RET_VW", "ret_vw_bgn", "tret", "rfret"])
def test_C23_a_return_of_month_t_cannot_be_registered(name: str) -> None:
    with pytest.raises(registry.BannedInput, match="only through vol12"):
        registry.Input("harmless", "panel", (name,))
    with pytest.raises(registry.BannedInput, match="only through vol12"):
        registry.Input("harmless", "panel", (name,), lag=1)
    with pytest.raises(registry.BannedInput, match="only through vol12"):
        registry.Input("harmless", "panel", (name,), "vol12")


def test_C23_vol12_without_a_lag_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(registry.BannedInput, match="only through vol12"):
        registry.Input("vol12", "panel", ("ret_vw", "tret"), "vol12", lag=0)
    registry.Input("vol12", "panel", ("ret_vw", "tret"), "vol12", lag=1)
    # Building checks the same rule, for an entry that was changed after it was made.
    entry = copy.copy(next(e for e in registry.REGISTRY if e.name == "vol12"))
    object.__setattr__(entry, "lag", 0)
    others = tuple(e for e in registry.REGISTRY if e.name != "vol12")
    monkeypatch.setattr(build, "REGISTRY", (*others, entry))
    with pytest.raises(registry.BannedInput, match="only through vol12"):
        build.build_features(_panel([{"cusip": "a", "t": 1}]), _no_stock())


# Columns of the raw panel that hold a spread, yield, price, duration or published value.
REPRICED = ("cs", "ytm", "md_dur", "convx", "bbtm", "sze", "mcap_s", "mcap_e")
REPRICED += ("val_hz", "val_hz_dts", "val_ipr", "val_ipr_dts")


def test_C23_repricing_changes_nothing() -> None:
    raw_panel, raw_stock = _world()
    rng = np.random.default_rng(CONFIG.base_seed)
    repriced = raw_panel.with_columns(
        pl.Series(name, rng.uniform(0.01, 90.0, raw_panel.height)).cast(raw_panel.schema[name])
        for name in REPRICED
    )
    for name in REPRICED:
        assert not repriced[name].equals(raw_panel[name]), name
    before, after = _build(raw_panel, raw_stock), _build(repriced, raw_stock)
    assert_frame_equal(before, after, check_exact=True)
    assert_frame_equal(build.tree_inputs(before), build.tree_inputs(after), check_exact=True)
    assert_frame_equal(build.linear_inputs(before), build.linear_inputs(after), check_exact=True)


@pytest.mark.parametrize("field", ["name", "source"])
def test_C23_building_fails_on_a_banned_name(monkeypatch: pytest.MonkeyPatch, field: str) -> None:
    entry = copy.copy(registry.REGISTRY[0])
    object.__setattr__(entry, field, "ytm" if field == "name" else ("ytm",))
    monkeypatch.setattr(build, "REGISTRY", (*registry.REGISTRY, entry))
    with pytest.raises(registry.BannedInput, match="ytm"):
        build.build_features(_panel([{"cusip": "a", "t": 1}]), _no_stock())


def test_a_name_registered_twice_raises() -> None:
    with pytest.raises(ValueError, match="twice: log_tmat"):
        registry.check_inputs((*registry.REGISTRY, registry.REGISTRY[0]))


# The table.


def test_one_row_per_panel_row_in_the_panel_order() -> None:
    bonds, stock = _load(*_world())
    table = build.build_features(bonds, stock)
    assert table.columns == [*build.KEYS, *NAMES]
    assert_frame_equal(table.select(build.KEYS), bonds.select(build.KEYS))
    for form, columns in (
        (build.tree_inputs(table), NAMES),
        (build.linear_inputs(table), NAMES + FLAGS),
    ):
        assert form.columns == columns
        assert form.height == bonds.height


def test_logs_and_the_maturity_cap() -> None:
    table = build.build_features(
        _panel([{"cusip": "a", "t": 1, "tmat": 100.0}, {"cusip": "b", "t": 1, "tmat": 40.0}]),
        _no_stock(),
    )
    assert table["log_tmat"].to_list() == [math.log(40.0)] * 2
    assert table["log_age"].to_list() == [math.log(2.0)] * 2
    assert table["log_fce_val"].to_list() == [math.log(500_000)] * 2


@pytest.mark.parametrize("column", ["tmat", "age", "fce_val"])
def test_a_logarithm_of_zero_raises(column: str) -> None:
    with pytest.raises(ValueError, match=column):
        build.build_features(_panel([{"cusip": "a", "t": 1, column: 0}]), _no_stock())


def test_a_repeated_bond_month_raises() -> None:
    with pytest.raises(ValueError, match="repeat a bond-month"):
        build.build_features(_panel([{"cusip": "a", "t": 1}] * 2), _no_stock())


def test_stock_signals_are_those_of_the_month_before() -> None:
    bonds = _panel([{"cusip": "a", "t": t, "permno": 7.0} for t in (2, 3)])
    table = build.build_features(bonds, _no_stock([(7, 1, 1.5), (7, 2, 2.5), (7, 3, 3.5)]))
    assert table["Beta"].to_list() == [1.5, 2.5]


# Nothing from the future, and no return that was not yet known.


def _scrambled(t: int, rng: np.random.Generator) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The world with everything after month ``t`` replaced by noise.

    Bond rows up to ``t`` may use stock rows up to ``t - 1``, so those of ``t``
    and later are noise too.
    """
    raw_panel, raw_stock = _world()
    n = raw_panel.height
    later = calendar.month_index("date") > t

    def noise(name: str, values: np.ndarray) -> pl.Expr:
        dtype = raw_panel.schema[name]
        return (
            pl.when(later).then(pl.lit(pl.Series(values)).cast(dtype)).otherwise(name).alias(name)
        )

    positive = ("md_dur", "tmat", "age", "dvol", "rvol", "cs")
    scrambled = raw_panel.with_columns(
        *(noise(name, rng.uniform(0.01, 90.0, n)) for name in positive),
        *(noise(name, rng.normal(0.0, 0.5, n)) for name in ("ret_vw", "tret")),
        *(noise(name, rng.integers(0, 2, n)) for name in ("call", "144a")),
        *(noise(name, rng.choice([1.0, 11.0], n)) for name in ("spc_rat", "mdc_rat")),
        noise("ff17num", rng.integers(1, 18, n)),
        noise("fce_val", rng.integers(1, 10**6, n)),
        noise("permno", rng.permutation(raw_panel["permno"].to_numpy())),
    )
    stamp = pl.col("yyyymm") // 100 * 12 + pl.col("yyyymm") % 100
    stock = raw_stock.with_columns(
        pl.when(stamp >= t)
        .then(pl.lit(pl.Series(rng.normal(0.0, 3.0, raw_stock.height))))
        .otherwise(name)
        .alias(name)
        for name in equity.SIGNALS
    )
    return scrambled, stock


def _cut(t: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The world without the rows after month ``t``, and without the stock rows from ``t`` on."""
    raw_panel, raw_stock = _world()
    stamp = pl.col("yyyymm") // 100 * 12 + pl.col("yyyymm") % 100
    return raw_panel.filter(calendar.month_index("date") <= t), raw_stock.filter(stamp < t)


FORMS = {"table": lambda f: f, "tree": build.tree_inputs, "linear": build.linear_inputs}


def test_C21_the_future_does_not_change_any_input() -> None:
    rng = np.random.default_rng(CONFIG.base_seed)
    before = _build(*_world())
    for name in (*HOLED_BOND, *HOLED_STOCK):
        assert 0.1 < before[name].null_count() / before.height < 0.6, name
    months = sorted(before["month"].unique())
    for t in rng.choice(months[8:-4], size=5, replace=False).tolist():
        past = pl.col("month") <= t
        noisy = _build(*_scrambled(t, rng))
        for after in (noisy, _build(*_cut(t))):
            for name, form in FORMS.items():
                old = form(before).filter(before["month"] <= t)
                new = form(after).filter(after["month"] <= t)
                assert old.height > 0, name
                assert_frame_equal(old, new, check_exact=True)
        # The noise reached every input, so the check above could have failed.
        assert_frame_equal(before.filter(past).select(build.KEYS), noisy.filter(past)[build.KEYS])
        for name in NAMES:
            assert not before.filter(~past)[name].equals(noisy.filter(~past)[name]), name


def test_C22_vol12_ignores_the_return_of_its_own_and_later_months() -> None:
    raw_panel, raw_stock = _world()
    table = _build(raw_panel, raw_stock)
    rows = table.filter(pl.col("vol12").is_not_null()).with_columns(
        next_month=pl.col("month").shift(-1).over("cusip")
    )
    row = rows.filter(pl.col("next_month") == pl.col("month") + 1).row(0, named=True)
    cusip, t = row["cusip"], row["month"]

    def vol12(changed: int, month: int) -> float:
        hit = (pl.col("cusip").cast(pl.String) == cusip) & (calendar.month_index("date") == changed)
        assert raw_panel.filter(hit).height == 1
        edited = raw_panel.with_columns(
            ret_vw=pl.when(hit).then(5.0).otherwise("ret_vw").cast(raw_panel.schema["ret_vw"])
        )
        return _build(edited, raw_stock).filter(cusip=cusip, month=month)["vol12"].item()

    assert vol12(t, t) == row["vol12"]
    assert vol12(t + 1, t) == row["vol12"]
    # One month later the changed return is in the window.
    assert vol12(t, t + 1) > 1.0


# Calendar months.


def _vol12(rows: Sequence[dict[str, Any]]) -> list[float | None]:
    return build.build_features(_panel(rows), _no_stock())["vol12"].to_list()


def test_C24_five_values_are_missing_and_six_give_the_hand_number() -> None:
    rows = [{"cusip": "a", "t": t, "ret_vw": t / 100 + 0.5, "tret": 0.5} for t in range(1, 8)]
    result = _vol12(rows)
    assert result[:6] == [None] * 6  # rows 1 to 6 see 0 to 5 values
    # 0.01 to 0.06: squared deviations add up to 0.00175, divided by 5.
    assert result[6] == pytest.approx(math.sqrt(0.00035), rel=1e-12)


def test_C24_the_window_is_calendar_months_t_minus_12_to_t_minus_1() -> None:
    values = {1: 0.9, 2: 0.01, 4: 0.02, 6: 0.03, 8: 0.04, 10: 0.05, 13: 0.06, 14: 0.7}
    rows = [{"cusip": "a", "t": t, "ret_vw": v} for t, v in values.items()]
    result = dict(zip(values, _vol12(rows), strict=True))
    assert result[10] is None  # five values: months 1, 2, 4, 6, 8
    assert result[13] == pytest.approx(statistics.stdev([0.9, 0.01, 0.02, 0.03, 0.04, 0.05]))
    # Month 1 is thirteen months back: out, although it is only six rows back.
    assert result[14] == pytest.approx(statistics.stdev([0.01, 0.02, 0.03, 0.04, 0.05, 0.06]))


def test_C24_rows_of_a_gap_are_not_borrowed_from_further_back_or_another_bond() -> None:
    rows = [{"cusip": "a", "t": t} for t in (*range(1, 9), 19)]
    rows += [{"cusip": "b", "t": t} for t in (19, 20)]
    result = _vol12(rows)
    assert result[-3:] == [None, None, None]


def test_C24_a_month_without_a_return_or_a_treasury_return_is_no_value() -> None:
    rows = [{"cusip": "a", "t": t, "ret_vw": t / 100} for t in range(1, 9)]
    rows[0]["ret_vw"] = None
    rows[1]["tret"] = None
    assert _vol12(rows)[-1] is None  # months 3 to 7: five values
    rows[1]["tret"] = 0.0
    assert _vol12(rows)[-1] == pytest.approx(statistics.stdev([v / 100 for v in range(2, 8)]))


# The tree form and the linear form.


def test_C25_missing_inputs_keep_the_row() -> None:
    bonds = _panel(
        [
            {"cusip": "a", "t": 2, "permno": 7.0},
            {"cusip": "b", "t": 2, "permno": None, "dvol": None, "ff17num": None},
        ]
    )
    stock = _no_stock([(7, 1, 1.5)]).with_columns(DolVol=pl.lit(float("-inf")))
    table = build.build_features(bonds, stock)
    tree, linear = build.tree_inputs(table), build.linear_inputs(table)
    assert table.height == tree.height == linear.height == 2
    for name in (*equity.SIGNALS, "dvol", "ff17num", "vol12"):
        assert tree[name][1] is None, name
        assert (linear[name][1], linear[f"{name}_missing"][1]) == (0.0, 1.0), name
    # An infinite value is a missing value.
    assert tree["DolVol"].to_list() == [None, None]
    assert linear["DolVol_missing"].to_list() == [1.0, 1.0]
    assert (linear["Beta"][0], linear["Beta_missing"][0]) == (0.0, 0.0)
    assert tree["Beta"][0] == 1.5


def test_C25_a_hole_is_not_filled_from_the_month_before_or_after() -> None:
    values = (0.01, None, 0.03)
    rows = [{"cusip": "a", "t": t, "dvol": v} for t, v in enumerate(values, start=1)]
    table = build.build_features(_panel(rows), _no_stock())
    assert build.tree_inputs(table)["dvol"].to_list() == list(values)
    linear = build.linear_inputs(table)
    assert linear["dvol"].to_list() == [0.0, 0.0, 0.0]
    assert linear["dvol_missing"].to_list() == [0.0, 1.0, 0.0]


def test_linear_ranks_by_hand() -> None:
    rows: list[dict[str, Any]] = [
        {"cusip": "a", "t": 1, "rvol": 1.0, "call": 0},
        {"cusip": "b", "t": 1, "rvol": 3.0, "call": 1},
        {"cusip": "c", "t": 1, "rvol": 3.0, "call": 1},
        {"cusip": "d", "t": 1, "rvol": 10.0, "call": 1},
        {"cusip": "e", "t": 1, "rvol": None},
        {"cusip": "f", "t": 1, "rvol": 99.0, "hy": True},  # alone in its universe
        {"cusip": "g", "t": 1, "rvol": 5.0, "eligible": False},  # not in any universe
        {"cusip": "a", "t": 2, "rvol": 500.0},  # another month
        {"cusip": "b", "t": 2, "rvol": 400.0},
    ]
    linear = build.linear_inputs(build.build_features(_panel(rows), _no_stock()))
    assert linear["rvol"].to_list() == [-0.5, 0.0, 0.0, 0.5, 0.0, 0.0, None, 0.5, -0.5]
    assert linear["rvol_missing"].to_list() == [0, 0, 0, 0, 1, 0, None, 0, 0]
    assert linear.row(6) == (None,) * len(linear.columns)
    # A flag is ranked like any number: ties share their average rank.
    # Bonds a to e: two zeros share rank 1.5 and three ones rank 4, out of 1 to 5.
    assert linear["call"].to_list()[:5] == [-0.375, 0.25, 0.25, 0.25, -0.375]
    # A code is not ranked.
    assert linear["ff17num"].to_list() == [3, 3, 3, 3, 3, 3, None, 3, 3]


def test_eligible_rows_need_a_universe() -> None:
    table = build.build_features(_panel([{"cusip": "a", "t": 1, "hy": None}]), _no_stock())
    with pytest.raises(ValueError, match="without a universe"):
        build.linear_inputs(table)


# Properties: order does not matter, and both calculations agree with a plain one.


_VALUE = st.none() | st.floats(-1.0, 1.0).map(lambda v: round(v, 3))


@st.composite
def _rows(draw: st.DrawFn) -> list[dict[str, Any]]:
    keys = draw(
        st.lists(
            st.tuples(st.sampled_from("abc"), st.integers(1, 30)),
            min_size=1,
            max_size=60,
            unique=True,
        )
    )
    return [
        {
            "cusip": cusip,
            "t": t,
            "ret_vw": draw(_VALUE),
            "tret": draw(_VALUE),
            "rvol": draw(_VALUE),
            "dvol": draw(st.sampled_from([None, 0.0, 1.0, 2.0])),
            "hy": draw(st.booleans()),
            "eligible": draw(st.booleans()),
        }
        for cusip, t in keys
    ]


@given(rows=_rows(), data=st.data())
@settings(max_examples=60, deadline=None)
def test_C24_agrees_with_a_plain_calculation_in_any_row_order(
    rows: list[dict[str, Any]], data: st.DataObject
) -> None:
    table = build.build_features(_panel(rows), _no_stock())
    excess = {
        (r["cusip"], r["t"]): r["ret_vw"] - r["tret"]
        for r in rows
        if r["ret_vw"] is not None and r["tret"] is not None
    }
    for row, got in zip(rows, table["vol12"], strict=True):
        window = [
            excess[row["cusip"], m]
            for m in range(row["t"] - 12, row["t"])
            if (row["cusip"], m) in excess
        ]
        if len(window) < 6:
            assert got is None
        else:
            assert got == pytest.approx(statistics.stdev(window), abs=1e-7)

    linear = build.linear_inputs(table)
    for name in ("rvol", "dvol"):
        for row, got in zip(rows, linear[name], strict=True):
            if not row["eligible"]:
                assert got is None
                continue
            group = [
                r[name]
                for r in rows
                if r["eligible"] and (r["t"], r["hy"]) == (row["t"], row["hy"])
                if r[name] is not None
            ]
            if row[name] is None or len(group) == 1:
                assert got == 0.0
            else:
                rank = sum(v < row[name] for v in group) + (group.count(row[name]) + 1) / 2
                assert got == pytest.approx((rank - 1) / (len(group) - 1) - 0.5, abs=1e-12)

    order = data.draw(st.permutations(range(len(rows))))
    again = build.build_features(_panel([rows[i] for i in order]), _no_stock())
    assert_frame_equal(again, table[list(order)])
    assert_frame_equal(build.linear_inputs(again), linear[list(order)])
