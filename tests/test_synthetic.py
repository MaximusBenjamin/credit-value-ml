import dataclasses
import os
import subprocess
import sys
import time
from functools import cache
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from polars.testing import assert_frame_equal

from cvml.config import Month
from cvml.synthetic import (
    DAILY_SCHEMA,
    PANEL_SCHEMA,
    STOCK_SCHEMA,
    SyntheticData,
    SyntheticSettings,
    _price_duration_convexity,
    generate,
)

TABLES = ("panel", "daily", "stock", "truth")


@cache
def _data(seed: int = 7, **changes: Any) -> SyntheticData:
    return generate(SyntheticSettings(**changes), seed=seed)


def _month(column: str) -> pl.Expr:
    return pl.col(column).dt.year() * 12 + pl.col(column).dt.month()


def _rows(data: SyntheticData) -> pl.DataFrame:
    """Panel and truth side by side, with a month index."""
    truth = data.truth.drop("cusip", "date")
    return data.panel.hstack(truth).with_columns(pl.col("cusip").cast(pl.String), m=_month("date"))


def _with_next(data: SyntheticData) -> pl.DataFrame:
    """Standard rows with the spread and return of exactly one month later."""
    rows = _rows(data)
    later = rows.select(
        "cusip",
        m=pl.col("m") - 1,
        next_cs=pl.col("cs").cast(pl.Float64),
        next_excess=(pl.col("ret_vw") - pl.col("tret")).cast(pl.Float64),
        next_carry="carry",
    )
    standard = rows.filter(pl.col("ret_type") == "standard")
    return standard.join(later, on=["cusip", "m"], validate="1:1")


def _slope(frame: pl.DataFrame, y: pl.Expr, x: pl.Expr) -> float:
    """Slope of y on x with a separate intercept for each month."""
    both = frame.select("m", y=y, x=x).with_columns(
        pl.col("y") - pl.col("y").mean().over("m"), pl.col("x") - pl.col("x").mean().over("m")
    )
    xs, ys = both["x"].to_numpy(), both["y"].to_numpy()
    return float(xs @ ys / (xs @ xs))


def _dts_mispricing() -> pl.Expr:
    duration = pl.col("md_dur").cast(pl.Float64)
    return duration * pl.col("cs").cast(pl.Float64) * pl.col("mispricing")


# --- same seed, same columns ---------------------------------------------------------------


def test_same_seed_gives_identical_output() -> None:
    first = generate(SyntheticSettings(), seed=11)
    second = generate(SyntheticSettings(), seed=11)
    for name in TABLES:
        assert_frame_equal(getattr(first, name), getattr(second, name), check_exact=True)


def test_another_seed_gives_other_numbers() -> None:
    assert not _data(seed=1).panel.equals(_data(seed=2).panel)


def test_default_seed_is_the_study_seed() -> None:
    assert generate().panel.equals(generate(seed=20261223).panel)


def test_output_does_not_depend_on_the_process() -> None:
    code = (
        "import hashlib\n"
        "from cvml.synthetic import SyntheticSettings, generate\n"
        "d = generate(SyntheticSettings(n_issuers=20, n_months=14), seed=3)\n"
        "text = ''.join(t.write_csv() for t in (d.panel, d.daily, d.stock, d.truth))\n"
        "print(hashlib.sha256(text.encode()).hexdigest())\n"
    )

    def digest(hashseed: str) -> str:
        env = {**os.environ, "PYTHONHASHSEED": hashseed}
        done = subprocess.run(
            [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
        )
        return done.stdout

    assert digest("1") == digest("2")


def test_tables_have_the_columns_and_types_of_the_public_files() -> None:
    data = _data()
    assert dict(data.panel.schema) == PANEL_SCHEMA
    assert dict(data.daily.schema) == DAILY_SCHEMA
    assert dict(data.stock.schema) == STOCK_SCHEMA
    assert list(data.panel.columns) == list(PANEL_SCHEMA)
    assert (len(PANEL_SCHEMA), len(DAILY_SCHEMA), len(STOCK_SCHEMA)) == (145, 32, 18)
    # The three files do not agree on the types of their keys.
    assert data.panel.schema["permno"] == pl.Float64
    assert data.daily.schema["permno"] == data.stock.schema["permno"] == pl.Int32
    assert data.panel.schema["date"] == pl.Datetime("us")
    assert data.daily.schema["trd_exctn_dt"] == pl.Datetime("ns")


def test_truth_is_kept_apart_from_the_inputs() -> None:
    data = _data()
    answers = set(data.truth.columns) - {"cusip", "date"}
    for table in (data.panel, data.daily, data.stock):
        assert not answers & set(table.columns)
    assert_frame_equal(data.truth.select("cusip", "date"), data.panel.select("cusip", "date"))


# --- size and timing ------------------------------------------------------------------------


def test_C03_no_duplicate_keys() -> None:
    data = _data()
    assert data.panel.select("cusip", "date").is_duplicated().sum() == 0
    assert data.daily.select("cusip_id", "trd_exctn_dt").is_duplicated().sum() == 0
    assert data.stock.select("permno", "yyyymm").is_duplicated().sum() == 0


def test_months_and_price_days() -> None:
    rows = _rows(_data())
    assert rows["date"].min() == rows["date"].dt.month_end().min()
    assert (rows["date"] == rows["date"].dt.month_end()).all()
    assert rows["m"].max() - rows["m"].min() == 59  # type: ignore[operator]
    assert (rows["sig_dt"] < rows["dt_e"]).all()
    assert (rows["dt_s"] < rows["dt_e"]).all()
    assert (rows["hprd"] > 0).all()
    assert (_month_of(rows, "dt_e") == rows["m"]).all()
    assert (_month_of(rows, "dt_s") == rows["m"] - 1).all()
    assert (_month_of(rows, "dt_s_bgn") == rows["m"]).all()
    later = rows.select("cusip", m=pl.col("m") - 1, next_start="dt_s")
    both = rows.join(later, on=["cusip", "m"], validate="1:1")
    assert (both["dt_e"] == both["next_start"]).all()


def _month_of(frame: pl.DataFrame, column: str) -> pl.Series:
    return frame.select(_month(column))[column]


def test_first_month_and_size_are_settings() -> None:
    data = _data(n_issuers=12, n_months=8, first_month=Month(2018, 11))
    months = data.panel["date"].unique().sort()
    assert len(months) == 8
    assert (months[0].year, months[0].month) == (2018, 11)
    assert data.truth["issuer_id"].n_unique() == 12


# --- planted mispricing --------------------------------------------------------------------


@pytest.mark.parametrize("half_life", [0.0, 1.0, 3.0, 6.0])
def test_planted_mispricing_predicts_returns_with_the_set_strength(half_life: float) -> None:
    correction = 1.0 - SyntheticSettings(mispricing_half_life=half_life).persistence
    assert correction == pytest.approx(1.0 if half_life == 0 else 1.0 - 0.5 ** (1.0 / half_life))
    both = _with_next(_data(mispricing_half_life=half_life))

    # The share of a mispricing that leaves the spread within a month ...
    change = (pl.col("next_cs") / pl.col("cs").cast(pl.Float64)).log()
    assert _slope(both, change, pl.col("mispricing")) == pytest.approx(-correction, abs=0.03)
    # ... and the return it earns: duration x spread x share x mispricing.
    spread_return = pl.col("next_excess") - pl.col("next_carry")
    assert _slope(both, spread_return, _dts_mispricing()) == pytest.approx(correction, rel=0.12)
    expected = pl.col("expected_mispricing_return")
    assert _slope(both, spread_return, expected) == pytest.approx(1.0, rel=0.12)


def test_mispricing_size_is_a_setting() -> None:
    for size in (0.05, 0.30):
        assert _data(mispricing_sd=size).truth["mispricing"].std() == pytest.approx(size, rel=0.05)


def test_with_no_mispricing_the_residual_predicts_nothing() -> None:
    data = _data(mispricing_sd=0.0)
    assert (data.truth["mispricing"] == 0).all()
    assert (data.truth["expected_mispricing_return"] == 0).all()
    both = _with_next(data)
    change = (pl.col("next_cs") / pl.col("cs").cast(pl.Float64)).log()
    assert abs(_slope(both, change, pl.col("noise"))) < 0.01


def test_log_spread_is_fair_value_plus_noise_plus_mispricing() -> None:
    rows = _rows(_data())
    parts = rows["fair_log_spread"] + rows["noise"] + rows["mispricing"]
    np.testing.assert_allclose(np.log(rows["cs"].to_numpy()), parts.to_numpy(), atol=1e-6)


# --- fair value ----------------------------------------------------------------------------


def _fair_value_misfit(data: SyntheticData, stock_lag: int) -> float:
    """What a fit linear in the inputs, month by month, leaves of the true fair value."""
    stock = data.stock.with_columns(
        m=(pl.col("yyyymm") // 100) * 12 + pl.col("yyyymm") % 100 + stock_lag
    ).select(pl.col("permno").cast(pl.Float64), "m", "RealizedVol", "BookLeverage", "RoE")
    rows = _rows(data).join(stock, on=["permno", "m"], validate="m:1")
    design = np.column_stack(
        [
            rows["m"].to_dummies().to_numpy(),
            (rows["spc_rat"] == 11).to_numpy(),
            np.log(rows["tmat"].to_numpy().astype(np.float64)),
            rows.select("call", "RealizedVol", "BookLeverage", "RoE").to_numpy(),
        ]
    ).astype(np.float64)
    truth = rows["fair_log_spread"].to_numpy()
    fitted = design @ np.linalg.lstsq(design, truth, rcond=None)[0]
    return float(np.std(truth - fitted))


def test_linear_fair_value_is_linear_in_the_inputs_of_the_month_before() -> None:
    data = _data(missing_accounts_rate=0.0)
    assert _fair_value_misfit(data, stock_lag=1) < 1e-6
    assert _fair_value_misfit(data, stock_lag=0) > 1e-3


def test_interactions_are_what_a_linear_fit_cannot_reach() -> None:
    data = _data(missing_accounts_rate=0.0, fair_value="interactions", interaction_sd=0.35)
    assert _fair_value_misfit(data, stock_lag=1) == pytest.approx(0.35, rel=0.15)


# --- returns -------------------------------------------------------------------------------


def test_returns_split_into_carry_spread_change_and_the_rest() -> None:
    data = _data()
    daily = data.daily.select(
        cusip="cusip_id",
        day=pl.col("trd_exctn_dt").cast(pl.Datetime("us")),
        spread="credit_spread",
        duration=pl.col("mod_dur").cast(pl.Float64),
        convexity=pl.col("convexity").cast(pl.Float64),
    )
    start = daily.rename({"day": "dt_s", "spread": "s0"})
    end = daily.select("cusip", dt_e="day", s1="spread")
    rows = (
        _rows(data)
        .join(start, on=["cusip", "dt_s"], how="left", validate="1:1", maintain_order="left")
        .join(end, on=["cusip", "dt_e"], how="left", validate="1:1", maintain_order="left")
    )
    assert rows.height == data.panel.height
    assert rows["s0"].null_count() == rows["s1"].null_count() == 0

    days = (rows["dt_e"] - rows["dt_s"]).dt.total_days()
    change = rows["s1"] - rows["s0"]
    carry = rows["s0"] * days / 365
    spread_change = -rows["duration"] * change + 0.5 * rows["convexity"] * change**2
    excess = rows["ret_vw"].cast(pl.Float64) - rows["tret"].cast(pl.Float64)
    np.testing.assert_allclose(rows["carry"].to_numpy(), carry.to_numpy(), atol=1e-12)
    np.testing.assert_allclose(
        rows["spread_change"].to_numpy(), spread_change.to_numpy(), atol=1e-12
    )
    total = rows["carry"] + rows["spread_change"] + rows["unexplained"]
    np.testing.assert_allclose(total.to_numpy(), excess.to_numpy(), atol=1e-12)


def test_unexplained_is_only_the_return_noise() -> None:
    quiet = _rows(_data(return_noise_sd=0.0)).filter(pl.col("ret_type") != "default_evnt")
    assert quiet["unexplained"].abs().max() < 1e-6  # type: ignore[operator]
    loud = _rows(_data(return_noise_sd=0.01)).filter(pl.col("ret_type") != "default_evnt")
    assert loud["unexplained"].std() == pytest.approx(0.01, rel=0.05)


def test_month_begin_return_skips_some_carry() -> None:
    rows = _rows(_data(return_noise_sd=0.0))
    assert (rows["ret_vw_bgn"] < rows["ret_vw"]).all()
    assert (rows["ret_vw"] - rows["ret_vw_bgn"]).max() < 0.02  # type: ignore[operator]


# --- prices and costs ----------------------------------------------------------------------


def test_price_formula_against_summed_cash_flows() -> None:
    coupon, yields, years = 0.06, 0.05, 7.0
    periods = np.arange(1, 15)
    flows = np.full(14, coupon / 2)
    flows[-1] += 1
    value = flows * (1 + yields / 2) ** -periods
    price = value.sum()
    duration = (periods / 2 * value).sum() / price / (1 + yields / 2)
    convexity = (periods * (periods + 1) / 4 * value).sum() / price / (1 + yields / 2) ** 2

    def one(x: float) -> npt.NDArray[np.float64]:
        return np.array([x])

    got = _price_duration_convexity(one(coupon), one(yields), one(years))
    assert got[0][0] == pytest.approx(price, rel=1e-12)
    assert got[1][0] == pytest.approx(duration, rel=1e-6)
    assert got[2][0] == pytest.approx(convexity, rel=1e-5)


def test_daily_prices_agree_with_yield_duration_and_convexity() -> None:
    data = _data()
    coupons = data.truth.select(cusip_id=pl.col("cusip").cast(pl.String), c="coupon_rate").unique()
    daily = data.daily.join(coupons, on="cusip_id", validate="m:1", maintain_order="left")

    def column(name: str) -> npt.NDArray[np.float64]:
        return daily[name].to_numpy().astype(np.float64)

    price, duration, convexity = _price_duration_convexity(
        column("c"), column("ytm"), column("bond_maturity")
    )
    np.testing.assert_allclose(column("pr"), 100 * price, rtol=1e-5)
    np.testing.assert_allclose(column("mod_dur"), duration, rtol=1e-5)
    np.testing.assert_allclose(column("convexity"), convexity, rtol=1e-5)
    assert np.median(column("convexity") / column("mod_dur") ** 2) == pytest.approx(1.2, abs=0.15)


@pytest.mark.parametrize("bid_ask", [0.002, 0.02])
def test_bid_ask_spread_is_a_setting(bid_ask: float) -> None:
    data = _data(bid_ask=bid_ask, bid_ask_missing_rate=0.2)
    assert data.panel["spd_rel"].median() == pytest.approx(bid_ask, rel=0.1)
    assert data.panel["spd_rel"].null_count() / data.panel.height == pytest.approx(0.2, abs=0.02)
    assert (data.panel["spd_rel"].drop_nulls() > 0).all()
    quoted = data.daily.drop_nulls("prc_bid")
    relative = (quoted["prc_ask"] - quoted["prc_bid"]) / (
        (quoted["prc_ask"] + quoted["prc_bid"]) / 2
    )
    assert relative.median() == pytest.approx(bid_ask, rel=0.1)


# --- defaults, gaps, exits, missing data ---------------------------------------------------


def test_defaults_follow_a_standard_row_and_lose_money() -> None:
    rows = _rows(_data(default_rate_hy=0.15, default_rate_ig=0.02, gap_rate=0.0, exit_rate=0.0))
    events = rows.filter(pl.col("ret_type") == "default_evnt")
    assert events.height > 20
    assert (events["ret_vw"] < -0.2).all()
    before = events.select("cusip", m=pl.col("m") - 1).join(rows, on=["cusip", "m"])
    assert before.height == events.height
    assert (before["ret_type"] == "standard").all()
    after = rows.join(events.select("cusip", defaulted="m"), on="cusip")
    assert (after.filter(pl.col("m") > pl.col("defaulted"))["ret_type"] == "trad_in_def").all()
    assert (after["m"] - after["defaulted"]).max() <= 3  # type: ignore[operator]


def test_no_defaults_when_the_rates_are_zero() -> None:
    data = _data(default_rate_hy=0.0, default_rate_ig=0.0)
    assert data.panel["ret_type"].cast(pl.String).unique().to_list() == ["standard"]


def _holes(data: SyntheticData) -> tuple[float, int]:
    """Share of rows followed by a gap, and bonds gone before the last month."""
    rows = _rows(data)
    last = rows["m"].max()
    ordered = rows.sort("cusip", "m").with_columns(step=pl.col("m").shift(-1).over("cusip") - "m")
    followed = ordered.filter(pl.col("step").is_not_null())
    gone = ordered.group_by("cusip").agg(pl.col("m").max()).filter(pl.col("m") < last)
    return followed.filter(pl.col("step") > 1).height / followed.height, gone.height


def test_gaps_and_exits_are_settings() -> None:
    calm = {"default_rate_hy": 0.0, "default_rate_ig": 0.0}
    # Without gaps or exits a bond can still leave: it is within a year of maturity.
    share, matured = _holes(_data(gap_rate=0.0, exit_rate=0.0, **calm))
    assert share == 0
    share, _ = _holes(_data(gap_rate=0.1, exit_rate=0.0, **calm))
    assert share == pytest.approx(0.1, abs=0.015)
    share, leavers = _holes(_data(gap_rate=0.0, exit_rate=0.05, **calm))
    assert share == 0
    assert leavers > 2 * matured


def test_a_bond_cannot_exit_before_it_is_issued() -> None:
    calm = {"default_rate_hy": 0.0, "default_rate_ig": 0.0, "gap_rate": 0.0}
    every = set(_data(exit_rate=0.0, **calm).panel["cusip"].cast(pl.String))
    some = set(_data(exit_rate=0.05, **calm).panel["cusip"].cast(pl.String))
    # An exit in a bond's first month removes it altogether: the exit rate, no more.
    assert len(every - some) / len(every) == pytest.approx(0.05, abs=0.03)


def test_missing_accounts_is_a_setting_and_spares_equity_data() -> None:
    accounts = ["BookLeverage", "RoE", "GP", "BMdec"]
    stock = _data(missing_accounts_rate=0.3).stock
    for name in accounts:
        assert stock[name].null_count() / stock.height == pytest.approx(0.3, abs=0.04)
    assert stock["RealizedVol"].null_count() == 0
    full = _data(missing_accounts_rate=0.0).stock
    assert sum(full.null_count().row(0)) == 0


def test_issuers_can_lack_permno_or_have_two_cusips() -> None:
    data = _data(unlinked_rate=0.2, missing_permno_rate=0.1, two_cusip_rate=0.25)
    rows = _rows(data)
    by_issuer = rows.group_by("issuer_id").agg(
        cusips=pl.col("issuer_cusip").n_unique(),
        permnos=pl.col("permno").drop_nulls().n_unique(),
        missing=pl.col("permno").is_null().mean(),
    )
    assert (by_issuer["permnos"] <= 1).all()
    assert (by_issuer["missing"] == 1).mean() == pytest.approx(0.2, abs=0.07)
    partly = by_issuer.filter((pl.col("missing") > 0) & (pl.col("missing") < 1))
    assert partly.height > 0
    assert (by_issuer["cusips"] == 2).mean() == pytest.approx(0.25, abs=0.08)
    shared = rows.group_by("issuer_cusip").agg(pl.col("issuer_id").n_unique())
    assert (shared["issuer_id"] == 1).all()
    assert set(rows["permno"].drop_nulls().cast(pl.Int32)) <= set(data.stock["permno"])


def test_a_setting_does_not_reshuffle_the_rest() -> None:
    base, other = _data(), _data(mispricing_sd=0.3)
    assert_frame_equal(base.stock, other.stock)
    assert_frame_equal(base.truth.select("cusip", "date"), other.truth.select("cusip", "date"))


@pytest.mark.parametrize(
    "changes",
    [
        {"n_issuers": 0},
        {"n_months": 0},
        {"fair_value": "quadratic"},
        {"gap_rate": 1.5},
        {"mispricing_sd": -0.1},
        {"bid_ask": float("nan")},
    ],
)
def test_bad_settings_are_refused(changes: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        SyntheticSettings(**changes)


def test_settings_are_frozen() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        SyntheticSettings().n_issuers = 1  # type: ignore[misc]


rate = st.one_of(st.just(0.0), st.just(1.0), st.floats(0.0, 1.0))


@settings(max_examples=60, deadline=None)
@given(
    seed=st.integers(0, 2**32),
    n_issuers=st.integers(1, 8),
    n_months=st.integers(1, 30),
    fair_value=st.sampled_from(["linear", "interactions"]),
    default_rate_hy=rate,
    gap_rate=rate,
    exit_rate=rate,
    unlinked_rate=rate,
    missing_accounts_rate=rate,
    bid_ask_missing_rate=rate,
)
def test_C03_invariants_hold_for_any_settings(seed: int, **changes: Any) -> None:
    data = generate(SyntheticSettings(**changes), seed=seed)
    assert dict(data.panel.schema) == PANEL_SCHEMA
    assert dict(data.daily.schema) == DAILY_SCHEMA
    assert dict(data.stock.schema) == STOCK_SCHEMA
    assert data.panel.select("cusip", "date").is_duplicated().sum() == 0
    assert data.daily.select("cusip_id", "trd_exctn_dt").is_duplicated().sum() == 0
    assert data.stock.select("permno", "yyyymm").is_duplicated().sum() == 0
    assert data.truth.height == data.panel.height
    assert (data.panel["dt_s"] < data.panel["dt_e"]).all()
    assert (data.panel["cs"] > 0).all()
    assert (data.panel["md_dur"] > 0).all()
    assert (data.panel["ret_vw"] > -1).all()
    days = data.daily.select(cusip="cusip_id", day=pl.col("trd_exctn_dt").cast(pl.Datetime("us")))
    for column in ("dt_s", "dt_e"):
        wanted = data.panel.select(pl.col("cusip").cast(pl.String), day=column)
        assert wanted.join(days, on=["cusip", "day"], how="anti").height == 0
    for table in (data.panel, data.daily, data.stock, data.truth):
        for series in table.get_columns():
            if series.dtype.is_float():
                assert series.drop_nulls().is_finite().all(), series.name


def test_full_size_panel_builds_in_under_five_seconds() -> None:
    start = time.perf_counter()
    data = generate(SyntheticSettings(n_issuers=200, n_months=60), seed=5)
    assert time.perf_counter() - start < 5.0
    assert data.truth["issuer_id"].n_unique() == 200
