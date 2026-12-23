from dataclasses import replace
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from polars.testing import assert_frame_equal

from cvml.config import load_config
from cvml.data import calendar
from cvml.data.panel import build_panel
from cvml.evaluate import risk_control, stats
from cvml.portfolio import sorts
from cvml.synthetic import SyntheticSettings, generate

CONFIG = load_config()
PERIOD = CONFIG.periods.development


@pytest.fixture(autouse=True)
def closed_holdout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(calendar, "HOLDOUT_RECORD", tmp_path / "HOLDOUT_OPENED.json")


def _panel(settings: SyntheticSettings) -> pl.DataFrame:
    with TemporaryDirectory() as folder:
        path = Path(folder) / "panel.parquet"
        generate(settings, seed=7).panel.write_parquet(path)
        return build_panel(path)


@cache
def _world() -> pl.DataFrame:
    """2010-2012, well over 50 bonds in both universes, with gaps and defaults."""
    return _panel(
        SyntheticSettings(
            n_issuers=130, n_months=36, hy_share=0.5, default_rate_hy=0.1, default_rate_ig=0.03
        )
    )


@cache
def _book() -> sorts.Book:
    return sorts.prepare(_world())


def _signal() -> pl.DataFrame:
    return _world().filter("eligible").select("cusip", "month", signal=pl.col("val_hz").cast(float))


# --- C55: volatility by cell ------------------------------------------------------


def _volatility_world(driver: Literal["dts", "duration"]) -> pl.DataFrame:
    """The return over Treasuries of month t + 1 is noise with a standard deviation
    proportional to duration x spread, or to duration alone, of month t."""
    panel = _panel(
        SyntheticSettings(
            n_issuers=130, n_months=60, hy_share=0.5, default_rate_hy=0.0, default_rate_ig=0.0
        )
    ).sort("cusip", "month")
    size = {"dts": 0.5 * pl.col("md_dur") * pl.col("cs"), "duration": 0.004 * pl.col("md_dur")}
    before = panel.select("cusip", pl.col("month") + 1, sd=size[driver].cast(pl.Float64))
    noise = np.random.default_rng(CONFIG.base_seed).standard_normal(panel.height)
    return (
        panel.join(before, on=["cusip", "month"], how="left", maintain_order="left")
        .with_columns(noise=pl.Series(noise))
        .with_columns(
            ret_vw=pl.when(pl.col("sd").is_null())
            .then("ret_vw")
            .otherwise(pl.col("tret") + pl.col("sd") * pl.col("noise"))
            .cast(pl.Float32)
        )
        .drop("sd", "noise")
    )


@pytest.mark.parametrize("driver", ["dts", "duration"])
def test_C55_the_forecast_that_matches_the_world_wins(driver: str) -> None:
    panel = _volatility_world(driver)
    cells = risk_control.volatility_cells(sorts.prepare(panel), panel)
    forecasts = risk_control.volatility_forecasts(cells, PERIOD)
    pooled = forecasts.filter(pl.col("year").is_null())
    assert pooled.height == 4
    for universe in sorts.UNIVERSES:
        rmse = dict(pooled.filter(universe=universe).select("predictor", "rmse").iter_rows())
        if driver == "dts":
            assert rmse["dts"] < 0.8 * rmse["duration_plus_spread"]
        else:
            assert rmse["duration_plus_spread"] < 0.8 * rmse["dts"]
    elasticity = risk_control.dts_elasticity(cells, PERIOD, CONFIG)
    for row in elasticity.iter_rows(named=True):
        assert row["ci_low"] < row["elasticity"] < row["ci_high"]
        if driver == "dts":
            assert row["elasticity"] == pytest.approx(1.0, abs=0.1)
        else:
            assert row["elasticity"] < 0.8


def test_cells_are_cut_at_formation_and_hold_next_months_returns() -> None:
    cells = risk_control.volatility_cells(_book(), _world())
    assert cells.select("universe", "year", "duration_cell", "spread_cell").is_unique().all()
    assert cells["year"].unique().sort().to_list() == [2010, 2011, 2012]

    # One cell by hand: every eligible bond is sorted, those without a return dropped after.
    rows = _book().rows.filter("eligible", ~pl.col("hy"))
    rows = rows.join(
        _world().select(pl.col("cusip").cast(pl.String), "month", "md_dur"),
        on=["cusip", "month"],
    )
    cut = []
    for _, bonds in rows.group_by("month"):
        bonds = bonds.sort("md_dur", "tie")
        fifth = pl.Series(np.arange(bonds.height) * 5 // bonds.height + 1)
        bonds = bonds.with_columns(d=fifth).filter(d=2).sort("cs", "tie")
        fifth = pl.Series(np.arange(bonds.height) * 5 // bonds.height + 1)
        cut.append(bonds.with_columns(s=fifth).filter(s=4))
    own = pl.concat(cut).filter(pl.col("excess").is_not_null(), pl.col("month") // 12 == 2011)
    row = cells.row(
        by_predicate=(pl.col("universe") == "ig")
        & (pl.col("year") == 2011)
        & (pl.col("duration_cell") == 2)
        & (pl.col("spread_cell") == 4),
        named=True,
    )
    assert row["rows"] == own.height
    assert row["volatility"] == pytest.approx(own["excess"].std())
    assert row["dts"] == pytest.approx((own["md_dur"].cast(float) * own["cs"]).mean())


def test_a_year_is_forecast_from_earlier_years_only() -> None:
    cells = risk_control.volatility_cells(_book(), _world())
    changed = cells.with_columns(
        volatility=pl.when(pl.col("year") == 2012)
        .then(pl.col("volatility") * 3)
        .otherwise("volatility")
    )
    before = risk_control.volatility_forecasts(cells, PERIOD)
    after = risk_control.volatility_forecasts(changed, PERIOD)
    assert before.filter(year=2011).height == 4
    assert_frame_equal(before.filter(year=2011), after.filter(year=2011))
    assert before.filter(year=2010).height == 0


# --- neutralisation ---------------------------------------------------------------


def test_the_dts_scheme_is_the_backtests_own() -> None:
    quintiles = risk_control.neutral_quintiles(_book(), _world(), _signal(), "dts")
    assert_frame_equal(
        sorts.backtest(_book(), quintiles, neutral=False).weights,
        sorts.backtest(_book(), _signal()).weights,
    )


def _groups(scheme: str) -> pl.DataFrame:
    """The group of every eligible bond under ``scheme``, ranked here from scratch."""
    bonds = _book().rows.filter("eligible")
    bonds = bonds.join(
        _world().select(pl.col("cusip").cast(pl.String), "month", "md_dur"),
        on=["cusip", "month"],
    )

    def cut(table: pl.DataFrame, by: list[str], value: str, parts: int) -> pl.DataFrame:
        rank = pl.struct(value, "tie").rank("ordinal").over(by) - 1
        return table.with_columns((rank * parts // pl.len().over(by)).alias(f"{value}_part"))

    if scheme == "dts":
        bonds = cut(bonds, ["month", "hy"], "dts", 5)
        return bonds.select("cusip", "month", "hy", group=pl.col("dts_part"))
    bonds = cut(bonds, ["month", "hy"], "md_dur", 5)
    if scheme == "duration":
        return bonds.select("cusip", "month", "hy", group=pl.col("md_dur_part"))
    bonds = cut(bonds, ["month", "hy", "md_dur_part"], "cs", 3)
    return bonds.select("cusip", "month", "hy", group=pl.col("md_dur_part") * 3 + pl.col("cs_part"))


@settings(max_examples=15, deadline=None)
@given(seed=st.integers(0, 2**32 - 1), scheme=st.sampled_from(sorted(risk_control.SCHEMES)))
def test_a_constant_per_group_changes_nothing_and_row_order_neither(seed: int, scheme: str) -> None:
    groups = _groups(scheme)
    keys = groups.select("month", "hy", "group").unique().sort("month", "hy", "group")
    offsets = np.random.default_rng(seed).normal(0, 100, keys.height)
    shifted = (
        _signal()
        .join(groups, on=["cusip", "month"])
        .join(keys.with_columns(offset=pl.Series(offsets)), on=["month", "hy", "group"])
        .select("cusip", "month", signal=pl.col("signal") + pl.col("offset"))
        .sample(fraction=1.0, shuffle=True, seed=seed % 1000)
    )
    base = risk_control.neutral_quintiles(_book(), _world(), _signal(), scheme)
    other = risk_control.neutral_quintiles(_book(), _world(), shifted, scheme)
    assert_frame_equal(other.sort("cusip", "month"), base.sort("cusip", "month"))


def test_a_broken_signal_raises() -> None:
    broken = _signal().with_columns(signal=pl.lit(float("nan")))
    with pytest.raises(ValueError, match="NaN"):
        risk_control.neutral_quintiles(_book(), _world(), broken, "duration")


def test_control_table_against_a_hand_calculation() -> None:
    # A few standard bonds lose their spread, so that some are carried: a carried
    # bond is in a leg but has no current duration or DTS.
    lost = pl.Series(np.random.default_rng(3).random(_world().height) < 0.05)
    drop = lost & (_world()["ret_type"] == "standard")
    panel = _world().with_columns(
        cs=pl.when(drop).then(None).otherwise("cs"),
        eligible=pl.col("eligible") & ~drop,
    )
    signal = panel.filter("eligible").select("cusip", "month", signal=pl.col("val_hz").cast(float))
    book = sorts.prepare(panel)
    table = risk_control.control_table(panel, {"a": signal}, PERIOD, CONFIG)
    assert table.height == 3 * 2 * 6
    assert table["months"].unique().to_list() == [35]

    quintiles = risk_control.neutral_quintiles(book, panel, signal, "duration")
    result = sorts.backtest(book, quintiles, neutral=False)
    bonds = panel.select(
        pl.col("cusip").cast(pl.String),
        pl.col("month") + 1,
        "eligible",
        "md_dur",
        dts=pl.col("md_dur").cast(float) * pl.col("cs"),
    )
    held = result.weights.filter(universe="hy").join(bonds, on=["cusip", "month"], how="left")
    assert held.filter("carried").height > 0
    held = held.filter(pl.col("leg") != 0, "eligible")
    net: dict[str, list[float]] = {"dts": [], "md_dur": []}
    for _, month in held.sort("month").group_by("month", maintain_order=True):
        for value, series in net.items():
            legs = {
                sign: np.average(
                    month.filter(leg=sign)[value].to_numpy(),
                    weights=np.abs(month.filter(leg=sign)["weight"].to_numpy()),
                )
                for sign in (1, -1)
            }
            series.append(legs[1] - legs[-1])

    own = table.filter(arm="a", universe="hy", scheme="duration")
    rows = {row["measure"]: row for row in own.iter_rows(named=True)}
    for name, value in (("dts", "dts"), ("duration", "md_dur")):
        for suffix, series in (("net", net[value]), ("abs", np.abs(net[value]))):
            test = stats.ewc(series, CONFIG.statistics.ewc_scale)
            row = rows[f"{name}_{suffix}"]
            assert row["value"] == pytest.approx(test.mean)
            assert [row["ci_low"], row["ci_high"]] == pytest.approx(
                list(test.interval(CONFIG.decision.significance))
            )

    monthly = result.monthly.filter(universe="hy").sort("month")
    market = sorts.factors(book).filter(factor="market", universe="hy")
    market = market.filter(pl.col("month").is_in(monthly["month"])).sort("month")
    beta = np.polyfit(market["ret"].to_numpy(), monthly["gross"].to_numpy(), 1)[0]
    assert rows["market_beta"]["value"] == pytest.approx(beta)
    assert rows["market_beta"]["ci_low"] < beta < rows["market_beta"]["ci_high"]
    net_returns = monthly["ret"].to_numpy()
    sharpe = net_returns.mean() / net_returns.std(ddof=1) * np.sqrt(12)
    assert rows["sharpe_net"]["value"] == pytest.approx(sharpe)
    assert rows["sharpe_net"]["ci_low"] is None


def test_a_duration_bet_is_smallest_where_duration_is_neutralised() -> None:
    """The signal is duration plus noise: whatever scheme cuts duration into
    quintiles leaves far less of it than the DTS scheme does."""
    noise = np.random.default_rng(1).normal(0, 2, _world().height)
    signal = (
        _world()
        .with_columns(noise=pl.Series(noise))
        .filter("eligible")
        .select("cusip", "month", signal=pl.col("md_dur").cast(float) + pl.col("noise"))
    )
    table = risk_control.control_table(_world(), {"a": signal}, PERIOD, CONFIG)
    exposure = table.filter(measure="duration_abs")
    for universe in sorts.UNIVERSES:
        by_scheme = dict(exposure.filter(universe=universe).select("scheme", "value").iter_rows())
        assert by_scheme["duration"] < 0.5 * by_scheme["dts"]
        assert by_scheme["duration_spread"] < 0.5 * by_scheme["dts"]


def test_returns_stay_inside_the_period() -> None:
    first = replace(PERIOD.first, year=2011)
    period = replace(PERIOD, first=first, last=replace(first, month=12, year=2012))
    table = risk_control.control_table(_world(), {"a": _signal()}, period, CONFIG)
    # 2011-01 to 2012-12, the panel's last month.
    assert table["months"].unique().to_list() == [24]
