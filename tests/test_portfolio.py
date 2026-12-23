import json
import logging
from dataclasses import replace
from datetime import datetime
from fractions import Fraction
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from polars.testing import assert_frame_equal
from statsmodels.regression.linear_model import OLS

from cvml.config import Config, load_config
from cvml.data import calendar
from cvml.data.panel import build_panel
from cvml.evaluate import stats
from cvml.portfolio import costs, sorts
from cvml.portfolio.neutralise import equal_groups, neutralise, with_tie_key
from cvml.synthetic import SyntheticSettings, generate

CONFIG = load_config()
BASE = 2010 * 12


@pytest.fixture(autouse=True)
def closed_holdout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(calendar, "HOLDOUT_RECORD", tmp_path / "HOLDOUT_OPENED.json")


def _config(quantiles: int = 2, min_bonds: int = 2, dts_groups: int = 1) -> Config:
    portfolio = replace(
        CONFIG.portfolio,
        quantiles=quantiles,
        min_bonds_per_month=min_bonds,
        neutral_dts_groups=dts_groups,
    )
    return replace(CONFIG, portfolio=portfolio)


def _row(cusip: str, month: int, **values: object) -> dict[str, object]:
    """One bond-month of a hand-made panel. ``month`` counts from 1 (January 2010).

    ``ret`` is the return earned in that month, ending at that row.
    """
    ret = values.pop("ret", 0.0)
    row: dict[str, object] = {
        "cusip": cusip,
        "date": datetime(2010 + (month - 1) // 12, (month - 1) % 12 + 1, 28),
        "month": BASE + month,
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
        "ret_vw": ret,
        "ret_vw_bgn": ret,
        "tret": 0.0,
        "rfret": 0.0,
    }
    assert not set(values) - set(row)
    row.update(values)
    if row["cs"] is None or row["ret_type"] != "standard":
        row["eligible"] = False
    return row


def _panel(rows: list[dict[str, object]]) -> pl.DataFrame:
    return pl.DataFrame(rows, infer_schema_length=None)


def _signals(months: dict[int, dict[str, float]]) -> pl.DataFrame:
    return pl.DataFrame(
        [
            {"cusip": cusip, "month": BASE + month, "signal": value}
            for month, values in months.items()
            for cusip, value in values.items()
        ],
        schema={"cusip": pl.String, "month": pl.Int64, "signal": pl.Float64},
    )


def _backtest(
    panel: pl.DataFrame, signal: pl.DataFrame, config: Config, **options: object
) -> sorts.Backtest:
    return sorts.backtest(sorts.prepare(panel, config), signal, **options)


def _held(result: sorts.Backtest, cusip: str) -> dict[int, dict[str, object]]:
    """The weight rows of one bond, by return month counted like :func:`_row`."""
    return {row["month"] - BASE: row for row in result.weights.filter(cusip=cusip).to_dicts()}


def _monthly(result: sorts.Backtest, month: int) -> dict[str, float]:
    return result.monthly.filter(universe="ig", month=BASE + month).row(0, named=True)


# --- C29: turnover, costs and returns by hand -------------------------------------

_HALF_SPREAD = {"a": 0.005, "b": 0.01, "c": 0.002, "d": 0.003, "e": 0.004}


def _hand(carried: bool = False) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Four bonds; then d defaults and leaves, e enters and a's price has doubled.

    With ``carried``, b has no spread in month 2 and stays in the long leg.
    """

    def row(cusip: str, month: int, ret: float, mcap: float, **values: object):
        return _row(
            cusip,
            month,
            ret=ret,
            ret_vw_bgn=ret / 2,
            tret=0.01,
            rfret=0.002,
            mcap_e=mcap,
            sze=1.0 + 7 * month * mcap % 13,  # unrelated to mcap_e on purpose
            spd_rel=2 * _HALF_SPREAD[cusip],
            **values,
        )

    b_two = {"cs": None} if carried else {}
    rows = [
        row("a", 1, 0.0, 100),
        row("b", 1, 0.0, 300),
        row("c", 1, 0.0, 200),
        row("d", 1, 0.0, 400),
        row("a", 2, 1.00, 200),
        row("b", 2, 0.00, 300, **b_two),
        row("c", 2, 0.10, 220),
        row("d", 2, -0.05, 380, ret_type="default_evnt"),
        row("e", 2, 0.0, 100),
        row("a", 3, 0.02, 204),
        row("b", 3, 0.04, 312),
        row("c", 3, -0.01, 218),
        row("e", 3, 0.03, 103),
    ]
    signals = {
        1: {"a": 4, "b": 3, "c": 2, "d": 1},
        2: {"a": 1, "b": 4, "c": 2, "e": 3},
    }
    if carried:
        del signals[2]["b"]
    return _panel(rows), _signals(signals)


@pytest.mark.parametrize("carried", [False, True], ids=["all_ranked", "one_carried"])
def test_C29_turnover_costs_and_returns_by_hand(carried: bool) -> None:
    result = _backtest(*_hand(carried), _config(), neutral=False)

    # Formation month 1, return month 2: long a 1/4, b 3/4; short c 1/3, d 2/3.
    first = _monthly(result, 2)
    assert first["turnover"] == pytest.approx(1.0)
    cost = 0.25 * 0.005 + 0.75 * 0.01 + 1 / 3 * 0.002 + 2 / 3 * 0.003
    assert first["cost"] == pytest.approx(cost)
    assert first["long"] == pytest.approx(0.25 * 0.99 + 0.75 * -0.01)
    assert first["short"] == pytest.approx(1 / 3 * 0.09 + 2 / 3 * -0.06)
    assert first["gross"] == pytest.approx(0.25)
    assert first["ret"] == pytest.approx(0.25 - cost)
    # Over the risk-free rate both legs shift alike; next month's start halves ret_vw.
    assert first["gross_rf"] == pytest.approx(0.25)
    bgn = (0.25 * 0.49 + 0.75 * -0.01) - (1 / 3 * 0.04 + 2 / 3 * -0.035)
    assert first["gross_bgn"] == pytest.approx(bgn)
    assert first["ret_bgn"] == pytest.approx(bgn - cost)

    # Drift: long earned 25%, so a 0.25 -> 0.4 and b 0.75 -> 0.6; short earned 0.
    drifted = {"a": 0.4, "b": 0.6, "c": -1.1 / 3, "d": -2 * 0.95 / 3}
    # Formation month 2: long b 3/4, e 1/4; short a 200/420, c 220/420.
    target = {"a": -200 / 420, "b": 0.75, "c": -220 / 420, "d": 0.0, "e": 0.25}
    trade = {name: target[name] - drifted.get(name, 0.0) for name in target}
    second = _monthly(result, 3)
    assert second["turnover"] == pytest.approx(sum(map(abs, trade.values())) / 2)
    assert second["cost"] == pytest.approx(
        sum(abs(trade[name]) * _HALF_SPREAD[name] for name in trade)
    )
    long = 0.75 * 0.03 + 0.25 * 0.02
    short = 200 / 420 * 0.01 + 220 / 420 * -0.02
    assert second["gross"] == pytest.approx(long - short)

    for name, weight in target.items():
        row = _held(result, name)[3]
        assert row["weight"] == pytest.approx(weight), name
        assert row["trade"] == pytest.approx(trade[name]), name
        assert row["carried"] == (carried and name == "b")
    legs = result.legs.filter(month=BASE + 3, leg="long").row(0, named=True)
    assert legs["n_carried"] == int(carried)
    assert legs["carried_weight"] == pytest.approx(0.75 if carried else 0.0)


def test_C29_equal_weights_are_the_check() -> None:
    result = _backtest(*_hand(), _config(), neutral=False, weighting="equal")
    first = _monthly(result, 2)
    assert first["long"] == pytest.approx((0.99 - 0.01) / 2)
    assert first["short"] == pytest.approx((0.09 - 0.06) / 2)
    with pytest.raises(ValueError, match="unknown weighting"):
        _backtest(*_hand(), _config(), weighting="sze")


def test_C29_the_weight_is_mcap_e_and_not_sze() -> None:
    panel, signal = _hand()
    other = panel.with_columns(sze=pl.col("mcap_e") * 3 + 1)
    assert_frame_equal(
        _backtest(panel, signal, _config(), neutral=False).weights,
        _backtest(other, signal, _config(), neutral=False).weights,
    )


# --- C30: drift -------------------------------------------------------------------


@pytest.mark.parametrize("carried", [False, True], ids=["ranked", "carried"])
def test_C30_unchanged_portfolio_with_drifting_prices_does_not_trade(carried: bool) -> None:
    prices = {"a": [1, 1.2, 1.1], "b": [1, 0.8, 0.9], "c": [1, 1.05, 1.0], "d": [1, 1.0, 1.3]}
    faces = {"a": 100, "b": 300, "c": 200, "d": 400}
    rows = [
        _row(
            name,
            month + 1,
            ret=path[month] / path[month - 1] - 1 if month else 0.0,
            mcap_e=faces[name] * path[month],
            cs=None if carried and name == "b" and month == 1 else 0.01,
        )
        for name, path in prices.items()
        for month in range(3)
    ]
    order = {"a": 4, "b": 3, "c": 2, "d": 1}
    signals = {1: order, 2: {k: v for k, v in order.items() if not (carried and k == "b")}}
    result = _backtest(_panel(rows), _signals(signals), _config(), neutral=False)
    assert _monthly(result, 3)["turnover"] == pytest.approx(0.0, abs=1e-12)
    assert _monthly(result, 3)["cost"] == pytest.approx(0.0, abs=1e-14)
    assert _held(result, "b")[3]["carried"] == carried


# --- C09: defaults ----------------------------------------------------------------


def _defaulting(path: dict[int, dict[str, object]], months: int = 7) -> pl.DataFrame:
    """Four quiet bonds and ``x``, whose months are given by ``path``."""
    rows = [_row(name, month) for name in "abcd" for month in range(1, months + 1)]
    rows += [_row("x", month, **values) for month, values in path.items()]
    return _panel(rows)


def _ranked(x: float | None, months: int = 7) -> pl.DataFrame:
    """Signals of every month: ``x`` above all others, or without a signal."""
    others = {"a": 4.0, "b": 3.0, "c": 2.0, "d": 1.0}
    mine = {} if x is None else {"x": x}
    return _signals({month: {**others, **mine} for month in range(1, months + 1)})


_DEFAULT = {"ret_type": "default_evnt", "ret": -0.5}
_NO_SPREAD = {"cs": None}


def _quiet_after(path: dict[int, dict[str, object]], months: int = 7):
    after = range(max(path) + 1, months + 1)
    return {**path, **{month: {"ret_type": "trad_in_def"} for month in after}}


def test_C09_a_eligible_bond_that_defaults_next_month() -> None:
    panel = _defaulting(_quiet_after({1: {}, 2: _DEFAULT}))
    result = _backtest(panel, _ranked(9.0), _config(), neutral=False)
    held = _held(result, "x")
    # Long x and a at a half each; the loss is in the return of month 2.
    assert _monthly(result, 2)["gross"] == pytest.approx(-0.5 / 2)
    assert held[3]["weight"] == 0 and held[3]["trade"] < 0
    assert sorted(held) == [2, 3]


def test_C09_b_held_bond_without_a_spread_keeps_its_loss() -> None:
    panel = _defaulting(_quiet_after({1: {}, 2: _NO_SPREAD, 3: _DEFAULT}))
    result = _backtest(panel, _ranked(9.0), _config(), neutral=False)
    held = _held(result, "x")
    assert held[3]["carried"] and held[3]["weight"] > 0
    assert _monthly(result, 3)["gross"] == pytest.approx(-0.5 * held[3]["return_weight"])
    assert held[4]["weight"] == 0 and sorted(held) == [2, 3, 4]
    month = result.legs.filter(month=BASE + 3, leg="long").row(0, named=True)
    assert (month["n_carried"], month["n_carried_defaulted"]) == (1, 1)


def test_C09_c_bond_without_a_spread_that_is_not_held_never_enters() -> None:
    panel = _defaulting(_quiet_after({1: _NO_SPREAD, 2: _DEFAULT}))
    result = _backtest(panel, _ranked(9.0), _config(), neutral=False)
    assert _held(result, "x") == {}
    assert result.monthly.filter(universe="ig")["gross"].abs().max() == 0


def test_C09_d_after_three_carried_months_the_bond_is_sold_first() -> None:
    path = {1: {}, 2: _NO_SPREAD, 3: _NO_SPREAD, 4: _NO_SPREAD, 5: _NO_SPREAD, 6: _DEFAULT}
    result = _backtest(_defaulting(_quiet_after(path)), _ranked(9.0), _config(), neutral=False)
    held = _held(result, "x")
    assert [held[month]["carried"] for month in (2, 3, 4, 5)] == [False, True, True, True]
    # Sold at the end price of month 5, with costs; the default of month 6 is not ours.
    assert held[6]["weight"] == 0 and held[6]["trade"] < 0 and held[6]["half_spread"] > 0
    assert sorted(held) == [2, 3, 4, 5, 6]
    assert _monthly(result, 6)["gross"] == 0


def test_C09_the_count_of_carried_months_starts_again_after_a_ranked_month() -> None:
    path = {m: (_NO_SPREAD if m in (2, 3, 5, 6, 7) else {}) for m in range(1, 9)}
    result = _backtest(
        _defaulting(path, months=8), _ranked(9.0, months=8), _config(), neutral=False
    )
    held = _held(result, "x")
    assert [m - 1 for m in sorted(held) if held[m]["carried"]] == [2, 3, 5, 6, 7]


def test_C09_an_eligible_bond_without_a_signal_is_not_carried() -> None:
    panel = _defaulting({month: {} for month in range(1, 8)})
    signal = _ranked(9.0).filter(~((pl.col("cusip") == "x") & (pl.col("month") > BASE + 1)))
    result = _backtest(panel, signal, _config(), neutral=False)
    assert sorted(_held(result, "x")) == [2, 3]
    assert _held(result, "x")[3]["weight"] == 0


def test_C09_a_carried_bond_without_mcap_e_uses_its_last_value() -> None:
    path = {1: {"mcap_e": 300.0}, 2: {"cs": None, "mcap_e": None}, 3: {}}
    result = _backtest(
        _defaulting(path, months=3), _ranked(9.0, months=3), _config(), neutral=False
    )
    # Long: a and b at 100 each, x at its last 300.
    assert _held(result, "x")[3]["weight"] == pytest.approx(0.6)


def test_C09_a_ranked_bond_without_mcap_e_is_counted_and_not_bought() -> None:
    path = {month: {"mcap_e": None} for month in range(1, 4)}
    result = _backtest(
        _defaulting(path, months=3), _ranked(9.0, months=3), _config(), neutral=False
    )
    assert _held(result, "x") == {}
    top = result.quintiles.filter(universe="ig", month=BASE + 2, quintile=2).row(0, named=True)
    assert (top["n_ranked"], top["n_no_weight"]) == (2, 1)


# --- Missing returns --------------------------------------------------------------


def test_missing_returns_are_counted_by_quintile_whatever_the_cause() -> None:
    rows = [_row(name, month, ret=0.01) for name in "abcd" for month in (1, 2, 3)]
    rows += [_row("e", 1), _row("e", 3)]  # gap
    rows += [_row("f", 1)]  # gone
    rows += [_row("g", 1), _row("g", 2, ret=None)]  # a row without a return
    rows += [_row("h", 1), _row("h", 2, ret=-0.4, ret_vw_bgn=None, ret_type="default_evnt")]
    signal = _signals({1: {name: float(rank) for rank, name in enumerate("abhdecfg")}})
    result = _backtest(_panel(rows), signal, _config(), neutral=False)
    quintiles = result.quintiles.filter(universe="ig", month=BASE + 2).to_dicts()
    low, high = quintiles
    assert (low["n_ranked"], high["n_ranked"]) == (4, 4)
    assert (low["n_missing_return"], high["n_missing_return"]) == (0, 3)
    assert (low["n_missing_bgn"], high["n_missing_bgn"]) == (1, 3)
    assert (low["n_missing_bgn_default"], high["n_missing_bgn_default"]) == (1, 0)
    # The high quintile is e, c, f, g: only c has a return, so the leg is its return.
    assert _monthly(result, 2)["long"] == pytest.approx(0.01)
    held = {name: _held(result, name)[2] for name in "ecfg"}
    assert held["c"]["return_weight"] == 1 and held["c"]["weight"] == 0.25
    assert all(held[name]["return_weight"] == 0 for name in "efg")


def test_a_return_without_its_treasury_return_is_an_error() -> None:
    panel = _panel([_row("a", 1), _row("a", 2, ret=0.1, tret=None)])
    with pytest.raises(ValueError, match="Treasury or risk-free"):
        sorts.prepare(panel)


# --- Artificial panel -------------------------------------------------------------


@cache
def _world(seed: int = 7) -> pl.DataFrame:
    """A clean panel of 36 months with well over 50 bonds in both universes."""
    world = SyntheticSettings(
        n_issuers=130, n_months=36, hy_share=0.5, default_rate_hy=0.1, default_rate_ig=0.03
    )
    with TemporaryDirectory() as folder:
        path = Path(folder) / "panel.parquet"
        generate(world, seed=seed).panel.write_parquet(path)
        return build_panel(path)


@cache
def _book() -> sorts.Book:
    return sorts.prepare(_world())


def _value_signal(panel: pl.DataFrame) -> pl.DataFrame:
    return panel.filter("eligible").select("cusip", "month", signal=pl.col("val_hz").cast(float))


def _next_return(panel: pl.DataFrame) -> pl.DataFrame:
    forward = calendar.forward_returns(panel)
    return forward.select(
        "cusip", "month", signal=(pl.col("next_ret_vw") - pl.col("next_tret")).cast(float)
    )


def test_C26_next_months_return_as_signal_earns_from_the_top() -> None:
    result = sorts.backtest(_book(), _next_return(_world()))
    for universe in sorts.UNIVERSES:
        months = result.monthly.filter(universe=universe)
        assert months.height == 35
        assert months["gross"].min() > 0
        assert months["gross"].mean() > 0.01
        assert months["long"].mean() > months["short"].mean()
    opposite = _next_return(_world()).with_columns(signal=-pl.col("signal"))
    assert sorts.backtest(_book(), opposite).monthly["gross"].max() < 0


def test_C27_shuffled_labels_earn_nothing() -> None:
    signal = _value_signal(_world()).sort("month", "cusip")
    signal = signal.join(_world().select("cusip", "month", "hy"), on=["cusip", "month"])
    rng = np.random.default_rng(CONFIG.base_seed)
    means: dict[str, list[float]] = {name: [] for name in sorts.UNIVERSES}
    rejected = {name: 0 for name in sorts.UNIVERSES}
    draws = 200
    for _ in range(draws):
        shuffled = signal.with_columns(
            signal=pl.col("signal").shuffle(seed=int(rng.integers(2**31))).over("month", "hy")
        ).drop("hy")
        result = sorts.backtest(_book(), shuffled)
        for universe in sorts.UNIVERSES:
            gross = result.monthly.filter(universe=universe)["gross"].to_numpy()
            test = stats.ewc(gross, CONFIG.statistics.ewc_scale)
            means[universe].append(test.mean)
            rejected[universe] += test.p_value < 0.05
    for universe in sorts.UNIVERSES:
        values = np.array(means[universe])
        error = values.std(ddof=1) / np.sqrt(draws)
        share = rejected[universe] / draws
        print(f"\n{universe}: mean {values.mean():.2e} (se {error:.2e}), rejected {share:.3f}")
        assert abs(values.mean()) < 3 * error
        assert 0.02 <= share <= 0.09


def test_C28_neutralised_signal_has_mean_zero_in_every_dts_group() -> None:
    panel = _world().filter("eligible")
    table = with_tie_key(
        panel.select(
            "cusip",
            "month",
            "hy",
            dts=pl.col("md_dur").cast(float) * pl.col("cs").cast(float),
            signal=pl.col("val_hz").cast(float),
        ),
        CONFIG.base_seed,
    )
    result = neutralise(table, CONFIG.portfolio.neutral_dts_groups)
    means = result.group_by("month", "hy", "dts_group").agg(
        mean=pl.col("neutral").mean(), low=pl.col("dts").min(), high=pl.col("dts").max()
    )
    assert means.height == 36 * 2 * 5
    assert means["mean"].abs().max() < 1e-10
    # The groups follow DTS.
    ordered = means.sort("month", "hy", "dts_group")
    previous = pl.col("high").shift().over("month", "hy")
    assert ordered.filter(pl.col("low") < previous).height == 0

    # And the portfolio sorts on exactly this neutral signal.
    by_hand = result.select("cusip", "month", signal="neutral")
    signal = _value_signal(_world())
    assert_frame_equal(
        sorts.backtest(_book(), signal).weights,
        sorts.backtest(_book(), by_hand, neutral=False).weights,
    )
    assert not sorts.backtest(_book(), signal).weights.equals(
        sorts.backtest(_book(), signal, neutral=False).weights
    )


def test_C31_net_is_gross_minus_cost() -> None:
    result = sorts.backtest(_book(), _value_signal(_world()))
    monthly = result.monthly
    assert monthly["cost"].min() >= 0
    np.testing.assert_allclose(monthly["ret"], monthly["gross"] - monthly["cost"], atol=1e-15)
    paid = result.weights.group_by("universe", "month").agg(
        paid=(pl.col("trade").abs() * pl.col("half_spread")).sum(),
        traded=pl.col("trade").abs().sum() / 2,
    )
    both = monthly.join(paid, on=["universe", "month"], validate="1:1")
    np.testing.assert_allclose(both["cost"], both["paid"], atol=1e-15)
    np.testing.assert_allclose(both["turnover"], both["traded"], atol=1e-12)

    for universe in sorts.UNIVERSES:
        once = result.costs(universe)["cost"]
        np.testing.assert_array_equal(result.costs(universe, 2.0)["cost"], 2 * once)
        gross = result.returns(universe, multiplier=0.0)["ret"]
        previous = gross.to_numpy()
        for multiplier in CONFIG.portfolio.cost_multipliers:
            net = result.returns(universe, multiplier=multiplier)["ret"].to_numpy()
            np.testing.assert_allclose(net, gross - multiplier * once, atol=1e-15)
            assert np.all(net <= previous)
            previous = net
        even = costs.break_even_multiplier(gross.to_numpy(), once.to_numpy())
        assert result.returns(universe, multiplier=max(even, 0))["ret"].mean() <= 1e-12
    with pytest.raises(ValueError, match="negative"):
        result.returns("ig", multiplier=-1)


def test_C32_all_signals_equal_breaks_ties_by_the_seeded_hash() -> None:
    panel = _world()
    signal = panel.filter("eligible").select("cusip", "month", signal=pl.lit(0.1))
    first = sorts.backtest(_book(), signal)
    again = sorts.backtest(
        sorts.prepare(panel.sample(fraction=1.0, shuffle=True, seed=3)),
        signal.sample(fraction=1.0, shuffle=True, seed=4),
    )
    assert_frame_equal(first.weights, again.weights)
    assert_frame_equal(first.monthly, again.monthly)

    month = int(panel["month"].min())
    ranked = panel.filter(month=month, hy=False, eligible=True).select("cusip")
    ordered = with_tie_key(ranked, CONFIG.base_seed).sort("tie")["cusip"]
    fifth = equal_groups(
        with_tie_key(ranked, CONFIG.base_seed).with_columns(flat=pl.lit(0.0)),
        ("flat",),
        "flat",
        5,
        "quintile",
    )
    held = first.weights.filter(universe="ig", month=month + 1)
    top = fifth.filter(quintile=5)["cusip"]
    assert set(held.filter(leg=1)["cusip"]) == set(top) == set(ordered.tail(len(top)))
    other_seed = sorts.prepare(panel, replace(CONFIG, base_seed=1))
    assert not sorts.backtest(other_seed, signal).weights.equals(first.weights)


@pytest.mark.parametrize("bonds", [49, 50])
def test_C32_fewer_than_50_bonds_give_no_portfolio(
    bonds: int, caplog: pytest.LogCaptureFixture
) -> None:
    rows = [_row(f"b{i:02d}", month) for i in range(bonds) for month in (1, 2)]
    signal = _signals({1: {f"b{i:02d}": float(i) for i in range(bonds)}})
    with caplog.at_level(logging.WARNING):
        result = _backtest(_panel(rows), signal, CONFIG)
    ig = result.monthly.filter(universe="ig")
    skipped = result.skipped.filter(universe="ig")
    if bonds < 50:
        assert ig.height == 0 and result.weights.height == 0
        assert skipped.to_dicts() == [{"month": BASE + 2, "universe": "ig", "n_ranked": 49}]
        assert "no ig portfolio formed" in caplog.text
    else:
        assert ig.height == 1 and skipped.height == 0


@pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan")])
def test_C32_an_infinite_signal_is_an_error(value: float) -> None:
    panel, signal = _hand()
    broken = signal.with_columns(
        signal=pl.when(pl.col("cusip") == "a").then(value).otherwise("signal")
    )
    with pytest.raises(ValueError, match="NaN or infinite"):
        _backtest(panel, broken, _config())


def test_signal_rows_are_checked() -> None:
    panel, signal = _hand()
    book = sorts.prepare(panel, _config())
    with pytest.raises(ValueError, match="repeat a bond-month"):
        sorts.backtest(book, pl.concat([signal, signal.head(1)]))
    with pytest.raises(ValueError, match="no bond-month in the panel"):
        sorts.backtest(book, signal.with_columns(cusip=pl.lit("zz") + pl.col("cusip")))
    with pytest.raises(ValueError, match="expected columns"):
        sorts.backtest(book, signal.rename({"signal": "score"}))


def test_C33_scale_and_a_monthly_constant_change_nothing() -> None:
    signal = _value_signal(_world())
    base = sorts.backtest(_book(), signal)
    for changed in (
        signal.with_columns(signal=pl.col("signal") * 10),
        signal.with_columns(signal=pl.col("signal") + (pl.col("month") % 7).cast(float) / 3),
    ):
        assert_frame_equal(sorts.backtest(_book(), changed).weights, base.weights)


@settings(max_examples=100, deadline=None)  # three months each
@given(seed=st.integers(0, 2**32 - 1), decimals=st.sampled_from([1, 2]))
def test_C33_equal_neutral_signals_follow_the_tie_rule_across_dts_groups(
    seed: int, decimals: int
) -> None:
    """Against exact arithmetic: signals with few decimals tie often, also between
    bonds of different DTS groups, whose means are rounded differently."""
    rng = np.random.default_rng(seed)
    rows = int(rng.integers(20, 300))
    steps = rng.integers(-30, 31, rows)
    table = with_tie_key(
        pl.DataFrame(
            {
                "cusip": [f"B{k:04d}" for k in range(rows)],
                "month": rng.integers(0, 3, rows),
                "hy": rng.random(rows) < 0.3,
                "dts": rng.random(rows),
                "signal": steps / 10**decimals,
                "step": steps,
            }
        ),
        CONFIG.base_seed,
    )
    neutral = neutralise(table, 5)

    exact: dict[tuple[int, bool, int], list[Fraction]] = {}
    for row in neutral.iter_rows(named=True):
        key = (row["month"], row["hy"], row["dts_group"])
        exact.setdefault(key, []).append(Fraction(row["step"], 10**decimals))
    order: dict[tuple[int, bool], list[tuple[Fraction, str, str]]] = {}
    for row in neutral.iter_rows(named=True):
        values = exact[(row["month"], row["hy"], row["dts_group"])]
        value = Fraction(row["step"], 10**decimals) - sum(values, Fraction()) / len(values)
        order.setdefault((row["month"], row["hy"]), []).append((value, row["tie"], row["cusip"]))
    expected = {
        (month, cusip): rank * 5 // len(bonds) + 1
        for (month, _), bonds in order.items()
        for rank, (_, _, cusip) in enumerate(sorted(bonds))
    }
    # A constant or a scale changes neither the exact order nor the quintiles.
    for changed in (pl.col("signal"), pl.col("signal") + 0.7, pl.col("signal") * 1e-7):
        ranked = neutralise(table.with_columns(signal=changed), 5)
        got = equal_groups(ranked, ("month", "hy"), "neutral", 5, "quintile")
        quintiles = {(r["month"], r["cusip"]): r["quintile"] for r in got.iter_rows(named=True)}
        assert quintiles == expected
        assert "_run" not in got.columns


def test_C33_a_signal_with_one_decimal_is_not_reordered_by_rounding() -> None:
    signal = _value_signal(_world()).with_columns(pl.col("signal").round(1))
    base = sorts.backtest(_book(), signal)
    for changed in (
        pl.col("signal") * 10,
        pl.col("signal") * 1e-7,
        pl.col("signal") + 0.7,
        pl.col("signal") + 1000,
        pl.col("signal") + (pl.col("month") % 7).cast(float) / 3,
    ):
        other = sorts.backtest(_book(), signal.with_columns(signal=changed))
        assert_frame_equal(other.weights, base.weights)


def test_C20_locked_values_change_nothing_and_no_portfolio_reaches_the_holdout() -> None:
    world = SyntheticSettings(
        n_issuers=130, n_months=24, first_month=replace(CONFIG.periods.holdout.first, year=2018)
    )
    end = CONFIG.periods.development.last.index
    with TemporaryDirectory() as folder:
        path = Path(folder) / "panel.parquet"
        generate(world, seed=2).panel.write_parquet(path)
        closed = build_panel(path)
        calendar.HOLDOUT_RECORD.write_text(
            json.dumps(
                {
                    "commit": "0" * 40,
                    "opened_at": "2030-01-01T00:00:00+00:00",
                    "approved_by": "test",
                    "settings_hash": calendar.settings_hash(),
                }
            )
        )
        opened = build_panel(path)

    def run(panel: pl.DataFrame) -> tuple[sorts.Backtest, pl.DataFrame]:
        book = sorts.prepare(panel)
        signal = panel.select("cusip", "month", signal=pl.col("cs").cast(float))
        return sorts.backtest(book, signal), sorts.factors(book)

    open_result, open_factors = run(opened)
    assert open_result.monthly["month"].max() > end
    calendar.HOLDOUT_RECORD.unlink()

    # Closed, holdout rows stay eligible but have no spread or duration.
    late = closed.filter(pl.col("month") > end, "eligible")
    assert late.height > 0
    assert late["cs"].null_count() == late["md_dur"].null_count() == late.height
    result, factors = run(closed)
    assert result.skipped.height == 0
    for name in ("monthly", "legs", "quintiles", "weights"):
        table = getattr(result, name)
        assert table["month"].max() == end, name
        assert_frame_equal(table, getattr(open_result, name).filter(pl.col("month") <= end))
    assert factors["month"].max() == end
    assert_frame_equal(factors, open_factors.filter(pl.col("month") <= end))


# --- Properties on random panels ---------------------------------------------------


def _random_panel(seed: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Twelve bonds over ten months, with holes, missing values and defaults."""
    rng = np.random.default_rng(seed)
    rows, signals = [], []
    for number in range(12):
        name = f"b{number:02d}"
        for month in range(1, 11):
            draw = rng.random(6)
            if draw[0] < 0.08:
                continue
            state = "default_evnt" if draw[1] < 0.05 else "standard"
            certain = number < 6  # these keep every portfolio possible
            rows.append(
                _row(
                    name,
                    month,
                    ret=None if draw[2] < 0.05 and not certain else float(rng.normal(0, 0.05)),
                    ret_type="standard" if certain else state,
                    cs=None if draw[3] < 0.3 and not certain else float(rng.uniform(0.01, 0.05)),
                    mcap_e=None if draw[4] < 0.05 and not certain else float(rng.uniform(1, 9)),
                    spd_rel=float(rng.uniform(0, 0.02)),
                )
            )
            if draw[5] >= 0.05 or certain:
                signals.append(
                    {"cusip": name, "month": BASE + month, "signal": float(rng.integers(0, 4))}
                )
    return _panel(rows), pl.DataFrame(signals)


@given(st.integers(0, 10**6))
@settings(max_examples=150, deadline=None)
def test_holdings_keep_their_rules_on_random_panels(seed: int) -> None:
    panel, signal = _random_panel(seed)
    config = _config(quantiles=2, min_bonds=4, dts_groups=2)
    try:
        result = _backtest(panel, signal, config)
    except ValueError as error:
        assert "a leg" in str(error)
        return
    order = np.random.default_rng(seed).permutation(panel.height)
    again = _backtest(panel[order], signal.sample(fraction=1, shuffle=True, seed=1), config)
    assert_frame_equal(again.weights, result.weights)
    assert_frame_equal(again.monthly, result.monthly)

    weights = result.weights.join(
        calendar.forward_returns(panel)
        .with_columns(month=pl.col("month") + 1)
        .select("cusip", "month", "next_ret_vw", "next_tret"),
        on=["cusip", "month"],
        how="left",
    )
    sums = weights.group_by("month", "leg").agg(
        pl.col("weight", "return_weight", "return_weight_bgn").sum()
    )
    for name in ("weight", "return_weight", "return_weight_bgn"):
        held = sums.filter(pl.col("leg") != 0)
        np.testing.assert_allclose(held[name], held["leg"].cast(float), atol=1e-12)
    parts = weights.group_by("month").agg(
        gross=(pl.col("return_weight") * (pl.col("next_ret_vw") - pl.col("next_tret"))).sum(),
        cost=(pl.col("trade").abs() * pl.col("half_spread")).sum(),
    )
    both = result.monthly.join(parts, on="month", suffix="_parts", validate="1:1")
    np.testing.assert_allclose(both["gross"], both["gross_parts"], atol=1e-12)
    np.testing.assert_allclose(both["cost"], both["cost_parts"], atol=1e-12)

    # Replay the carry rule bond by bond over the formation months.
    facts = {(row["cusip"], row["month"]): row for row in panel.to_dicts()}
    holdings = {
        (row["cusip"], row["month"] - 1): row
        for row in result.weights.to_dicts()
        if row["leg"] != 0
    }
    formed = set((result.monthly.filter(universe="ig")["month"] - 1).to_list())
    for cusip in panel["cusip"].unique():
        leg = run = 0
        for month in range(BASE + 1, BASE + 11):
            if month not in formed:
                leg = run = 0
                continue
            fact = facts.get((cusip, month))
            now = holdings.get((cusip, month))
            due = (
                leg != 0
                and fact is not None
                and fact["ret_type"] == "standard"
                and not fact["eligible"]
                and run < sorts.CARRY_MONTHS
            )
            if due:
                assert now is not None and now["carried"] and now["leg"] == leg
            elif now is not None:
                assert not now["carried"] and fact["eligible"] and fact["mcap_e"] is not None
            run = run + 1 if due else 0
            leg = now["leg"] if now else 0


# --- C83: factors -----------------------------------------------------------------


def test_C83_factors_by_hand_and_a_portfolio_of_half_the_carry_factor() -> None:
    rng = np.random.default_rng(1)
    names = [f"b{i}" for i in range(10)]
    months = 8
    returns = rng.normal(0.004, 0.03, (10, months))
    treasury = rng.normal(0.002, 0.01, months)
    mcap = rng.uniform(50, 500, (10, months))
    rows = [
        _row(
            name,
            month + 1,
            ret=float(returns[i, month]),
            tret=float(treasury[month]),
            mcap_e=float(mcap[i, month]),
            cs=0.01 + 0.002 * i,  # b8, b9 are the widest, b0, b1 the tightest
        )
        for i, name in enumerate(names)
        for month in range(months)
    ]
    book = sorts.prepare(_panel(rows), _config(quantiles=5, min_bonds=10))
    factors = sorts.factors(book)
    market = factors.filter(universe="ig", factor="market").sort("month")
    carry = factors.filter(universe="ig", factor="carry").sort("month")
    assert factors.filter(universe="hy").height == 0
    assert market["month"].to_list() == [BASE + m for m in range(2, months + 1)]

    excess = returns - treasury
    for formation in range(months - 1):
        weight = mcap[:, formation]
        earned = excess[:, formation + 1]
        by_hand = float(np.sum(weight * earned) / weight.sum())
        assert market["ret"][formation] == pytest.approx(by_hand, abs=1e-15)
        top = np.sum(weight[8:] * earned[8:]) / weight[8:].sum()
        bottom = np.sum(weight[:2] * earned[:2]) / weight[:2].sum()
        assert carry["ret"][formation] == pytest.approx(float(top - bottom), abs=1e-15)

    portfolio = 0.5 * carry["ret"].to_numpy()
    design = np.column_stack([np.ones(months - 1), market["ret"], carry["ret"]])
    fit = OLS(portfolio, design).fit()
    assert fit.params[0] == pytest.approx(0.0, abs=1e-10)
    assert fit.params[1] == pytest.approx(0.0, abs=1e-10)
    assert fit.params[2] == pytest.approx(0.5, abs=1e-10)


# --- Costs ------------------------------------------------------------------------


def test_costs_functions() -> None:
    weights = np.array([0.25, 0.75])
    np.testing.assert_allclose(costs.drift(weights, np.array([1.0, 0.0])), [0.4, 0.6])
    np.testing.assert_allclose(costs.drift(weights, np.array([np.nan, 0.2])), weights)
    np.testing.assert_allclose(costs.drift(weights, np.array([np.nan, np.nan])), weights)
    trades = np.array([0.5, -0.5, 0.0])
    assert costs.turnover(trades) == 0.5
    assert costs.trading_cost(trades, np.array([0.01, 0.02, np.nan])) == pytest.approx(0.015)
    for bad in (np.nan, -0.01):
        with pytest.raises(ValueError, match="half-spread"):
            costs.trading_cost(trades, np.array([bad, 0.02, 0.01]))
    with pytest.raises(ValueError, match="break even"):
        costs.break_even_multiplier(trades, np.zeros(3))
