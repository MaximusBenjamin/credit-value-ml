"""The main result on the artificial panel: every column rebuilt from plain backtests,
and the run that reads saved signals and writes the tables."""

import hashlib
import json
import logging
import math
import re
from collections.abc import Mapping
from dataclasses import asdict, astuple, replace
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal
from scipy.stats import t as student_t

from cvml import checkpoint, run_signals
from cvml.config import Month, load_config
from cvml.data import calendar, manifest
from cvml.data.panel import build_panel
from cvml.evaluate import decompose, main_result
from cvml.evaluate.compare import PARTS, sharpe_difference, verdict
from cvml.portfolio import sorts
from cvml.synthetic import SyntheticSettings, generate

KEYS = ["cusip", "month"]
UNIVERSES = {"ig": False, "hy": True}
MODELS = ("l0", "l1", "m1", "m2")
SIX = (*MODELS, "val_ipr_dts", "val_hz_dts")
# How far each model's signal is from the planted mispricing.
NOISE = {"l0": 0.5, "l1": 0.4, "m1": 0.05, "m2": 0.1}
SPLIT = (*PARTS, "costs")
ROOT = math.sqrt(12)


@pytest.fixture(autouse=True)
def closed_holdout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(calendar, "HOLDOUT_RECORD", tmp_path / "HOLDOUT_OPENED.json")


@cache
def _world(mispricing_sd: float = 0.15) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """A panel of six years, the planted mispricing of its rows and its return parts.

    Some rows lack a published signal or a market value, and some change their
    IG or HY flag for a month: the artificial panel has none of these itself.
    """
    settings = SyntheticSettings(n_issuers=300, n_months=72, mispricing_sd=mispricing_sd)
    data = generate(settings, seed=1)
    with TemporaryDirectory() as folder:
        data.panel.write_parquet(Path(folder) / "panel.parquet")
        data.daily.write_parquet(Path(folder) / "daily.parquet")
        panel = build_panel(Path(folder) / "panel.parquet")

        row = pl.int_range(pl.len())
        flip = row % 97 == 0
        panel = panel.with_columns(
            val_ipr_dts=pl.when(row % 13 != 0).then("val_ipr_dts"),
            val_hz_dts=pl.when(row % 17 != 0).then("val_hz_dts"),
            mcap_e=pl.when(row % 211 != 0).then("mcap_e"),
            hy=pl.when(flip).then(~pl.col("hy")).otherwise("hy"),
        )
        parts = decompose.bond_parts(panel, daily_path=Path(folder) / "daily.parquet")

    truth = data.truth.select(pl.col("cusip").cast(pl.String), "date", "mispricing")
    rows = (
        panel.with_columns(pl.col("cusip").cast(pl.String))
        .join(truth, on=["cusip", "date"], validate="1:1", maintain_order="left")
        .select(*KEYS, "mispricing")
    )
    return panel, rows, parts


@cache
def _book(mispricing_sd: float = 0.15) -> sorts.Book:
    return sorts.prepare(_world(mispricing_sd)[0])


def _signals(mispricing_sd: float = 0.15) -> dict[str, pl.DataFrame]:
    rows = _world(mispricing_sd)[1]
    return {
        name: rows.select(
            *KEYS,
            signal=pl.col("mispricing")
            + pl.Series(np.random.default_rng(seed).normal(0, NOISE[name], rows.height)),
        )
        for seed, name in enumerate(MODELS)
    }


@cache
def _result(mispricing_sd: float = 0.15) -> main_result.MainResult:
    panel, _, parts = _world(mispricing_sd)
    signals = _signals(mispricing_sd)
    return main_result.main_result(_book(mispricing_sd), panel, signals, parts)


def _run(signals: Mapping[str, pl.DataFrame], panel: pl.DataFrame | None = None):
    original, _, parts = _world()
    return main_result.main_result(_book(), original if panel is None else panel, signals, parts)


# The same things, computed here.


@cache
def _sets() -> dict[str, pl.DataFrame]:
    """The bond-months of each set: ``cusip``, ``month``, ``hy`` and every signal."""
    panel, rows, _ = _world()
    months = rows["month"].unique()
    wide = _book().rows.filter(pl.col("eligible") & pl.col("month").is_in(months.implode()))
    wide = wide.select(*KEYS, "hy")
    for name, table in _signals().items():
        wide = wide.join(table.rename({"signal": name}), on=KEYS, how="left")
    published = panel.select(pl.col("cusip").cast(pl.String), "month", *SIX[4:])
    wide = wide.join(published, on=KEYS, how="left")
    return {"all": wide, "published": wide.drop_nulls(["val_ipr_dts", "val_hz_dts"])}


def _members(bonds: str, only: str = "everything") -> pl.DataFrame:
    """The set, or what is left of it in one of the repeated settings."""
    members = _sets()[bonds]
    panel = _world()[0].with_columns(pl.col("cusip").cast(pl.String))
    if only == "non_callable":
        members = members.join(panel.filter(call=0), on=KEYS, how="semi")
    if only == "same_rating_flag":
        earlier = zip(panel["cusip"], panel["month"] + 1, strict=True)
        before = dict(zip(earlier, panel["hy"], strict=True))
        keys = zip(members["cusip"], members["month"], members["hy"], strict=True)
        members = members.filter(pl.Series([before.get((c, m), hy) == hy for c, m, hy in keys]))
    return members


@cache
def _backtest(
    bonds: str, name: str, weighting: str = "value", only: str = "everything"
) -> sorts.Backtest:
    signal = _members(bonds, only).select(*KEYS, signal=name)
    return sorts.backtest(_book(), signal, weighting=weighting)


def _net(bonds: str, name: str, universe: str, column: str = "ret", **options) -> np.ndarray:
    monthly = _backtest(bonds, name, **options).monthly.filter(universe=universe)
    return monthly[column].to_numpy()


def _ewc(values: np.ndarray) -> tuple[float, int]:
    """Standard error of the mean and degrees of freedom of the cosine test."""
    n = len(values)
    nu = int(np.floor(0.4 * np.cbrt(n * n)))
    t = np.arange(1, n + 1)
    squares = [
        (math.sqrt(2 / n) * np.sum(values * np.cos(np.pi * j * (t - 0.5) / n))) ** 2
        for j in range(1, nu + 1)
    ]
    return math.sqrt(np.mean(squares) / n), nu


def _sharpe(values: np.ndarray) -> float:
    return float(values.mean() / values.std(ddof=1))


def _psi(values: np.ndarray) -> np.ndarray:
    z = (values - values.mean()) / values.std(ddof=1)
    return z - _sharpe(values) / 2 * (z**2 - 1)


def _test_of_gap(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    difference = (_sharpe(a) - _sharpe(b)) * ROOT
    error, nu = _ewc(_psi(a) - _psi(b))
    error *= ROOT
    half = student_t.ppf(0.975, nu) * error
    return {
        "sharpe_arm": _sharpe(a) * ROOT,
        "sharpe_against": _sharpe(b) * ROOT,
        "difference": difference,
        "standard_error": error,
        "t_stat": difference / error,
        "p_value": 2 * student_t.sf(abs(difference / error), nu),
        "ci_low": difference - half,
        "ci_high": difference + half,
    }


def _newey_west_t(values: np.ndarray, lags: int = 12) -> float:
    n = len(values)
    error = values - values.mean()
    variance = np.sum(error**2) / n
    for lag in range(1, lags + 1):
        variance += 2 * (1 - lag / (lags + 1)) * np.sum(error[lag:] * error[:-lag]) / n
    return float(values.mean() / math.sqrt(variance / n))


def _sharpe_parts(bonds: str, name: str, universe: str) -> dict[str, float]:
    """The net Sharpe ratio per year by part of the return, and the costs."""
    result = _backtest(bonds, name)
    held = result.weights.filter(universe=universe).join(_world()[2], on=KEYS, how="left")
    monthly = held.group_by("month").agg(
        (pl.col(part).fill_null(0) * pl.col("return_weight")).sum() for part in PARTS
    )
    monthly = monthly.sort("month")
    net = _net(bonds, name, universe)
    scale = ROOT / net.std(ddof=1)
    parts = {part: float(monthly[part].mean()) * scale for part in PARTS}
    return parts | {"costs": -float(_net(bonds, name, universe, "cost").mean()) * scale}


def _market(universe: str) -> dict[int, float]:
    """The return of every eligible bond, by the month it is earned."""
    held = _book().rows.filter(
        pl.col("eligible")
        & (pl.col("hy") == UNIVERSES[universe])
        & pl.col("mcap").is_not_null()
        & pl.col("excess").is_not_null()
    )
    found = held.group_by("month").agg(
        ret=(pl.col("excess") * pl.col("mcap")).sum() / pl.col("mcap").sum()
    )
    return {month + 1: ret for month, ret in found.iter_rows()}


def _numbers(evidence: Mapping[str, object]) -> list[object]:
    """Everything the verdict reads, in one flat list."""

    def flat(value: object) -> list[object]:
        return [x for part in value for x in flat(part)] if isinstance(value, tuple) else [value]

    return [x for universe in sorted(evidence) for x in flat(astuple(evidence[universe]))]


def _digest(keys: pl.DataFrame) -> str:
    lines = sorted(keys.select(KEYS).iter_rows())
    return hashlib.sha256("\n".join(f"{c},{m}" for c, m in lines).encode()).hexdigest()


def _one(table: pl.DataFrame, **where: str) -> dict[str, object]:
    return table.row(
        by_predicate=pl.all_horizontal(pl.col(k) == v for k, v in where.items()), named=True
    )


def test_every_column_of_the_main_table_by_hand() -> None:
    table = _result().main

    assert table.height == 2 * (4 + 6)
    for universe, high_yield in UNIVERSES.items():
        market = _market(universe)
        for bonds, names in (("all", MODELS), ("published", SIX)):
            members = _sets()[bonds].filter(hy=high_yield)
            for name in names:
                row = _one(table, universe=universe, bonds=bonds, model=name)
                result = _backtest(bonds, name)
                monthly = result.monthly.filter(universe=universe)
                gross, net, cost = (monthly[c].to_numpy() for c in ("gross", "ret", "cost"))
                weights = result.weights.filter(universe=universe)
                months = weights.group_by("month").agg(
                    turnover=pl.col("trade").abs().sum() / 2,
                    cost=(pl.col("trade").abs() * pl.col("half_spread").fill_nan(0)).sum(),
                )
                months = months.sort("month")
                assert months["cost"].to_numpy() == pytest.approx(cost)
                n = len(net)
                error, nu = _ewc(net - net.mean())
                adjusted = (net.mean() / error) / math.sqrt(n) * math.sqrt(2 / nu)
                adjusted *= math.gamma(nu / 2) / math.gamma((nu - 1) / 2)
                half = student_t.ppf(0.975, nu) * _ewc(_psi(net))[0]
                volatility = net.std(ddof=1) * ROOT
                earned = [market[month] for month in monthly["month"]]
                no_return = weights.filter(pl.col("leg") != 0).join(
                    _book().rows.filter(pl.col("excess").is_null()),
                    left_on=["cusip", pl.col("month") - 1],
                    right_on=KEYS,
                    how="semi",
                )
                expected = {
                    "n_months": n,
                    "bond_months": members.height,
                    "unscored_bond_months": 0,
                    "gross_return": gross.mean() * 12,
                    "net_return_0.5x": (gross - 0.5 * cost).mean() * 12,
                    "net_return_1x": (gross - cost).mean() * 12,
                    "net_return_2x": (gross - 2 * cost).mean() * 12,
                    "volatility": volatility,
                    "sharpe": _sharpe(net) * ROOT,
                    "sharpe_adjusted": adjusted * ROOT,
                    "sharpe_ci_low": (_sharpe(net) - half) * ROOT,
                    "sharpe_ci_high": (_sharpe(net) + half) * ROOT,
                    "newey_west_t": _newey_west_t(net),
                    "turnover": months["turnover"].mean(),
                    "break_even_cost": gross.mean() / cost.mean(),
                    "leverage_for_target_volatility": 0.05 / volatility,
                    "long_minus_universe": (monthly["long"].to_numpy() - earned).mean() * 12,
                    "short_minus_universe": (monthly["short"].to_numpy() - earned).mean() * 12,
                    "not_bought": members.join(
                        _book().rows.filter(pl.col("mcap").is_null()), on=KEYS, how="semi"
                    ).height,
                    "without_return": no_return.height,
                    **_sharpe_parts(bonds, name, universe),
                }
                for column, value in expected.items():
                    assert row[column] == pytest.approx(value, rel=1e-9, abs=1e-12), column
                assert row["keys_sha256"] == _digest(members)
                assert sum(row[part] for part in SPLIT) == pytest.approx(row["sharpe"])
                assert set(row) == {*expected, "universe", "bonds", "model", "keys_sha256"}
    # The planted rows are there to be counted.
    assert table["not_bought"].sum() > 0
    assert table["without_return"].sum() > 0


COMPARED = (
    ("all", "m1", "l1"),
    ("all", "m2", "l1"),
    ("published", "m1", "val_ipr_dts"),
    ("published", "m1", "l1"),
)


@pytest.mark.parametrize("universe", UNIVERSES)
@pytest.mark.parametrize(("bonds", "arm", "against"), COMPARED)
def test_every_column_of_a_comparison_by_hand(
    universe: str, bonds: str, arm: str, against: str
) -> None:
    row = _one(
        _result().comparison,
        universe=universe,
        bonds=bonds,
        arm=arm,
        against=against,
        setting="main",
    )
    a, b = (_net(bonds, name, universe) for name in (arm, against))
    members = _sets()[bonds].filter(hy=UNIVERSES[universe])
    split_a, split_b = (_sharpe_parts(bonds, name, universe) for name in (arm, against))

    months = _backtest(bonds, arm).monthly.filter(universe=universe)["month"]
    factors = sorts.factors(_book()).filter(universe=universe)
    market, carry = (
        factors.filter(factor=f).join(pl.DataFrame(months), on="month", how="semi").sort("month")
        for f in ("market", "carry")
    )
    design = np.column_stack([np.ones(len(a)), market["ret"], carry["ret"]])
    gap = a / a.std(ddof=1) - b / b.std(ddof=1)
    beta = np.linalg.lstsq(design, gap, rcond=None)[0]
    influence = np.linalg.solve(design.T @ design / len(a), design.T)[0] * (gap - design @ beta)
    error, nu = _ewc(influence)
    half = student_t.ppf(0.975, nu) * error

    scaled_a, scaled_b = (
        np.array([series[t] / series[t - 36 : t].std(ddof=1) for t in range(36, len(series))])
        for series in (a, b)
    )
    trailing = _test_of_gap(scaled_a, scaled_b)

    sides = [_backtest(bonds, name).returns(universe) for name in (arm, against)]
    edge = sharpe_difference(*sides, _book().config).smallest_detectable_edge
    expected = {
        "bond_months": members.height,
        "ranked_bond_months": members.height,
        "n_months": len(a),
        **_test_of_gap(a, b),
        "smallest_detectable_edge": edge,
        "raw_return_gap_not_at_equal_risk": (a - b).mean() * 12,
        **{part: split_a[part] - split_b[part] for part in SPLIT},
        "intercept": beta[0] * ROOT,
        "intercept_ci_low": (beta[0] - half) * ROOT,
        "intercept_ci_high": (beta[0] + half) * ROOT,
        "market_exposure": beta[1],
        "carry_exposure": beta[2],
        "trailing_months": len(a) - 36,
        "trailing_difference": trailing["difference"],
        "trailing_ci_low": trailing["ci_low"],
        "trailing_ci_high": trailing["ci_high"],
    }
    for column, value in expected.items():
        assert row[column] == pytest.approx(value, rel=1e-9, abs=1e-12), column
    assert row["keys_sha256"] == _digest(members)
    assert sum(row[part] for part in SPLIT) == pytest.approx(row["difference"])


@pytest.mark.parametrize("universe", UNIVERSES)
@pytest.mark.parametrize(
    ("setting", "column", "options"),
    [
        ("next_month", "ret_bgn", {}),
        ("equal_weights", "ret", {"weighting": "equal"}),
        ("non_callable", "ret", {"only": "non_callable"}),
        ("same_rating_flag", "ret", {"only": "same_rating_flag"}),
    ],
)
def test_every_repeat_of_the_primary_comparison_by_hand(
    universe: str, setting: str, column: str, options: dict[str, str]
) -> None:
    table = _result().comparison
    row = _one(table, universe=universe, setting=setting)
    a, b = (_net("all", name, universe, column, **options) for name in ("m1", "l1"))

    assert (row["arm"], row["against"], row["bonds"]) == ("m1", "l1", "all")
    members = _sets()["all"].filter(hy=UNIVERSES[universe])
    ranked = _members("all", options.get("only", "everything")).filter(hy=UNIVERSES[universe])
    assert (row["bond_months"], row["keys_sha256"]) == (members.height, _digest(members))
    assert row["ranked_bond_months"] == ranked.height
    assert (ranked.height < members.height) == ("only" in options)
    assert row["n_months"] == len(a)
    if universe == "hy" and setting == "non_callable":
        # Too few high-yield bonds are not callable to form any portfolio.
        assert (len(a), row["difference"], row["p_value"]) == (0, None, None)
    else:
        for name, value in _test_of_gap(a, b).items():
            assert row[name] == pytest.approx(value, rel=1e-9), name
        assert row["raw_return_gap_not_at_equal_risk"] == pytest.approx((a - b).mean() * 12)
    assert row["intercept"] is None
    assert row["verdict"] is None


CONDITIONS = (
    "significant_gap",
    "profitable_after_costs",
    "not_just_carry",
    "not_just_exposure",
    "positive_in_holdout",
    "positive_next_month",
)


def test_the_verdict_and_its_conditions_by_hand() -> None:
    result = _result()
    primary = result.comparison.filter(
        pl.col("setting") == "main", bonds="all", arm="m1", against="l1"
    )
    rows = {row["universe"]: row for row in primary.iter_rows(named=True)}
    low, high = sorted(rows, key=lambda u: rows[u]["p_value"])
    holm = {low: min(1.0, 2 * rows[low]["p_value"])}
    holm[high] = max(holm[low], rows[high]["p_value"])

    for universe, row in rows.items():
        next_month = _one(result.comparison, universe=universe, setting="next_month")
        m1 = _one(result.main, universe=universe, bonds="all", model="m1")
        from_prices = row["spread_change"] + row["default_missing"]
        assert row["p_value_holm"] == pytest.approx(holm[universe])
        assert row["verdict"] == "pending holdout"
        assert row["significant_gap"] == (row["difference"] > 0 and holm[universe] <= 0.05)
        assert row["profitable_after_costs"] == (m1["sharpe"] > 0)
        assert row["not_just_carry"] == (from_prices > 0 and from_prices + row["unexplained"] > 0)
        assert row["not_just_exposure"] == (row["intercept"] > 0)
        assert row["positive_in_holdout"] is None
        assert row["positive_next_month"] == (next_month["difference"] > 0)
        failed = [name for name in CONDITIONS if row[name] is False]
        assert row["failed_conditions"] == ("; ".join(failed) or None)
        # Without one of these the rule gives this verdict for any holdout.
        needed = ("significant_gap", "profitable_after_costs", "positive_next_month")
        open_still = all(row[name] for name in needed)
        expected = None if open_still else "No detectable edge"
        assert row["verdict_whatever_the_holdout"] == expected
        evidence = result.evidence[universe]
        assert evidence.development.difference == row["difference"]
        # Otherwise condition 6 could read the ordinary return and nothing would show.
        assert abs(next_month["difference"] - row["difference"]) > 1e-6
        assert evidence.next_month.difference == pytest.approx(next_month["difference"])
        assert evidence.parts.a.total == pytest.approx(m1["sharpe"])
        assert evidence.adjusted.intercept == pytest.approx(row["intercept"])
    # Planted mispricing, seen with less noise by M1: the gap has the right sign.
    assert all(row["difference"] > 0 for row in rows.values())
    assert any(row["significant_gap"] for row in rows.values())
    others = result.comparison.filter(~((pl.col("bonds") == "all") & (pl.col("against") == "l1")))
    assert others["verdict"].null_count() == others.height


def test_the_monthly_table_is_that_of_the_backtests() -> None:
    monthly = _result().monthly

    for bonds, names in (("all", MODELS), ("published", SIX)):
        for name in names:
            found = monthly.filter(bonds=bonds, model=name).drop("bonds", "model")
            expected = _backtest(bonds, name).monthly.select(found.columns)
            assert_frame_equal(found.sort("universe", "month"), expected)


def test_C51_every_row_and_both_sides_of_a_set_have_the_same_bonds() -> None:
    result = _result()
    columns = ["universe", "bonds", "bond_months", "keys_sha256"]
    sets = pl.concat([result.main.select(columns), result.comparison.select(columns)]).unique()

    assert sets.height == 4
    for universe in UNIVERSES:
        counts = dict(sets.filter(universe=universe).select("bonds", "bond_months").iter_rows())
        assert 0 < counts["published"] < counts["all"]
    inside = _sets()["published"].join(_sets()["all"], on=KEYS, how="anti")
    assert inside.height == 0


@pytest.mark.parametrize("change", ["removed", "changed"])
def test_the_published_signals_move_nothing_on_all_bonds(change: str) -> None:
    panel = _world()[0]
    value = pl.lit(None, pl.Float32) if change == "removed" else -pl.col("val_ipr_dts")
    other = _run(_signals(), panel.with_columns(val_ipr_dts=value, val_hz_dts=value))
    result = _result()

    # Sums over holdings are added in no fixed order, so the last digits can differ.
    for name in ("main", "comparison", "monthly"):
        found, expected = (getattr(r, name).filter(bonds="all") for r in (other, result))
        assert_frame_equal(found, expected, rel_tol=0, abs_tol=1e-12)
    assert _numbers(other.evidence) == pytest.approx(_numbers(result.evidence), abs=1e-12)
    published = other.comparison.filter(bonds="published", arm="m1", against="val_ipr_dts")
    if change == "removed":
        assert published["bond_months"].to_list() == [0, 0]
        assert published["difference"].null_count() == 2
    else:
        before = result.comparison.filter(bonds="published", arm="m1", against="val_ipr_dts")
        assert (published["difference"] != before["difference"]).all()


def test_the_same_signal_for_both_models_gives_no_gap() -> None:
    signals = _signals()
    signals |= {"l1": signals["m1"], "m2": signals["m1"]}
    comparison = _run(signals).comparison

    twins = comparison.filter(pl.col("against") == "l1")
    for column in ("difference", "raw_return_gap_not_at_equal_risk"):
        assert set(twins[column].drop_nulls()) == {0.0}
    main = twins.filter(setting="main")
    for column in (*SPLIT, "intercept", "market_exposure", "carry_exposure"):
        assert main[column].abs().max() <= 1e-12, column
    assert set(main["trailing_difference"]) == {0.0}
    assert set(main["p_value"]) == {1.0}
    primary = main.filter(bonds="all", arm="m1")
    assert primary["verdict"].to_list() == ["pending holdout"] * 2
    assert primary["significant_gap"].to_list() == [False, False]
    other = comparison.filter(against="val_ipr_dts")
    assert (other["difference"] != 0).all()


def test_without_planted_mispricing_no_gap_is_significant() -> None:
    result = _result(0.0)

    primary = result.comparison.filter(pl.col("verdict").is_not_null())
    assert primary["significant_gap"].to_list() == [False, False]
    assert result.main.height == 20


def test_a_model_that_misses_a_bond_another_scores_is_an_error() -> None:
    signals = _signals()
    bond = _sets()["all"].row(100, named=True)
    one = (pl.col("cusip") == bond["cusip"]) & (pl.col("month") == bond["month"])
    signals["m2"] = signals["m2"].filter(~one)

    with pytest.raises(ValueError, match="m2 misses 1 eligible bond-months"):
        _run(signals)


def test_a_bond_no_model_scores_is_counted() -> None:
    bond = _sets()["published"].row(100, named=True)
    one = (pl.col("cusip") == bond["cusip"]) & (pl.col("month") == bond["month"])
    signals = {name: table.filter(~one) for name, table in _signals().items()}
    table = _run(signals).main
    before = _result().main

    universe = "hy" if bond["hy"] else "ig"
    for bonds in ("all", "published"):
        found = _one(table, universe=universe, bonds=bonds, model="m1")
        expected = _one(before, universe=universe, bonds=bonds, model="m1")
        assert found["unscored_bond_months"] == 1
        assert found["bond_months"] == expected["bond_months"] - 1
        assert found["keys_sha256"] != expected["keys_sha256"]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda s: s.pop("m2"), "expected the models"),
        (lambda s: s.update(val_ipr_dts=s["m1"]), "expected the models"),
        (
            lambda s: s.update(
                l0=s["l0"].with_columns(pl.col("month") + 1000),
            ),
            "l0: .* signals have no bond-month",
        ),
    ],
)
def test_wrong_signals_are_refused(change, message: str) -> None:
    signals = _signals()
    change(signals)

    with pytest.raises(ValueError, match=message):
        _run(signals)


# --- main(): from saved signals to the files ---------------------------------

COMMIT = "c0ffee000000"
TABLES = ("comparison.csv", "main.csv", "monthly_long_short.csv")
ARMS = {"l0": "month", "l1": "b", "m1": "b", "m2": "b"}
# A world that covers both periods, with enough bonds of both kinds in every month.
LONG = SyntheticSettings(
    n_issuers=400, n_months=218, first_month=Month(2007, 10), hy_share=0.5, default_rate_hy=0.01
)
FOLDERS = {"development": "dev", "holdout": "holdout"}
# In the holdout the two models of the primary comparison change places.
NOISE_OF = {"development": NOISE, "holdout": {**NOISE, "m1": NOISE["l1"], "l1": NOISE["m1"]}}
_RAW = TemporaryDirectory()


@cache
def _raw() -> tuple[Path, Path, pl.DataFrame]:
    """The long world's panel and daily files, and the planted mispricing of its rows."""
    data = generate(LONG, seed=2)
    panel, daily = Path(_RAW.name) / "panel.parquet", Path(_RAW.name) / "daily.parquet"
    data.panel.write_parquet(panel)
    data.daily.write_parquet(daily)
    truth = data.truth.select(pl.col("cusip").cast(pl.String), "date", "mispricing")
    return panel, daily, truth


def _planted(panel: pl.DataFrame, period: str) -> dict[str, pl.DataFrame]:
    """``cusip``, ``month``, ``hy`` and ``signal`` of each model, on the eligible bonds
    of the formation months of ``period``."""
    months = run_signals.formation_months(period)
    rows = (
        panel.with_columns(pl.col("cusip").cast(pl.String))
        .filter("eligible", pl.col("month").is_in(months))
        .join(_raw()[2], on=["cusip", "date"], validate="1:1", maintain_order="left")
    )
    return {
        name: rows.select(
            *KEYS,
            "hy",
            signal=pl.col("mispricing")
            + pl.Series(np.random.default_rng(seed).normal(0, NOISE_OF[period][name], rows.height)),
        )
        for seed, name in enumerate(MODELS)
    }


def _save(root: Path, period: str, signals: Mapping[str, pl.DataFrame]) -> None:
    """The signals as the run leaves them: a unit per arm, universe and month, and
    ``signals.json`` below ``root/results``, which names them."""
    key = checkpoint.Key(COMMIT, "settings", "input", "folds")
    stage = f"t18/{COMMIT}/run/signals-{period}"
    for name, protocol in ARMS.items():
        for universe, high_yield in UNIVERSES.items():
            for month in run_signals.formation_months(period):
                unit = f"{name}/{protocol}/{universe}/{run_signals.month_text(month)}"
                table = signals[name].filter(hy=high_yield, month=month)
                checkpoint.write_unit(
                    root / "out" / stage / unit, key, {"signal": table.drop("hy")}
                )
    listing = {
        "period": period,
        "stages": {"signals": {"root": stage, "key": asdict(key)}},
        "signals": {f"{name}/{protocol}": "signals" for name, protocol in ARMS.items()},
        "trials": {},
    }
    folder = root / "results" / FOLDERS[period]
    folder.mkdir(parents=True)
    (folder / "signals.json").write_text(json.dumps(listing))


def _main(root: Path, period: str, *argv: str) -> int:
    panel, daily, _ = _raw()
    return main_result.main(
        argv,
        panel_file=panel,
        derived=root / "derived",
        daily_path=daily,
        listing_dir=root / "results" / FOLDERS[period],
        job_dir=root / "out" / "t19b" / COMMIT,
    )


def _written(root: Path, period: str) -> Path:
    return root / "out" / "t19b" / COMMIT / "results" / FOLDERS[period]


def _direct(panel: pl.DataFrame, signals: Mapping[str, pl.DataFrame]) -> main_result.MainResult:
    """The same from tables in memory."""
    parts = decompose.bond_parts(panel, daily_path=_raw()[1])
    models = {name: table.drop("hy") for name, table in signals.items()}
    return main_result.main_result(sorts.prepare(panel), panel, models, parts)


def _assert_table(path: Path, expected: pl.DataFrame) -> None:
    """``path`` holds ``expected``, its numbers with 10 decimals."""
    rounded = path.parent.parent / f"expected-{path.name}"
    expected.write_csv(rounded, float_precision=10)
    found, wanted = (pl.read_csv(p, infer_schema_length=None) for p in (path, rounded))
    # Two runs can differ in the last bit, so a rounding can go either way.
    assert_frame_equal(found, wanted, rel_tol=0, abs_tol=2e-10)
    decimals = [
        len(text.partition(".")[2])
        for line in path.read_text().splitlines()[1:]
        for text in line.split(",")
        if re.fullmatch(r"-?\d+\.\d+", text)
    ]
    assert decimals and set(decimals) == {10}


def _as_text(monthly: pl.DataFrame) -> pl.DataFrame:
    return monthly.with_columns(
        month=pl.Series([run_signals.month_text(m) for m in monthly["month"]])
    )


def test_main_writes_the_three_tables_from_the_saved_signals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("CVML_COMMIT", COMMIT)
    panel = build_panel(_raw()[0])
    signals = _planted(panel, "development")
    _save(tmp_path, "development", signals)

    with caplog.at_level(logging.INFO, logger=main_result.__name__):
        assert _main(tmp_path, "development") == 0

    folder, expected = _written(tmp_path, "development"), _direct(panel, signals)
    assert sorted(path.name for path in folder.iterdir()) == list(TABLES)
    _assert_table(folder / "main.csv", expected.main)
    _assert_table(folder / "comparison.csv", expected.comparison)
    _assert_table(folder / "monthly_long_short.csv", _as_text(expected.monthly))
    months = pl.read_csv(folder / "monthly_long_short.csv")["month"]
    assert (months.min(), months.max(), months.n_unique()) == ("2008-01", "2018-12", 132)
    logged = [r.getMessage() for r in caplog.records if r.getMessage().startswith("verdict")]
    assert logged == ["verdict ig: pending holdout", "verdict hy: pending holdout"]


@pytest.fixture
def opened(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fields = {"commit": "c", "opened_at": "now", "approved_by": "test"}
    record = tmp_path / "record.json"
    record.write_text(json.dumps({**fields, "settings_hash": calendar.settings_hash()}))
    monkeypatch.setattr(calendar, "HOLDOUT_RECORD", record)


@pytest.mark.usefixtures("opened")
def test_main_in_the_holdout_judges_with_both_periods(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CVML_COMMIT", COMMIT)
    panel = build_panel(_raw()[0])
    signals = {period: _planted(panel, period) for period in FOLDERS}
    for period, tables in signals.items():
        _save(tmp_path, period, tables)

    assert _main(tmp_path, "holdout", "--period", "holdout") == 0

    folder = _written(tmp_path, "holdout")
    before, after = (_direct(panel, signals[period]) for period in FOLDERS)
    months = pl.read_csv(folder / "monthly_long_short.csv")["month"]
    assert (months.min(), months.max(), months.n_unique()) == ("2019-01", "2025-11", 83)
    _assert_table(folder / "main.csv", after.main)
    _assert_table(folder / "monthly_long_short.csv", _as_text(after.monthly))

    judged = verdict(
        {
            universe: replace(found, holdout=after.evidence[universe].development)
            for universe, found in before.evidence.items()
        },
        load_config(),
    )
    found = pl.read_csv(folder / "comparison.csv", infer_schema_length=None)
    rows = found.filter(pl.col("verdict").is_not_null())
    assert rows.select("universe", "arm", "against", "setting", "bonds").rows() == [
        (universe, "m1", "l1", "main", "all") for universe in UNIVERSES
    ]
    for row in rows.iter_rows(named=True):
        universe = row["universe"]
        holdout_gap = after.evidence[universe].development.difference
        assert holdout_gap < 0 < before.evidence[universe].development.difference
        # The row describes the holdout months; the rule also reads the earlier ones.
        assert row["difference"] == pytest.approx(holdout_gap, abs=1e-9)
        assert row["n_months"] == 83
        assert row["verdict"] == str(judged[universe].verdict) != "pending holdout"
        assert row["p_value_holm"] == pytest.approx(judged[universe].adjusted_p_value, abs=1e-9)
        for condition, holds in judged[universe].conditions.items():
            assert row[condition.name.lower()] == holds, condition
        assert row["positive_in_holdout"] is False
        assert "positive_in_holdout" in row["failed_conditions"].split("; ")
        assert row["significant_gap"] is True  # of the development period
    # Everything but the verdict is that of the holdout months.
    others = ["verdict", "p_value_holm", *CONDITIONS]
    others += ["failed_conditions", "verdict_whatever_the_holdout"]
    rounded = tmp_path / "comparison-holdout.csv"
    after.comparison.write_csv(rounded, float_precision=10)
    expected = pl.read_csv(rounded, infer_schema_length=None)
    assert_frame_equal(found.drop(others), expected.drop(others), rel_tol=0, abs_tol=2e-10)


def test_main_refuses_the_holdout_while_it_is_locked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(main_result, "load_panel", lambda *a: pytest.fail("the panel was read"))
    with pytest.raises(SystemExit) as stopped:
        _main(tmp_path, "holdout", "--period", "holdout")
    assert stopped.value.code == 2 and "locked" in capsys.readouterr().err
    assert not _written(tmp_path, "holdout").exists()


def test_main_writes_nothing_when_a_signal_is_not_finished(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CVML_COMMIT", COMMIT)
    _save(tmp_path, "development", _planted(build_panel(_raw()[0]), "development"))
    unit = tmp_path / "out" / "t18" / COMMIT / "run" / "signals-development" / "m2/b/hy/2018-11"
    (unit / checkpoint.MARK).unlink()
    with pytest.raises(checkpoint.CheckpointError):
        _main(tmp_path, "development")
    assert not _written(tmp_path, "development").exists()


def test_main_stops_when_the_raw_files_fail_their_check(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[list[str]] = []
    monkeypatch.setattr(manifest, "main", lambda argv: asked.append(argv) or 1)
    monkeypatch.setattr(main_result, "load_panel", lambda *a: pytest.fail("the panel was read"))
    assert main_result.main([]) == 1
    assert asked == [["verify"]]


# --- C105: months with too few bonds -----------------------------------------


def _formed(period: str, where: str) -> list[int]:
    """Three formation months of ``period``: in the middle, the last or the first."""
    months = run_signals.formation_months(period)
    return {"middle": months[30:33], "last": months[-3:], "first": months[:3]}[where]


@cache
def _long() -> tuple[pl.DataFrame, sorts.Book, pl.DataFrame, dict[str, pl.DataFrame]]:
    """The long world with its holdout signals. Only with the holdout opened."""
    panel = build_panel(_raw()[0])
    parts = decompose.bond_parts(panel, daily_path=_raw()[1])
    return panel, sorts.prepare(panel), parts, _planted(panel, "holdout")


def _holdout(
    panel: pl.DataFrame | None = None, gone: pl.Expr | None = None
) -> main_result.MainResult:
    """The holdout result, from another panel or without the signals where ``gone``."""
    original, book, parts, signals = _long()
    models = {
        name: table.filter(True if gone is None else ~gone).drop("hy")
        for name, table in signals.items()
    }
    return main_result.main_result(book, original if panel is None else panel, models, parts)


@cache
def _whole() -> main_result.MainResult:
    return _holdout()


def _assert_same(found: pl.DataFrame, expected: pl.DataFrame) -> None:
    assert_frame_equal(found, expected, rel_tol=0, abs_tol=1e-12)


def _assert_no_numbers(rows: pl.DataFrame, kept: list[str], n_months: int) -> None:
    assert rows.height > 0
    assert set(rows["n_months"]) == {n_months}
    assert all(rows[name].null_count() == 0 for name in kept)
    rest = rows.drop(kept)
    assert [name for name in rest.columns if rest[name].null_count() < rows.height] == []


KEPT_MAIN = ["universe", "bonds", "model", "bond_months", "keys_sha256"]
KEPT_MAIN += ["unscored_bond_months", "n_months"]
KEPT_COMPARISON = ["universe", "arm", "against", "setting", "bonds", "bond_months"]
KEPT_COMPARISON += ["keys_sha256", "ranked_bond_months", "n_months"]


@pytest.mark.usefixtures("opened")
@pytest.mark.parametrize("where", ["middle", "last", "first"])
def test_C105_a_short_non_callable_row_stays_without_numbers(where: str) -> None:
    short = pl.col("hy") & pl.col("month").is_in(_formed("holdout", where))
    # The long world has too few non-callable HY bonds: here none of them is callable,
    # but for all of them in the short months.
    enough = _long()[0].with_columns(call=pl.when("hy").then(0).otherwise("call"))
    panel = enough.with_columns(call=pl.when(short).then(1).otherwise("call"))

    found, whole = _holdout(panel), _holdout(enough)

    row = (pl.col("universe") == "hy") & (pl.col("setting") == "non_callable")
    assert whole.comparison.filter(row)["n_months"].item() == 83
    assert whole.comparison.filter(row)["raw_return_gap_not_at_equal_risk"].item() is not None
    _assert_no_numbers(found.comparison.filter(row), KEPT_COMPARISON, 80)
    ranked = [r.comparison.filter(row)["ranked_bond_months"].item() for r in (found, whole)]
    assert ranked[0] < ranked[1]
    _assert_same(found.comparison.filter(~row), whole.comparison.filter(~row))
    _assert_same(found.main, whole.main)
    _assert_same(found.monthly, whole.monthly)


@pytest.mark.usefixtures("opened")
def test_C105_a_published_set_short_at_the_end_stays_without_numbers() -> None:
    short = pl.col("hy") & pl.col("month").is_in(_formed("holdout", "last"))
    panel = _long()[0].with_columns(val_ipr_dts=pl.when(~short).then("val_ipr_dts"))

    found, whole = _holdout(panel), _whole()

    row = (pl.col("universe") == "hy") & (pl.col("bonds") == "published")
    _assert_no_numbers(found.main.filter(row), KEPT_MAIN, 80)
    _assert_no_numbers(found.comparison.filter(row), KEPT_COMPARISON, 80)
    assert found.monthly.filter(row).group_by("model").len()["len"].to_list() == [80] * 6
    for name in ("main", "comparison", "monthly"):
        _assert_same(getattr(found, name).filter(~row), getattr(whole, name).filter(~row))


@pytest.mark.usefixtures("opened")
@pytest.mark.parametrize(
    ("short", "named"),
    [
        ({"ig": "middle"}, "ig: 80 of 83 months"),
        ({"ig": "last"}, "ig: 80 of 83 months"),
        ({"hy": "middle"}, "hy: 80 of 83 months"),
        ({"hy": "last"}, "hy: 80 of 83 months"),
        ({"ig": "first", "hy": "last"}, "ig: 80 of 83 months; hy: 80 of 83 months"),
    ],
)
def test_C105_a_short_main_row_stops_the_run(short: dict[str, str], named: str) -> None:
    gone = pl.any_horizontal(
        (pl.col("hy") == UNIVERSES[universe]) & pl.col("month").is_in(_formed("holdout", where))
        for universe, where in short.items()
    )
    # The whole message, so that no return is in it.
    message = f"^too few bonds for a portfolio of all bonds, {named}$"
    with pytest.raises(ValueError, match=message):
        _holdout(gone=gone)


@pytest.mark.usefixtures("opened")
@pytest.mark.parametrize(
    ("period", "universes", "message"),
    [
        ("holdout", ["hy"], "hy: 82 of 83 months"),
        ("development", ["hy"], "hy: 131 of 132 months"),
        ("holdout", ["ig", "hy"], "82 return months, not the 83 of holdout"),
        ("development", ["ig", "hy"], "131 return months, not the 132 of development"),
    ],
)
def test_C105_a_holdout_run_short_of_a_month_writes_no_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    period: str,
    universes: list[str],
    message: str,
) -> None:
    monkeypatch.setenv("CVML_COMMIT", COMMIT)
    panel = build_panel(_raw()[0])
    signals = {name: _planted(panel, name) for name in FOLDERS}
    last = _formed(period, "last")[-1]
    flags = [UNIVERSES[universe] for universe in universes]
    gone = pl.col("hy").is_in(flags) & (pl.col("month") == last)
    signals[period] = {name: table.filter(~gone) for name, table in signals[period].items()}
    for name, tables in signals.items():
        _save(tmp_path, name, tables)

    with pytest.raises(ValueError, match=message):
        _main(tmp_path, "holdout", "--period", "holdout")
    assert not _written(tmp_path, "holdout").exists()
