"""The decomposition table, on hand-made holdings and on the artificial panel."""

from collections import defaultdict
from datetime import date, datetime
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from cvml.config import Month, load_config
from cvml.data import calendar
from cvml.data.panel import build_panel
from cvml.evaluate import compare, decompose, decompose_report, stats
from cvml.evaluate.compare import PARTS
from cvml.portfolio import sorts
from cvml.synthetic import SyntheticSettings, generate

CONFIG = load_config()
SHARED = (*PARTS, "costs")
LIMITS = decompose_report.LIMITS


@pytest.fixture(autouse=True)
def closed_holdout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(calendar, "HOLDOUT_RECORD", tmp_path / "HOLDOUT_OPENED.json")


def _months(first: Month, count: int) -> list[int]:
    return list(range(first.index, first.index + count))


def _backtest(
    months: list[int],
    holdings: dict[str, tuple[list[str], np.ndarray, float]],
    excess: dict[str, float],
) -> sorts.Backtest:
    """A backtest written down: per universe the bonds held, their weight per month and the cost."""
    monthly, weights = [], []
    for universe, (bonds, size, cost) in holdings.items():
        for month, weight in zip(months, size.tolist(), strict=True):
            gross = weight * sum(excess[bond] for bond in bonds)
            monthly.append((month, universe, gross, cost, gross - cost))
            weights += [(universe, month, bond, weight) for bond in bonds]
    empty = pl.DataFrame()
    return sorts.Backtest(
        monthly=pl.DataFrame(
            monthly, schema=["month", "universe", "gross", "cost", "ret"], orient="row"
        ),
        legs=empty,
        quintiles=empty,
        weights=pl.DataFrame(
            weights, schema=["universe", "month", "cusip", "return_weight"], orient="row"
        ),
        skipped=empty,
    )


# --- Condition 3 and the large-move limit, by hand ---------------------------------

# Start spread 0.2 and duration 5 without convexity, so the formula is -5 x change.
# name: spread change, what the return earns beyond carry.
_BONDS = {
    "x": (-0.08, 0.01),  # duration x move 0.4: formula from the limit 0.5 on
    "y": (0.14, 0.0),  # 0.7: formula at the limit 1.0 only
    "z": (0.008, 0.1),  # 0.04: always the formula
    "w": (0.0, 0.0),
    "h": (0.0, 0.01),
    "i": (0.0, 0.0),
}
_HAND_MONTHS = _months(Month(2008, 1), 30)
_CARRY = 0.2 * 27 / 365
_EXCESS = {bond: _CARRY + beyond for bond, (_, beyond) in _BONDS.items()}
# The spread change and the third part of the three IG bonds M1 holds, at each limit.
_FORMULA = {0.3: (-0.04, 0.01), 0.5: (-0.04 + 0.4, 0.0), 1.0: (-0.04 + 0.4 - 0.7, 0.0)}


@pytest.fixture(scope="module")
def hand_parts(tmp_path_factory: pytest.TempPathFactory) -> dict[float, pl.DataFrame]:
    rows, days = [], []
    for month in _HAND_MONTHS:
        year, number = divmod(month - 1, 12)
        start, end = date(year, number + 1, 1), date(year, number + 1, 28)
        for bond, (change, _) in _BONDS.items():
            rows.append(
                (bond, datetime(year, number + 1, 28), month, start, end, "standard", _EXCESS[bond])
            )
            days += [(bond, start, 0.2, 5.0, 0.0), (bond, end, 0.2 + change, 5.0, 0.0)]
    panel = pl.DataFrame(
        rows,
        schema=["cusip", "date", "month", "dt_s", "dt_e", "ret_type", "ret_vw"],
        orient="row",
    ).with_columns(tret=pl.lit(0.0))
    path = tmp_path_factory.mktemp("hand") / "daily.parquet"
    pl.DataFrame(
        days,
        schema=["cusip_id", "trd_exctn_dt", "credit_spread", "mod_dur", "convexity"],
        orient="row",
    ).write_parquet(path)
    return {
        limit: decompose.bond_parts(panel, large_move=limit, daily_path=path) for limit in LIMITS
    }


def _hand_results() -> dict[str, sorts.Backtest]:
    step = np.arange(len(_HAND_MONTHS))
    flexible, linear = 1 + (step % 3) * 0.5, 1 + (step % 4) * 0.3
    return {
        "m1": _backtest(
            _HAND_MONTHS,
            {"ig": (["x", "y", "z"], flexible, 0.001), "hy": (["h"], flexible, 0.001)},
            _EXCESS,
        ),
        # The HY costs of L1 take its whole gross return, so its total is not clear of zero.
        "l1": _backtest(
            _HAND_MONTHS,
            {"ig": (["w"], linear, 0.002), "hy": (["i"], linear, float(linear.mean()) * _CARRY)},
            _EXCESS,
        ),
    }


def test_condition_3_changes_between_the_limits(hand_parts: dict[float, pl.DataFrame]) -> None:
    results = _hand_results()
    found = decompose_report.split_backtests(results, hand_parts, CONFIG)

    gaps = found.limits.filter(universe="ig", against="l1")
    assert gaps["limit"].to_list() == [0.3, 0.5, 1.0]
    assert gaps["condition_3"].to_list() == [False, True, False]
    assert found.limits.filter(universe="hy", against="l1")["condition_3"].to_list() == [False] * 3
    assert found.notes == {
        "ig": "Condition 3 (not just carry) holds at the large-move limit of 0.5 "
        "but fails at 0.3 and 1.0."
    }

    step = np.arange(len(_HAND_MONTHS))
    flexible, linear = 1 + (step % 3) * 0.5, 1 + (step % 4) * 0.3
    net_m1 = flexible * (3 * _CARRY + 0.11) - 0.001
    net_l1 = linear * _CARRY - 0.002
    for row in gaps.iter_rows(named=True):
        formula, third = _FORMULA[row["limit"]]

        def at_risk(of_m1: float, of_l1: float) -> float:
            m1 = of_m1 * flexible.mean() / net_m1.std(ddof=1)
            return (m1 - of_l1 * linear.mean() / net_l1.std(ddof=1)) * np.sqrt(12)

        assert row["carry"] == pytest.approx(at_risk(3 * _CARRY, _CARRY), abs=1e-10)
        assert row["spread_change"] == pytest.approx(at_risk(formula, 0), abs=1e-10)
        assert row["default_missing"] == pytest.approx(at_risk(third, 0), abs=1e-10)
        assert row["unexplained"] == pytest.approx(at_risk(0.11 - formula - third, 0), abs=1e-10)
        assert sum(row[name] for name in SHARED) == pytest.approx(row["total"], abs=1e-10)


def test_condition_3_is_the_one_of_the_decision_rule() -> None:
    """Over many drawn parts, so that each of its two sums decides on its own."""
    draws = np.random.default_rng(1)
    noise = draws.normal(size=(2, len(_HAND_MONTHS)))
    market, carry = (pl.DataFrame({"month": _HAND_MONTHS, "ret": draw}) for draw in noise)
    step = np.arange(len(_HAND_MONTHS))
    flexible, linear = 1 + (step % 3) * 0.5, 1 + (step % 4) * 0.3
    bonds = ["a", "b", "c", "d"]
    seen = set()
    for _ in range(100):
        values = draws.normal(0, 0.01, (len(bonds), len(PARTS)))
        parts = pl.DataFrame(
            [
                (bond, month, *row, None)
                for month in _HAND_MONTHS
                for bond, row in zip(bonds, values.tolist(), strict=True)
            ],
            schema=["cusip", "month", *PARTS, "reason"],
            orient="row",
        ).with_columns(pl.col("reason").cast(pl.String))
        excess = dict(zip(bonds, values.sum(axis=1).tolist(), strict=True))
        results = {
            "m1": _backtest(
                _HAND_MONTHS,
                {"ig": (["a"], flexible, 0.001), "hy": (["b"], flexible, 0.001)},
                excess,
            ),
            "l1": _backtest(
                _HAND_MONTHS, {"ig": (["c"], linear, 0.002), "hy": (["d"], linear, 0.002)}, excess
            ),
        }
        found = decompose_report.split_backtests(results, dict.fromkeys(LIMITS, parts), CONFIG)

        evidence = {}
        for universe in sorts.UNIVERSES:
            a, b = (results[arm].returns(universe) for arm in ("m1", "l1"))
            gap = compare.sharpe_difference(a, b, CONFIG)
            split = compare.equal_risk_parts(
                *(
                    decompose.portfolio_parts(results[arm].weights, parts, universe)
                    for arm in ("m1", "l1")
                ),
                results["m1"].costs(universe),
                results["l1"].costs(universe),
            )
            adjusted = compare.factor_adjusted(a, b, market, carry, CONFIG)
            evidence[universe] = compare.UniverseEvidence(gap, split, adjusted, gap)
        for universe, verdict in compare.verdict(evidence, CONFIG).items():
            holds = verdict.conditions[compare.Condition.NOT_JUST_CARRY]
            row = found.limits.filter(universe=universe, against="l1")
            assert row["condition_3"].to_list() == [holds] * len(LIMITS)
            gap = evidence[universe].parts.gap
            from_prices = gap.spread_change + gap.default_missing
            seen.add((from_prices > 0, from_prices + gap.unexplained > 0))
        assert found.notes == {}
    assert len(seen) == 4


def test_shares_only_where_the_total_is_clear_of_zero(
    hand_parts: dict[float, pl.DataFrame],
) -> None:
    found = decompose_report.split_backtests(_hand_results(), hand_parts, CONFIG)

    clear = found.periods.filter(universe="ig", arm="m1", period="all").row(0, named=True)
    assert clear["total_ci_low"] > 0
    for name in SHARED:
        assert clear[f"{name}_share"] == pytest.approx(clear[name] / clear["total"], abs=1e-12)

    unclear = found.periods.filter(universe="hy", arm="l1", period="all").row(0, named=True)
    assert unclear["total_ci_low"] < 0 < unclear["total_ci_high"]
    assert [unclear[f"{name}_share"] for name in SHARED] == [None] * len(SHARED)
    # A part that is always zero has a value and an interval of no width.
    assert unclear["default_missing"] == 0
    assert (unclear["default_missing_ci_low"], unclear["default_missing_ci_high"]) == (0, 0)


def test_the_year_2020_stands_alone_and_is_too_short_for_an_interval() -> None:
    months = _months(Month(2019, 1), 36)
    size = 1 + (np.arange(36) % 5) * 0.1
    result = _backtest(months, dict.fromkeys(sorts.UNIVERSES, (["a"], size, 0.001)), {"a": 0.01})
    parts = pl.DataFrame(
        {
            "cusip": ["a"] * 36,
            "month": months,
            "carry": [0.004] * 36,
            "spread_change": [0.006] * 36,
            "default_missing": [0.0] * 36,
            "unexplained": [0.0] * 36,
            "reason": [None] * 36,
        },
        schema_overrides={"reason": pl.String},
    )
    # Both arms hold the same: only the windows are read here.
    found = decompose_report.split_backtests(
        {"m1": result, "l1": result}, dict.fromkeys(LIMITS, parts), CONFIG
    ).periods.filter(universe="ig", arm="m1")

    assert found.select("period", "n_months").rows() == [("all", 36), ("2020", 12), ("other", 24)]
    crisis = found.row(by_predicate=pl.col("period") == "2020", named=True)
    assert crisis["total"] == pytest.approx((size[12:24] * 0.01 - 0.001).mean() * 12, abs=1e-12)
    assert crisis["total_ci_low"] is None and crisis["carry_share"] is None
    other = found.row(by_predicate=pl.col("period") == "other", named=True)
    outside = np.concatenate([size[:12], size[24:]]) * 0.01 - 0.001
    test = stats.ewc(outside, CONFIG.statistics.ewc_scale)
    interval = [12 * end for end in test.interval(CONFIG.decision.significance)]
    assert [other["total_ci_low"], other["total_ci_high"]] == pytest.approx(interval)


# --- The artificial panel -----------------------------------------------------------


@cache
def _world() -> tuple[sorts.Book, dict[str, pl.DataFrame], dict[float, pl.DataFrame]]:
    """Forty months from mid-2007 with many defaults, and a test signal per arm."""
    data = generate(
        SyntheticSettings(
            first_month=Month(2007, 6), n_months=40, default_rate_hy=0.15, default_rate_ig=0.02
        ),
        seed=11,
    )
    with TemporaryDirectory() as folder:
        data.panel.write_parquet(Path(folder) / "panel.parquet")
        data.daily.write_parquet(Path(folder) / "daily.parquet")
        panel = build_panel(Path(folder) / "panel.parquet")
        parts = {
            limit: decompose.bond_parts(
                panel, large_move=limit, daily_path=Path(folder) / "daily.parquet"
            )
            for limit in LIMITS
        }
    planted = data.truth.select(pl.col("cusip").cast(pl.String), "date", "mispricing")
    rows = panel.select(pl.col("cusip").cast(pl.String), "date", "month").join(
        planted, on=["cusip", "date"], validate="1:1", maintain_order="left"
    )
    signals = {}
    for seed, (arm, noise) in enumerate({"m1": 0.2, "l1": 0.6}.items()):
        draw = np.random.default_rng(seed).normal(size=rows.height)
        signals[arm] = rows.select(
            "cusip", "month", signal=pl.col("mispricing") + pl.Series(noise * draw)
        )
    return sorts.prepare(panel, CONFIG), signals, parts


@cache
def _report() -> decompose_report.Decomposition:
    return decompose_report.decomposition_report(*_world(), CONFIG.periods.development)


def _results() -> dict[str, sorts.Backtest]:
    book, signals, _ = _world()
    first = CONFIG.periods.development.first.index
    return {
        arm: sorts.backtest(book, table.filter(pl.col("month") >= first - 1))
        for arm, table in signals.items()
    }


def test_C53_the_parts_of_every_row_add_up() -> None:
    found, results = _report(), _results()

    assert found.periods.height == 2 * 2 * 3
    for row in found.periods.iter_rows(named=True):
        returns = results[row["arm"]].returns(row["universe"])
        month = returns["month"].to_numpy()
        # The period starts the returns in 2008-01; the panel starts half a year before.
        assert month[0] == CONFIG.periods.development.first.index
        crisis = month <= Month(2009, 12).index
        inside = {"all": month > 0, "2008-09": crisis, "other": ~crisis}[row["period"]]
        assert row["n_months"] == inside.sum()
        total = returns["ret"].to_numpy()[inside].mean() * 12
        assert row["total"] == pytest.approx(total, abs=1e-12)
        assert sum(row[name] for name in SHARED) == pytest.approx(total, abs=1e-10)
        assert (row["total_ci_low"] is None) == (row["n_months"] < stats.MIN_MONTHS)

    assert found.limits.height == 2 * len(LIMITS) * 3
    for row in found.limits.iter_rows(named=True):
        assert sum(row[name] for name in SHARED) == pytest.approx(row["total"], abs=1e-10)
        if row["against"] is None:
            returns = results[row["arm"]].returns(row["universe"])["ret"].to_numpy()
            sharpe = returns.mean() / returns.std(ddof=1) * np.sqrt(12)
            assert row["total"] == pytest.approx(sharpe, abs=1e-10)


def test_the_third_part_by_year_and_reason() -> None:
    found, results = _report().third, _results()
    reasons = {
        (row["cusip"], row["month"]): row["reason"]
        for row in _world()[2][0.5].iter_rows(named=True)
    }

    count, size = defaultdict(int), defaultdict(float)
    held, total = defaultdict(int), defaultdict(float)
    for arm, result in results.items():
        for row in result.weights.iter_rows(named=True):
            if row["return_weight"] == 0:
                continue
            key = (row["universe"], arm, (row["month"] - 1) // 12)
            held[key] += 1
            total[key] += abs(row["return_weight"])
            reason = reasons[row["cusip"], row["month"]]
            count[*key, reason] += 1
            size[*key, reason] += abs(row["return_weight"])

    assert found.height == len(held) * 3
    assert sorted(found["year"].unique()) == [2008, 2009, 2010]
    assert found.filter(reason="default")["bond_months"].sum() > 0
    for row in found.iter_rows(named=True):
        key = (row["universe"], row["arm"], row["year"])
        assert row["held_bond_months"] == held[key]
        assert row["bond_months"] == count[*key, row["reason"]]
        assert row["weight_share"] == pytest.approx(size[*key, row["reason"]] / total[key])


def test_the_order_of_the_arms_rows_does_not_matter() -> None:
    book, signals, parts = _world()
    shuffled = {
        arm: table.sample(table.height, shuffle=True, seed=3) for arm, table in signals.items()
    }
    found = decompose_report.decomposition_report(
        book,
        shuffled,
        {limit: table[::-1] for limit, table in parts.items()},
        CONFIG.periods.development,
    )

    expected = _report()
    for name in ("periods", "third", "limits"):
        assert_frame_equal(getattr(found, name), getattr(expected, name), abs_tol=1e-12, rel_tol=0)
