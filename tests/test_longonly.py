"""The long-only portfolio: the limits (C58), a signal that says nothing (C59) and the rules."""

from dataclasses import replace
from datetime import datetime
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from polars.testing import assert_frame_equal

from cvml.config import load_config
from cvml.data import calendar
from cvml.data.panel import build_panel
from cvml.evaluate.decompose import bond_parts
from cvml.models.protocol import issuer_groups
from cvml.portfolio import longonly
from cvml.synthetic import SyntheticSettings, generate

CONFIG = load_config()
FEW = replace(CONFIG, portfolio=replace(CONFIG.portfolio, min_bonds_per_month=2))
BASE = 2010 * 12
TOLERANCE = 1e-6


@pytest.fixture(autouse=True)
def closed_holdout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(calendar, "HOLDOUT_RECORD", tmp_path / "HOLDOUT_OPENED.json")


# --- one month, by hand -----------------------------------------------------------


def _month(n: int, **values: object) -> longonly.Month:
    """``n`` equal bonds, one issuer each, held at the benchmark, any of them buyable."""
    share = np.full(n, 1 / n)
    fields = {
        "drifted": share,
        "benchmark": share,
        "rank": np.full(n, 0.5),
        "cost": np.full(n, 0.002),
        "duration": np.full(n, 5.0),
        "dts": np.full(n, 0.05),
        "industry": np.arange(n) % 10,
        "issuer": np.arange(n),
    }
    fields["upper"] = fields["benchmark"] + longonly.BOND_LIMIT
    fields.update(values)
    return longonly.Month(**fields)


def _assert_limits(month: longonly.Month, solution: longonly.Solution) -> None:
    weight, benchmark = solution.weight, month.benchmark
    assert weight.min() >= 0 and weight.sum() == pytest.approx(1, abs=TOLERANCE)
    assert np.all(weight <= month.upper + TOLERANCE)
    assert abs((weight - benchmark) @ month.duration) <= longonly.DURATION_LIMIT + TOLERANCE
    assert abs(weight @ month.dts / (benchmark @ month.dts) - 1) <= longonly.DTS_LIMIT + TOLERANCE
    for group in np.unique(month.industry):
        inside = month.industry == group
        assert abs((weight - benchmark)[inside].sum()) <= longonly.INDUSTRY_LIMIT + TOLERANCE
    for group in np.unique(month.issuer):
        inside = month.issuer == group
        assert (weight - benchmark)[inside].sum() <= longonly.ISSUER_LIMIT + TOLERANCE
    if not solution.relaxed:
        forced = month.drifted[month.forced].sum()
        one_way = np.abs(weight - month.drifted).sum() / 2
        assert one_way <= longonly.TURNOVER_LIMIT + forced + TOLERANCE


@settings(max_examples=60, deadline=None)
@given(st.integers(0, 2**32 - 1))
def test_C58_random_months_meet_every_limit_or_are_relaxed(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = 400
    benchmark = rng.lognormal(0, 1, n) * (rng.random(n) < 0.8)
    benchmark /= benchmark.sum()
    drifted = rng.lognormal(0, 2, n) * (rng.random(n) < 0.6)
    drifted /= drifted.sum()
    # Some bonds can only be kept, some must be sold, and no benchmark bond is either.
    other = benchmark == 0
    keep = other & (rng.random(n) < 0.2)
    gone = other & ~keep & (rng.random(n) < 0.3)
    limit = benchmark + longonly.BOND_LIMIT
    upper = np.where(keep, np.minimum(drifted, limit), np.where(gone, 0.0, limit))
    month = _month(
        n,
        drifted=drifted,
        benchmark=benchmark,
        upper=upper,
        rank=rng.random(n),
        cost=rng.uniform(0, 0.02, n),
        duration=rng.uniform(1, 15, n),
        dts=rng.lognormal(-3, 0.7, n),
        industry=rng.integers(0, 12, n),
        issuer=rng.integers(0, 150, n),
    )
    _assert_limits(month, longonly.solve(month))


def test_C58_the_brake_buys_the_cheapest_and_sells_the_dearest() -> None:
    n = 400
    month = _month(n, rank=np.linspace(0, 1, n), cost=np.zeros(n))
    solution = longonly.solve(month)
    trade = solution.weight - month.drifted
    assert not solution.relaxed
    assert np.abs(trade).sum() / 2 == pytest.approx(longonly.TURNOVER_LIMIT, abs=TOLERANCE)
    assert month.rank[trade > TOLERANCE].min() > month.rank[trade < -TOLERANCE].max()
    _assert_limits(month, solution)


def test_C58_cost_decides_between_equal_ranks_and_rank_beats_a_small_cost() -> None:
    n = 400
    upper = np.full(n, 1 / n + longonly.BOND_LIMIT)
    upper[0] = 0.0  # bond 0 is forced out and its weight goes somewhere
    cost = np.full(n, 0.004)
    cost[7] = 0.001
    cheap = longonly.solve(_month(n, upper=upper, cost=cost))
    assert cheap.weight[7] == pytest.approx(2 / n)
    rank = np.full(n, 0.5)
    rank[9] = 0.6
    chosen = longonly.solve(_month(n, upper=upper, cost=cost, rank=rank))
    assert chosen.weight[9] >= 1 / n + 1 / n - TOLERANCE


def test_C59_no_signal_moves_a_far_portfolio_to_the_limits_and_no_further() -> None:
    n = 400
    drifted = np.zeros(n)
    drifted[0] = 1.0
    month = _month(n, drifted=drifted)
    solution = longonly.solve(month)
    assert solution.relaxed
    _assert_limits(month, solution)
    before = np.abs(month.drifted - month.benchmark).sum()
    assert np.abs(solution.weight - month.benchmark).sum() < before
    # Only what the limits ask for: bond 0 comes down to its limit, nothing more moves.
    needed = 1 - month.upper[0]
    assert np.abs(solution.weight - month.drifted).sum() / 2 == pytest.approx(needed, abs=1e-6)


def test_C58_limits_that_no_turnover_meets_raise() -> None:
    upper = np.full(400, 1 / 400 + longonly.BOND_LIMIT)
    upper[::10] = 0.0  # all of industry 0, a tenth of the benchmark
    with pytest.raises(ValueError, match="at any turnover"):
        longonly.solve(_month(400, upper=upper))


# --- the artificial panel ---------------------------------------------------------


@cache
def _world(seed: int = 3) -> pl.DataFrame:
    """14 months with gaps, exits, defaults and bonds that lose their spread."""
    world = SyntheticSettings(
        n_issuers=150,
        n_months=14,
        hy_share=0.45,
        default_rate_hy=0.15,
        default_rate_ig=0.05,
    )
    with TemporaryDirectory() as folder:
        path = Path(folder) / "panel.parquet"
        generate(world, seed=seed).panel.write_parquet(path)
        panel = build_panel(path)
    number = pl.col("cusip").cast(pl.String).rank("dense")
    draw = pl.int_range(pl.len()).shuffle(seed) % 20
    return panel.with_columns(
        # Below the IG threshold, between the two, and above both.
        fce_val=pl.when(number % 7 == 0)
        .then(200_000)
        .when(number % 7 == 1)
        .then(260_000)
        .otherwise("fce_val"),
        eligible=pl.col("eligible") & (draw != 0),
    )


def _signal(panel: pl.DataFrame, seed: int) -> pl.DataFrame:
    """Random signals for 95 of 100 bond-months."""
    rng = np.random.default_rng(seed)
    keys = panel.sort("cusip", "month").select(pl.col("cusip").cast(pl.String), "month")
    values = rng.normal(size=keys.height)
    return keys.with_columns(signal=pl.Series(values)).filter(
        pl.Series(rng.random(len(keys)) < 0.95)
    )


def _check_every_month(
    panel: pl.DataFrame, signal: pl.DataFrame, result: longonly.LongOnly
) -> dict[str, int]:
    """Recompute every limit from the panel and the weights alone, and count what happened."""
    facts = panel.with_columns(
        pl.col("cusip").cast(pl.String),
        issuer=issuer_groups(panel),
        dts=pl.col("md_dur") * pl.col("cs"),
    ).join(signal, on=["cusip", "month"], how="left")
    by_key = {(row["cusip"], row["month"]): row for row in facts.iter_rows(named=True)}
    seen = {"carried": 0, "forced_default": 0, "relaxed": 0, "months": 0}
    for universe, high_yield in (("ig", False), ("hy", True)):
        face = longonly.BENCHMARK_FACE[universe]
        held: dict[str, float] = {}
        last: dict[str, tuple[float, float]] = {}  # duration and dts when last ranked
        carried_for: dict[str, int] = {}
        previous = None
        monthly = result.monthly.filter(universe=universe)
        for row in monthly.iter_rows(named=True):
            month = row["month"] - 1
            weights = {
                w["cusip"]: w
                for w in result.weights.filter(universe=universe, month=row["month"]).to_dicts()
            }
            eligible = [
                r
                for r in facts.filter(month=month, hy=high_yield, eligible=True).to_dicts()
                if r["mcap_e"] is not None and r["fce_val"] >= face
            ]
            total = sum(r["mcap_e"] for r in eligible)
            benchmark = {r["cusip"]: r["mcap_e"] / total for r in eligible}
            if previous != month - 1:
                held, carried_for = dict(benchmark), {}
            previous = month

            weight = {c: w["weight"] for c, w in weights.items() if w["weight"] > 0}
            names = set(weight) | set(benchmark) | set(held)
            forced, carried, values = 0.0, set(), {}
            for cusip in names:
                fact = by_key.get((cusip, month))
                ranked = bool(
                    fact
                    and fact["hy"] == high_yield
                    and fact["eligible"]
                    and fact["signal"] is not None
                )
                if ranked:
                    values[cusip] = last[cusip] = (fact["md_dur"], fact["dts"])
                elif (
                    held.get(cusip, 0) > 0
                    and fact
                    and fact["ret_type"] == "standard"
                    and not fact["eligible"]
                    and carried_for.get(cusip, 0) < 3
                    and cusip in last
                ):
                    carried.add(cusip)
                    values[cusip] = last[cusip]
                    assert weight.get(cusip, 0) <= held[cusip] + TOLERANCE, "carried bond bought"
                else:
                    assert cusip not in weight, "a bond that is not rankable is held"
                    if held.get(cusip, 0) > 0:
                        forced += held[cusip]
                        seen["forced_default"] += bool(fact and fact["ret_type"] == "default_evnt")
                    if cusip in benchmark:
                        values[cusip] = (fact["md_dur"], fact["dts"])
                if cusip in weights:
                    trade = weight.get(cusip, 0) - held.get(cusip, 0)
                    assert weights[cusip]["trade"] == pytest.approx(trade, abs=1e-9)
                    assert weights[cusip]["benchmark_weight"] == pytest.approx(
                        benchmark.get(cusip, 0), abs=1e-12
                    )

            assert min(weight.values()) > 0
            assert sum(weight.values()) == pytest.approx(1, abs=TOLERANCE)
            active = {c: weight.get(c, 0) - benchmark.get(c, 0) for c in names}
            gap = sum(active[c] * values[c][0] for c in values)
            assert abs(gap) <= longonly.DURATION_LIMIT + TOLERANCE
            index = sum(benchmark[c] * values[c][1] for c in benchmark)
            gap = sum(active[c] * values[c][1] for c in values)
            assert abs(gap / index) <= longonly.DTS_LIMIT + TOLERANCE
            for key, limit, two_sided in (
                ("ff17num", longonly.INDUSTRY_LIMIT, True),
                ("issuer", longonly.ISSUER_LIMIT, False),
            ):
                sums: dict[object, float] = {}
                for cusip in names:
                    if cusip not in weight and cusip not in benchmark:
                        continue
                    group = facts.filter(cusip=cusip)[key][0]
                    sums[group] = sums.get(group, 0.0) + active[cusip]
                assert max(sums.values()) <= limit + TOLERANCE, key
                assert not two_sided or min(sums.values()) >= -limit - TOLERANCE, key
            assert max(active.values()) <= longonly.BOND_LIMIT + TOLERANCE

            one_way = sum(abs(weight.get(c, 0) - held.get(c, 0)) for c in names) / 2
            assert row["turnover"] == pytest.approx(one_way, abs=1e-9)
            assert row["forced"] == pytest.approx(forced, abs=1e-9)
            if not row["relaxed"]:
                assert one_way <= longonly.TURNOVER_LIMIT + forced + TOLERANCE

            returns = {c: by_key.get((c, row["month"]), {}).get("ret_vw") for c in set(weight)}
            known = {c: r for c, r in returns.items() if r is not None}
            grown = sum(weight[c] * r for c, r in known.items()) / sum(weight[c] for c in known)
            held = {c: w * (1 + known.get(c, grown)) / (1 + grown) for c, w in weight.items()}
            carried_for = {c: carried_for.get(c, 0) + 1 for c in carried if c in weight}
            seen["carried"] += len(carried_for)
            seen["relaxed"] += row["relaxed"]
            seen["months"] += 1
    return seen


@pytest.mark.parametrize("seed", [3, 11])
def test_C58_every_limit_every_month(seed: int) -> None:
    panel = _world(seed)
    signal = _signal(panel, seed)
    result = longonly.long_only(longonly.prepare(panel), signal)
    seen = _check_every_month(panel, signal, result)
    # The world must have exercised the rules, or the checks above said little.
    assert seen["months"] == 2 * 14 - 2 * 1
    assert seen["carried"] > 0 and seen["forced_default"] > 0, seen
    limits = result.limits
    assert limits.filter(~pl.col("relaxed"))["discretionary_turnover"].max() <= 0.05 + TOLERANCE
    assert limits["bond_excess"].max() <= longonly.BOND_LIMIT + TOLERANCE


def test_C59_a_zero_signal_meets_every_limit_every_month() -> None:
    panel = _world()
    zero = panel.select(pl.col("cusip").cast(pl.String), "month", signal=pl.lit(0.0))
    result = longonly.long_only(longonly.prepare(panel), zero)
    _check_every_month(panel, zero, result)


def test_C58_nothing_after_the_month_of_trading_changes_the_weights() -> None:
    panel, signal = _world(), _signal(_world(), 5)
    whole = longonly.long_only(longonly.prepare(panel), signal).weights
    traded = ["cusip", "month", "universe", "weight", "trade", "half_spread"]

    @settings(max_examples=6, deadline=None)
    @given(st.integers(2, 11), st.integers(0, 1000))
    def check(offset: int, seed: int) -> None:
        cut = panel["month"].min() + offset
        later = pl.col("month") > cut
        changed = panel.with_columns(
            pl.when(later).then(pl.col(name) * 1.5 + 0.001).otherwise(name).alias(name)
            for name in ("ret_vw", "cs", "md_dur", "spd_rel", "mcap_e")
        )
        other = pl.concat(
            [signal.filter(month=month) for month in range(panel["month"].min(), cut + 1)]
            + [_signal(panel, seed).filter(pl.col("month") > cut)]
        )
        result = longonly.long_only(longonly.prepare(changed), other).weights
        assert_frame_equal(
            result.filter(pl.col("month") <= cut + 1).select(traded),
            whole.filter(pl.col("month") <= cut + 1).select(traded),
        )

    check()


def test_C58_row_order_does_not_matter() -> None:
    panel, signal = _world(), _signal(_world(), 5)
    first = longonly.long_only(longonly.prepare(panel), signal)
    second = longonly.long_only(
        longonly.prepare(panel.sample(fraction=1, shuffle=True, seed=1)),
        signal.sample(fraction=1, shuffle=True, seed=2),
    )
    assert_frame_equal(first.weights, second.weights)
    assert_frame_equal(first.monthly, second.monthly)


def test_active_weights_times_returns_are_the_gross_active_return() -> None:
    panel = _world()
    result = longonly.long_only(longonly.prepare(panel), _signal(panel, 5))
    excess = panel.select(
        pl.col("cusip").cast(pl.String),
        "month",
        excess=pl.col("ret_vw").cast(pl.Float64) - pl.col("tret").cast(pl.Float64),
    )
    summed = (
        result.active_weights()
        .join(excess, on=["cusip", "month"], how="left")
        .group_by("universe", "month")
        .agg(gross=(pl.col("return_weight") * pl.col("excess").fill_null(0)).sum())
        .sort("universe", "month")
    )
    monthly = result.monthly
    assert summed["gross"].to_numpy() == pytest.approx(
        (monthly["portfolio"] - monthly["benchmark"]).to_numpy(), abs=1e-12
    )
    assert monthly["active"].to_numpy() == pytest.approx(
        (monthly["portfolio"] - monthly["cost"] - monthly["benchmark"]).to_numpy(), abs=1e-15
    )


def test_a_signal_off_the_panel_or_not_finite_raises() -> None:
    panel = _world()
    book = longonly.prepare(panel)
    signal = _signal(panel, 1)
    with pytest.raises(ValueError, match="no bond-month"):
        longonly.long_only(book, signal.with_columns(month=pl.col("month") + 1))
    with pytest.raises(ValueError, match="NaN or infinite"):
        longonly.long_only(book, signal.with_columns(signal=pl.lit(float("nan"))))


# --- a hand-made panel ------------------------------------------------------------


def _row(bond: int, month: int, **values: object) -> dict[str, object]:
    """One bond-month of 300 equal bonds. ``month`` counts from 1 (January 2010)."""
    row: dict[str, object] = {
        "cusip": f"b{bond:03d}",
        "issuer_cusip": f"i{bond:03d}",
        "permno": bond,
        "ff17num": bond % 10,
        "date": datetime(2010, month, 28),
        "month": BASE + month,
        "hy": False,
        "eligible": True,
        "ret_type": "standard",
        "cs": 0.01,
        "md_dur": 5.0,
        "mcap_e": 100.0,
        "fce_val": 500_000,
        "tmat": 7.0,
        "spd_rel": 0.004,
        "ret_vw": 0.0,
        "ret_vw_bgn": 0.0,
        "tret": 0.0,
        "rfret": 0.0,
    }
    assert not set(values) - set(row)
    row.update(values)
    return row


def _hand(changes: dict[tuple[int, int], dict[str, object]], months: int = 7) -> pl.DataFrame:
    return pl.DataFrame(
        [
            _row(bond, month, **changes.get((bond, month), {}))
            for month in range(1, months + 1)
            for bond in range(300)
        ],
        infer_schema_length=None,
    )


def _best_first(panel: pl.DataFrame) -> pl.DataFrame:
    """Bond 0 is the cheapest every month, then bond 1, and so on."""
    return panel.select("cusip", "month", signal=-pl.col("permno").cast(pl.Float64))


def _bond(result: longonly.LongOnly, bond: int) -> dict[int, dict[str, object]]:
    rows = result.weights.filter(universe="ig", cusip=f"b{bond:03d}").to_dicts()
    return {row["month"] - BASE: row for row in rows}


def test_C58_an_unrankable_bond_is_never_increased_and_sold_after_three_months() -> None:
    lost = {(0, month): {"eligible": False, "cs": None, "md_dur": None} for month in range(3, 8)}
    panel = _hand(lost)
    result = longonly.long_only(longonly.prepare(panel, FEW), _best_first(panel))
    held = _bond(result, 0)
    bought = held[3]["weight"]  # formed in month 2, the last one in which it is ranked
    assert bought > 1 / 300
    # Formation months 3, 4 and 5 carry it; month 6 is the fourth and sells it.
    for return_month in (4, 5, 6):
        assert held[return_month]["carried"]
        assert 0 < held[return_month]["weight"] <= bought + 1e-9
        bought = held[return_month]["weight"]
    assert held[7]["weight"] == 0 and held[7]["trade"] < 0
    forced = result.monthly.filter(universe="ig", month=BASE + 7)["forced"][0]
    assert forced == pytest.approx(-held[7]["trade"])


def test_C58_a_default_is_sold_after_its_month_as_a_forced_exit() -> None:
    default = {(0, 4): {"eligible": False, "ret_type": "default_evnt", "ret_vw": -0.5}}
    panel = _hand(default)
    result = longonly.long_only(longonly.prepare(panel, FEW), _best_first(panel))
    held = _bond(result, 0)
    before = held[4]["weight"]  # held over month 4, the month it defaults
    month = result.monthly.filter(universe="ig", month=BASE + 5).row(0, named=True)
    assert held[5]["weight"] == 0
    after_the_loss = before * 0.5 / (1 - before * 0.5)
    assert month["forced"] == pytest.approx(after_the_loss)
    assert held[5]["trade"] == pytest.approx(-after_the_loss)
    lost = result.monthly.filter(universe="ig", month=BASE + 4).row(0, named=True)
    assert lost["portfolio"] == pytest.approx(-0.5 * before)


def test_C58_a_forced_sale_pays_its_half_spread() -> None:
    # Bond 0 defaults in month 4, when its half-spread is 0.01 and every other one 0.002.
    default = {
        (0, 4): {"eligible": False, "ret_type": "default_evnt", "ret_vw": -0.5, "spd_rel": 0.02}
    }
    panel = _hand(default)
    result = longonly.long_only(longonly.prepare(panel, FEW), _best_first(panel))
    sold = result.weights.filter(universe="ig", month=BASE + 5)
    paid = {
        cusip: abs(trade) * (0.01 if cusip == "b000" else 0.002)
        for cusip, trade in sold.select("cusip", "trade").iter_rows()
    }
    assert paid["b000"] > 0
    cost = result.monthly.filter(universe="ig", month=BASE + 5)["cost"][0]
    assert cost == pytest.approx(sum(paid.values()))


def test_C58_the_objective_uses_last_months_cost_and_charges_this_months() -> None:
    def run(changes: dict[tuple[int, int], dict[str, object]]) -> longonly.LongOnly:
        panel = _hand(changes, months=4)
        return longonly.long_only(longonly.prepare(panel, FEW), _best_first(panel))

    formed_in_3 = pl.col("month") == BASE + 4

    def traded(result: longonly.LongOnly) -> pl.DataFrame:
        return result.weights.filter(formed_in_3, universe="ig")

    plain = run({})
    bought = traded(plain).filter(pl.col("trade") > TOLERANCE)["cusip"].to_list()
    assert bought

    def dearer(month: int) -> longonly.LongOnly:
        """The bonds bought in month 3 get a half-spread of 0.75 in ``month``."""
        return run({(int(cusip[1:]), month): {"spd_rel": 1.5} for cusip in bought})

    now, earlier = dearer(3), dearer(2)
    columns = ["cusip", "weight"]
    assert_frame_equal(traded(plain).select(columns), traded(now).select(columns))
    # The same cost a month earlier is known when trading, and moves the weights.
    weights = [dict(traded(result).select(columns).iter_rows()) for result in (plain, earlier)]
    assert max(abs(weights[0][c] - weights[1].get(c, 0.0)) for c in bought) > 0.001
    cost = now.monthly.filter(formed_in_3, universe="ig")["cost"][0]
    charged = sum(
        abs(trade) * (0.75 if cusip in bought else 0.002)
        for cusip, trade in traded(now).select("cusip", "trade").iter_rows()
    )
    assert cost == pytest.approx(charged)


def test_C58_a_month_without_a_portfolio_restarts_from_the_benchmark() -> None:
    panel = _hand({}, months=6)
    signal = _best_first(panel).filter(pl.col("month") != BASE + 3)
    result = longonly.long_only(longonly.prepare(panel, FEW), signal)
    ig = result.monthly.filter(universe="ig")
    assert (ig["month"] - BASE).to_list() == [2, 3, 5, 6]
    assert result.skipped.filter(universe="ig")["month"].to_list() == [BASE + 4]
    again = result.weights.filter(universe="ig", month=BASE + 5)
    moved = (again["weight"] - again["benchmark_weight"]).abs().sum() / 2
    assert moved == pytest.approx(longonly.TURNOVER_LIMIT, abs=TOLERANCE)


def test_C59_a_zero_signal_trades_only_what_a_forced_exit_frees() -> None:
    default = {(0, 3): {"eligible": False, "ret_type": "default_evnt", "ret_vw": -0.5}}
    panel = _hand(default)
    zero = panel.select("cusip", "month", signal=pl.lit(0.0))
    result = longonly.long_only(longonly.prepare(panel, FEW), zero)
    ig = result.monthly.filter(universe="ig")
    assert ig["turnover"].to_numpy() == pytest.approx(ig["forced"].to_numpy(), abs=1e-9)
    assert ig["forced"].gt(0).to_list() == [False, False, True, False, False, False]


@pytest.mark.parametrize("value", [0.0, 3.0])
def test_C59_at_the_benchmark_with_nothing_forcing_a_trade_nothing_trades(value: float) -> None:
    panel = _hand({})
    same = panel.select("cusip", "month", signal=pl.lit(value))
    result = longonly.long_only(longonly.prepare(panel, FEW), same)
    assert result.monthly["turnover"].max() == pytest.approx(0, abs=1e-9)
    assert result.monthly["active_share"].max() == pytest.approx(0, abs=1e-9)


def test_a_month_exactly_at_the_benchmark_counts_as_zero_in_the_split() -> None:
    default = {(0, 3): {"eligible": False, "ret_type": "default_evnt", "ret_vw": -0.5}}
    # Returns that differ by bond, so that a month away from the benchmark has parts.
    later = {(bond, 5): {"ret_vw": bond * 1e-4} for bond in range(300)}
    ig = _hand(default | later)
    # The same bonds again as high yield, so that both universes have a portfolio.
    panel = pl.concat(
        [
            ig,
            ig.with_columns(
                cusip=pl.lit("h") + pl.col("cusip"),
                issuer_cusip=pl.lit("h") + pl.col("issuer_cusip"),
                permno=pl.col("permno") + 1000,
                hy=pl.lit(True),
            ),
        ]
    )
    zero = panel.select("cusip", "month", signal=pl.lit(0.0))
    result = longonly.long_only(longonly.prepare(panel, FEW), zero)
    parts = panel.select(
        "cusip",
        "month",
        carry="ret_vw",
        spread_change=pl.lit(0.0),
        default_missing=pl.lit(0.0),
        unexplained=pl.lit(0.0),
    )
    # The solver leaves rounding there; put month 2 exactly at the benchmark.
    weights = result.weights.with_columns(
        return_weight=pl.when(pl.col("month") == BASE + 2)
        .then("benchmark_return_weight")
        .otherwise("return_weight")
    )
    result = replace(result, weights=weights)
    table = longonly.report({longonly.NO_SIGNAL: result}, parts, CONFIG)
    row = table.filter(universe="ig").row(0, named=True)
    assert row["months"] == 6
    assert row["carry"] - row["cost"] == pytest.approx(row["active_return"], abs=1e-12)


# --- the table --------------------------------------------------------------------


def test_report_gives_the_information_ratios_and_their_gap() -> None:
    world = SyntheticSettings(n_issuers=150, n_months=30, hy_share=0.45)
    data = generate(world, seed=4)
    with TemporaryDirectory() as folder:
        data.panel.write_parquet(Path(folder) / "panel.parquet")
        data.daily.write_parquet(Path(folder) / "daily.parquet")
        panel = build_panel(Path(folder) / "panel.parquet")
        parts = bond_parts(panel, daily_path=Path(folder) / "daily.parquet")
    book = longonly.prepare(panel)
    results = {
        arm: longonly.long_only(book, _signal(panel, i)) for i, arm in enumerate(("l1", "m1"))
    }
    same = _signal(panel, 0).with_columns(signal=pl.lit(0.0))
    results[longonly.NO_SIGNAL] = longonly.long_only(book, same)
    table = longonly.report(results, parts, CONFIG)
    rows = {(row["arm"], row["universe"]): row for row in table.iter_rows(named=True)}
    for (arm, universe), row in rows.items():
        active = results[arm].active(universe)["ret"].to_numpy()
        assert row["months"] == len(active) == 29
        held = results[arm].weights.filter(universe=universe)
        away = (held["weight"] - held["benchmark_weight"]).abs().sum() / 2 / 29
        assert row["active_share"] == pytest.approx(away)
        split = row["carry"] + row["spread_change"] + row["default_missing"] + row["unexplained"]
        assert split - row["cost"] == pytest.approx(row["active_return"], abs=1e-12)
        assert row["carry"] != 0
        assert row["active_return"] == pytest.approx(12 * active.mean())
        assert row["tracking_error"] == pytest.approx(np.sqrt(12) * active.std(ddof=1))
        ratio = active.mean() / active.std(ddof=1) * np.sqrt(12)
        assert row["information_ratio"] == pytest.approx(ratio)
    for universe in ("ig", "hy"):
        gap = rows["m1", universe]["information_ratio"] - rows["l1", universe]["information_ratio"]
        assert rows["m1", universe]["ir_gap"] == pytest.approx(gap)
        assert 0 <= rows["m1", universe]["p_value"] <= 1
        assert rows["l1", universe]["ir_gap"] is None
        assert rows[longonly.NO_SIGNAL, universe]["ir_gap"] is None
