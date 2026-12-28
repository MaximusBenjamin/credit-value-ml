"""The equal-risk comparison of two portfolios and the decision rule."""

import itertools
from collections.abc import Callable
from dataclasses import asdict, replace

import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray
from scipy.stats import t as student_t
from statsmodels.regression.linear_model import OLS

from cvml.config import load_config
from cvml.evaluate import compare, stats
from cvml.evaluate.compare import (
    COST,
    MONTH,
    PARTS,
    RETURN,
    Condition,
    FactorAdjusted,
    SharpeDifference,
    UniverseEvidence,
    UniverseVerdict,
    Verdict,
)

CONFIG = load_config()
SCALE = CONFIG.statistics.ewc_scale
MONTHS = 132  # length of the development period
FIRST = CONFIG.periods.development.first.index
ROOT_YEAR = np.sqrt(12)

# Pairs with the same true Sharpe ratio.
PAIRS = 10_000
YEARLY_SHARPE = 0.7
CORRELATION = 0.8
DEVIATION_A, DEVIATION_B = 0.02, 0.01
LENGTHS = (132, 83)
AUTOCORRELATIONS = (0.0, 0.3)
SHOCKS = ("normal", "t4")

Values = NDArray[np.float64]


def _table(values: Values, column: str = RETURN, first: int = FIRST) -> pl.DataFrame:
    return pl.DataFrame({MONTH: first + np.arange(len(values)), column: values})


def _parts_table(parts: dict[str, Values], first: int = FIRST) -> pl.DataFrame:
    n = len(parts["carry"])
    return pl.DataFrame({MONTH: first + np.arange(n), **parts})


def _pair(seed: int = 1, n: int = MONTHS) -> tuple[Values, Values]:
    """Two correlated return series, the first with more risk."""
    shocks = np.random.default_rng(seed).standard_normal((2, n))
    a = 0.006 + 0.02 * shocks[0]
    b = 0.002 + 0.01 * (0.8 * shocks[0] + 0.6 * shocks[1])
    return a, b


def _standardised(values: Values, mean: float, deviation: float) -> Values:
    """``values`` moved and scaled to exactly this sample mean and deviation."""
    z = (values - values.mean()) / values.std(ddof=1)
    return mean + deviation * z


def _factors(seed: int = 2, n: int = MONTHS) -> tuple[Values, Values]:
    shocks = np.random.default_rng(seed).standard_normal((2, n))
    return 0.003 + 0.015 * shocks[0], 0.002 + 0.01 * shocks[1]


def _portfolio(seed: int, n: int = MONTHS) -> tuple[dict[str, Values], Values]:
    """Parts of a gross return, and its costs."""
    rng = np.random.default_rng(seed)
    parts = {
        "carry": 0.003 + 0.001 * rng.standard_normal(n),
        "spread_change": 0.002 + 0.012 * rng.standard_normal(n),
        "default_missing": -0.02 * (rng.random(n) < 0.05),
        "unexplained": 0.002 * rng.standard_normal(n),
    }
    return parts, 0.001 * rng.random(n)


def _net(parts: dict[str, Values], cost: Values) -> Values:
    return sum(parts[name] for name in PARTS) - cost  # type: ignore[no-any-return]


def _evidence(
    a: tuple[dict[str, Values], Values],
    b: tuple[dict[str, Values], Values],
    *,
    holdout: bool = True,
    next_month_shift: float = 0.0,
) -> UniverseEvidence:
    """Everything the rule reads, built from two portfolios as the study does."""
    net_a, net_b = _net(*a), _net(*b)
    market, carry = _factors(n=len(net_a))
    development = compare.sharpe_difference(_table(net_a), _table(net_b), CONFIG)
    return UniverseEvidence(
        development=development,
        parts=compare.equal_risk_parts(
            _parts_table(a[0]), _parts_table(b[0]), _table(a[1], COST), _table(b[1], COST)
        ),
        adjusted=compare.factor_adjusted(
            _table(net_a), _table(net_b), _table(market), _table(carry), CONFIG
        ),
        next_month=compare.sharpe_difference(
            _table(net_a + next_month_shift), _table(net_b), CONFIG
        ),
        holdout=development if holdout else None,
    )


def _judge(universe: UniverseEvidence) -> UniverseVerdict:
    return compare.verdict({"IG": universe, "HY": universe}, CONFIG)["IG"]


# Sharpe difference


@pytest.mark.parametrize("seed", range(5))
def test_sharpe_difference_by_hand(seed: int) -> None:
    a, b = _pair(seed)
    result = compare.sharpe_difference(_table(a), _table(b), CONFIG)

    def influence(r: Values) -> tuple[float, Values]:
        z = (r - r.mean()) / r.std(ddof=1)
        s = r.mean() / r.std(ddof=1)
        return float(s), z - s / 2 * (z**2 - 1)

    (s_a, psi_a), (s_b, psi_b) = influence(a), influence(b)
    error = stats.ewc(psi_a - psi_b, SCALE).standard_error * ROOT_YEAR
    difference = (s_a - s_b) * ROOT_YEAR
    assert result.n_months == MONTHS
    assert result.degrees_of_freedom == 10
    assert result.sharpe_a == pytest.approx(s_a * ROOT_YEAR, abs=1e-12)
    assert result.sharpe_b == pytest.approx(s_b * ROOT_YEAR, abs=1e-12)
    assert result.difference == pytest.approx(difference, abs=1e-12)
    assert result.standard_error == pytest.approx(error, abs=1e-12)
    assert result.t_stat == pytest.approx(difference / error, abs=1e-10)
    assert result.p_value == pytest.approx(2 * student_t.sf(abs(difference / error), 10), abs=1e-10)
    half_width = student_t.ppf(0.975, 10) * error
    assert result.ci_low == pytest.approx(difference - half_width, abs=1e-12)
    assert result.ci_high == pytest.approx(difference + half_width, abs=1e-12)
    assert result.smallest_detectable_edge is not None
    _check_edge(a, b, result.smallest_detectable_edge)


def _check_edge(a: Values, b: Values, edge: float) -> None:
    """The edge is k standard errors, taken with the two Sharpe ratios that far apart."""
    z_a, z_b = ((r - r.mean()) / r.std(ddof=1) for r in (a, b))
    middle = (a.mean() / a.std(ddof=1) + b.mean() / b.std(ddof=1)) / 2
    gap = edge / ROOT_YEAR
    psi_a = z_a - (middle + gap / 2) / 2 * (z_a**2 - 1)
    psi_b = z_b - (middle - gap / 2) / 2 * (z_b**2 - 1)
    test = stats.ewc(psi_a - psi_b, SCALE)
    k = stats.minimum_detectable_effect(
        1.0, test.degrees_of_freedom, significance=0.05, power=0.80, universes=2
    )
    assert gap > 0
    assert gap == pytest.approx(k * test.standard_error, rel=1e-9)


@settings(max_examples=100, deadline=None)
@given(
    seed=st.integers(0, 2**32 - 1),
    n=st.integers(24, 200),
    tail=st.sampled_from([3.0, 4.0, 30.0]),
    yearly=st.floats(-3, 3),
)
def test_the_edge_solves_its_own_standard_error(
    seed: int, n: int, tail: float, yearly: float
) -> None:
    shocks = np.random.default_rng(seed).standard_t(tail, (2, n))
    a = 0.02 * (yearly / ROOT_YEAR + shocks[0])
    b = 0.01 * (0.8 * shocks[0] + 0.6 * shocks[1])
    edge = compare.sharpe_difference(_table(a), _table(b), CONFIG).smallest_detectable_edge
    if edge is not None:
        _check_edge(a, b, edge)


def test_the_edge_is_none_when_no_gap_has_the_stated_power() -> None:
    # Six wild months in a row: the standard error grows faster than the gap.
    a, b = _pair()
    a[60:66] *= 25
    b[60:66] *= 25
    result = compare.sharpe_difference(_table(a), _table(b), CONFIG)
    assert result.smallest_detectable_edge is None
    assert result.standard_error > 0
    z_a, z_b = ((r - r.mean()) / r.std(ddof=1) for r in (a, b))
    q = ((z_a**2 - 1) + (z_b**2 - 1)) / 4
    k = stats.minimum_detectable_effect(1.0, 10, significance=0.05, power=0.80, universes=2)
    assert k * stats.ewc(q, SCALE).standard_error >= 1


@settings(max_examples=50, deadline=None)
@given(seed=st.integers(0, 2**32 - 1), scale_a=st.floats(0.01, 100), scale_b=st.floats(0.01, 100))
def test_sharpe_difference_ignores_size_and_changes_sign_when_swapped(
    seed: int, scale_a: float, scale_b: float
) -> None:
    a, b = _pair(seed)
    base = asdict(compare.sharpe_difference(_table(a), _table(b), CONFIG))
    scaled = asdict(compare.sharpe_difference(_table(scale_a * a), _table(scale_b * b), CONFIG))
    assert scaled == pytest.approx(base, rel=1e-9, abs=1e-9)
    swapped = compare.sharpe_difference(_table(b), _table(a), CONFIG)
    assert swapped.difference == pytest.approx(-base["difference"], abs=1e-12)
    assert swapped.standard_error == pytest.approx(base["standard_error"], abs=1e-12)
    assert swapped.p_value == pytest.approx(base["p_value"], abs=1e-9)


@pytest.mark.parametrize("multiple", [1.0, 3.0])
def test_sharpe_difference_refuses_a_series_against_itself(multiple: float) -> None:
    a, _ = _pair()
    with pytest.raises(ValueError, match="no test"):
        compare.sharpe_difference(_table(multiple * a), _table(a), CONFIG)


# Factor adjustment


def test_factor_adjusted_matches_least_squares_and_ewc_on_the_influence() -> None:
    a, b = _pair()
    market, carry = _factors()
    result = compare.factor_adjusted(_table(a), _table(b), _table(market), _table(carry), CONFIG)
    gap = a / a.std(ddof=1) - b / b.std(ddof=1)
    design = np.column_stack([np.ones(MONTHS), market, carry])
    fit = OLS(gap, design).fit()
    inverse = np.linalg.inv(design.T @ design / MONTHS)
    influence = np.array([(inverse @ x * e)[0] for x, e in zip(design, fit.resid, strict=True)])
    error = stats.ewc(influence, SCALE).standard_error * ROOT_YEAR
    half_width = student_t.ppf(0.975, 10) * error
    assert result.intercept == pytest.approx(fit.params[0] * ROOT_YEAR, abs=1e-10)
    assert result.market_exposure == pytest.approx(fit.params[1], abs=1e-10)
    assert result.carry_exposure == pytest.approx(fit.params[2], abs=1e-10)
    assert result.standard_error == pytest.approx(error, abs=1e-10)
    assert result.ci_low == pytest.approx(result.intercept - half_width, abs=1e-10)
    assert result.ci_high == pytest.approx(result.intercept + half_width, abs=1e-10)
    assert result.degrees_of_freedom == 10
    assert result.difference == pytest.approx(
        compare.sharpe_difference(_table(a), _table(b), CONFIG).difference, abs=1e-10
    )


def test_factor_adjusted_finds_the_planted_intercept_and_exposures() -> None:
    market, carry = _factors()
    b = _pair(3)[1]
    # A series with deviation 1 is its own volatility-scaled return.
    noise = np.random.default_rng(4).standard_normal(MONTHS)
    design = np.column_stack([np.ones(MONTHS), market, carry])
    noise -= design @ np.linalg.lstsq(design, noise, rcond=None)[0]
    a = 0.1 + 20 * market - 30 * carry + 0.5 * noise
    scale = a.std(ddof=1)
    result = compare.factor_adjusted(
        _table(a),
        _table(b),
        _table(market),
        _table(carry),
        CONFIG,
    )
    b_fit = OLS(b / b.std(ddof=1), design).fit()
    expected = np.array([0.1, 20, -30]) / scale - b_fit.params
    assert result.intercept == pytest.approx(expected[0] * ROOT_YEAR, abs=1e-10)
    assert result.market_exposure == pytest.approx(expected[1], abs=1e-9)
    assert result.carry_exposure == pytest.approx(expected[2], abs=1e-9)


def test_factor_adjusted_refuses_collinear_factors() -> None:
    a, b = _pair()
    market, _ = _factors()
    with pytest.raises(ValueError, match="collinear"):
        compare.factor_adjusted(_table(a), _table(b), _table(market), _table(2 * market), CONFIG)


# Months and input shape


def _calls() -> dict[str, tuple[list[pl.DataFrame], Callable[..., object]]]:
    a, b = _pair()
    market, carry = _factors()
    parts_a, cost_a = _portfolio(1)
    parts_b, cost_b = _portfolio(2)
    return {
        "sharpe_difference": (
            [_table(a), _table(b)],
            lambda *tables: compare.sharpe_difference(*tables, config=CONFIG),
        ),
        "factor_adjusted": (
            [_table(a), _table(b), _table(market), _table(carry)],
            lambda *tables: compare.factor_adjusted(*tables, config=CONFIG),
        ),
        "equal_risk_parts": (
            [
                _parts_table(parts_a),
                _parts_table(parts_b),
                _table(cost_a, COST),
                _table(cost_b, COST),
            ],
            compare.equal_risk_parts,
        ),
    }


BROKEN_MONTHS: dict[str, Callable[[pl.DataFrame], pl.DataFrame]] = {
    "shifted": lambda t: t.with_columns(pl.col(MONTH) + 1),
    "one short": lambda t: t.head(t.height - 1),
    "a hole": lambda t: pl.concat([t.head(50), t.slice(51)]),
    "a repeated month": lambda t: pl.concat([t, t.tail(1)]),
    "shuffled": lambda t: t.sample(fraction=1.0, shuffle=True, seed=1),
    "reversed": lambda t: t.reverse(),
}


@pytest.mark.parametrize("broken", BROKEN_MONTHS)
@pytest.mark.parametrize("name", ["sharpe_difference", "factor_adjusted", "equal_risk_parts"])
def test_months_must_match_exactly(name: str, broken: str) -> None:
    tables, call = _calls()[name]
    call(*tables)
    for position in range(len(tables)):
        changed = list(tables)
        changed[position] = BROKEN_MONTHS[broken](tables[position])
        with pytest.raises(ValueError, match="month"):
            call(*changed)
    # The same hole, or disorder, in every table is refused too.
    if broken in ("a hole", "a repeated month", "shuffled", "reversed"):
        with pytest.raises(ValueError, match="consecutive"):
            call(*(BROKEN_MONTHS[broken](table) for table in tables))


@settings(max_examples=50, deadline=None)
@given(data=st.data())
def test_any_change_to_the_months_of_one_table_is_refused(data: st.DataObject) -> None:
    tables, call = _calls()[
        data.draw(st.sampled_from(["sharpe_difference", "factor_adjusted", "equal_risk_parts"]))
    ]
    position = data.draw(st.integers(0, len(tables) - 1))
    row = data.draw(st.integers(0, MONTHS - 1))
    month = data.draw(
        st.integers(FIRST - 24, FIRST + MONTHS + 24).filter(lambda m: m != FIRST + row)
    )
    changed = list(tables)
    values = changed[position][MONTH].to_numpy().copy()
    values[row] = month
    changed[position] = changed[position].with_columns(pl.Series(MONTH, values))
    with pytest.raises(ValueError, match="month"):
        call(*changed)


@pytest.mark.parametrize("name", ["sharpe_difference", "factor_adjusted", "equal_risk_parts"])
@pytest.mark.parametrize(
    ("spoil", "message"),
    [
        (lambda t: t.with_columns(extra=pl.lit(1.0)), "expected columns"),
        (lambda t: t.drop(t.columns[-1]), "expected columns"),
        (lambda t: t.with_columns(pl.col(MONTH).cast(pl.Float64)), "integer"),
        (
            lambda t: t.with_columns(pl.lit(float("nan")).alias(t.columns[-1])),
            "missing or infinite",
        ),
        (lambda t: t.with_columns(pl.lit(None, pl.Float64).alias(t.columns[-1])), "missing"),
        (lambda t: t.head(23), "month"),
    ],
)
def test_unusable_table_is_an_error(
    name: str, spoil: Callable[[pl.DataFrame], pl.DataFrame], message: str
) -> None:
    tables, call = _calls()[name]
    with pytest.raises(ValueError, match=message):
        call(spoil(tables[0]), *tables[1:])


def test_a_negative_cost_is_an_error() -> None:
    parts, cost = _portfolio(1)
    other, other_cost = _portfolio(2)
    with pytest.raises(ValueError, match="negative"):
        compare.equal_risk_parts(
            _parts_table(parts),
            _parts_table(other),
            _table(cost - 0.01, COST),
            _table(other_cost, COST),
        )


# The test and the rule


@pytest.mark.parametrize("leverage", [3.0, 0.25])
@pytest.mark.parametrize("which", ["a", "b"])
def test_C77_leverage_cannot_win(which: str, leverage: float) -> None:
    a, b = _portfolio(1), _portfolio(2)

    def levered(p: tuple[dict[str, Values], Values]) -> tuple[dict[str, Values], Values]:
        return {name: leverage * values for name, values in p[0].items()}, leverage * p[1]

    changed_a = levered(a) if which == "a" else a
    changed_b = levered(b) if which == "b" else b
    before, after = _evidence(a, b), _evidence(changed_a, changed_b)

    raw_before = _net(*a).mean() - _net(*b).mean()
    raw_after = _net(*changed_a).mean() - _net(*changed_b).mean()
    assert abs(raw_after - raw_before) > 1e-4
    for name in ("development", "next_month", "adjusted"):
        assert asdict(getattr(after, name)) == pytest.approx(
            asdict(getattr(before, name)), abs=1e-10
        ), name
    for name in ("a", "b", "gap"):
        assert asdict(getattr(after.parts, name)) == pytest.approx(
            asdict(getattr(before.parts, name)), abs=1e-10
        ), name
    judged_before, judged_after = _judge(before), _judge(after)
    assert judged_after.verdict == judged_before.verdict
    assert judged_after.conditions == judged_before.conditions
    assert judged_after.adjusted_p_value == pytest.approx(judged_before.adjusted_p_value, abs=1e-10)


def _equal_sharpe_pairs(n: int, phi: float, shock: str, seed: int) -> tuple[Values, Values]:
    """``PAIRS`` pairs with the same true Sharpe ratio, one with twice the volatility."""
    rng = np.random.default_rng(seed)
    burn = 100
    noise = rng.standard_normal((2, PAIRS, n + burn))
    noise[1] = CORRELATION * noise[0] + np.sqrt(1 - CORRELATION**2) * noise[1]
    if shock == "t4":
        # Bivariate Student-t with 4 degrees of freedom, scaled to variance 1.
        noise *= np.sqrt(2 / rng.chisquare(4, (PAIRS, n + burn)))
    for t in range(1, n + burn):
        noise[:, :, t] += phi * noise[:, :, t - 1]
    # Variance of the AR(1) series is 1 / (1 - phi^2).
    noise = noise[:, :, burn:] * np.sqrt(1 - phi**2)
    sharpe = YEARLY_SHARPE / ROOT_YEAR
    return DEVIATION_A * (sharpe + noise[0]), DEVIATION_B * (sharpe + noise[1])


def _compare_rows(a: Values, b: Values) -> list[SharpeDifference]:
    months = pl.Series(MONTH, FIRST + np.arange(a.shape[1]))
    return [
        compare.sharpe_difference(
            pl.DataFrame([months, pl.Series(RETURN, row_a)]),
            pl.DataFrame([months, pl.Series(RETURN, row_b)]),
            CONFIG,
        )
        for row_a, row_b in zip(a, b, strict=True)
    ]


@pytest.mark.parametrize("shock", SHOCKS)
@pytest.mark.parametrize("phi", AUTOCORRELATIONS)
@pytest.mark.parametrize("n", LENGTHS)
def test_C78_equal_sharpe_ratios_are_kept_and_the_stated_edge_is_found(
    n: int, phi: float, shock: str
) -> None:
    a, b = _equal_sharpe_pairs(n, phi, shock, CONFIG.base_seed)
    null = _compare_rows(a, b)
    at_5 = float(np.mean([result.p_value <= 0.05 for result in null]))
    at_2_5 = float(np.mean([result.p_value <= 0.025 for result in null]))
    # A sample without an edge counts as an infinite one.
    edges = [r.smallest_detectable_edge for r in null]
    edges = np.array([np.inf if edge is None else edge for edge in edges])
    edge = float(np.median(edges))
    none = float(np.mean(np.isinf(edges)))

    a, b = _equal_sharpe_pairs(n, phi, shock, CONFIG.base_seed + 1)
    # Raise the true Sharpe ratio of a by the edge: its true deviation is known.
    a = a + edge / ROOT_YEAR * DEVIATION_A
    planted = _compare_rows(a, b)
    power = float(np.mean([r.p_value <= 0.025 and r.difference > 0 for r in planted]))
    print(
        f"\nn={n} autocorrelation={phi} shocks={shock}: rejects {at_5:.4f} at 5% and"
        f" {at_2_5:.4f} at 2.5%; median edge {edge:.3f} a year ({none:.4f} none),"
        f" found in {power:.4f}"
    )
    assert 0.040 <= at_5 <= 0.070
    assert 0.018 <= at_2_5 <= 0.038
    assert 0.74 <= power <= 0.84
    assert none <= 0.03


def _carry_case(extra_in: str) -> UniverseEvidence:
    """Equal spread-change mean and volatility; ``a`` earns 30bp a month more."""
    rng = np.random.default_rng(79)
    shocks = rng.standard_normal((2, MONTHS))
    change_a = _standardised(shocks[0], 0.002, 0.01)
    change_b = _standardised(0.9 * shocks[0] + np.sqrt(0.19) * shocks[1], 0.002, 0.01)
    carry = np.full(MONTHS, 0.003)
    zero = np.zeros(MONTHS)
    parts_b = {"carry": carry, "spread_change": change_b, "default_missing": zero,
               "unexplained": zero}  # fmt: skip
    parts_a = {**parts_b, "spread_change": change_a}
    parts_a[extra_in] = parts_a[extra_in] + 0.003
    cost = np.full(MONTHS, 0.0005)
    return _evidence((parts_a, cost), (parts_b, cost))


def test_C79_more_carry_is_not_mispricing() -> None:
    in_disguise = _carry_case("carry")
    assert in_disguise.development.difference > 0
    assert in_disguise.development.p_value <= 0.025
    assert in_disguise.parts.gap.carry > 0
    assert in_disguise.parts.gap.spread_change == pytest.approx(0, abs=1e-12)
    judged = _judge(in_disguise)
    assert judged.conditions[Condition.SIGNIFICANT_GAP]
    assert Condition.NOT_JUST_CARRY in judged.failed
    assert judged.verdict == Verdict.CARRY_OR_MARKET

    as_spread_change = _judge(_carry_case("spread_change"))
    assert as_spread_change.conditions[Condition.SIGNIFICANT_GAP]
    assert as_spread_change.conditions[Condition.NOT_JUST_CARRY]
    assert as_spread_change.verdict == Verdict.ADDS_VALUE


@pytest.mark.parametrize("seed", range(5))
def test_C80_parts_add_up_to_the_sharpe_ratios_and_the_primary_number(seed: int) -> None:
    a, b = _portfolio(seed), _portfolio(seed + 100)
    split = compare.equal_risk_parts(
        _parts_table(a[0]), _parts_table(b[0]), _table(a[1], COST), _table(b[1], COST)
    )
    primary = compare.sharpe_difference(_table(_net(*a)), _table(_net(*b)), CONFIG)
    for portfolio, found, sharpe in (
        (a, split.a, primary.sharpe_a),
        (b, split.b, primary.sharpe_b),
    ):
        net = _net(*portfolio)
        scale = ROOT_YEAR / net.std(ddof=1)
        for name in PARTS:
            assert getattr(found, name) == pytest.approx(portfolio[0][name].mean() * scale)
        assert found.costs == pytest.approx(-portfolio[1].mean() * scale)
        assert found.total == pytest.approx(net.mean() * scale, abs=1e-12)
        assert found.total == pytest.approx(sharpe, abs=1e-10)
    for found, total in (
        (split.a, primary.sharpe_a),
        (split.b, primary.sharpe_b),
        (split.gap, primary.difference),
    ):
        added = sum(getattr(found, name) for name in (*PARTS, "costs"))
        assert added == pytest.approx(total, abs=1e-10)
        assert found.total == pytest.approx(total, abs=1e-10)


def test_C81_a_default_loss_is_in_its_own_part_and_counts_against_condition_3() -> None:
    # The attribution of one bond's loss to the part is made by the decomposition;
    # here the loss arrives in that part and must reach the rule.
    b = _portfolio(2)
    parts, cost = _portfolio(2)
    parts["spread_change"] = parts["spread_change"] + 0.003
    without = _evidence((parts, cost), b)
    assert _judge(without).conditions[Condition.NOT_JUST_CARRY]

    loss = np.zeros(MONTHS)
    loss[60] = -0.6
    hit = {**parts, "default_missing": parts["default_missing"] + loss}
    found = _evidence((hit, cost), b)
    scale = ROOT_YEAR / _net(hit, cost).std(ddof=1)
    assert found.parts.a.default_missing == pytest.approx(hit["default_missing"].mean() * scale)
    assert found.parts.a.total == pytest.approx(found.development.sharpe_a, abs=1e-10)
    assert found.parts.a.spread_change + found.parts.a.default_missing < 0
    judged = _judge(found)
    assert not judged.conditions[Condition.NOT_JUST_CARRY]


def _stated(difference: float, p_value: float) -> SharpeDifference:
    return SharpeDifference(
        n_months=MONTHS,
        sharpe_a=1.0,
        sharpe_b=1.0 - difference,
        difference=difference,
        standard_error=0.2,
        t_stat=difference / 0.2,
        p_value=p_value,
        ci_low=difference - 0.4,
        ci_high=difference + 0.4,
        smallest_detectable_edge=0.6,
        degrees_of_freedom=10,
    )


def _stated_evidence(holds: tuple[bool, ...], p_value: float = 0.001) -> UniverseEvidence:
    """Evidence in which conditions 1 to 6 hold exactly as given."""

    def sign(holding: bool, size: float = 0.3) -> float:
        return size if holding else -size

    significant, profitable, not_carry, not_exposure, holdout, next_month = holds
    difference = sign(significant, 0.5)
    spread_change = sign(not_carry)

    def split(total: float, spread: float, costs: float) -> compare.SharpeParts:
        return compare.SharpeParts(
            carry=total - spread - costs,
            spread_change=spread,
            default_missing=0.0,
            unexplained=0.0,
            costs=costs,
            total=total,
        )

    a_total = sign(profitable, 1.0)
    # More than a loses after costs: when it is not profitable, only costs make it so.
    costs = -1.5
    return UniverseEvidence(
        development=_stated(difference, p_value),
        parts=compare.EqualRiskParts(
            a=split(a_total, 0.0, costs),
            b=split(a_total - difference, -spread_change, costs),
            gap=split(difference, spread_change, 0.0),
        ),
        adjusted=FactorAdjusted(
            difference=difference,
            intercept=sign(not_exposure),
            standard_error=0.2,
            ci_low=-1.0,
            ci_high=1.0,
            market_exposure=0.0,
            carry_exposure=0.0,
            degrees_of_freedom=10,
        ),
        next_month=_stated(sign(next_month), p_value),
        holdout=_stated(sign(holdout), 0.5),
    )


def _protocol_rule(holds: tuple[bool, ...]) -> str:
    """The decision rule of ``docs/PROTOCOL.md``, written out a second time."""
    one, two, three, four, five, six = holds
    if one and two and three and four and five and six:
        return "ML adds value"
    if one and two and five and six and not (three and four):
        return "ML earns more, but as carry or market risk"
    return "No detectable edge"


def test_C82_every_combination_of_the_six_conditions_in_two_universes() -> None:
    combinations = list(itertools.product([True, False], repeat=6))
    built = {holds: _stated_evidence(holds) for holds in combinations}
    seen = set()
    for ig, hy in itertools.product(combinations, repeat=2):
        judged = compare.verdict({"IG": built[ig], "HY": built[hy]}, CONFIG)
        for name, holds in (("IG", ig), ("HY", hy)):
            found = judged[name]
            assert found.verdict == _protocol_rule(holds), (name, ig, hy)
            assert tuple(found.conditions[c] for c in Condition) == holds
            assert found.failed == tuple(c for c in Condition if not holds[c - 1])
            seen.add(found.verdict)
    assert seen == {Verdict.ADDS_VALUE, Verdict.CARRY_OR_MARKET, Verdict.NO_EDGE}


@pytest.mark.parametrize(
    ("p_ig", "p_hy", "passes_ig", "passes_hy", "adjusted"),
    [
        (0.03, 0.04, False, False, (0.06, 0.06)),
        (0.04, 0.03, False, False, (0.06, 0.06)),
        (0.02, 0.04, True, True, (0.04, 0.04)),
        (0.01, 0.06, True, False, (0.02, 0.06)),
        (0.025, 0.05, True, True, (0.05, 0.05)),
        (0.026, 0.5, False, False, (0.052, 0.5)),
    ],
)
def test_C82_holm_across_the_universes(
    p_ig: float, p_hy: float, passes_ig: bool, passes_hy: bool, adjusted: tuple[float, float]
) -> None:
    everything = (True,) * 6
    judged = compare.verdict(
        {"IG": _stated_evidence(everything, p_ig), "HY": _stated_evidence(everything, p_hy)},
        CONFIG,
    )
    for name, passes, p_value in zip(("IG", "HY"), (passes_ig, passes_hy), adjusted, strict=True):
        assert judged[name].adjusted_p_value == pytest.approx(p_value)
        assert judged[name].conditions[Condition.SIGNIFICANT_GAP] == passes
        assert judged[name].verdict == (Verdict.ADDS_VALUE if passes else Verdict.NO_EDGE)


@pytest.mark.parametrize("holds", list(itertools.product([True, False], repeat=6)))
def test_C82_without_holdout_the_verdict_is_pending(holds: tuple[bool, ...]) -> None:
    universe = replace(_stated_evidence(holds), holdout=None)
    found = _judge(universe)
    development = [c for c in Condition if c != Condition.POSITIVE_IN_HOLDOUT]
    assert found.verdict == Verdict.PENDING == "pending holdout"
    assert list(found.conditions) == development
    assert found.failed == tuple(c for c in development if not holds[c - 1])


@pytest.mark.parametrize("holds", list(itertools.product([True, False], repeat=6)))
def test_a_verdict_is_settled_only_when_no_holdout_could_change_it(holds: tuple[bool, ...]) -> None:
    either = {_protocol_rule((*holds[:4], holdout, holds[5])) for holdout in (True, False)}
    expected = either.pop() if len(either) == 1 else None
    universe = _stated_evidence(holds)
    assert _judge(universe).settled == expected
    assert _judge(replace(universe, holdout=None)).settled == expected


def test_C82_condition_3_needs_both_signs_with_and_without_the_unexplained_part() -> None:
    base = _stated_evidence((True,) * 6)
    for spread, default, unexplained, holds in (
        (0.3, -0.1, 0.0, True),
        (0.3, -0.4, 0.5, False),  # negative without the unexplained part
        (0.3, 0.0, -0.4, False),  # negative with it
        (-0.1, 0.3, 0.0, True),  # defaults count with spread changes
    ):
        gap = replace(
            base.parts.gap,
            spread_change=spread,
            default_missing=default,
            unexplained=unexplained,
            carry=base.parts.gap.total - spread - default - unexplained,
        )
        universe = replace(base, parts=replace(base.parts, gap=gap))
        assert _judge(universe).conditions[Condition.NOT_JUST_CARRY] == holds


def test_C82_rounding_error_is_not_a_positive_sign() -> None:
    base = _stated_evidence((True,) * 6)
    universe = replace(base, adjusted=replace(base.adjusted, intercept=1e-16))
    assert not _judge(universe).conditions[Condition.NOT_JUST_EXPOSURE]


def test_verdict_refuses_incomplete_or_mixed_evidence() -> None:
    universe = _stated_evidence((True,) * 6)
    with pytest.raises(ValueError, match="2 universes"):
        compare.verdict({"IG": universe}, CONFIG)
    with pytest.raises(ValueError, match="some universes only"):
        compare.verdict({"IG": universe, "HY": replace(universe, holdout=None)}, CONFIG)
    other_adjustment = replace(universe, adjusted=replace(universe.adjusted, difference=0.1))
    with pytest.raises(ValueError, match="HY: the factor adjustment"):
        compare.verdict({"IG": universe, "HY": other_adjustment}, CONFIG)
    other_parts = replace(universe, development=_stated(0.4, 0.001))
    with pytest.raises(ValueError, match="IG: the parts"):
        compare.verdict({"IG": other_parts, "HY": universe}, CONFIG)
