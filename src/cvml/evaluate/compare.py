"""Is portfolio ``a`` better than portfolio ``b`` at equal risk, and the verdict.

``a`` is the challenger (the flexible model) and ``b`` the benchmark (the linear
one). Every monthly input is a table with an integer ``month`` column
(``year * 12 + month``, consecutive) beside its values: :data:`RETURN` for a
return, :data:`COST` for trading costs and :data:`PARTS` for the parts of a gross
return. The tables of one call must hold exactly the same months in the same
order. Returns and costs are decimals per month; a portfolio's Sharpe ratio is
the mean of its net return over its standard deviation (n - 1) over all months.

Sharpe ratios and everything in their units are stated per year.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from enum import IntEnum, StrEnum

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.stats import t as student_t
from statsmodels.regression.linear_model import OLS

from cvml.config import Config
from cvml.evaluate import stats

MONTH = "month"
RETURN = "ret"
COST = "cost"
# The four parts of a gross excess return. They add up to it.
PARTS = ("carry", "spread_change", "default_missing", "unexplained")

_ROOT_YEAR = math.sqrt(stats.MONTHS_PER_YEAR)
# A sign condition needs more than rounding error, in yearly Sharpe units.
_ZERO = 1e-12
# Two results describe the same pair of series when their gaps agree this well.
_SAME_GAP = 1e-8


@dataclass(frozen=True)
class SharpeDifference:
    """The gap in yearly Sharpe ratio, ``a`` minus ``b``, with its EWC test.

    ``ci_low`` and ``ci_high`` bound the gap. ``smallest_detectable_edge`` is the
    smallest true gap that a sample like this one would find with the power of
    the settings file, at the harder Holm step, with the standard error taken at
    that gap. It is ``None`` when the sample cannot promise that power for any
    gap.
    """

    n_months: int
    sharpe_a: float
    sharpe_b: float
    difference: float
    standard_error: float
    t_stat: float
    p_value: float
    ci_low: float
    ci_high: float
    smallest_detectable_edge: float | None
    degrees_of_freedom: int


@dataclass(frozen=True)
class FactorAdjusted:
    """The equal-risk gap after the credit market and the carry factor.

    The monthly regression is ``r_a / sd_a - r_b / sd_b`` on a constant, market
    and carry. ``difference`` is the gap before the regression and ``intercept``
    what is left of it, both per year. The exposures are in volatility units per
    unit of factor return.
    """

    difference: float
    intercept: float
    standard_error: float
    ci_low: float
    ci_high: float
    market_exposure: float
    carry_exposure: float
    degrees_of_freedom: int


@dataclass(frozen=True)
class SharpeParts:
    """A yearly net Sharpe ratio, or a gap between two, split by source.

    ``costs`` is what trading takes away, so it is zero or negative in one
    portfolio. The five parts add up to ``total``.
    """

    carry: float
    spread_change: float
    default_missing: float
    unexplained: float
    costs: float
    total: float


@dataclass(frozen=True)
class EqualRiskParts:
    """Both net Sharpe ratios, ``a`` and ``b``, and their ``gap``, split by source."""

    a: SharpeParts
    b: SharpeParts
    gap: SharpeParts


@dataclass(frozen=True)
class UniverseEvidence:
    """What the decision rule reads for one universe.

    ``development``, ``parts`` and ``adjusted`` describe the same two net return
    series. ``next_month`` is the comparison with the return that starts in the
    next month. ``holdout`` is ``None`` until the holdout is opened.
    """

    development: SharpeDifference
    parts: EqualRiskParts
    adjusted: FactorAdjusted
    next_month: SharpeDifference
    holdout: SharpeDifference | None = None


class Condition(IntEnum):
    """The six conditions of the decision rule, numbered as in ``docs/PROTOCOL.md``."""

    SIGNIFICANT_GAP = 1
    PROFITABLE_AFTER_COSTS = 2
    NOT_JUST_CARRY = 3
    NOT_JUST_EXPOSURE = 4
    POSITIVE_IN_HOLDOUT = 5
    POSITIVE_NEXT_MONTH = 6


class Verdict(StrEnum):
    """The outcomes of the decision rule, and ``PENDING`` before the holdout."""

    ADDS_VALUE = "ML adds value"
    CARRY_OR_MARKET = "ML earns more, but as carry or market risk"
    NO_EDGE = "No detectable edge"
    PENDING = "pending holdout"


@dataclass(frozen=True)
class UniverseVerdict:
    """The verdict of one universe.

    ``conditions`` holds the conditions that could be judged: all six, or all but
    the holdout one. ``adjusted_p_value`` is after Holm across the universes.
    """

    verdict: Verdict
    conditions: dict[Condition, bool]
    adjusted_p_value: float

    @property
    def failed(self) -> tuple[Condition, ...]:
        """The conditions that do not hold."""
        return tuple(condition for condition, holds in self.conditions.items() if not holds)

    @property
    def settled(self) -> Verdict | None:
        """The verdict that the rule gives whatever the holdout shows, or ``None``."""
        positive, negative = (
            _outcome({**self.conditions, Condition.POSITIVE_IN_HOLDOUT: holds})
            for holds in (True, False)
        )
        return positive if positive == negative else None


def sharpe_difference(a: pl.DataFrame, b: pl.DataFrame, config: Config) -> SharpeDifference:
    """Yearly Sharpe ratio of ``a`` minus that of ``b``, on net returns.

    ``a`` and ``b`` have ``month`` (month index) and ``ret`` (net return, decimal per
    month), the same consecutive months, at least 24. ``config`` gives the
    significance, the power and the EWC scale.

    Returns a :class:`SharpeDifference`: Sharpe ratios, gap, interval and smallest
    detectable gap per year, with a two-sided p-value.

    Each portfolio gives an influence series ``psi = z - S / 2 * (z ** 2 - 1)``,
    with ``z`` its standardised return and ``S`` its monthly Sharpe ratio, so
    ``psi`` carries the uncertainty of the mean and of the volatility. The standard
    error of the gap is the EWC standard error of ``psi_a - psi_b``. The smallest
    detectable edge does not use that one: a higher Sharpe ratio makes its own
    estimate noisier (see :func:`_detectable_edge`).

    Raises :class:`ValueError` for other columns, months that differ or have a hole,
    a missing value, a constant series, or two series that differ only in size.
    """
    returns_a, returns_b = (values[:, 0] for values in _aligned([a, b], (RETURN,)))
    sharpe_a, z_a = _standardise(returns_a)
    sharpe_b, z_b = _standardise(returns_b)
    psi_a, psi_b = _influence(z_a, sharpe_a), _influence(z_b, sharpe_b)
    if np.allclose(psi_a, psi_b, rtol=0, atol=1e-10):
        raise ValueError(
            "one series is the other at another size, or itself: their gap has no test"
        )

    influence = stats.ewc(psi_a - psi_b, config.statistics.ewc_scale)
    nu = influence.degrees_of_freedom
    difference = (sharpe_a - sharpe_b) * _ROOT_YEAR
    standard_error = influence.standard_error * _ROOT_YEAR
    t_stat = difference / standard_error
    half_width = float(student_t.ppf(1 - config.decision.significance / 2, nu)) * standard_error
    edge = _detectable_edge(z_a, z_b, (sharpe_a + sharpe_b) / 2, nu, config)
    return SharpeDifference(
        n_months=len(returns_a),
        sharpe_a=sharpe_a * _ROOT_YEAR,
        sharpe_b=sharpe_b * _ROOT_YEAR,
        difference=difference,
        standard_error=standard_error,
        t_stat=t_stat,
        p_value=float(2 * student_t.sf(abs(t_stat), nu)),
        ci_low=difference - half_width,
        ci_high=difference + half_width,
        smallest_detectable_edge=None if edge is None else edge * _ROOT_YEAR,
        degrees_of_freedom=nu,
    )


def factor_adjusted(
    a: pl.DataFrame,
    b: pl.DataFrame,
    market: pl.DataFrame,
    carry: pl.DataFrame,
    config: Config,
) -> FactorAdjusted:
    """The equal-risk gap after the credit market and the carry factor.

    ``a`` and ``b`` are net returns as for :func:`sharpe_difference`; ``market`` and
    ``carry`` are factor returns with the same columns and months. ``config`` gives
    the significance and the EWC scale. Least squares of ``a / sd_a - b / sd_b`` on a
    constant and the two factors. Returns a :class:`FactorAdjusted`, per year. The
    interval of the intercept comes from the EWC test of its influence series, the
    intercept's row of ``(X'X / n)^-1 X_t e_t``. Raises :class:`ValueError` for
    tables that do not fit, or a constant and factors that are collinear.
    """
    returns_a, returns_b, market_values, carry_values = (
        values[:, 0] for values in _aligned([a, b, market, carry], (RETURN,))
    )
    gap = returns_a / _volatility(returns_a) - returns_b / _volatility(returns_b)
    n = len(gap)
    design = np.column_stack([np.ones(n), market_values, carry_values])
    if np.linalg.matrix_rank(design) < design.shape[1]:
        raise ValueError("constant, market and carry are collinear")
    fit = OLS(gap, design).fit()
    intercept, market_exposure, carry_exposure = (float(value) for value in fit.params)
    weights = np.linalg.solve(design.T @ design / n, design.T)[0]
    test = stats.ewc(weights * np.asarray(fit.resid), config.statistics.ewc_scale)
    half_width = (
        float(student_t.ppf(1 - config.decision.significance / 2, test.degrees_of_freedom))
        * test.standard_error
    )
    return FactorAdjusted(
        difference=float(np.mean(gap)) * _ROOT_YEAR,
        intercept=intercept * _ROOT_YEAR,
        standard_error=test.standard_error * _ROOT_YEAR,
        ci_low=(intercept - half_width) * _ROOT_YEAR,
        ci_high=(intercept + half_width) * _ROOT_YEAR,
        market_exposure=market_exposure,
        carry_exposure=carry_exposure,
        degrees_of_freedom=test.degrees_of_freedom,
    )


def equal_risk_parts(
    parts_a: pl.DataFrame,
    parts_b: pl.DataFrame,
    costs_a: pl.DataFrame,
    costs_b: pl.DataFrame,
) -> EqualRiskParts:
    """Both net Sharpe ratios, and their gap, split into the parts of the return.

    ``parts_a`` and ``parts_b`` have ``month`` and the four columns of
    :data:`PARTS`; ``costs_a`` and ``costs_b`` have ``month`` and ``cost``. All are
    decimals per month over the same months. A portfolio's net return is the sum of
    the parts minus its cost, and every part's mean is divided by the volatility of
    that net return. Returns :class:`EqualRiskParts`, per year. Raises
    :class:`ValueError` for tables that do not fit, a negative cost or a constant net
    return.
    """
    gross_a, gross_b = _aligned([parts_a, parts_b], PARTS)
    cost_a, cost_b = (values[:, 0] for values in _aligned([costs_a, costs_b], (COST,)))
    if not np.array_equal(parts_a[MONTH].to_numpy(), costs_a[MONTH].to_numpy()):
        raise ValueError("months of the parts and of the costs differ")
    a = _split(gross_a, cost_a)
    b = _split(gross_b, cost_b)
    gap = SharpeParts(
        **{f.name: getattr(a, f.name) - getattr(b, f.name) for f in fields(SharpeParts)}
    )
    return EqualRiskParts(a=a, b=b, gap=gap)


def verdict(evidence: Mapping[str, UniverseEvidence], config: Config) -> dict[str, UniverseVerdict]:
    """The decision rule of the study, one verdict per universe.

    ``evidence`` maps each universe to its :class:`UniverseEvidence` and ``config``
    gives the significance and the number of universes. Returns a
    :class:`UniverseVerdict` per universe.

    Condition 1 needs a positive gap whose p-value is at most ``significance`` after
    Holm across the universes. Conditions 2 to 6 ask for the sign only: a positive
    net Sharpe ratio of ``a``; a positive equal-risk gap from spread changes and
    defaults, both without and with the unexplained part; a positive intercept after
    market and carry; a positive gap in the holdout; and a positive gap with next
    month's return.

    ML adds value when all six hold. It earns more, but as carry or market risk, when
    1, 2, 5 and 6 hold and 3 or 4 fails. Everything else is no detectable edge.
    Without holdout data the verdict is pending, also when the other conditions
    already decide it: see :attr:`UniverseVerdict.settled`.

    Raises :class:`ValueError` for another number of universes, a holdout for only
    some of them, or evidence whose parts do not come from the same two series.
    """
    if len(evidence) != config.decision.universes:
        raise ValueError(f"expected {config.decision.universes} universes, got {len(evidence)}")
    opened = {universe.holdout is not None for universe in evidence.values()}
    if len(opened) != 1:
        raise ValueError("the holdout is given for some universes only")
    for name, universe in evidence.items():
        _check_same_series(name, universe)

    adjusted = stats.holm([universe.development.p_value for universe in evidence.values()])
    return {
        name: _judge(universe, float(p_value), config.decision.significance)
        for (name, universe), p_value in zip(evidence.items(), adjusted, strict=True)
    }


def _judge(universe: UniverseEvidence, p_value: float, significance: float) -> UniverseVerdict:
    gap = universe.parts.gap
    from_prices = gap.spread_change + gap.default_missing
    conditions = {
        Condition.SIGNIFICANT_GAP: (
            universe.development.difference > _ZERO and p_value <= significance
        ),
        Condition.PROFITABLE_AFTER_COSTS: universe.parts.a.total > _ZERO,
        Condition.NOT_JUST_CARRY: from_prices > _ZERO and from_prices + gap.unexplained > _ZERO,
        Condition.NOT_JUST_EXPOSURE: universe.adjusted.intercept > _ZERO,
    }
    if universe.holdout is not None:
        conditions[Condition.POSITIVE_IN_HOLDOUT] = universe.holdout.difference > _ZERO
    conditions[Condition.POSITIVE_NEXT_MONTH] = universe.next_month.difference > _ZERO

    outcome = Verdict.PENDING if universe.holdout is None else _outcome(conditions)
    return UniverseVerdict(verdict=outcome, conditions=conditions, adjusted_p_value=p_value)


def _outcome(conditions: Mapping[Condition, bool]) -> Verdict:
    """The verdict on all six conditions."""
    risk = {Condition.NOT_JUST_CARRY, Condition.NOT_JUST_EXPOSURE}
    if all(conditions.values()):
        return Verdict.ADDS_VALUE
    if all(holds for condition, holds in conditions.items() if condition not in risk):
        return Verdict.CARRY_OR_MARKET
    return Verdict.NO_EDGE


def _check_same_series(name: str, universe: UniverseEvidence) -> None:
    expected = universe.development.difference
    for label, found in (
        ("parts", universe.parts.gap.total),
        ("factor adjustment", universe.adjusted.difference),
    ):
        if not math.isclose(found, expected, rel_tol=_SAME_GAP, abs_tol=_SAME_GAP):
            raise ValueError(
                f"{name}: the {label} has a gap of {found}, the comparison {expected}:"
                " they are not from the same two series"
            )


def _split(gross: NDArray[np.float64], cost: NDArray[np.float64]) -> SharpeParts:
    if np.any(cost < 0):
        raise ValueError("a cost is negative")
    net = gross.sum(axis=1) - cost
    scale = _ROOT_YEAR / _volatility(net)
    means = dict(zip(PARTS, (float(v) for v in gross.mean(axis=0) * scale), strict=True))
    return SharpeParts(
        **means,
        costs=-float(cost.mean()) * scale,
        total=float(net.mean()) * scale,
    )


def _standardise(returns: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
    """Monthly Sharpe ratio and standardised returns."""
    mean = float(np.mean(returns))
    deviation = _volatility(returns)
    return mean / deviation, (returns - mean) / deviation


def _influence(z: NDArray[np.float64], sharpe: float) -> NDArray[np.float64]:
    return z - sharpe / 2 * (z**2 - 1)


def _detectable_edge(
    z_a: NDArray[np.float64],
    z_b: NDArray[np.float64],
    mean_sharpe: float,
    degrees_of_freedom: int,
    config: Config,
) -> float | None:
    """Smallest monthly Sharpe gap found with the stated power, or ``None``.

    With the two Sharpe ratios at ``mean_sharpe`` plus and minus half a gap
    ``g``, the difference of the influence series is ``p - g q``. With ``V`` the
    squared EWC standard error of a series, ``C`` the matching covariance of
    ``p`` and ``q`` and ``k`` the detectable effect of a unit standard error,
    ``g = k sqrt(V(p - g q))``, so ``g`` is the positive root of
    ``(1 - k^2 V(q)) g^2 + 2 k^2 C g - k^2 V(p) = 0``. There is none when
    ``k^2 V(q) >= 1``: the noise then grows at least as fast as the gap.
    """

    def variance(series: NDArray[np.float64]) -> float:
        return stats.ewc(series, config.statistics.ewc_scale).standard_error ** 2

    p = _influence(z_a, mean_sharpe) - _influence(z_b, mean_sharpe)
    q = ((z_a**2 - 1) + (z_b**2 - 1)) / 4
    variance_p, variance_q = variance(p), variance(q)
    covariance = (variance(p + q) - variance_p - variance_q) / 2
    decision = config.decision
    k = stats.minimum_detectable_effect(
        1.0,
        degrees_of_freedom,
        significance=decision.significance,
        power=decision.power,
        universes=decision.universes,
    )
    square = 1 - k**2 * variance_q
    if square <= 0:
        return None
    linear = 2 * k**2 * covariance
    constant = -(k**2) * variance_p
    return (-linear + math.sqrt(linear**2 - 4 * square * constant)) / (2 * square)


def _volatility(returns: NDArray[np.float64]) -> float:
    if np.ptp(returns) == 0:
        raise ValueError("series is constant: its Sharpe ratio is undefined")
    return float(np.std(returns, ddof=1))


def _aligned(tables: list[pl.DataFrame], columns: tuple[str, ...]) -> list[NDArray[np.float64]]:
    """The value columns of each table, once all months are checked to match."""
    expected = {MONTH, *columns}
    months = []
    values = []
    for table in tables:
        if set(table.columns) != expected:
            raise ValueError(f"expected columns {sorted(expected)}, got {sorted(table.columns)}")
        if not table[MONTH].dtype.is_integer() or table[MONTH].null_count():
            raise ValueError("month must be an integer without missing values")
        months.append(table[MONTH].to_numpy().astype(np.int64))
        array = table.select(columns).to_numpy().astype(np.float64)
        if not np.all(np.isfinite(array)):
            raise ValueError("series holds a missing or infinite value")
        values.append(array)
    if len(months[0]) < stats.MIN_MONTHS:
        raise ValueError(f"need at least {stats.MIN_MONTHS} months, got {len(months[0])}")
    if np.any(np.diff(months[0]) != 1):
        raise ValueError("months must be consecutive and in order")
    if any(not np.array_equal(months[0], other) for other in months[1:]):
        raise ValueError("months of the series differ")
    return values
