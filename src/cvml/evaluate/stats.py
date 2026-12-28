"""How uncertain the average of a monthly return series is.

Every series holds one value per calendar month, in time order and without holes:
the lag corrections count months, not rows. Returns are decimals per month. A
missing or infinite value is an error and is never dropped.

The test that decides the study is the equal-weighted cosine (EWC) test of a
zero mean (Lazarus, Lewis, Stock and Watson, 2018, JBES 36(4)): see :func:`ewc`.
Newey-West and the stationary bootstrap are shown beside it for comparison with
the literature and decide nothing. Tests and intervals are two-sided at the
significance level of the settings file.
"""

import math
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq
from scipy.special import gammaln
from scipy.stats import nct
from scipy.stats import t as student_t
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.multitest import multipletests

from cvml.config import Config

MONTHS_PER_YEAR = 12
MIN_MONTHS = 24
# The noncentral-t shift is searched here: SciPy returns NaN for large shifts.
SHIFT_BRACKET = (1.0, 8.0)


@dataclass(frozen=True)
class NeweyWest:
    """Mean of a series with its autocorrelation-robust test against zero.

    ``mean`` and ``standard_error`` are in the units of the series.
    """

    mean: float
    standard_error: float
    t_stat: float
    p_value: float


@dataclass(frozen=True)
class EWC:
    """Mean of a series with its equal-weighted cosine test against zero."""

    mean: float
    standard_error: float
    t_stat: float
    p_value: float
    degrees_of_freedom: int

    def interval(self, significance: float) -> tuple[float, float]:
        """Interval of the mean at level ``1 - significance``, as (low, high)."""
        critical = float(student_t.ppf(1 - significance / 2, self.degrees_of_freedom))
        half_width = critical * self.standard_error
        return self.mean - half_width, self.mean + half_width


@dataclass(frozen=True)
class SeriesSummary:
    """The statistics of one return series, per month or per year (``period``).

    ``standard_error``, ``t_stat``, ``p_value``, ``ci_low``, ``ci_high``,
    ``sharpe_adjusted`` and ``minimum_detectable_effect`` come from the EWC test
    with ``degrees_of_freedom`` degrees of freedom. ``ci_low`` and ``ci_high``
    bound the mean. ``minimum_detectable_effect`` is the smallest true mean that
    a sample like this one would find with the power of the settings file. The
    ``newey_west`` and ``bootstrap`` fields are references only.
    """

    period: Literal["month", "year"]
    n_months: int
    mean: float
    volatility: float
    sharpe: float
    sharpe_adjusted: float
    standard_error: float
    t_stat: float
    p_value: float
    ci_low: float
    ci_high: float
    minimum_detectable_effect: float
    degrees_of_freedom: int
    newey_west_t: float
    newey_west_p: float
    bootstrap_low: float
    bootstrap_high: float

    def annualised(self) -> "SeriesSummary":
        """The same statistics per year.

        The mean, and everything measured in the units of the mean, is multiplied
        by 12. Volatility and Sharpe ratios are multiplied by the square root of
        12. The t-statistics, p-values and degrees of freedom do not change.
        """
        if self.period != "month":
            raise ValueError("already annualised")
        root = float(np.sqrt(MONTHS_PER_YEAR))
        return replace(
            self,
            period="year",
            mean=self.mean * MONTHS_PER_YEAR,
            standard_error=self.standard_error * MONTHS_PER_YEAR,
            ci_low=self.ci_low * MONTHS_PER_YEAR,
            ci_high=self.ci_high * MONTHS_PER_YEAR,
            bootstrap_low=self.bootstrap_low * MONTHS_PER_YEAR,
            bootstrap_high=self.bootstrap_high * MONTHS_PER_YEAR,
            minimum_detectable_effect=self.minimum_detectable_effect * MONTHS_PER_YEAR,
            volatility=self.volatility * root,
            sharpe=self.sharpe * root,
            sharpe_adjusted=self.sharpe_adjusted * root,
        )


def summarise(returns: ArrayLike, config: Config) -> SeriesSummary:
    """All monthly statistics of one series, with the study's settings and seed.

    ``returns`` are excess returns, decimals per month, one per calendar month and at
    least :data:`MIN_MONTHS` of them. ``config`` gives the significance, power, lags,
    bootstrap and seed. Returns a :class:`SeriesSummary` per month; call
    :meth:`SeriesSummary.annualised` for the year. Raises :class:`ValueError` for a
    series that is short, constant or holds a missing or infinite value.
    """
    values = _series(returns, minimum=MIN_MONTHS)
    settings = config.statistics
    decision = config.decision
    test = ewc(values, settings.ewc_scale)
    low, high = test.interval(decision.significance)
    reference = newey_west(values, settings.hac_lags)
    bootstrap_low, bootstrap_high = bootstrap_interval(
        values,
        draws=settings.bootstrap_draws,
        mean_block=settings.bootstrap_mean_block_months,
        seed=config.base_seed,
        significance=decision.significance,
    )
    return SeriesSummary(
        period="month",
        n_months=len(values),
        mean=test.mean,
        volatility=float(np.std(values, ddof=1)),
        sharpe=sharpe_ratio(values),
        sharpe_adjusted=adjusted_sharpe_ratio(values, settings.ewc_scale),
        standard_error=test.standard_error,
        t_stat=test.t_stat,
        p_value=test.p_value,
        ci_low=low,
        ci_high=high,
        minimum_detectable_effect=minimum_detectable_effect(
            test.standard_error,
            test.degrees_of_freedom,
            significance=decision.significance,
            power=decision.power,
            universes=decision.universes,
        ),
        degrees_of_freedom=test.degrees_of_freedom,
        newey_west_t=reference.t_stat,
        newey_west_p=reference.p_value,
        bootstrap_low=bootstrap_low,
        bootstrap_high=bootstrap_high,
    )


def ewc(returns: ArrayLike, scale: float) -> EWC:
    """Equal-weighted cosine test of a zero mean, on at least 24 months.

    ``returns`` is a monthly series. ``scale`` sets the number of cosine terms,
    ``nu = floor(scale * n ** (2 / 3))`` for ``n`` months. The projections are
    ``sqrt(2 / n) * sum_t x_t cos(pi j (t - 0.5) / n)``, for ``j = 1..nu`` and
    ``t = 1..n``. The long-run variance is the mean of their squares, and the
    t-statistic has a Student-t distribution with ``nu`` degrees of freedom.

    Returns an :class:`EWC` with a two-sided p-value; ``mean`` and
    ``standard_error`` are in the units of the series. Raises :class:`ValueError`
    for a short, constant or broken series, or fewer than 2 cosine terms.
    """
    values = _series(returns, minimum=MIN_MONTHS)
    n = len(values)
    # cbrt(n * n), not n ** (2 / 3): the power rounds down when n is a cube.
    nu = math.floor(scale * math.cbrt(n * n))
    if nu < 2:
        raise ValueError(f"need at least 2 cosine terms, got {nu}")
    frequencies = np.pi * np.arange(1, nu + 1) / n
    cosines = np.cos(np.outer(frequencies, np.arange(n) + 0.5))
    projections = math.sqrt(2 / n) * (cosines @ values)
    standard_error = math.sqrt(float(np.mean(projections**2)) / n)
    mean = float(np.mean(values))
    t_stat = mean / standard_error
    return EWC(
        mean=mean,
        standard_error=standard_error,
        t_stat=t_stat,
        p_value=float(2 * student_t.sf(abs(t_stat), nu)),
        degrees_of_freedom=nu,
    )


def newey_west(returns: ArrayLike, lags: int) -> NeweyWest:
    """Newey-West test of a zero mean: statsmodels OLS on a constant, HAC errors.

    ``returns`` is a monthly series and ``lags`` the number of months of
    autocorrelation allowed for. Bartlett weights, no small-sample correction,
    normal two-sided p-value. Returns a :class:`NeweyWest`. Raises
    :class:`ValueError` for fewer than ``lags + 2`` values or a broken series.
    """
    values = _series(returns, minimum=lags + 2)
    fit = OLS(values, np.ones_like(values)).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return NeweyWest(
        mean=float(fit.params[0]),
        standard_error=float(fit.bse[0]),
        t_stat=float(fit.tvalues[0]),
        p_value=float(fit.pvalues[0]),
    )


def sharpe_ratio(returns: ArrayLike) -> float:
    """Monthly mean over monthly standard deviation, of an excess return.

    ``returns`` is a monthly series of at least 2 values. Not annualised: times the
    square root of 12 for the year. Raises :class:`ValueError` for a constant or
    broken series.
    """
    values = _series(returns)
    return float(np.mean(values) / np.std(values, ddof=1))


def adjusted_sharpe_ratio(returns: ArrayLike, scale: float) -> float:
    """Monthly Sharpe ratio with the long-run standard deviation as denominator.

    ``returns`` is a monthly series of at least 24 excess returns and ``scale`` the
    setting of :func:`ewc`. The result is the EWC t-statistic divided by the square
    root of the number of months, times ``J(nu) = sqrt(2 / nu) Gamma(nu / 2) /
    Gamma((nu - 1) / 2)``. The reciprocal of an estimated standard deviation averages
    too high in a short sample, and ``J`` removes that bias. Times the square root of
    12 it is the adjusted annual Sharpe ratio. Raises :class:`ValueError` as
    :func:`ewc` does.
    """
    values = _series(returns, minimum=MIN_MONTHS)
    test = ewc(values, scale)
    nu = test.degrees_of_freedom
    correction = math.sqrt(2 / nu) * _gamma_ratio(nu / 2, (nu - 1) / 2)
    return test.t_stat / math.sqrt(len(values)) * correction


def stationary_bootstrap_indices(
    n: int, draws: int, mean_block: float, rng: np.random.Generator
) -> NDArray[np.int64]:
    """Row numbers for ``draws`` resamples of a series of length ``n``.

    Politis and Romano (1994): blocks start at a uniformly drawn month, have a
    geometric length with mean ``mean_block`` months and wrap from the last month to
    the first. ``rng`` is the random generator. Returns integers shaped (draws, n).
    Raises :class:`ValueError` if ``n``, ``draws`` or ``mean_block`` is below 1.
    statsmodels has no implementation.
    """
    if n < 1 or draws < 1 or mean_block < 1:
        raise ValueError("n, draws and mean_block must be at least 1")
    starts = rng.integers(0, n, size=(draws, n))
    begins_block = rng.random((draws, n)) < 1.0 / mean_block
    begins_block[:, 0] = True
    position = np.arange(n)
    block_position = np.maximum.accumulate(np.where(begins_block, position, 0), axis=1)
    block_start = np.take_along_axis(starts, block_position, axis=1)
    indices: NDArray[np.int64] = (block_start + position - block_position) % n
    return indices


def bootstrap_interval(
    returns: ArrayLike, *, draws: int, mean_block: float, seed: int, significance: float
) -> tuple[float, float]:
    """Percentile interval of the mean under the stationary bootstrap, as (low, high).

    ``returns`` is a monthly series; the bounds are in its units. ``draws`` is the
    number of resamples, ``mean_block`` the mean block length in months, ``seed``
    the seed of the draws and ``significance`` one minus the coverage. Raises
    :class:`ValueError` for a short, constant or broken series.
    """
    values = _series(returns)
    rng = np.random.default_rng(seed)
    indices = stationary_bootstrap_indices(len(values), draws, mean_block, rng)
    means = values[indices].mean(axis=1)
    low, high = np.quantile(means, [significance / 2, 1 - significance / 2])
    return float(low), float(high)


def minimum_detectable_effect(
    standard_error: float,
    degrees_of_freedom: int,
    *,
    significance: float,
    power: float,
    universes: int,
) -> float:
    """Smallest true mean the EWC test finds with probability ``power``.

    ``standard_error`` and ``degrees_of_freedom`` are those of :func:`ewc`. The test
    is the harder Holm step, ``significance / universes`` two-sided, and only the
    upper tail counts. ``delta`` is the noncentral-t shift that gives the power, and
    ``c(nu) = E[s] / sigma`` turns the estimated standard error into the true one:
    ``delta * standard_error / c(nu)``, in the units of ``standard_error``. Raises
    :class:`ValueError` when no shift in :data:`SHIFT_BRACKET` gives ``power``.
    """
    nu = degrees_of_freedom
    critical = float(student_t.ppf(1 - significance / (2 * universes), nu))
    delta = float(brentq(lambda shift: nct.sf(critical, nu, shift) - power, *SHIFT_BRACKET))
    bias = math.sqrt(2 / nu) * _gamma_ratio((nu + 1) / 2, nu / 2)
    return delta * standard_error / bias


def holm(p_values: ArrayLike) -> NDArray[np.float64]:
    """Holm-adjusted p-values, in the order given.

    ``p_values`` is one-dimensional, each between 0 and 1, else :class:`ValueError`.
    A result is significant when its adjusted p-value is at most the significance
    level of the settings file.
    """
    values = _series(p_values, minimum=1, varying=False)
    if np.any((values < 0) | (values > 1)):
        raise ValueError("p-values must lie between 0 and 1")
    adjusted: NDArray[np.float64] = multipletests(values, method="holm")[1]
    return adjusted


def _gamma_ratio(top: float, bottom: float) -> float:
    """``Gamma(top) / Gamma(bottom)``, without overflow."""
    return float(np.exp(gammaln(top) - gammaln(bottom)))


def _series(values: ArrayLike, *, minimum: int = 2, varying: bool = True) -> NDArray[np.float64]:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError("expected a one-dimensional series")
    if len(array) < minimum:
        raise ValueError(f"need at least {minimum} values, got {len(array)}")
    if not np.all(np.isfinite(array)):
        raise ValueError("series holds a missing or infinite value")
    if varying and np.ptp(array) == 0:
        raise ValueError("series is constant: its Sharpe ratio and t-statistic are undefined")
    return array
