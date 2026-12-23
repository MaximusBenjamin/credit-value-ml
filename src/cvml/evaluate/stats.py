"""How uncertain the average of a monthly return series is.

Every series holds one value per calendar month, in time order and without holes:
the lag corrections count months, not rows. Returns are decimals per month. A
missing or infinite value is an error and is never dropped.

Tests and intervals are two-sided at ``SIGNIFICANCE``.
"""

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import norm
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.multitest import multipletests

from cvml.config import Config

MONTHS_PER_YEAR = 12
SIGNIFICANCE = 0.05
POWER = 0.80


@dataclass(frozen=True)
class NeweyWest:
    """Mean of a series with its autocorrelation-robust test against zero."""

    mean: float
    standard_error: float
    t_stat: float
    p_value: float


@dataclass(frozen=True)
class SeriesSummary:
    """The statistics of one return series, per month or per year (``period``).

    ``ci_low`` and ``ci_high`` bound the mean. ``minimum_detectable_effect`` is
    the smallest true mean this sample would find with probability ``POWER``.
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

    def annualised(self) -> "SeriesSummary":
        """The same statistics per year.

        The mean, and everything measured in the units of the mean, is multiplied
        by 12. Volatility and Sharpe ratios are multiplied by the square root of
        12. The t-statistic and p-value do not change.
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
            minimum_detectable_effect=self.minimum_detectable_effect * MONTHS_PER_YEAR,
            volatility=self.volatility * root,
            sharpe=self.sharpe * root,
            sharpe_adjusted=self.sharpe_adjusted * root,
        )


def summarise(returns: ArrayLike, config: Config) -> SeriesSummary:
    """All monthly statistics of one series, with the study's lags, draws and seed."""
    values = _series(returns)
    settings = config.statistics
    test = newey_west(values, settings.hac_lags)
    low, high = bootstrap_interval(
        values,
        draws=settings.bootstrap_draws,
        mean_block=settings.bootstrap_mean_block_months,
        seed=config.base_seed,
    )
    return SeriesSummary(
        period="month",
        n_months=len(values),
        mean=test.mean,
        volatility=float(np.std(values, ddof=1)),
        sharpe=sharpe_ratio(values),
        sharpe_adjusted=adjusted_sharpe_ratio(values, settings.hac_lags),
        standard_error=test.standard_error,
        t_stat=test.t_stat,
        p_value=test.p_value,
        ci_low=low,
        ci_high=high,
        minimum_detectable_effect=minimum_detectable_effect(test.standard_error),
    )


def newey_west(returns: ArrayLike, lags: int) -> NeweyWest:
    """Newey-West test of a zero mean: statsmodels OLS on a constant, HAC errors.

    Bartlett weights, no small-sample correction, normal p-value.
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
    """Monthly mean over monthly standard deviation, of an excess return."""
    values = _series(returns)
    return float(np.mean(values) / np.std(values, ddof=1))


def adjusted_sharpe_ratio(returns: ArrayLike, lags: int) -> float:
    """Monthly Sharpe ratio with the long-run standard deviation as denominator.

    This is the autocorrelation adjustment of Lo (2002), with the long-run
    variance taken from the Newey-West estimator, so it equals the t-statistic
    divided by the square root of the number of months. Times the square root of
    12 it is the adjusted annual Sharpe ratio.

    In short samples the long-run variance is estimated too low. With no true
    autocorrelation, this ratio still averages about 10% above the plain one over
    132 months, and about 17% above over 83. The standard error, t-statistic and
    minimum detectable effect lean the same way.
    """
    values = _series(returns, minimum=lags + 2)
    return float(newey_west(values, lags).t_stat / np.sqrt(len(values)))


def stationary_bootstrap_indices(
    n: int, draws: int, mean_block: float, rng: np.random.Generator
) -> NDArray[np.int64]:
    """Row numbers for ``draws`` resamples of a series of length ``n``.

    Politis and Romano (1994): blocks start at a uniformly drawn month, have a
    geometric length with mean ``mean_block`` and wrap from the last month to the
    first. statsmodels has no implementation.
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
    returns: ArrayLike, *, draws: int, mean_block: float, seed: int
) -> tuple[float, float]:
    """Percentile interval of the mean under the stationary bootstrap."""
    values = _series(returns)
    rng = np.random.default_rng(seed)
    indices = stationary_bootstrap_indices(len(values), draws, mean_block, rng)
    means = values[indices].mean(axis=1)
    low, high = np.quantile(means, [SIGNIFICANCE / 2, 1 - SIGNIFICANCE / 2])
    return float(low), float(high)


def minimum_detectable_effect(standard_error: float) -> float:
    """Smallest true mean found with probability ``POWER`` by the two-sided test.

    In the units of ``standard_error``.
    """
    return float((norm.ppf(1 - SIGNIFICANCE / 2) + norm.ppf(POWER)) * standard_error)


def holm(p_values: ArrayLike) -> NDArray[np.float64]:
    """Holm-adjusted p-values, in the order given."""
    values = _series(p_values, minimum=1, varying=False)
    if np.any((values < 0) | (values > 1)):
        raise ValueError("p-values must lie between 0 and 1")
    adjusted: NDArray[np.float64] = multipletests(values, method="holm")[1]
    return adjusted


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
