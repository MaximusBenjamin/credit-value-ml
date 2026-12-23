from dataclasses import asdict

import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.power import NormalIndPower

from cvml.config import load_config
from cvml.evaluate import stats

CONFIG = load_config()
LAGS = CONFIG.statistics.hac_lags
BLOCK = CONFIG.statistics.bootstrap_mean_block_months
MONTHS = 132  # length of the development period


def _ar1(seed: int, n_series: int, n: int, phi: float) -> NDArray[np.float64]:
    """Stationary-enough AR(1) series with true mean zero, one per row."""
    burn = 200
    noise = np.random.default_rng(seed).standard_normal((n_series, n + burn))
    values = np.zeros_like(noise)
    for t in range(1, n + burn):
        values[:, t] = phi * values[:, t - 1] + noise[:, t]
    return values[:, burn:]


def _returns(seed: int = 1, n: int = MONTHS) -> NDArray[np.float64]:
    return 0.002 + 0.01 * _ar1(seed, 1, n, 0.3)[0]


def _bartlett_standard_error(values: NDArray[np.float64], lags: int) -> float:
    """Newey-West standard error of a mean, written out as a second opinion."""
    centred = values - values.mean()
    total = float(centred @ centred)
    for lag in range(1, lags + 1):
        total += 2 * (1 - lag / (lags + 1)) * float(centred[lag:] @ centred[:-lag])
    return float(np.sqrt(total) / len(values))


@pytest.mark.parametrize("seed", range(5))
def test_C34_newey_west_matches_statsmodels(seed: int) -> None:
    values = _returns(seed)
    ours = stats.newey_west(values, LAGS)
    reference = OLS(values, np.ones_like(values)).fit(cov_type="HAC", cov_kwds={"maxlags": LAGS})
    assert ours.mean == pytest.approx(reference.params[0], abs=1e-8)
    assert ours.standard_error == pytest.approx(reference.bse[0], abs=1e-8)
    assert ours.t_stat == pytest.approx(reference.tvalues[0], abs=1e-8)
    assert ours.p_value == pytest.approx(reference.pvalues[0], abs=1e-8)
    assert ours.standard_error == pytest.approx(_bartlett_standard_error(values, LAGS), abs=1e-8)


def test_C34_standard_error_is_multiplied_by_12_with_the_mean() -> None:
    values = _returns()
    monthly = stats.summarise(values, CONFIG)
    annual = monthly.annualised()
    reference = OLS(12 * values, np.ones_like(values)).fit(
        cov_type="HAC", cov_kwds={"maxlags": LAGS}
    )
    assert annual.period == "year"
    assert annual.mean == pytest.approx(reference.params[0], abs=1e-8)
    assert annual.standard_error == pytest.approx(reference.bse[0], abs=1e-8)
    assert annual.standard_error == pytest.approx(12 * monthly.standard_error, abs=1e-8)
    assert annual.t_stat == monthly.t_stat
    assert annual.p_value == monthly.p_value
    assert annual.ci_low == pytest.approx(12 * monthly.ci_low)
    assert annual.ci_high == pytest.approx(12 * monthly.ci_high)
    assert annual.minimum_detectable_effect == pytest.approx(12 * monthly.minimum_detectable_effect)
    assert annual.volatility == pytest.approx(np.sqrt(12) * monthly.volatility)
    assert annual.sharpe == pytest.approx(np.sqrt(12) * monthly.sharpe)
    assert annual.sharpe_adjusted == pytest.approx(np.sqrt(12) * monthly.sharpe_adjusted)
    with pytest.raises(ValueError, match="already annualised"):
        annual.annualised()


def test_C35_newey_west_rejects_far_less_often_than_plain_t_under_autocorrelation() -> None:
    series = _ar1(seed=CONFIG.base_seed, n_series=1000, n=MONTHS, phi=0.5)
    critical = 1.959963984540054
    plain_t = series.mean(axis=1) / (series.std(axis=1, ddof=1) / np.sqrt(MONTHS))
    plain_rate = float(np.mean(np.abs(plain_t) > critical))
    newey_west_rate = float(
        np.mean([abs(stats.newey_west(row, LAGS).t_stat) > critical for row in series])
    )
    print(f"\nrejection at 5%: plain t {plain_rate:.3f}, Newey-West {newey_west_rate:.3f}")
    assert plain_rate > 0.20
    assert newey_west_rate < plain_rate / 2


def test_C36_adjusted_sharpe_equals_plain_without_autocorrelation() -> None:
    # A long series, so that the noise in the estimated autocorrelations is small.
    values = 0.2 + np.random.default_rng(CONFIG.base_seed).standard_normal(100_000)
    ratio = stats.adjusted_sharpe_ratio(values, LAGS) / stats.sharpe_ratio(values)
    print(f"\nadjusted over plain Sharpe, no autocorrelation: {ratio:.4f}")
    assert ratio == pytest.approx(1.0, abs=0.05)


def test_adjusted_sharpe_is_lower_under_positive_autocorrelation() -> None:
    values = 0.2 + _ar1(CONFIG.base_seed, 1, 100_000, 0.5)[0]
    ratio = stats.adjusted_sharpe_ratio(values, LAGS) / stats.sharpe_ratio(values)
    # Long-run over one-month standard deviation is sqrt(3) for AR(1) with 0.5;
    # the Bartlett weights recover most of it with 12 lags.
    assert ratio == pytest.approx(1 / np.sqrt(3), abs=0.05)


def test_C36_minimum_detectable_effect_has_the_stated_power() -> None:
    noise = np.random.default_rng(CONFIG.base_seed).standard_normal((2000, MONTHS))
    errors = [stats.newey_west(row, LAGS).standard_error for row in noise]
    effect = stats.minimum_detectable_effect(float(np.mean(errors)))
    fresh = np.random.default_rng(CONFIG.base_seed + 1).standard_normal((2000, MONTHS))
    power = float(np.mean([stats.newey_west(row + effect, LAGS).p_value < 0.05 for row in fresh]))
    print(f"\nminimum detectable effect {effect:.4f} per month, simulated power {power:.3f}")
    assert 0.75 <= power <= 0.85


def test_minimum_detectable_effect_matches_statsmodels_power() -> None:
    reference = NormalIndPower().solve_power(
        effect_size=None, nobs1=1, ratio=0, alpha=0.05, power=0.8
    )
    assert stats.minimum_detectable_effect(1.0) == pytest.approx(reference, rel=1e-4)
    assert stats.minimum_detectable_effect(0.003) == pytest.approx(0.003 * reference, rel=1e-4)


def test_holm_by_hand_and_in_input_order() -> None:
    # Sorted: 0.01 x 3, 0.03 x 2, then 0.04 x 1 raised to the running maximum.
    assert stats.holm([0.04, 0.01, 0.03]) == pytest.approx([0.06, 0.03, 0.06])
    assert stats.holm([0.02]) == pytest.approx([0.02])
    assert stats.holm([0.9, 0.9]) == pytest.approx([1.0, 1.0])


@pytest.mark.parametrize("p_values", [[], [0.5, 1.2], [-0.1], [float("nan")]])
def test_holm_refuses_bad_p_values(p_values: list[float]) -> None:
    with pytest.raises(ValueError):
        stats.holm(p_values)


@given(
    n=st.integers(1, 200),
    draws=st.integers(1, 20),
    mean_block=st.floats(1, 50),
    seed=st.integers(0, 2**32 - 1),
)
def test_bootstrap_indices_stay_in_the_series(
    n: int, draws: int, mean_block: float, seed: int
) -> None:
    rng = np.random.default_rng(seed)
    indices = stats.stationary_bootstrap_indices(n, draws, mean_block, rng)
    assert indices.shape == (draws, n)
    assert indices.min() >= 0
    assert indices.max() < n


def test_bootstrap_blocks_are_consecutive_wrapping_and_12_months_long_on_average() -> None:
    n, draws = 500, 4000
    rng = np.random.default_rng(CONFIG.base_seed)
    indices = stats.stationary_bootstrap_indices(n, draws, BLOCK, rng)
    continues = np.diff(indices, axis=1) % n == 1
    # A new block continues the old one by chance once in n draws.
    share_new = 1 - continues.mean()
    assert share_new == pytest.approx((1 - 1 / n) / BLOCK, rel=0.01)
    assert np.any((indices[:, :-1] == n - 1) & (indices[:, 1:] == 0))
    frequency = np.bincount(indices.ravel(), minlength=n) / indices.size
    assert frequency == pytest.approx(np.full(n, 1 / n), rel=0.1)


def test_bootstrap_with_block_length_one_is_the_plain_bootstrap() -> None:
    values = np.random.default_rng(3).standard_normal(400)
    low, high = stats.bootstrap_interval(values, draws=10_000, mean_block=1, seed=4)
    half_width = 1.96 * values.std() / np.sqrt(len(values))
    assert (low + high) / 2 == pytest.approx(values.mean(), abs=0.05 * half_width)
    assert (high - low) / 2 == pytest.approx(half_width, rel=0.05)


def test_bootstrap_widens_under_autocorrelation_and_repeats_with_the_seed() -> None:
    values = _ar1(5, 1, 2000, 0.5)[0]
    blocked = stats.bootstrap_interval(values, draws=2000, mean_block=BLOCK, seed=7)
    plain = stats.bootstrap_interval(values, draws=2000, mean_block=1, seed=7)
    assert blocked[1] - blocked[0] > 1.4 * (plain[1] - plain[0])
    assert blocked == stats.bootstrap_interval(values, draws=2000, mean_block=BLOCK, seed=7)
    assert blocked != stats.bootstrap_interval(values, draws=2000, mean_block=BLOCK, seed=8)


def test_summary_uses_the_study_settings() -> None:
    values = _returns()
    summary = stats.summarise(values, CONFIG)
    assert summary.period == "month"
    assert summary.n_months == MONTHS
    assert summary.mean == pytest.approx(values.mean())
    assert summary.volatility == pytest.approx(values.std(ddof=1))
    assert summary.sharpe == pytest.approx(values.mean() / values.std(ddof=1))
    assert summary.sharpe_adjusted == pytest.approx(summary.t_stat / np.sqrt(MONTHS))
    assert (summary.ci_low, summary.ci_high) == stats.bootstrap_interval(
        values, draws=10_000, mean_block=12, seed=CONFIG.base_seed
    )
    assert summary.minimum_detectable_effect == stats.minimum_detectable_effect(
        summary.standard_error
    )
    assert summary == stats.summarise(pl.Series(values), CONFIG)


@settings(max_examples=25, deadline=None)
@given(seed=st.integers(0, 2**32 - 1), n=st.integers(LAGS + 2, 200), scale=st.floats(1e-3, 1e3))
def test_summary_scales_and_changes_sign_with_the_returns(seed: int, n: int, scale: float) -> None:
    values = 0.001 + 0.01 * np.random.default_rng(seed).standard_normal(n)
    base = asdict(stats.summarise(values, CONFIG))
    flipped = asdict(stats.summarise(-scale * values, CONFIG))
    for name in ("t_stat", "sharpe", "sharpe_adjusted"):
        assert flipped[name] == pytest.approx(-base[name], rel=1e-6, abs=1e-9)
    for name in ("volatility", "standard_error", "minimum_detectable_effect"):
        assert flipped[name] == pytest.approx(scale * base[name], rel=1e-6)
    assert flipped["p_value"] == pytest.approx(base["p_value"], rel=1e-6, abs=1e-12)
    assert flipped["ci_low"] == pytest.approx(-scale * base["ci_high"], rel=1e-6, abs=1e-9)
    assert flipped["ci_high"] == pytest.approx(-scale * base["ci_low"], rel=1e-6, abs=1e-9)


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ([0.01] * 20, "constant"),
        ([0.01, float("nan")] * 10, "missing or infinite"),
        ([0.01, float("inf")] * 10, "missing or infinite"),
        (pl.Series([0.01, None, 0.02] * 10), "missing or infinite"),
        ([[0.01, 0.02]] * 20, "one-dimensional"),
        ([0.01, 0.02] * 6, "at least 14"),
    ],
)
def test_unusable_series_is_an_error(values: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        stats.summarise(values, CONFIG)  # type: ignore[arg-type]
