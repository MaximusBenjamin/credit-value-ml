from dataclasses import asdict, replace

import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray
from scipy.stats import norm
from scipy.stats import t as student_t
from statsmodels.regression.linear_model import OLS

from cvml.config import load_config
from cvml.evaluate import stats

CONFIG = load_config()
LAGS = CONFIG.statistics.hac_lags
BLOCK = CONFIG.statistics.bootstrap_mean_block_months
SCALE = CONFIG.statistics.ewc_scale
SIGNIFICANCE = CONFIG.decision.significance
MONTHS = 132  # length of the development period
LENGTHS = {132: 10, 83: 7}  # development and holdout months, with their nu
AUTOCORRELATIONS = (0.0, 0.3, 0.5)
SIMULATIONS = 20_000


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


def _bartlett_standard_error(values: NDArray[np.float64], lags: int) -> NDArray[np.float64]:
    """Newey-West standard error of each row's mean, written out as a second opinion."""
    centred = values - values.mean(axis=-1, keepdims=True)
    total = (centred * centred).sum(axis=-1)
    for lag in range(1, lags + 1):
        product = (centred[..., lag:] * centred[..., :-lag]).sum(axis=-1)
        total += 2 * (1 - lag / (lags + 1)) * product
    return np.sqrt(total) / values.shape[-1]


def _mde(standard_error: float, nu: int) -> float:
    decision = CONFIG.decision
    return stats.minimum_detectable_effect(
        standard_error,
        nu,
        significance=decision.significance,
        power=decision.power,
        universes=decision.universes,
    )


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


@pytest.mark.parametrize("n", LENGTHS)
@pytest.mark.parametrize("seed", range(5))
def test_C34_ewc_matches_least_squares_on_cosines(seed: int, n: int) -> None:
    values = _returns(seed, n)
    nu = LENGTHS[n]
    result = stats.ewc(values, SCALE)
    assert result.degrees_of_freedom == nu
    months = np.arange(1, n + 1)
    cosines = [np.cos(np.pi * j * (months - 0.5) / n) for j in range(1, nu + 1)]
    fit = OLS(values, np.column_stack([np.ones(n), *cosines])).fit()
    # The regressors are orthogonal and each cosine has squared length n / 2.
    long_run_variance = n / 2 * np.mean(np.asarray(fit.params[1:]) ** 2)
    standard_error = np.sqrt(long_run_variance / n)
    assert result.mean == pytest.approx(fit.params[0], abs=1e-8)
    assert result.standard_error**2 * n == pytest.approx(long_run_variance, abs=1e-8)
    assert result.standard_error == pytest.approx(standard_error, abs=1e-8)
    assert result.t_stat == pytest.approx(fit.params[0] / standard_error, abs=1e-8)
    assert result.p_value == pytest.approx(
        2 * student_t.sf(abs(fit.params[0] / standard_error), nu), abs=1e-8
    )


def test_C34_standard_error_is_multiplied_by_12_with_the_mean() -> None:
    values = _returns()
    monthly = stats.summarise(values, CONFIG)
    annual = monthly.annualised()
    reference = stats.ewc(12 * values, SCALE)
    assert annual.period == "year"
    assert annual.mean == pytest.approx(reference.mean, abs=1e-8)
    assert annual.standard_error == pytest.approx(reference.standard_error, abs=1e-8)
    assert annual.standard_error == pytest.approx(12 * monthly.standard_error, abs=1e-8)
    for name in ("t_stat", "p_value", "degrees_of_freedom", "newey_west_t", "newey_west_p"):
        assert getattr(annual, name) == getattr(monthly, name), name
    for name in ("ci_low", "ci_high", "bootstrap_low", "bootstrap_high"):
        assert getattr(annual, name) == pytest.approx(12 * getattr(monthly, name)), name
    assert annual.minimum_detectable_effect == pytest.approx(12 * monthly.minimum_detectable_effect)
    assert annual.volatility == pytest.approx(np.sqrt(12) * monthly.volatility)
    assert annual.sharpe == pytest.approx(np.sqrt(12) * monthly.sharpe)
    assert annual.sharpe_adjusted == pytest.approx(np.sqrt(12) * monthly.sharpe_adjusted)
    with pytest.raises(ValueError, match="already annualised"):
        annual.annualised()


@pytest.mark.parametrize("phi", AUTOCORRELATIONS)
@pytest.mark.parametrize("n", LENGTHS)
def test_C35_decision_test_keeps_its_level(n: int, phi: float) -> None:
    series = _ar1(CONFIG.base_seed, SIMULATIONS, n, phi)  # true mean zero
    results = [stats.ewc(row, SCALE) for row in series]
    at_5 = float(np.mean([result.p_value <= 0.05 for result in results]))
    at_2_5 = float(np.mean([result.p_value <= 0.025 for result in results]))
    intervals = np.array([result.interval(SIGNIFICANCE) for result in results])
    coverage = float(np.mean((intervals[:, 0] <= 0) & (intervals[:, 1] >= 0)))

    means = series.mean(axis=1)
    plain_t = means / (series.std(axis=1, ddof=1) / np.sqrt(n))
    plain = float(np.mean(np.abs(plain_t) > student_t.ppf(0.975, n - 1)))
    newey_west_t = means / _bartlett_standard_error(series, LAGS)
    newey_west = float(np.mean(np.abs(newey_west_t) > norm.ppf(0.975)))
    print(
        f"\nn={n} autocorrelation={phi}: EWC rejects {at_5:.4f} at 5% and {at_2_5:.4f} at 2.5%,"
        f" coverage {coverage:.4f}; plain t {plain:.4f}, Newey-West {newey_west:.4f} at 5%"
    )
    assert 0.040 <= at_5 <= 0.065
    assert 0.018 <= at_2_5 <= 0.035
    assert 0.935 <= coverage <= 0.960
    if phi == 0.5:
        assert plain > 0.08
        assert newey_west > 0.08


@pytest.mark.parametrize("phi", (0.0, 0.3))
@pytest.mark.parametrize("n", LENGTHS)
def test_C36_adjusted_sharpe_averages_the_true_long_run_sharpe(n: int, phi: float) -> None:
    # The noise has variance 1, so its long-run variance is 1 / (1 - phi)^2.
    mean = 0.25
    true_sharpe = mean * (1 - phi)
    series = mean + _ar1(CONFIG.base_seed, SIMULATIONS, n, phi)
    average = float(np.mean([stats.adjusted_sharpe_ratio(row, SCALE) for row in series]))
    print(f"\nn={n} autocorrelation={phi}: adjusted over true Sharpe {average / true_sharpe:.4f}")
    assert average == pytest.approx(true_sharpe, rel=0.04)


@pytest.mark.parametrize("phi", AUTOCORRELATIONS)
@pytest.mark.parametrize("n", LENGTHS)
def test_C36_minimum_detectable_effect_has_the_stated_power(n: int, phi: float) -> None:
    nu = LENGTHS[n]
    noise = _ar1(CONFIG.base_seed, SIMULATIONS, n, phi)
    standard_error = float(np.mean([stats.ewc(row, SCALE).standard_error for row in noise]))
    effect = _mde(standard_error, nu)
    fresh = effect + _ar1(CONFIG.base_seed + 1, SIMULATIONS, n, phi)
    results = [stats.ewc(row, SCALE) for row in fresh]
    # Upper tail of the harder Holm step: two-sided p at most 0.05 / 2.
    power = float(np.mean([r.p_value <= 0.025 and r.t_stat > 0 for r in results]))
    print(f"\nn={n} autocorrelation={phi}: effect {effect:.4f} per month, power {power:.4f}")
    assert 0.77 <= power <= 0.83


@pytest.mark.parametrize(("nu", "delta"), [(10, 3.541), (7, 3.788)])
def test_minimum_detectable_effect_has_the_known_shift(nu: int, delta: float) -> None:
    # delta = effect * c(nu) / standard error, with c(nu) = E[sqrt(chi2_nu / nu)].
    bias = float(np.mean(np.sqrt(np.random.default_rng(1).chisquare(nu, 4_000_000) / nu)))
    assert _mde(1.0, nu) * bias == pytest.approx(delta, abs=2e-3)
    assert _mde(0.003, nu) == pytest.approx(0.003 * _mde(1.0, nu))


def test_fewer_than_24_months_is_an_error() -> None:
    values = _returns(n=24)
    assert stats.ewc(values, SCALE).degrees_of_freedom == 3
    for call in (
        lambda: stats.ewc(values[:23], SCALE),
        lambda: stats.adjusted_sharpe_ratio(values[:23], SCALE),
        lambda: stats.summarise(values[:23], CONFIG),
    ):
        with pytest.raises(ValueError, match="at least 24"):
            call()


def test_fewer_than_2_cosine_terms_is_an_error() -> None:
    with pytest.raises(ValueError, match="cosine terms"):
        stats.ewc(_returns(n=24), 0.1)


@pytest.mark.parametrize(("n", "nu"), [(64, 6), (125, 10), (1000, 40)])
def test_degrees_of_freedom_are_not_rounded_down_at_a_cube(n: int, nu: int) -> None:
    # 0.4 * 1000 ** (2 / 3) is 39.99999999999999 in floating point.
    assert stats.ewc(_returns(n=n), SCALE).degrees_of_freedom == nu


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
    low, high = stats.bootstrap_interval(
        values, draws=10_000, mean_block=1, seed=4, significance=0.05
    )
    half_width = 1.96 * values.std() / np.sqrt(len(values))
    assert (low + high) / 2 == pytest.approx(values.mean(), abs=0.05 * half_width)
    assert (high - low) / 2 == pytest.approx(half_width, rel=0.05)


def test_bootstrap_widens_under_autocorrelation_and_repeats_with_the_seed() -> None:
    values = _ar1(5, 1, 2000, 0.5)[0]
    blocked = stats.bootstrap_interval(
        values, draws=2000, mean_block=BLOCK, seed=7, significance=0.05
    )
    plain = stats.bootstrap_interval(values, draws=2000, mean_block=1, seed=7, significance=0.05)
    assert blocked[1] - blocked[0] > 1.4 * (plain[1] - plain[0])
    assert blocked == stats.bootstrap_interval(
        values, draws=2000, mean_block=BLOCK, seed=7, significance=0.05
    )
    assert blocked != stats.bootstrap_interval(
        values, draws=2000, mean_block=BLOCK, seed=8, significance=0.05
    )


def test_summary_uses_the_study_settings() -> None:
    values = _returns()
    summary = stats.summarise(values, CONFIG)
    test = stats.ewc(values, SCALE)
    reference = stats.newey_west(values, LAGS)
    assert summary.period == "month"
    assert summary.n_months == MONTHS
    assert summary.mean == pytest.approx(values.mean())
    assert summary.volatility == pytest.approx(values.std(ddof=1))
    assert summary.sharpe == pytest.approx(values.mean() / values.std(ddof=1))
    assert summary.degrees_of_freedom == 10
    assert summary.standard_error == test.standard_error
    assert summary.t_stat == test.t_stat
    assert summary.p_value == test.p_value
    half_width = student_t.ppf(0.975, 10) * test.standard_error
    assert summary.ci_low == pytest.approx(values.mean() - half_width)
    assert summary.ci_high == pytest.approx(values.mean() + half_width)
    # J(10) = sqrt(2 / 10) * Gamma(5) / Gamma(4.5).
    correction = np.sqrt(0.2) * 24 / (105 * np.sqrt(np.pi) / 16)
    assert summary.sharpe_adjusted == pytest.approx(test.t_stat / np.sqrt(MONTHS) * correction)
    assert summary.minimum_detectable_effect == _mde(test.standard_error, 10)
    assert summary.newey_west_t == reference.t_stat
    assert summary.newey_west_p == reference.p_value
    assert (summary.bootstrap_low, summary.bootstrap_high) == stats.bootstrap_interval(
        values, draws=10_000, mean_block=12, seed=CONFIG.base_seed, significance=0.05
    )
    assert summary == stats.summarise(pl.Series(values), CONFIG)


def test_summary_takes_every_threshold_from_the_settings() -> None:
    values = _returns()
    base = stats.summarise(values, CONFIG)
    statistics = replace(CONFIG.statistics, ewc_scale=0.8)
    assert stats.summarise(values, replace(CONFIG, statistics=statistics)).degrees_of_freedom == 20

    def changed(**decision: float) -> stats.SeriesSummary:
        return stats.summarise(
            values, replace(CONFIG, decision=replace(CONFIG.decision, **decision))
        )

    stricter = changed(significance=0.01)
    assert stricter.ci_high - stricter.ci_low > base.ci_high - base.ci_low
    assert stricter.bootstrap_high - stricter.bootstrap_low > (
        base.bootstrap_high - base.bootstrap_low
    )
    assert stricter.minimum_detectable_effect > base.minimum_detectable_effect
    assert changed(power=0.9).minimum_detectable_effect > base.minimum_detectable_effect
    assert changed(universes=1).minimum_detectable_effect < base.minimum_detectable_effect


@settings(max_examples=25, deadline=None)
@given(seed=st.integers(0, 2**32 - 1), n=st.integers(24, 200), scale=st.floats(1e-3, 1e3))
def test_summary_scales_and_changes_sign_with_the_returns(seed: int, n: int, scale: float) -> None:
    values = 0.001 + 0.01 * np.random.default_rng(seed).standard_normal(n)
    base = asdict(stats.summarise(values, CONFIG))
    flipped = asdict(stats.summarise(-scale * values, CONFIG))
    for name in ("t_stat", "newey_west_t", "sharpe", "sharpe_adjusted"):
        assert flipped[name] == pytest.approx(-base[name], rel=1e-6, abs=1e-9)
    for name in ("volatility", "standard_error", "minimum_detectable_effect"):
        assert flipped[name] == pytest.approx(scale * base[name], rel=1e-6)
    for name in ("p_value", "newey_west_p"):
        assert flipped[name] == pytest.approx(base[name], rel=1e-6, abs=1e-12)
    for low, high in (("ci_low", "ci_high"), ("bootstrap_low", "bootstrap_high")):
        assert flipped[low] == pytest.approx(-scale * base[high], rel=1e-6, abs=1e-9)
        assert flipped[high] == pytest.approx(-scale * base[low], rel=1e-6, abs=1e-9)


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ([0.01] * 30, "constant"),
        ([0.01, float("nan")] * 15, "missing or infinite"),
        ([0.01, float("inf")] * 15, "missing or infinite"),
        (pl.Series([0.01, None, 0.02] * 10), "missing or infinite"),
        ([[0.01, 0.02]] * 20, "one-dimensional"),
        ([0.01, 0.02] * 6, "at least 24"),
    ],
)
def test_unusable_series_is_an_error(values: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        stats.summarise(values, CONFIG)  # type: ignore[arg-type]
