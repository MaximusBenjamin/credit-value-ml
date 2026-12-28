"""Defaults and turnover on the real panel, and the portfolio identities behind them.

Runs in a box job, where ``CVML_ROOT`` is set; without it these tests are
skipped. The holdout stays closed: spreads and durations are read for months up
to the end of the development period only. The portfolios are sorted on the
published spread ``cs`` or on shuffled labels; only counts, costs and the results
of the shuffles are printed, never the return of a signal.
"""

import os
import resource
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from cvml.config import load_config
from cvml.data import calendar, panel
from cvml.evaluate import stats
from cvml.portfolio import sorts

CONFIG = load_config()
FIRST_RETURN_MONTH = 2002 * 12 + 9
LAST_RETURN_MONTH = CONFIG.periods.development.last.index
pytestmark = pytest.mark.skipif(not os.environ.get("CVML_ROOT"), reason="CVML_ROOT is not set")


@pytest.fixture(scope="module", autouse=True)
def closed_holdout(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """Closed whatever the repository holds, from before the panel is built."""
    record = tmp_path_factory.mktemp("lock") / "HOLDOUT_OPENED.json"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(calendar, "HOLDOUT_RECORD", record)
        yield


@pytest.fixture(scope="module")
def table(tmp_path_factory: pytest.TempPathFactory) -> pl.DataFrame:
    derived: Path = tmp_path_factory.mktemp("derived")
    return panel.load_panel(derived=derived, commit=os.environ.get("CVML_COMMIT", "test"))


@pytest.fixture(scope="module")
def book(table: pl.DataFrame) -> sorts.Book:
    return sorts.prepare(table)


@pytest.fixture(scope="module")
def spread_signal(table: pl.DataFrame) -> pl.DataFrame:
    development = table.filter(pl.col("month") <= LAST_RETURN_MONTH, "eligible")
    return development.select("cusip", "month", signal=pl.col("cs").cast(pl.Float64))


@pytest.fixture(scope="module")
def result(book: sorts.Book, spread_signal: pl.DataFrame) -> sorts.Backtest:
    start = time.monotonic()
    value = sorts.backtest(book, spread_signal)
    print(f"\none backtest: {time.monotonic() - start:.1f} s")
    return value


def test_real_portfolio_identities(table: pl.DataFrame, result: sorts.Backtest) -> None:
    assert result.skipped.height == 0
    for universe in sorts.UNIVERSES:
        months = result.monthly.filter(universe=universe)["month"].to_list()
        assert months == list(range(FIRST_RETURN_MONTH, LAST_RETURN_MONTH + 1))

    weights = result.weights.join(
        table.select("cusip", "month", "ret_vw", "tret", "ret_type"),
        on=["cusip", "month"],
        how="left",
        validate="m:1",
    )
    sums = weights.filter(pl.col("leg") != 0).group_by("universe", "month", "leg")
    sums = sums.agg(pl.col("weight", "return_weight").sum())
    for name in ("weight", "return_weight"):
        np.testing.assert_allclose(sums[name], sums["leg"].cast(pl.Float64), atol=1e-9)

    excess = pl.col("ret_vw").cast(pl.Float64) - pl.col("tret").cast(pl.Float64)
    parts = weights.group_by("universe", "month").agg(
        gross=(pl.col("return_weight") * excess).sum(),
        cost=(pl.col("trade").abs() * pl.col("half_spread")).sum(),
    )
    both = result.monthly.join(parts, on=["universe", "month"], suffix="_parts", validate="1:1")
    assert both.height == result.monthly.height
    np.testing.assert_allclose(both["gross"], both["gross_parts"], atol=1e-12)
    np.testing.assert_allclose(both["cost"], both["cost_parts"], atol=1e-12)
    np.testing.assert_allclose(both["ret"], both["gross"] - both["cost"], atol=1e-15)
    print(f"\n{result.weights.height} weight rows, {result.monthly.height} universe-months")


def test_real_counts(result: sorts.Backtest) -> None:
    legs = result.legs.group_by("universe", "leg").agg(
        bonds=pl.col("n_bonds").mean(),
        carried=pl.col("n_carried").sum(),
        carried_weight=pl.col("carried_weight").mean(),
        carried_defaulted=pl.col("n_carried_defaulted").sum(),
        missing=pl.col("n_missing_return").sum(),
        missing_bgn=pl.col("n_missing_bgn").sum(),
        missing_bgn_default=pl.col("n_missing_bgn_default").sum(),
    )
    quintiles = result.quintiles.group_by("universe", "quintile").agg(
        pl.col("n_ranked", "n_no_weight", "n_missing_return", "n_missing_bgn_default").sum()
    )
    trading = result.monthly.group_by("universe").agg(
        turnover=pl.col("turnover").mean(), cost_bp=pl.col("cost").mean() * 1e4
    )
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200):
        print(f"\n{legs.sort('universe', 'leg')}")
        print(quintiles.sort("universe", "quintile"))
        print(trading.sort("universe"))
    assert result.legs["carried_weight"].max() < 1
    assert result.monthly["cost"].min() >= 0


def test_C09_real_held_bonds_keep_their_defaults(
    table: pl.DataFrame, result: sorts.Backtest
) -> None:
    events = calendar.default_events(table).filter(
        (pl.col("reason") == "reached")
        & pl.col("month").is_between(FIRST_RETURN_MONTH, LAST_RETURN_MONTH)
    )
    rows = events.select("cusip", "month").join(
        result.weights.filter(pl.col("leg") != 0), on=["cusip", "month"], how="left"
    )
    held = rows.filter(pl.col("leg").is_not_null())
    returns = table.select("cusip", "month", "ret_vw")
    with_return = held.join(returns, on=["cusip", "month"], how="left", validate="1:1")
    print(
        f"\n{events.height} defaults reached from the month before in the sample;"
        f" {held.height} held, {int(held['carried'].sum())} of them carried;"
        f" {with_return['ret_vw'].null_count()} held without a return"
    )
    assert held.height > 0
    counted = with_return.filter(pl.col("ret_vw").is_not_null())
    assert (counted["return_weight"].abs() > 0).all()
    # A defaulted bond is sold at the end of its default month.
    after = held.select("cusip", month=pl.col("month") + 1).join(
        result.weights.filter(pl.col("leg") != 0), on=["cusip", "month"], how="inner"
    )
    assert after.height == 0


def test_C27_real_shuffled_labels_earn_nothing(
    table: pl.DataFrame, book: sorts.Book, spread_signal: pl.DataFrame
) -> None:
    signal = spread_signal.sort("month", "cusip").join(
        table.select("cusip", "month", "hy"), on=["cusip", "month"], maintain_order="left"
    )
    rng = np.random.default_rng(CONFIG.base_seed)
    draws = 200
    means: dict[str, list[float]] = {name: [] for name in sorts.UNIVERSES}
    rejected = {name: 0 for name in sorts.UNIVERSES}
    for _ in range(draws):
        shuffled = signal.with_columns(
            signal=pl.col("signal").shuffle(seed=int(rng.integers(2**31))).over("month", "hy")
        ).drop("hy")
        monthly = sorts.backtest(book, shuffled).monthly
        for universe in sorts.UNIVERSES:
            gross = monthly.filter(universe=universe)["gross"].to_numpy()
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


def test_real_factors(book: sorts.Book) -> None:
    factors = sorts.factors(book)
    counts = factors.group_by("universe", "factor").agg(
        months=pl.len(), first=pl.col("month").min(), last=pl.col("month").max()
    )
    print(f"\n{counts.sort('universe', 'factor')}")
    assert factors.height == 4 * (LAST_RETURN_MONTH - FIRST_RETURN_MONTH + 1)
    assert factors["ret"].is_finite().all()


def test_peak_memory_is_under_16_gb() -> None:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024  # kilobytes on Linux
    print(f"\npeak memory of this test process: {peak / 1e9:.2f} GB")
    assert peak < 16e9
