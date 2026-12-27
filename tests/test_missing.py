from dataclasses import replace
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
from cvml.data.equity import ACCOUNT_SIGNALS, FINANCIAL_FF17, load_stock
from cvml.data.panel import build_panel
from cvml.evaluate import missing
from cvml.evaluate.compare import sharpe_difference
from cvml.evaluate.missing import ARMS, compare_missing
from cvml.features.build import build_features
from cvml.features.registry import REGISTRY
from cvml.portfolio.sorts import backtest, prepare
from cvml.synthetic import SyntheticSettings, generate

_BASE = load_config()
# Few enough bonds for a portfolio of the artificial panel's financials.
CONFIG = replace(_BASE, portfolio=replace(_BASE.portfolio, min_bonds_per_month=10))
KEYS = ["cusip", "month"]


@pytest.fixture(autouse=True)
def closed_holdout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(calendar, "HOLDOUT_RECORD", tmp_path / "HOLDOUT_OPENED.json")


@cache
def _world() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """A panel where no financial issuer has accounts.

    Also the keys of the eligible rows with their industry and planted mispricing,
    and the keys of the rows with every input.
    """
    data = generate(SyntheticSettings(n_months=48), seed=1)
    with TemporaryDirectory() as folder:
        data.panel.write_parquet(Path(folder) / "panel.parquet")
        data.stock.write_parquet(Path(folder) / "stock.parquet")
        panel = build_panel(Path(folder) / "panel.parquet")
        stock = load_stock(Path(folder) / "stock.parquet")

    financial = panel.filter(pl.col("ff17num") == FINANCIAL_FF17)["permno"].drop_nulls()
    removed = pl.col("permno").cast(pl.Float64).is_in(financial.unique().implode())
    stock = stock.with_columns(
        pl.when(removed).then(None).otherwise(name).alias(name) for name in ACCOUNT_SIGNALS
    )
    features = build_features(panel, stock).with_columns(pl.col("cusip").cast(pl.String))
    complete = features.filter(
        "eligible", pl.all_horizontal(pl.col(e.name).is_not_null() for e in REGISTRY)
    ).select(KEYS)

    truth = data.truth.select(pl.col("cusip").cast(pl.String), "date", "mispricing")
    rows = (
        panel.with_columns(pl.col("cusip").cast(pl.String))
        .join(truth, on=["cusip", "date"], validate="1:1", maintain_order="left")
        .filter("eligible")
        .select(*KEYS, "ff17num", "mispricing")
    )
    # Signals start where the inputs do, as in the study, whose panel begins years
    # before its first signal: else the complete rows would lack months.
    rows = rows.filter(pl.col("month") >= complete["month"].min())
    return panel, rows, complete


def _signal(rows: pl.DataFrame, noise: float, seed: int) -> pl.DataFrame:
    error = np.random.default_rng(seed).normal(0, noise, rows.height)
    return rows.select(*KEYS, signal=pl.col("mispricing") + pl.Series(error))


def _signals(rows: pl.DataFrame, complete: pl.DataFrame) -> dict[str, pl.DataFrame]:
    """The flexible model has less noise than the linear one."""
    on_complete = rows.join(complete, on=KEYS, how="semi", maintain_order="left")
    noise = {"m1": 0.05, "l1": 0.4}
    return {
        arm: _signal(on_complete if model == "complete" else rows, noise[arm[:2]], seed)
        for seed, (model, arm) in enumerate(
            (model, arm) for model, pair in ARMS.items() for arm in pair
        )
    }


@cache
def _table() -> pl.DataFrame:
    panel, rows, complete = _world()
    return compare_missing(panel, _signals(rows, complete), CONFIG)


def _cell(table: pl.DataFrame, model: str, evaluated_on: str, industry: str, universe: str):
    return table.filter(
        model=model, evaluated_on=evaluated_on, industry=industry, universe=universe
    ).row(0, named=True)


def test_C56_complete_rows_lose_the_industry_and_the_report_says_how_many() -> None:
    _, rows, complete = _world()
    # The last month has no return month, so it forms no portfolio and is not counted.
    rows = rows.filter(pl.col("month") < pl.col("month").max())
    on_complete = rows.join(complete, on=KEYS, how="semi")
    financials = rows.filter(ff17num=FINANCIAL_FF17).height
    others = rows.height - financials
    lost_others = others - on_complete.filter(pl.col("ff17num") != FINANCIAL_FF17).height
    table = _table()

    def total(model: str, evaluated_on: str, industry: str, column: str) -> int:
        return sum(
            _cell(table, model, evaluated_on, industry, universe)[column]
            for universe in ("ig", "hy")
        )

    assert financials > 0
    assert 0 < lost_others < others
    # All rows keep the industry.
    for model in ("all", "noaccounts"):
        assert total(model, "all_rows", "financial", "bond_months") == financials
        assert total(model, "all_rows", "financial", "bond_months_lost") == 0
    # Complete rows lose it, whichever model scores them.
    for model in ARMS:
        assert total(model, "complete_rows", "financial", "bond_months") == 0
        assert total(model, "complete_rows", "financial", "bond_months_lost") == financials
        assert total(model, "complete_rows", "other", "bond_months_lost") == lost_others
    gone = _cell(table, "complete", "complete_rows", "financial", "ig")
    assert gone["n_months"] == 0
    assert gone["difference"] is None


def test_a_cell_is_the_comparison_of_its_own_portfolios() -> None:
    panel, rows, complete = _world()
    signals = _signals(rows, complete)
    financial = rows.filter(ff17num=FINANCIAL_FF17).select(KEYS)
    book = prepare(panel, CONFIG)
    m1, l1 = (
        backtest(book, signals[arm].join(financial, on=KEYS, how="semi")).returns("ig")
        for arm in ARMS["noaccounts"]
    )
    expected = sharpe_difference(m1, l1, CONFIG)
    cell = _cell(_table(), "noaccounts", "all_rows", "financial", "ig")
    assert cell["n_months"] == expected.n_months
    assert cell["difference"] == pytest.approx(expected.difference)
    assert (cell["ci_low"], cell["ci_high"]) == pytest.approx((expected.ci_low, expected.ci_high))
    # The planted order of the two models is found.
    assert _cell(_table(), "all", "all_rows", "all", "ig")["difference"] > 0


def test_on_common_rows_equal_signals_give_equal_cells() -> None:
    panel, rows, complete = _world()
    signals = _signals(rows, complete)
    for model in ("complete", "noaccounts"):
        for arm, source in zip(ARMS[model], ARMS["all"], strict=True):
            signals[arm] = signals[source].join(
                signals[arm], on=KEYS, how="semi", maintain_order="left"
            )
    table = compare_missing(panel, signals, CONFIG)
    expected = table.filter(model="all", evaluated_on="complete_rows").drop("model")
    for model in ("complete", "noaccounts"):
        found = table.filter(model=model, evaluated_on="complete_rows").drop("model")
        assert_frame_equal(found, expected)


@settings(max_examples=3, deadline=None)
@given(seed=st.integers(0, 2**32 - 1))
def test_the_order_of_the_signal_rows_does_not_matter(seed: int) -> None:
    panel, rows, complete = _world()
    shuffled = {
        arm: table.sample(fraction=1, shuffle=True, seed=seed)
        for arm, table in _signals(rows, complete).items()
    }
    assert_frame_equal(compare_missing(panel, shuffled, CONFIG), _table())


@pytest.mark.parametrize(
    ("arm", "message"),
    [
        ("l1-complete", "m1-complete and l1-complete score different"),
        ("m1", "m1 and l1 score different"),
    ],
)
def test_two_models_on_different_rows_are_refused(arm: str, message: str) -> None:
    panel, rows, complete = _world()
    signals = _signals(rows, complete)
    signals[arm] = signals[arm][1:]
    with pytest.raises(ValueError, match=message):
        compare_missing(panel, signals, CONFIG)


@pytest.mark.parametrize(
    ("model", "message"),
    [("all", "complete arms are not in the all arms"), ("noaccounts", "noaccounts arms")],
)
def test_settings_that_do_not_cover_their_rows_are_refused(model: str, message: str) -> None:
    panel, rows, complete = _world()
    signals = _signals(rows, complete)
    for arm in ARMS[model]:
        signals[arm] = signals[arm].join(
            complete.head(1), on=KEYS, how="anti", maintain_order="left"
        )
    with pytest.raises(ValueError, match=message):
        compare_missing(panel, signals, CONFIG)


def test_a_signal_outside_the_panel_is_refused() -> None:
    panel, rows, complete = _world()
    signals = _signals(rows, complete)
    stray = signals["m1"].head(1).with_columns(cusip=pl.lit("NOTABOND0"))
    for arm in (*ARMS["all"], *ARMS["noaccounts"]):
        signals[arm] = pl.concat([signals[arm], stray])
    with pytest.raises(ValueError, match="m1: 1 signals have no bond-month"):
        compare_missing(panel, signals, CONFIG)


def test_C105_a_cell_short_only_at_the_end_has_no_numbers() -> None:
    panel, rows, complete = _world()
    # The last month has no return month: these are the last three that have one.
    last = rows["month"].unique().sort()[-4:-1]
    financial = pl.col("ff17num") == FINANCIAL_FF17
    # Without an industry, a bond leaves its industry's cells and no other.
    gone = ~pl.col("hy") & financial & pl.col("month").is_in(last.implode())
    fewer = panel.with_columns(ff17num=pl.when(~gone).then("ff17num"))

    found, whole = compare_missing(fewer, _signals(rows, complete), CONFIG), _table()

    # The financial IG cells on complete rows were empty, and now lose fewer bonds.
    touched = (pl.col("universe") == "ig") & (pl.col("industry") == "financial")
    short = touched & (pl.col("evaluated_on") == "all_rows")
    numbers = ["sharpe_m1", "sharpe_l1", "difference", "ci_low", "ci_high"]
    before, after = whole.filter(short), found.filter(short)
    months = rows["month"].n_unique() - 1
    assert after.height == 2
    assert set(before["n_months"]) == {months} and set(after["n_months"]) == {months - 3}
    assert before.select(numbers).null_count().row(0) == (0,) * 5
    assert after.select(numbers).null_count().row(0) == (2,) * 5
    assert (after["bond_months"] < before["bond_months"]).all()
    assert_frame_equal(found.filter(~touched), whole.filter(~touched), rel_tol=0, abs_tol=1e-12)


def test_C105_signals_short_of_the_period_write_no_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    panel, rows, complete = _world()
    signals = _signals(rows, complete)
    monkeypatch.setattr(missing, "load_panel", lambda: panel)
    monkeypatch.setattr(missing, "load_signals", lambda arm, *a, **options: signals[arm])

    with pytest.raises(ValueError, match="41 return months, not the 132 of development"):
        missing.main([], job_dir=tmp_path)
    assert list(tmp_path.glob("results/*/*")) == []
