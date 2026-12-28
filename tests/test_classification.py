"""Classification against regression, on invented tables and test signals.

A test signal is the planted mispricing plus noise; more noise makes a weaker arm.
The last test is the exception: it fits the arms themselves, in the shared world of
``worlds``.
"""

from collections import Counter
from functools import cache
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import pytest
import worlds
from hypothesis import given, settings
from hypothesis import strategies as st
from polars.testing import assert_frame_equal

from cvml.config import load_config
from cvml.data import calendar
from cvml.data.panel import build_panel
from cvml.evaluate import classification, compare, decompose
from cvml.features import build
from cvml.models import mlp, ordinal
from cvml.models.protocol import fit_predict, protocol_b
from cvml.models.xgb import M1
from cvml.portfolio import sorts
from cvml.synthetic import SyntheticSettings, generate

CONFIG = load_config()
PARTS = (*compare.PARTS, "costs")


@pytest.fixture(autouse=True)
def closed_holdout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(calendar, "HOLDOUT_RECORD", tmp_path / "HOLDOUT_OPENED.json")


@cache
def _world(mispricing_sd: float = 0.3) -> tuple[sorts.Book, pl.DataFrame, pl.DataFrame]:
    """The book, the bond parts and, per eligible bond-month, the planted mispricing."""
    data = generate(SyntheticSettings(mispricing_sd=mispricing_sd), seed=5)
    with TemporaryDirectory() as folder:
        data.panel.write_parquet(Path(folder) / "panel.parquet")
        data.daily.write_parquet(Path(folder) / "daily.parquet")
        panel = build_panel(Path(folder) / "panel.parquet")
        parts = decompose.bond_parts(panel, daily_path=Path(folder) / "daily.parquet")
    planted = data.truth.select(pl.col("cusip").cast(pl.String), "date", "mispricing")
    rows = panel.with_columns(pl.col("cusip").cast(pl.String)).join(
        planted, on=["cusip", "date"], validate="1:1", maintain_order="left"
    )
    last = rows["month"].max()
    truth = rows.filter(pl.col("eligible") & (pl.col("month") < last))
    return sorts.prepare(panel, CONFIG), parts, truth.select("cusip", "month", "mispricing")


def _signals(truth: pl.DataFrame, **noise: float) -> dict[str, pl.DataFrame]:
    """One signal per arm, ``mispricing + noise sd * a draw of its own``."""
    signals = {}
    for number, arm in enumerate(classification.ARMS):
        draw = np.random.default_rng(number).normal(size=truth.height)
        level = noise.get(arm.replace("-", "_"), 0.6)
        signals[arm] = truth.select(
            "cusip", "month", signal=pl.col("mispricing") + pl.Series(level * draw)
        )
    return signals


@cache
def _planted() -> tuple[dict[str, pl.DataFrame], classification.Classification]:
    book, parts, truth = _world()
    signals = _signals(truth, m1_class=0.1, m2_class=0.1)
    return signals, classification.compare_arms(book, signals, parts)


def test_the_tables_are_those_of_the_backtests() -> None:
    book = _world()[0]
    signals, found = _planted()
    results = {arm: sorts.backtest(book, table) for arm, table in signals.items()}

    assert found.arms.height == 2 * len(classification.ARMS)
    for row in found.arms.iter_rows(named=True):
        result = results[row["arm"]]
        returns = result.returns(row["universe"])["ret"].to_numpy()
        sharpe = returns.mean() / returns.std(ddof=1) * np.sqrt(12)
        assert row["sharpe"] == pytest.approx(sharpe, abs=1e-10)
        assert sum(row[name] for name in PARTS) == pytest.approx(row["sharpe"], abs=1e-10)
        monthly = result.monthly.filter(universe=row["universe"])
        assert row["turnover"] == pytest.approx(monthly["turnover"].mean())
        assert row["n_months"] == monthly.height

    assert found.gaps.height == 2 * len(classification.GAPS)
    for row in found.gaps.iter_rows(named=True):
        universe = row["universe"]
        direct = compare.sharpe_difference(
            results[row["arm"]].returns(universe), results[row["against"]].returns(universe), CONFIG
        )
        for name in ("difference", "ci_low", "ci_high", "smallest_detectable_edge"):
            assert row[name] == pytest.approx(getattr(direct, name)), name
        tested = (row["arm"], row["against"]) == ("m1-class", "m1")
        assert row["p_value"] == (pytest.approx(direct.p_value) if tested else None)


def test_a_better_class_arm_reads_as_classes() -> None:
    _, found = _planted()

    assert found.readings.filter(universe="ig")["line"].to_list() == ["classes"]
    class_gap = found.gaps.filter(universe="ig", arm="m1-class", against="m1")
    assert class_gap["ci_low"].item() > 0


def test_without_mispricing_there_is_no_evidence() -> None:
    book, parts, truth = _world(mispricing_sd=0.0)

    found = classification.compare_arms(book, _signals(truth), parts)

    assert found.readings["universe"].to_list() == ["ig", "hy"]
    for row in found.readings.iter_rows(named=True):
        gap = found.gaps.filter(universe=row["universe"], arm="m1-class", against="m1")
        assert row["line"] == "no_evidence"
        assert f"up to {gap['ci_high'].item():.2f} in yearly Sharpe" in row["reading"]


def test_arms_that_hold_the_same_bonds_or_opposite_ones() -> None:
    book, parts, truth = _world()
    signals = _signals(truth)
    signals["m2-squared"] = signals["m2"].with_columns(signal=2 * pl.col("signal"))
    signals["m2-class"] = signals["m2"].with_columns(signal=-pl.col("signal"))

    pairs = classification.compare_arms(book, signals, parts).pairs

    columns = ["rank_correlation", "long_in_common", "short_in_common"]
    for universe in ("ig", "hy"):
        same = pairs.filter(universe=universe, arm="m2", other="m2-squared").select(columns)
        assert same.row(0) == pytest.approx((1.0, 1.0, 1.0))
        opposite = pairs.filter(universe=universe, arm="m2", other="m2-class").select(columns)
        assert opposite.row(0) == pytest.approx((-1.0, 0.0, 0.0))
        unlike = pairs.filter(universe=universe, arm="m1", other="m1-huber").row(0, named=True)
        assert all(0 < unlike[name] < 1 for name in columns)


# The five gaps the reading looks at, in the order of the cases below.
READ = (
    ("m1-class", "m1"),
    ("m1-huber", "m1"),
    ("m1-rank", "m1"),
    ("m1-class", "m1-huber"),
    ("m1-class", "m1-rank"),
)
ABOVE, AROUND, BELOW = (1.0, 2.0), (-1.0, 1.0), (-2.0, -1.0)


@pytest.mark.parametrize(
    ("gaps", "expected"),
    [
        ((AROUND, ABOVE, ABOVE, AROUND, AROUND), "no_evidence"),
        ((ABOVE, ABOVE, ABOVE, AROUND, BELOW), "either"),
        ((ABOVE, ABOVE, AROUND, AROUND, AROUND), "loss"),
        # M1-rank beats M1 but M1-class beats it, so only the loss explains the gain.
        ((ABOVE, ABOVE, ABOVE, AROUND, ABOVE), "loss"),
        ((ABOVE, AROUND, ABOVE, ABOVE, AROUND), "form"),
        ((ABOVE, ABOVE, ABOVE, ABOVE, ABOVE), "classes"),
        ((ABOVE, AROUND, AROUND, ABOVE, AROUND), "unclear"),
        # An interval that ends at zero does not lie above it.
        (((0.0, 2.0), ABOVE, ABOVE, ABOVE, ABOVE), "no_evidence"),
    ],
)
def test_each_line_of_the_reading_table(
    gaps: tuple[tuple[float, float], ...], expected: str
) -> None:
    assert classification.reading(dict(zip(READ, gaps, strict=True))) == expected


def test_exactly_one_line_fits_every_combination_of_the_five_gaps() -> None:
    lines = Counter(
        classification.reading(dict(zip(READ, gaps, strict=True)))
        for gaps in product((ABOVE, AROUND, BELOW), repeat=len(READ))
    )

    # Counted by hand. Of 243, the tested gap is not above zero in 2 x 81. In the
    # other 81, the loss explains the gain in 2 of 9 (huber - M1, class - huber),
    # the form in 2 of 9, and class is above both of them in 3 x 3.
    assert lines == {
        "no_evidence": 162,
        "either": 2 * 2,
        "loss": 2 * 7,
        "form": 7 * 2,
        "classes": 9,
        "unclear": 7 * 7 - 9,
    }


@pytest.mark.parametrize(
    ("huber", "rank", "ending"),
    [
        (AROUND, BELOW, "ruled out."),
        (ABOVE, AROUND, "ruled out. M1-huber beats M1."),
        (AROUND, ABOVE, "ruled out. M1-rank beats M1."),
        (ABOVE, ABOVE, "ruled out. M1-huber and M1-rank beat M1."),
    ],
)
def test_no_evidence_says_how_much_stays_open(
    huber: tuple[float, float], rank: tuple[float, float], ending: str
) -> None:
    intervals = dict(zip(READ, ((-0.5, 0.314), huber, rank, AROUND, AROUND), strict=True))

    text = classification.sentence("no_evidence", intervals)

    assert text.startswith("No evidence that classes help. A gain of up to 0.31 ")
    assert text.endswith(ending)


def test_a_tested_gap_wholly_below_zero_says_classes_do_worse() -> None:
    intervals = dict(zip(READ, ((-0.5, -0.104), ABOVE, AROUND, AROUND, AROUND), strict=True))

    line = classification.reading(intervals)

    assert line == "no_evidence"
    assert classification.sentence(line, intervals) == (
        "Classes do worse here: the whole 95% interval of the gap lies below zero, "
        "from -0.50 to -0.10. M1-huber beats M1."
    )


def _exchange_one(signals: dict[str, pl.DataFrame]) -> None:
    """M1-huber has as many bond-months as the other arms, one of them another."""
    spare = signals["m1-huber"][:1]
    signals.update({arm: table[1:] for arm, table in signals.items()})
    signals["m1-huber"] = pl.concat([spare, signals["m1-huber"][1:]])


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (_exchange_one, "m1-huber does not cover the same bond-months"),
        (lambda s: s.pop("m2"), "expected the arms"),
        (lambda s: s.update(l1=s["m1"]), "expected the arms"),
        (lambda s: s.update({"m1-huber": s["m1-huber"][1:]}), "m1-huber does not cover"),
        (
            lambda s: s.update(m2=s["m2"].with_columns(signal=pl.lit(None, dtype=pl.Float64))),
            "m2 does not cover",
        ),
    ],
)
def test_arms_must_cover_the_same_bond_months(change, message: str) -> None:
    book, parts, truth = _world()
    signals = _signals(truth)
    change(signals)

    with pytest.raises(ValueError, match=message):
        classification.compare_arms(book, signals, parts)


def _m1() -> tuple[pl.DataFrame, pl.DataFrame]:
    """Ten bonds whose predicted spreads make fifths of two, by hand."""
    predicted = np.array([5, 1, 9, 3, 7, 2, 10, 4, 8, 6]) / 10
    residual = np.array([0.3, 0.2, -0.1, 0.9, 0.05, 0.1, -0.2, 0.8, 0.0, 0.4])
    keys = pl.DataFrame({"cusip": [f"B{i:02d}" for i in range(10)]}).with_columns(
        month=pl.lit(24121, dtype=pl.Int64)
    )
    signal = keys.with_columns(signal=pl.Series(residual))
    target = keys.with_columns(hy=pl.lit(False), y=pl.Series(predicted + residual))
    return signal, target


def test_m1_rank_by_hand() -> None:
    signal, target = _m1()

    found = classification.m1_rank(signal, target.reverse(), CONFIG.base_seed)

    # Fifths by predicted spread: rows (1, 5), (3, 7), (0, 9), (4, 8), (2, 6).
    by_hand = [0.25, 0.75, 0.75, 0.75, 0.75, 0.25, 0.25, 0.25, 0.25, 0.75]
    assert_frame_equal(found, signal.with_columns(signal=pl.Series(by_hand)))


@settings(max_examples=25)
@given(st.permutations(range(10)), st.permutations(range(10)))
def test_m1_rank_does_not_depend_on_row_order(first: list[int], second: list[int]) -> None:
    signal, target = _m1()
    expected = classification.m1_rank(signal, target, CONFIG.base_seed)

    found = classification.m1_rank(signal[first], target[second], CONFIG.base_seed)

    assert_frame_equal(found, expected[first])


def test_m1_rank_needs_a_target_for_every_signal() -> None:
    signal, target = _m1()

    with pytest.raises(ValueError, match="predicted is missing"):
        classification.m1_rank(signal, target[1:], CONFIG.base_seed)


# Fixed settings for the test that fits the arms; they are not tuned.
TREES = {
    "depth": 3,
    "learning_rate": 0.1,
    "trees": 100,
    "row_share": 1.0,
    "column_share": 1.0,
    "min_child_weight": 1.0,
    "l2": 1.0,
}
NET = {
    "layers": 2,
    "width": 64,
    "dropout": 0.0,
    "learning_rate": 3e-3,
    "weight_decay": 1e-4,
    "epochs": 20,
    "device": "cpu",
}


@pytest.mark.parametrize("family", ["m1", "m2"])
def test_C87_a_gross_error_moves_squared_error_more_than_huber(family: str) -> None:
    """1% of spreads are recorded ten times too wide. Each arm is fitted on the clean
    and on the damaged targets, and its held-out predictions are compared."""
    data = worlds.world(1, 0.15)
    if family == "m1":
        X, model, settings_ = build.tree_inputs(data.features).to_numpy(), M1, TREES
    else:
        pytest.importorskip("torch")
        X, model, settings_ = mlp.design(build.linear_inputs(data.features)), mlp.MLP, NET

    eligible = np.flatnonzero(data.bonds["eligible"].to_numpy())
    wrong = np.random.default_rng(0).choice(eligible, size=eligible.size // 100, replace=False)
    factor = np.ones(data.bonds.height)
    factor[wrong] = 10.0
    damaged = data.bonds.with_columns(cs=pl.col("cs") * pl.Series(factor))
    # The month means stay the clean ones, so only the damaged rows' targets differ.
    y = (data.y, data.y + np.log(factor))
    classes = tuple(ordinal.labels(panel, CONFIG.base_seed) for panel in (data.bonds, damaged))
    u = ordinal.spread_ranks(data.bonds, CONFIG.base_seed)

    for universe in ("ig", "hy"):
        in_play = worlds.rows_of(data, universe)
        splits = [
            split
            for split in protocol_b(data.bonds, in_play, [data.months[-1]], CONFIG)
            if split.assignment == 0
        ]
        scored = np.concatenate([split.score for split in splits])

        def predict(splits, target, **loss):
            fits = (fit_predict(model(seed=1, **settings_, **loss), X, target, s) for s in splits)
            return np.concatenate(list(fits))

        squared = [predict(splits, target, loss="squared") for target in y]
        # The study's threshold, taken here from the residuals of the clean fit.
        delta = 1.345 * 1.4826 * float(np.median(np.abs(data.y[scored] - squared[0])))
        huber = [predict(splits, target, loss="huber", huber_slope=delta) for target in y]
        above = [predict(splits, target, loss="ordinal") for target in classes]
        signal = [ordinal.signal(p[None], u[scored]) for p in above]

        moved = {
            "squared": np.abs(squared[1] - squared[0]).mean(),
            "huber": np.abs(huber[1] - huber[0]).mean(),
        }
        print(
            f"\nC87 {family} {universe}: mean absolute movement of predictions: "
            f"squared {moved['squared']:.4f}, huber {moved['huber']:.4f} (log spread); "
            f"class {np.abs(above[1] - above[0]).mean():.4f} (probability), "
            f"{np.abs(signal[1] - signal[0]).mean():.4f} (signal F(u))"
        )
        assert moved["squared"] > moved["huber"]
