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

from cvml.config import Month, Period, load_config
from cvml.data import calendar
from cvml.data.panel import build_panel
from cvml.evaluate import adapting, stats
from cvml.evaluate.compare import sharpe_difference
from cvml.models import linear, tune, xgb
from cvml.portfolio import sorts
from cvml.synthetic import SyntheticSettings, generate

CONFIG = load_config()
DATES = [2007 * 12 + 1, 2007 * 12 + 7, 2008 * 12 + 1]
UNIVERSES = ["ig", "hy"]
ROWS = [1, 2, 3, 4, 5, 6, 7, 8]
SPACE = {"depth": (2.0, 8.0, "int"), "l2": (0.1, 100.0, "log")}

# Loss per row by date: of the three trials, of the settings of other dates
# scored there, and of the settings of M1-fixed.
TRIALS = [[1.0, 0.5, 0.55], [0.4, 0.8, 0.45], [0.6, 0.65, 0.3]]
SWAPPED = [{1: 0.7, 2: 0.8}, {0: 0.5, 2: 0.6}, {0: 0.45, 1: 0.36}]
FIXED = [0.55, 0.45, 0.5]
BEST = [1, 0, 2]
# Of the new fits of the trials, by date. Only those of BEST may be read.
REFITTED = [[9.0, 0.6, 9.0], [0.5, 9.0, 9.0], [9.0, 9.0, 0.35]]


@pytest.fixture(autouse=True)
def closed_holdout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(calendar, "HOLDOUT_RECORD", tmp_path / "HOLDOUT_OPENED.json")


# --- The swap table ----------------------------------------------------------------


def _by_issuer(keys: dict[str, object], loss: float) -> list[dict[str, object]]:
    """One setting at one date, with the same loss per row for every issuer."""
    return [
        keys | {"issuer_group": f"g{i}", "loss_sum": loss * rows, "rows": rows}
        for i, rows in enumerate(ROWS)
    ]


def _tables(shared: bool = True) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """``trials``, ``issuers`` and ``swap`` of the hand example, both universes.

    With ``shared`` the third trial has the same settings at every date.
    """
    trials, issuers, swap = [], [], []
    for universe in UNIVERSES:
        for d, date in enumerate(DATES):
            for trial, loss in enumerate(TRIALS[d]):
                trials.append(
                    {
                        "universe": universe,
                        "date": date,
                        "run": 0,
                        "trial": trial,
                        "loss": loss,
                        "depth": 3 if shared and trial == 2 else 3 + d,
                        "l2": 1.0 if shared and trial == 2 else 2.0 + d + trial / 10,
                    }
                )
                keys = {"universe": universe, "date": date, "trial": trial}
                issuers += _by_issuer(keys, loss)
            for source, loss in [*SWAPPED[d].items(), (None, FIXED[d])]:
                keys = {
                    "universe": universe,
                    "date": date,
                    "source": None if source is None else DATES[source],
                }
                swap += _by_issuer(keys, loss)
    return (
        pl.DataFrame(trials),
        pl.DataFrame(issuers),
        pl.DataFrame(swap, infer_schema_length=None),
    )


def _own(losses: list[list[float]] = REFITTED) -> pl.DataFrame:
    """The new fits of the hand example: every trial, both universes."""
    return pl.DataFrame(
        [
            row
            for universe in UNIVERSES
            for d, date in enumerate(DATES)
            for trial, loss in enumerate(losses[d])
            for row in _by_issuer({"universe": universe, "date": date, "trial": trial}, loss)
        ]
    )


def test_C91_own_date_advantage_by_hand() -> None:
    _, issuers, swap = _tables()
    by_date = adapting.advantage_by_date(issuers, swap, _own(), CONFIG)
    # Trials 1, 0 and 2 win on half A; their loss on half B is that of the new fit.
    expected = [0.75 - 0.6, 0.55 - 0.5, 0.405 - 0.35]
    for universe in UNIVERSES:
        found = by_date.filter(universe=universe).sort("date")
        assert found["date"].to_list() == DATES
        np.testing.assert_allclose(found["advantage"], expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    ("shared", "name", "hindsight"),
    [(True, "shared trial 2", 1.3 / 3), (False, "chosen 2007-01", 1.45 / 3)],
)
def test_C91_retuned_fixed_and_hindsight_losses_by_hand(
    shared: bool, name: str, hindsight: float
) -> None:
    found = adapting.mean_losses(*_tables(shared), SPACE).filter(universe="ig")
    assert found["of"].to_list() == ["retuned", "fixed", f"{adapting.HINDSIGHT}: {name}"]
    np.testing.assert_allclose(found["value"], [0.4, 0.5, hindsight], rtol=0, atol=1e-12)


def _random_tables(seed: int) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """``issuers``, ``swap`` and ``own`` with their own loss for every issuer."""
    rng = np.random.default_rng(seed)
    _, issuers, swap = _tables()
    return tuple(  # type: ignore[return-value]
        table.with_columns(loss_sum=pl.col("rows") * pl.Series(rng.gamma(2.0, size=table.height)))
        for table in (issuers, swap, _own())
    )


@settings(max_examples=20, deadline=None)
@given(seed=st.integers(0, 2**32 - 1))
def test_C91_advantage_equals_an_independent_loop(seed: int) -> None:
    issuers, swap, refits = _random_tables(seed)
    by_date = adapting.advantage_by_date(issuers, swap, refits, CONFIG)
    fits = adapting.own_fits(issuers, CONFIG)
    for universe in UNIVERSES:
        for date in DATES:
            text = f"swap|{universe}|{date}|{CONFIG.base_seed}"
            halves = adapting.issuer_halves(len(ROWS), adapting.SPLITS, text)
            here = issuers.filter(universe=universe, date=date)
            own = [here.filter(trial=t).sort("issuer_group") for t in range(3)]
            others = [
                swap.filter(universe=universe, date=date, source=other).sort("issuer_group")
                for other in DATES
                if other != date
            ]
            values, winners = [], set()
            for half in halves:
                first, second = pl.Series(half), pl.Series(~half)

                def loss(table: pl.DataFrame, mask: pl.Series) -> float:
                    part = table.filter(mask)
                    return float(part["loss_sum"].sum() / part["rows"].sum())

                best = min(range(3), key=lambda t: loss(own[t], first))
                swapped = np.mean([loss(table, second) for table in others])
                new = refits.filter(universe=universe, date=date, trial=best).sort("issuer_group")
                values.append(swapped - loss(new, second))
                winners.add(best)
            refitted = {key[2] for key in fits.values() if key[:2] == (universe, date)}
            assert refitted == winners
            found = by_date.filter(universe=universe, date=date)["advantage"][0]
            assert found == pytest.approx(np.mean(values), abs=1e-12)


@settings(max_examples=20, deadline=None)
@given(seed=st.integers(0, 2**32 - 1))
def test_C91_row_order_changes_nothing(seed: int) -> None:
    trials, _, _ = _tables()
    issuers, swap, own = _random_tables(seed)
    shuffled = [
        t.sample(t.height, shuffle=True, seed=seed % 1000) for t in (trials, issuers, swap, own)
    ]
    assert_frame_equal(
        adapting.advantage_by_date(*shuffled[1:], CONFIG),
        adapting.advantage_by_date(issuers, swap, own, CONFIG),
    )
    assert_frame_equal(
        adapting.mean_losses(*shuffled[:3], SPACE),
        adapting.mean_losses(trials, issuers, swap, SPACE),
    )


@settings(max_examples=50, deadline=None)
@given(issuers=st.integers(2, 60), text=st.text(max_size=20))
def test_C91_issuer_halves_never_overlap(issuers: int, text: str) -> None:
    halves = adapting.issuer_halves(issuers, adapting.SPLITS, text)
    assert halves.shape == (adapting.SPLITS, issuers)
    # A group is in half A or, being its complement, in half B: never in both.
    assert set(halves.sum(axis=1)) == {issuers // 2}
    np.testing.assert_array_equal(halves, adapting.issuer_halves(issuers, adapting.SPLITS, text))


def test_C91_halves_are_random() -> None:
    halves = adapting.issuer_halves(40, adapting.SPLITS, "a")
    assert len({split.tobytes() for split in halves}) == adapting.SPLITS
    assert not np.array_equal(halves, adapting.issuer_halves(40, adapting.SPLITS, "b"))
    # Every issuer is in half A about as often as in half B.
    assert np.abs(halves.mean(axis=0) - 0.5).max() < 0.25


@pytest.mark.parametrize("fault", ["missing", "other rows", "extra source"])
def test_swap_table_that_cannot_be_compared_is_refused(fault: str) -> None:
    _, issuers, swap = _tables()
    if fault == "missing":
        swap = swap.slice(1)
    elif fault == "other rows":
        swap = swap.with_columns(rows=pl.col("rows") + 1)
    else:
        swap = pl.concat([swap, swap.head(8).with_columns(source=pl.col("date"))])
    with pytest.raises(ValueError, match=r"2007-0|2008-01"):
        adapting.advantage_by_date(issuers, swap, _own(), CONFIG)


def test_C91_the_new_fits_are_those_of_the_winners_on_half_a() -> None:
    _, issuers, _ = _tables()
    months = ["2007-01", "2007-07", "2008-01"]
    assert adapting.own_fits(issuers, CONFIG) == {
        f"swap/{universe}/{month}/own-{trial:03d}": (universe, date, trial)
        for universe in UNIVERSES
        for month, date, trial in zip(months, DATES, BEST, strict=True)
    }


def test_C91_a_missing_new_fit_is_an_error_not_a_fall_back_to_the_saved_trial() -> None:
    _, issuers, swap = _tables()
    winner = (pl.col("date") == DATES[1]) & (pl.col("trial") == BEST[1])
    with pytest.raises(ValueError, match="2007-07, new fits"):
        adapting.advantage_by_date(issuers, swap, _own().filter(~winner), CONFIG)


# --- lucky draws ----------------------------------------------------------------------


def _drawn(
    rng: np.random.Generator, column: str, fits: list[tuple[str, int, int | None]]
) -> pl.DataFrame:
    """One fit per entry, all equally good but for the draw each one has.

    An issuer's loss is one plus the draw of the fit, which both halves of the
    issuers share, plus noise of its own.
    """
    issuers = 20
    loss = 1.0 + 0.1 * rng.standard_normal((len(fits), 1))
    loss = loss + 0.05 * rng.standard_normal((len(fits), issuers))
    universe, date, label = zip(*fits, strict=True)
    each = np.repeat(np.arange(len(fits)), issuers)
    rows = np.tile(np.arange(1, issuers + 1), len(fits))
    return pl.DataFrame(
        {
            "universe": pl.Series(universe).gather(each),
            "date": pl.Series(date).gather(each),
            column: pl.Series(label, dtype=pl.Int64).gather(each),
            "issuer_group": np.tile([f"g{i:02d}" for i in range(issuers)], len(fits)),
            "loss_sum": loss.ravel() * rows,
            "rows": rows,
        }
    )


def test_C100_lucky_draws_do_not_count() -> None:
    dates = [DATES[0] + 6 * d for d in range(24)]
    trials = [(u, d, t) for u in UNIVERSES for d in dates for t in range(100)]
    sources = [
        (u, d, source)
        for u in UNIVERSES
        for d in dates
        for source in [*(other for other in dates if other != d), None]
    ]
    refitted, saved = [], []
    # Each universe of a call is a repeat of its own: 200 in all.
    for repeat in range(100):
        rng = np.random.default_rng(repeat)
        issuers = _drawn(rng, "trial", trials)
        swap = _drawn(rng, "source", sources)
        own = _drawn(rng, "trial", trials)
        # The saved trials in the place of the new fits: the lucky draws stay in.
        for found, fits in ((refitted, own), (saved, issuers)):
            by_date = adapting.advantage_by_date(issuers, swap, fits, CONFIG)
            found += [by_date.filter(universe=u)["advantage"].to_numpy().mean() for u in UNIVERSES]
    assert len(refitted) == len(saved) == 200

    def standard_error(values: list[float]) -> float:
        return float(np.std(values, ddof=1) / np.sqrt(len(values)))

    assert abs(np.mean(refitted)) < 3 * standard_error(refitted)
    assert np.mean(saved) > 10 * standard_error(saved)


@pytest.mark.parametrize(("shift", "allowed"), [(1.0, 1.0), (0.0, 0.0), (-1.0, 0.0)])
def test_regime_only_when_the_interval_is_above_zero(shift: float, allowed: float) -> None:
    values = shift + 0.1 * np.random.default_rng(1).standard_normal(24)
    values -= values.mean() - shift
    by_date = pl.DataFrame(
        [
            {"universe": universe, "date": DATES[0] + 6 * d, "advantage": value}
            for universe in UNIVERSES
            for d, value in enumerate(values)
        ]
    )
    found = adapting.advantage_summary(by_date, CONFIG).filter(universe="hy")
    mean, word = found.to_dicts()
    test = stats.ewc(values, CONFIG.statistics.ewc_scale)
    assert (mean["value"], mean["p_value"], mean["n"]) == (test.mean, test.p_value, 24)
    assert (mean["ci_low"], mean["ci_high"]) == test.interval(CONFIG.decision.significance)
    assert word["measure"] == "regime_word_allowed"
    assert word["value"] == allowed


# --- Noise share and edges ---------------------------------------------------------


def _choices(depth: list[list[int]]) -> pl.DataFrame:
    """Chosen settings from depths by date and run; ``l2`` is ``exp(depth)``."""
    return pl.DataFrame(
        [
            {
                "universe": universe,
                "date": DATES[0] + 6 * d,
                "run": run,
                "depth": value,
                "l2": float(np.exp(value)),
            }
            for universe in UNIVERSES
            for d, runs in enumerate(depth)
            for run, value in enumerate(runs)
        ]
    )


@pytest.mark.parametrize(
    ("depth", "share"),
    [
        # Identical repeats, moving dates.
        ([[3, 3, 3], [5, 5, 5], [7, 7, 7]], 1.0),
        # Within: (1 + 0 + 1) / 3. Across, run by run: (4 + 1 + 3) / 3.
        ([[3, 4, 5], [5, 5, 5], [7, 6, 8]], 0.75),
        # Repeats differ, dates do not: floored.
        ([[3, 5, 7], [3, 5, 7], [3, 5, 8]], 0.0),
        # Never moves.
        ([[4, 4, 4], [4, 4, 4], [4, 4, 4]], None),
    ],
)
def test_C91_noise_share_by_hand(depth: list[list[int]], share: float | None) -> None:
    found = adapting.noise_shares(_choices(depth), SPACE)
    assert found["of"].to_list() == ["depth", "l2"] * 2
    assert found["n"].to_list() == [3] * 4
    for value in found["value"]:
        assert value == (None if share is None else pytest.approx(share, abs=1e-12))


def test_C91_noise_share_of_pure_noise_is_about_zero() -> None:
    depth = np.random.default_rng(3).integers(2, 9, size=(2000, adapting.RUNS)).tolist()
    assert adapting.noise_shares(_choices(depth), SPACE)["value"].max() < 0.05


def test_noise_share_needs_every_run() -> None:
    with pytest.raises(ValueError, match="runs 0 to 2"):
        adapting.noise_shares(_choices([[3, 3, 3], [5, 5, 5]]).slice(1), SPACE)


def test_edge_share_counts_the_chosen_settings_at_the_ends() -> None:
    choices = _choices([[2], [8], [5]]).with_columns(l2=pl.Series([0.1, 0.1004, 50.0] * 2))
    found = adapting.edge_shares(choices, SPACE).filter(universe="ig")
    assert found["of"].to_list() == ["depth", "l2"]
    np.testing.assert_allclose(found["value"], [2 / 3, 2 / 3])


def test_chosen_table_holds_the_best_trial_of_each_run_beside_the_spread() -> None:
    trials, _, _ = _tables()
    repeat = trials.with_columns(run=pl.lit(1, dtype=pl.Int64))
    # Equal losses: the lowest trial number wins.
    tie = pl.col("universe") == "hy"
    repeat = repeat.with_columns(loss=pl.when(tie).then(1.0).otherwise("loss"))
    fixed = pl.DataFrame({"universe": UNIVERSES, "depth": [8, 4], "l2": [100.0, 3.0]})
    spreads = pl.DataFrame(
        [
            {"universe": universe, "date": date, "median_cs": 0.01 * (d + 1)}
            for universe in UNIVERSES
            for d, date in enumerate(DATES)
        ]
    )
    table = adapting.chosen_table(pl.concat([repeat, trials]), fixed, spreads, SPACE)
    best = table.filter(universe="ig", run="retuned")
    assert best["date"].to_list() == ["2007-01", "2007-07", "2008-01"]
    assert best["loss"].to_list() == [TRIALS[d][trial] for d, trial in enumerate(BEST)]
    assert best["median_cs"].to_list() == [0.01, 0.02, 0.03]
    assert table.filter(universe="hy", run="repeat-1")["l2"].to_list() == [2.0, 3.0, 4.0]
    assert table.filter(run="fixed")["on_edge"].to_list() == ["depth l2", ""]
    assert table.filter(run="fixed")["date"].to_list() == [None, None]
    with pytest.raises(ValueError, match="median spread"):
        adapting.chosen_table(trials, fixed, spreads.slice(1), SPACE)


# --- The fit test and the Sharpe test ----------------------------------------------


def _fit(period: Period, seed: int = 5) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    months = range(period.first.index - 1, period.last.index)
    rows = [
        {"arm": arm, "protocol": "b", "universe": universe, "month": month, "mse": mse}
        for arm, level in (("m1", 0.0), ("m1-fixed", 0.02), ("m1-long", -0.01))
        for universe in UNIVERSES
        for month, mse in zip(months, 0.1 + level + 0.005 * rng.random(len(months)), strict=True)
    ]
    # Another protocol must not be read.
    return pl.DataFrame([*rows, rows[0] | {"protocol": "a", "mse": 9.0}])


def test_fit_gap_over_the_formation_months_and_its_sub_periods() -> None:
    period = CONFIG.periods.development
    fit = _fit(period)
    found = adapting.fit_gap(fit, "m1-fixed", period, CONFIG).filter(universe="ig")
    assert found["period"].to_list() == ["all", "2008-09", "2010-14", "2015-18"]
    assert found["n"].to_list() == [132, 24, 60, 48]

    def mse(arm: str) -> np.ndarray:
        return fit.filter(arm=arm, universe="ig", protocol="b").sort("month")["mse"].to_numpy()

    gap = mse("m1-fixed") - mse("m1")
    test = stats.ewc(gap, CONFIG.statistics.ewc_scale)
    assert found.row(0, named=True)["value"] == test.mean > 0
    assert found.row(0, named=True)["p_value"] == test.p_value
    assert found["value"].to_list()[1:] == pytest.approx(
        [gap[:24].mean(), gap[24:84].mean(), gap[84:].mean()]
    )
    assert found["p_value"].to_list()[1:] == [None] * 3


def test_fit_gap_refuses_a_missing_month_and_has_no_sub_periods_in_the_holdout() -> None:
    period = CONFIG.periods.development
    with pytest.raises(ValueError, match="each month once"):
        adapting.fit_gap(_fit(period).slice(1), "m1-fixed", period, CONFIG)
    holdout = CONFIG.periods.holdout
    found = adapting.fit_gap(_fit(holdout), "m1-long", holdout, CONFIG)
    assert found["period"].to_list() == ["all", "all"]
    assert found["n"].to_list() == [83, 83]
    assert found["value"].max() < 0


@cache
def _panel() -> pl.DataFrame:
    world = SyntheticSettings(n_issuers=130, n_months=36, hy_share=0.5)
    with TemporaryDirectory() as folder:
        path = Path(folder) / "panel.parquet"
        generate(world, seed=4).panel.write_parquet(path)
        return build_panel(path)


def test_sharpe_gaps_take_the_pairs_of_questions_5_and_6() -> None:
    config = replace(
        CONFIG, periods=replace(CONFIG.periods, development=Period(Month(2008, 1), Month(2018, 12)))
    )
    book = sorts.prepare(_panel(), config)
    future = calendar.forward_returns(_panel()).select(
        "cusip", "month", ret=(pl.col("next_ret_vw") - pl.col("next_tret")).fill_null(0.0)
    )
    rng = np.random.default_rng(11)
    noise = {"m1-long": 0.02, "m1": 0.05, "m1-fixed": 0.2}
    signals = {
        arm: future.select(
            "cusip",
            "month",
            signal=pl.col("ret") + pl.Series(scale * rng.standard_normal(future.height)),
        )
        for arm, scale in noise.items()
    }
    gaps = adapting.sharpe_gaps(book, signals, config)
    assert set(gaps) == {(question, universe) for question in (5, 6) for universe in UNIVERSES}
    results = {arm: sorts.backtest(book, signal) for arm, signal in signals.items()}
    for (question, universe), gap in gaps.items():
        a, b = adapting.SHARPE_PAIRS[question]
        expected = sharpe_difference(
            results[a].returns(universe), results[b].returns(universe), config
        )
        assert gap == expected
        assert gap.difference > 0

    rows = adapting.sharpe_rows(gaps)
    assert rows["of"].unique().sort().to_list() == ["m1 minus m1-fixed", "m1-long minus m1"]
    fit = _fit(config.periods.development)
    fit_rows = pl.concat(
        adapting.fit_gap(fit, variant, config.periods.development, config)
        for variant in adapting.FIT_VARIANTS.values()
    )
    tests = adapting.secondary_inputs(pl.concat([fit_rows, rows]))
    assert tests.height == 8
    for row in tests.iter_rows(named=True):
        key = (row["question"], row["universe"])
        if row["test"] == "sharpe":
            assert row["estimate"] == gaps[key].difference
        else:
            # A fit estimate is the variant's error minus that of M1.
            assert (row["estimate"] > 0) == (row["question"] == 5)


# Where a setting is drawn in its range, as a share: the ends, either side of the
# hundredth that counts as the edge, and the inside.
_PLACES = st.sampled_from([0.0, 0.005, 0.02, 0.5, 0.98, 0.995, 1.0])


@pytest.mark.parametrize("model", ["l1", "m1"])
@settings(max_examples=50, deadline=None)
@given(data=st.data())
def test_chosen_and_the_edge_rule_are_the_same_as_in_tuning(
    model: str, data: st.DataObject
) -> None:
    space = linear.SPACE if model == "l1" else xgb.SPACE
    rows = []
    for trial in range(data.draw(st.integers(1, 6))):
        row: dict[str, object] = {"trial": trial, "loss": data.draw(st.sampled_from([0.1, 0.2]))}
        for name, (low, high, kind) in space.items():
            place = data.draw(_PLACES)
            if kind.endswith("int"):
                row[name] = round(low + place * (high - low))
            elif kind == "log":
                row[name] = float(np.exp(np.log(low) + place * (np.log(high) - np.log(low))))
            else:
                row[name] = low + place * (high - low)
        rows.append(row)
    trials = pl.DataFrame(data.draw(st.permutations(rows)))

    settings_, edges = tune.chosen(trials, model)  # type: ignore[arg-type]
    both = [
        trials.with_columns(universe=pl.lit(u), date=pl.lit(1), run=pl.lit(0)) for u in UNIVERSES
    ]
    choices = adapting.chosen(pl.concat(both))

    assert choices.filter(universe="ig").select(list(space)).row(0, named=True) == settings_
    shares = adapting.edge_shares(choices, space).filter(universe="ig")
    assert [row["of"] for row in shares.iter_rows(named=True) if row["value"] == 1.0] == edges
