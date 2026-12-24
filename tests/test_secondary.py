import json
from collections.abc import Iterator
from dataclasses import asdict, replace
from pathlib import Path
from typing import NamedTuple

import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from polars.testing import assert_frame_equal

from cvml import run_signals
from cvml.checkpoint import Key as CheckpointKey
from cvml.checkpoint import write_unit
from cvml.config import Month, load_config
from cvml.data import calendar, daily, panel
from cvml.evaluate import (
    adapting,
    attrition,
    classification,
    decompose_report,
    missing,
    risk_control,
    secondary,
)
from cvml.evaluate.compare import sharpe_difference
from cvml.models import common, tune
from cvml.models.xgb import SPACE
from cvml.portfolio import longonly, sorts
from cvml.synthetic import SyntheticSettings, generate

CONFIG = load_config()

Key = tuple[int, str, str]

SHARPE_KEYS = [(q, "sharpe", u) for q in (1, 5, 6, 7) for u in ("hy", "ig")]
FIT_KEYS = [(q, "fit", u) for q in (5, 6) for u in ("hy", "ig")]
NET_KEYS = [(7, "net_sign", u) for u in ("hy", "ig")]


def _tests(estimates: dict[Key, float], p_values: dict[Key, float]) -> pl.DataFrame:
    """A complete input. Unnamed tests favour their claim with p = 0.001."""
    rows = []
    for key in SHARPE_KEYS + FIT_KEYS + NET_KEYS:
        favourable = secondary.FAVOURABLE[key[:2]]
        p_value = None if key[1] == "net_sign" else p_values.get(key, 0.001)
        rows.append((*key[:2], key[2], estimates.get(key, 0.1 * favourable), p_value))
    return pl.DataFrame(rows, schema=secondary.INPUT, orient="row")


def _column(table: pl.DataFrame, name: str) -> dict[Key, object]:
    return {
        (row["question"], row["test"], row["universe"]): row[name]
        for row in table.iter_rows(named=True)
    }


def test_C91_holm_by_hand_for_the_two_families() -> None:
    sharpe = [0.001, 0.004, 0.006, 0.01, 0.03, 0.04, 0.2, 0.9]
    fit = [0.02, 0.01, 0.5, 0.03]
    p_values = dict(zip(SHARPE_KEYS, sharpe, strict=True)) | dict(zip(FIT_KEYS, fit, strict=True))
    adjusted = _column(secondary.secondary_table(_tests({}, p_values), CONFIG), "adjusted_p_value")
    # Times 8, 7, ..., 1 in order of size, never falling.
    assert [adjusted[key] for key in SHARPE_KEYS] == pytest.approx(
        [0.008, 0.028, 0.036, 0.05, 0.12, 0.12, 0.4, 0.9], abs=1e-12
    )
    assert [adjusted[key] for key in FIT_KEYS] == pytest.approx([0.06, 0.04, 0.5, 0.06], abs=1e-12)
    assert [adjusted[key] for key in NET_KEYS] == [None, None]


@pytest.mark.parametrize(
    ("fit_sign", "fit_p", "sharpe_sign", "sharpe_p", "sentence"),
    [
        (1, 0.001, 1, 0.001, "helps"),
        (1, 0.001, 1, 0.5, secondary.FIT_ONLY),
        (1, 0.001, -1, 0.001, secondary.FIT_ONLY),
        (1, 0.5, 1, 0.001, "not shown"),
        (-1, 0.001, 1, 0.001, "not shown"),
    ],
)
@pytest.mark.parametrize("question", [5, 6])
def test_adapting_and_window_need_the_fit_and_the_sharpe_test(
    question: int, fit_sign: int, fit_p: float, sharpe_sign: int, sharpe_p: float, sentence: str
) -> None:
    fit, sharpe = (question, "fit", "ig"), (question, "sharpe", "ig")
    # The longer window fits better when its error minus M1's is negative.
    fit_estimate = 0.01 * fit_sign * (1 if question == 5 else -1)
    table = secondary.secondary_table(
        _tests({fit: fit_estimate, sharpe: 0.2 * sharpe_sign}, {fit: fit_p, sharpe: sharpe_p}),
        CONFIG,
    )
    claim = secondary.CLAIMS[question]
    expected = {"helps": claim, "not shown": f"not shown that {claim}"}.get(sentence, sentence)
    found = _column(table, "sentence")
    assert found[fit] == found[sharpe] == expected
    # The other universe is judged by itself.
    assert found[(question, "sharpe", "hy")] == claim
    assert found[(1, "sharpe", "ig")] is None


@pytest.mark.parametrize(
    ("net", "p_value", "helps"),
    [(0.1, 0.001, True), (-0.1, 0.001, False), (0.1, 0.5, False), (0.0, 0.001, False)],
)
def test_classification_needs_its_sharpe_test_and_the_nets_sign(
    net: float, p_value: float, helps: bool
) -> None:
    key = (7, "sharpe", "hy")
    table = secondary.secondary_table(_tests({(7, "net_sign", "hy"): net}, {key: p_value}), CONFIG)
    claim = secondary.CLAIMS[7]
    assert _column(table, "sentence")[key] == (claim if helps else f"not shown that {claim}")
    assert _column(table, "significant")[(7, "net_sign", "hy")] is None


def test_significance_is_judged_after_holm() -> None:
    # 0.02 passes alone, but not as the largest of eight.
    p_values = {key: 0.02 for key in SHARPE_KEYS}
    table = secondary.secondary_table(_tests({}, p_values), CONFIG)
    assert not any(_column(table, "significant")[key] for key in SHARPE_KEYS)
    assert all(_column(table, "significant")[key] for key in FIT_KEYS)


@pytest.mark.parametrize("fault", ["missing", "double", "other"])
def test_a_family_is_corrected_whole_or_not_at_all(fault: str) -> None:
    tests = _tests({}, {})
    if fault == "missing":
        tests = tests.slice(1)
    elif fault == "double":
        tests = pl.concat([tests, tests.head(1)])
    else:
        tests = pl.concat([tests, tests.head(1).with_columns(question=pl.lit(2, dtype=pl.Int64))])
    with pytest.raises(ValueError, match="not complete"):
        secondary.secondary_table(tests, CONFIG)


@settings(max_examples=50, deadline=None)
@given(
    p_values=st.lists(st.floats(0, 1), min_size=12, max_size=12),
    order=st.permutations(range(14)),
)
def test_the_order_of_the_input_changes_nothing(p_values: list[float], order: list[int]) -> None:
    tests = _tests({}, dict(zip(SHARPE_KEYS + FIT_KEYS, p_values, strict=True)))
    assert_frame_equal(
        secondary.secondary_table(tests[order], CONFIG),
        secondary.secondary_table(tests, CONFIG),
    )


# --- The eight tables from the units of the long runs -----------------------------

# Every main() but this module's, which runs last and reads three of their files.
MAINS = (
    decompose_report,
    attrition,
    missing,
    risk_control,
    longonly,
    adapting,
    classification,
)
# A few trials a study, so that the tuning is written in seconds.
FEW = replace(CONFIG, models=replace(CONFIG.models, tuning_trials=3))
FIXED_DATE = Month(2008, 1).index
# Arm to how much of the spread's residual its signal keeps beside noise.
SIGNALS = {
    "l0": 0.2,
    "l1": 0.3,
    "m1": 1.0,
    "m2": 0.8,
    "m1-fixed": 0.5,
    "m1-long": 0.9,
    "m1-huber": 0.9,
    "m1-class": 0.9,
    "m2-squared": 0.7,
    "m2-class": 0.8,
    "m1-complete": 0.9,
    "l1-complete": 0.3,
    "m1-noaccounts": 0.6,
    "l1-noaccounts": 0.2,
}
# The squared error each arm of the fit tables has in every month, on top of M1's.
EXTRA_ERROR = {"m1": 0.0, "m1-fixed": 0.002, "m1-long": -0.001}
ISSUERS = [f"g{i:02d}" for i in range(12)]


class World(NamedTuple):
    bonds: pl.DataFrame
    signals: dict[str, pl.DataFrame]
    daily: Path
    listing: Path
    job: Path


def _write_units(root: Path, key: CheckpointKey, units: dict[str, dict[str, pl.DataFrame]]) -> None:
    for name, tables in units.items():
        write_unit(root / name, key, tables)


def _signals(bonds: pl.DataFrame) -> dict[str, pl.DataFrame]:
    months = run_signals.formation_months("development")
    rows = bonds.select("cusip", "month", "eligible", common.target(bonds)).filter(
        pl.col("eligible") & pl.col("month").is_in(months)
    )
    y = rows["y"].to_numpy()
    out = {}
    for number, (arm, weight) in enumerate(SIGNALS.items()):
        noise = np.random.default_rng(number).standard_normal(rows.height)
        out[arm] = rows.select("cusip", "month", signal=pl.Series(weight * y + 0.3 * noise))
    # The complete arms score only some rows, the same for both.
    kept = np.random.default_rng(99).random(rows.height) < 0.8
    for arm in ("m1-complete", "l1-complete"):
        out[arm] = out[arm].filter(pl.Series(kept))
    return out


def _signal_units(
    arm: str, table: pl.DataFrame, bonds: pl.DataFrame
) -> dict[str, dict[str, pl.DataFrame]]:
    rows = table.join(bonds.select("cusip", "month", "hy"), on=["cusip", "month"], validate="1:1")
    found = {}
    for unit in run_signals.signal_units(arm, "b", "development"):
        _, _, universe, text = unit.split("/")
        here = rows.filter(month=run_signals.month_index(text), hy=universe == "hy")
        found[unit] = {"signal": here.select("cusip", "month", "signal")}
    return found


def _study_units(arm: str, dates: list[int]) -> dict[str, dict[str, pl.DataFrame]]:
    """The trials of an arm's studies, with drawn settings and losses."""
    found = {}
    for universe in sorts.UNIVERSES:
        for date in dates:
            study = tune.Study(arm, "m1", universe, date)
            rng = np.random.default_rng([date, len(arm), ord(arm[-1]), universe == "hy"])
            for trial in range(FEW.models.tuning_trials):
                settings_ = {
                    name: int(rng.integers(low, high + 1))
                    if kind.endswith("int")
                    else float(rng.uniform(low, high))
                    for name, (low, high, kind) in SPACE.items()
                }
                rows = np.arange(1, len(ISSUERS) + 1)
                losses = rows * rng.gamma(2.0, size=len(ISSUERS))
                found[study.unit_name(trial)] = {
                    "trial": pl.DataFrame(
                        {"trial": trial, **settings_, "loss": losses.sum() / rows.sum()}
                    ),
                    "issuer_loss": pl.DataFrame(
                        {"issuer_group": ISSUERS, "loss_sum": losses, "rows": rows}
                    ),
                }
    return found


def _swap_units(dates: list[int]) -> dict[str, dict[str, pl.DataFrame]]:
    """Every date's settings at the others, and a new fit of every trial of its own."""
    found = {}
    rng = np.random.default_rng(7)
    rows = np.arange(1, len(ISSUERS) + 1)
    for universe in sorts.UNIVERSES:
        for date in dates:
            others = [run_signals.month_text(other) for other in dates if other != date]
            own = [f"own-{trial:03d}" for trial in range(FEW.models.tuning_trials)]
            for of in [*others, "fixed", *own]:
                found[f"swap/{universe}/{run_signals.month_text(date)}/{of}"] = {
                    "issuer_loss": pl.DataFrame(
                        {
                            "issuer_group": ISSUERS,
                            "loss_sum": rows * rng.gamma(2.0, size=len(ISSUERS)),
                            "rows": rows,
                        }
                    )
                }
    return found


def _fit(arm: str, extra: float | None) -> pl.DataFrame:
    months = run_signals.formation_months("development")
    base = np.random.default_rng(3).uniform(0.05, 0.1, len(months))
    wiggle = np.random.default_rng(len(arm)).normal(0, 2e-4, len(months))
    mse = None if extra is None else base + extra + (wiggle if extra else 0.0)
    return pl.concat(
        pl.DataFrame(
            {"arm": arm, "protocol": "b", "universe": universe, "month": months, "rows": 100}
        ).with_columns(r2=pl.lit(None, pl.Float64), mse=pl.lit(None, pl.Float64))
        if mse is None
        else pl.DataFrame(
            {"arm": arm, "protocol": "b", "universe": universe, "month": months, "rows": 100}
        ).with_columns(r2=pl.lit(0.5), mse=pl.Series(mse))
        for universe in sorts.UNIVERSES
    )


def _comparison(bonds: pl.DataFrame, signals: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """The rows of the main result's table that the mains read, and one they leave alone."""
    book = sorts.prepare(bonds)
    m1, l1 = (sorts.backtest(book, signals[arm]) for arm in ("m1", "l1"))
    rows = []
    for universe in sorts.UNIVERSES:
        gap = sharpe_difference(m1.returns(universe), l1.returns(universe), CONFIG)
        for against, difference in (("l1", gap.difference), ("val_ipr_dts", 0.25)):
            rows.append(
                {
                    "universe": universe,
                    "arm": "m1",
                    "against": against,
                    "setting": "main",
                    "bonds": "all",
                    "keys_sha256": "0123",
                    "difference": difference,
                    "verdict": "pending holdout" if against == "l1" else None,
                }
            )
    return pl.DataFrame(rows)


def _build(root: Path, patch: pytest.MonkeyPatch) -> World:
    """The artificial raw files, the units of every stage and the committed files."""
    made = generate(
        SyntheticSettings(n_issuers=450, hy_share=0.4, n_months=159, first_month=Month(2006, 1)),
        seed=5,
    )
    made.panel.write_parquet(root / "panel.parquet")
    made.daily.with_columns(accall=pl.lit(0.0)).write_parquet(root / "daily.parquet")
    bonds = panel.build_panel(root / "panel.parquet")
    signals = _signals(bonds)

    job = root / "out" / "t23d" / "c0ffee000000"
    listing = root / "committed"
    listing.mkdir()
    job.mkdir(parents=True)
    key = CheckpointKey("c0ffee000000", "settings", "inputs", "folds")
    dates = sorted({study.month for study in run_signals.studies("m1", "development")})
    repeats = [month.index for month in CONFIG.models.repeat_dates]
    stages = {
        "signals.json": {
            "inputs": {
                "inputs": {
                    "keys": bonds.select(tune.KEY_COLUMNS),
                    "target": bonds.select(common.target(bonds), "cs"),
                    "tree": pl.DataFrame({"unused": [0.0]}),
                    "linear": pl.DataFrame({"unused": [0.0]}),
                }
            },
            "signals": {
                name: tables
                for arm in ("l0", "l1", "m1", "m2")
                for name, tables in _signal_units(arm, signals[arm], bonds).items()
            },
            "tune-m1": _study_units("m1", dates),
        },
        "variants.json": {
            "variant-signals": {
                name: tables
                for arm in SIGNALS
                if arm not in ("l0", "l1", "m1", "m2")
                for name, tables in _signal_units(arm, signals[arm], bonds).items()
            },
            "tune-variants": {
                **_study_units("m1-fixed", [FIXED_DATE]),
                **_study_units("m1-repeat-1", repeats),
                **_study_units("m1-repeat-2", repeats),
            },
            "swap": _swap_units(dates),
        },
    }
    for file, named in stages.items():
        for stage, units in named.items():
            _write_units(job / "run" / stage, key, units)
        main_file = file == "signals.json"
        content = {
            "period": "development",
            "stages": {
                stage: {"root": f"t23d/c0ffee000000/run/{stage}", "key": asdict(key)}
                for stage in named
            },
            "signals": {
                f"{arm}/{'month' if arm == 'l0' else 'b'}": "signals"
                if main_file
                else "variant-signals"
                for arm in SIGNALS
                if (arm in ("l0", "l1", "m1", "m2")) == main_file
            },
            "trials": {"m1": "tune-m1"}
            if main_file
            else {
                **dict.fromkeys(("m1-fixed", "m1-repeat-1", "m1-repeat-2"), "tune-variants"),
                "swap": "swap",
            },
        }
        (listing / file).write_text(json.dumps(content))
    _fit("m1", 0.0).write_csv(listing / "fit.csv")
    pl.concat([_fit("m1-fixed", 0.002), _fit("m1-long", -0.001), _fit("m1-class", None)]).write_csv(
        listing / "fit_variants.csv"
    )
    _comparison(bonds, signals).write_csv(listing / "comparison.csv")

    for module in MAINS:
        patch.setattr(module, "load_panel", lambda: bonds)
    patch.setattr(daily, "_daily_file", lambda path: path or root / "daily.parquet")
    patch.setattr(adapting, "load_config", lambda: FEW)
    return World(bonds, signals, root / "daily.parquet", listing, job)


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> Iterator[World]:
    root = tmp_path_factory.mktemp("tables")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(calendar, "HOLDOUT_RECORD", root / "HOLDOUT_OPENED.json")
        built = _build(root, patch)
        for module in MAINS:
            assert module.main([], listing_dir=built.listing, job_dir=built.job) == 0, module
        assert secondary.main([], job_dir=built.job) == 0
        yield built


def _read(world: World, name: str) -> pl.DataFrame:
    return pl.read_csv(world.job / "results" / "dev" / f"{name}.csv", infer_schema_length=None)


def test_every_table_of_the_task_is_written(world: World) -> None:
    written = {path.stem for path in (world.job / "results" / "dev").iterdir()}
    assert written == {
        "comparison",
        "decomposition",
        "decomposition_third",
        "decomposition_limits",
        "attrition",
        "missing",
        "risk_control",
        "longonly",
        "adapting",
        "chosen_settings",
        "classification",
        "secondary_tests",
    }
    assert _read(world, "decomposition")["arm"].unique().sort().to_list() == [
        "l0",
        "l1",
        "m1",
        "m2",
    ]
    risk = _read(world, "risk_control")
    assert set(risk["table"]) == {"volatility_forecasts", "dts_elasticity", "exposures"}
    assert set(risk.filter(table="exposures")["arm"]) == {"l1", "m1"}
    held = _read(world, "longonly")
    assert set(held["arm"]) == {"l0", "l1", "m1", "m2", "no-signal"}
    assert set(held["months"]) == {132}


def test_the_missing_account_and_attrition_tables_are_those_of_their_functions(
    world: World,
) -> None:
    signals = {arm: world.signals[arm] for pair in missing.ARMS.values() for arm in pair}
    assert_frame_equal(
        _read(world, "missing"),
        missing.compare_missing(world.bonds, signals),
        check_dtypes=False,
    )
    table = _read(world, "attrition")
    expected = attrition.compare_attrition(
        world.bonds, {arm: world.signals[arm] for arm in attrition.ARMS}
    )
    found = table.filter(table="comparison").select(expected.columns)
    assert_frame_equal(found, expected, check_dtypes=False)
    counts = attrition.attrition_counts(
        world.bonds, attrition.vanished_returns(world.bonds), CONFIG.periods.development
    )
    assert_frame_equal(
        table.filter(table="counts").select(counts.columns), counts, check_dtypes=False
    )


def test_both_mains_put_their_note_beside_the_verdict_and_change_nothing_else(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    def changed(table: pl.DataFrame, universe: str) -> str | None:
        return "filling in changes the sign" if universe == "hy" else None

    report = decompose_report.decomposition_report

    def noted(*args: object) -> decompose_report.Decomposition:
        return replace(report(*args), notes={"ig": "Condition 3 changes."})  # type: ignore[arg-type]

    monkeypatch.setattr(calendar, "HOLDOUT_RECORD", world.job / "HOLDOUT_OPENED.json")
    monkeypatch.setattr(attrition, "load_panel", lambda: world.bonds)
    monkeypatch.setattr(decompose_report, "load_panel", lambda: world.bonds)
    monkeypatch.setattr(daily, "_daily_file", lambda path: path or world.daily)
    monkeypatch.setattr(attrition, "attrition_note", changed)
    monkeypatch.setattr(decompose_report, "decomposition_report", noted)
    job = world.job.parent / "noted"
    for module in (attrition, decompose_report):
        assert module.main([], listing_dir=world.listing, job_dir=job) == 0

    before = pl.read_csv(world.listing / "comparison.csv", infer_schema=False)
    after = pl.read_csv(job / "results" / "dev" / "comparison.csv", infer_schema=False)
    assert_frame_equal(after.select(before.columns), before)
    assert after.columns == [*before.columns, "note_vanished_bonds", "note_large_move"]
    # Rows: ig against l1 and against the publisher, then the same for hy.
    assert after["note_vanished_bonds"].to_list() == [
        None,
        None,
        "pending holdout; filling in changes the sign.",
        None,
    ]
    assert after["note_large_move"].to_list() == ["Condition 3 changes.", None, None, None]


@pytest.mark.parametrize("module", [decompose_report, attrition])
def test_another_primary_number_stops_the_main(
    world: World, tmp_path: Path, module: object
) -> None:
    listing = tmp_path / "committed"
    listing.mkdir()
    for path in world.listing.iterdir():
        (listing / path.name).write_bytes(path.read_bytes())
    table = pl.read_csv(listing / "comparison.csv")
    table.with_columns(difference=pl.col("difference") + 2e-9).write_csv(listing / "comparison.csv")
    job = world.job.parent / f"other-{module.__name__.split('.')[-1]}"  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="primary number"):
        module.main([], listing_dir=listing, job_dir=job)  # type: ignore[attr-defined]
    assert not list(job.rglob("*.csv"))


def test_adapting_reads_the_studies_the_repeats_and_the_swaps(world: World) -> None:
    table = _read(world, "adapting")
    assert set(table["measure"]) == {
        "fit_gap",
        "sharpe_gap",
        "own_date_advantage",
        "regime_word_allowed",
        "mean_loss",
        "noise_share",
        "edge_share",
    }
    fit = table.filter(measure="fit_gap", of="m1-fixed", period="all", universe="ig")
    assert fit["value"].item() == pytest.approx(0.002, abs=1e-4)
    assert set(table.filter(measure="own_date_advantage")["n"]) == {24}

    chosen = _read(world, "chosen_settings")
    counts = dict(chosen.filter(universe="ig").group_by("run").len().iter_rows())
    assert counts == {"retuned": 24, "repeat-1": 6, "repeat-2": 6, "fixed": 1}
    at = chosen.filter(universe="hy", run="retuned", date="2008-07")
    study = tune.Study("m1", "m1", "hy", Month(2008, 7).index)
    key = CheckpointKey("c0ffee000000", "settings", "inputs", "folds")
    trials = tune.load_trials(study, key, world.job / "run" / "tune-m1", FEW)
    assert at["loss"].item() == pytest.approx(trials["loss"].min(), abs=1e-10)
    spread = world.bonds.filter(eligible=True, hy=True, month=study.month)["cs"].median()
    assert at["median_cs"].item() == pytest.approx(spread, abs=1e-10)


def test_the_secondary_tests_start_from_the_other_tables(world: World) -> None:
    tests = _read(world, "secondary_tests")
    assert tests.height == 14
    held, adapted = _read(world, "longonly"), _read(world, "adapting")
    classes = _read(world, "classification")
    assert set(classes.filter(table="arms")["arm"]) == set(classification.ARMS)
    for universe in sorts.UNIVERSES:

        def estimate(question: int, test: str, universe: str = universe) -> float:
            return tests.filter(question=question, test=test, universe=universe)["estimate"].item()

        assert estimate(1, "sharpe") == held.filter(arm="m1", universe=universe)["ir_gap"].item()
        own = adapted.filter(universe=universe, period="all")
        for question, variant in adapting.FIT_VARIANTS.items():
            pair = " minus ".join(adapting.SHARPE_PAIRS[question])
            assert (
                estimate(question, "fit")
                == own.filter(measure="fit_gap", of=variant)["value"].item()
            )
            assert (
                estimate(question, "sharpe")
                == own.filter(measure="sharpe_gap", of=pair)["value"].item()
            )
        gaps = classes.filter(table="gaps", universe=universe)
        assert (
            estimate(7, "sharpe") == gaps.filter(arm="m1-class", against="m1")["difference"].item()
        )
        assert (
            estimate(7, "net_sign")
            == gaps.filter(arm="m2-class", against="m2-squared")["difference"].item()
        )


def test_the_sentence_of_question_7_comes_before_the_reading(world: World) -> None:
    tests, classes = _read(world, "secondary_tests"), _read(world, "classification")
    for universe in sorts.UNIVERSES:
        found = tests.filter(question=7, test="sharpe", universe=universe)["sentence"].item()
        reading = classes.filter(table="readings", universe=universe)["reading"].item()
        assert reading.startswith(f"{found.capitalize()}. ")
    # Running it again changes nothing.
    before = [(world.job / "results" / "dev" / f"{n}.csv").read_bytes() for n in _LAST]
    assert secondary.main([], job_dir=world.job) == 0
    assert before == [(world.job / "results" / "dev" / f"{n}.csv").read_bytes() for n in _LAST]


_LAST = ("secondary_tests", "classification")


@pytest.mark.parametrize("claimed", [True, False])
def test_without_the_claim_the_first_line_of_the_reading_table_is_shown(claimed: bool) -> None:
    gaps = pl.DataFrame(
        [("ig", arm, against, 0.1, 0.3) for arm, against in classification.GAPS],
        schema=["universe", "arm", "against", "ci_low", "ci_high"],
        orient="row",
    )
    classes = pl.DataFrame(
        {"table": ["readings"], "universe": ["ig"], "line": ["classes"], "reading": ["as found"]}
    )
    sentence = secondary.CLAIMS[7] if claimed else f"not shown that {secondary.CLAIMS[7]}"
    tests = pl.DataFrame(
        {"question": [7], "test": ["sharpe"], "universe": ["ig"], "sentence": [sentence]}
    )
    found = secondary._sentence_first(classes, gaps, tests)
    text = (
        "Classification helps. Something about training on classes helps."
        if claimed
        else "Not shown that classification helps. No evidence that classes help. A gain of up to "
        "0.30 in yearly Sharpe ratio cannot be ruled out. M1-huber and M1-rank beat M1."
    )
    assert found["reading"].to_list() == [text]
    assert found["line"].to_list() == ["classes"]


@pytest.mark.parametrize("module", [*MAINS, secondary])
def test_C20_every_main_refuses_the_holdout_while_it_is_locked(
    module: object, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setattr(calendar, "HOLDOUT_RECORD", tmp_path / "HOLDOUT_OPENED.json")
    with pytest.raises(SystemExit):
        module.main(["--period", "holdout"], job_dir=tmp_path)  # type: ignore[attr-defined]
    assert "the holdout is locked" in capsys.readouterr().err
    assert not list(tmp_path.rglob("*.csv"))
