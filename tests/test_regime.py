"""The regime tests stay silent in a world that stands still and speak when it
changes.

A *time line* is a made-up panel that looks the same at every date: each half-year is
the last six months of a panel of its own, with its own bonds and issuers. One long
artificial panel would not do: its bonds mature and its noise grows, so that
retuning could help for good reasons.

On each time line the study's own workers tune M1 at the 24 development dates and
M1-fixed once, swap the settings between the dates and fit the months. Losses only.

The full cases take about a day and run only when asked for::

    CVML_REGIME=1 CVML_THREADS=4 nice pytest tests/test_regime.py -x --show-capture=no

Each finished time line is saved in ``$CVML_REGIME_DIR``, and a run started again
goes on after it.
"""

import hashlib
import json
import os
import time
from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import polars as pl
import pytest
from scipy import stats
from test_run_signals import SMALL_TREES

from cvml import checkpoint, config, run_signals, run_variants, supervise, synthetic
from cvml.config import Config, Month, Period, load_config
from cvml.data import calendar, equity, panel
from cvml.evaluate import adapting
from cvml.evaluate import stats as study_stats
from cvml.features import build, registry
from cvml.models import common, protocol, tune, xgb

STUDY = load_config()
UNIVERSES = ("ig", "hy")

# The size of the two cases, fixed before any result.
FULL = replace(
    STUDY,
    models=replace(STUDY.models, tuning_trials=20, shared_trials=5),
    # One fold assignment for the monthly fits. Tuning and swap use the first alone.
    protocol=replace(STUDY.protocol, fold_assignments=1),
)
ISSUERS = 200
HY_SHARE = 0.35
C88_SEEDS = range(1, 51)
C89_SEEDS = range(101, 111)
# The most time lines of the still world that may say "adapting helps", and the most whose
# own-date interval may leave out 0.
C88_LIMIT = 5
# Every date of the development run; the relation of the changing world changes at the 13th.
DATES = sorted({s.month for s in run_signals.studies("m1", "development", STUDY)})
CHANGE = DATES[12]
# The first half-year fills the training window of the first month that M1-fixed is
# scored on; the last one holds the last formation month.
FIRST_HALF = Month(2004, 7).index
HALVES = 29
# Each half-year is cut from a panel of this many months.
PIECE_MONTHS = 18

# The same path in seconds, for every test run.
SMALL = replace(
    FULL,
    models=replace(FULL.models, tuning_trials=2, shared_trials=1, score_lags=(1,)),
    protocol=replace(FULL.protocol, folds=2),
)
SMALL_ISSUERS = 20

_COMMIT = "0" * 40
_asked = pytest.mark.skipif(os.environ.get("CVML_REGIME") != "1", reason="set CVML_REGIME=1")


def _half(seed: int, half: int, kind: str, issuers: int, folder: Path) -> list[pl.DataFrame]:
    """One half-year: the panel columns of the keys and ``cs``, and both input tables."""
    settings = synthetic.SyntheticSettings(
        n_issuers=issuers,
        hy_share=HY_SHARE,
        n_months=PIECE_MONTHS,
        fair_value=kind,  # type: ignore[arg-type]
    )
    made = synthetic.generate(settings, seed=seed * 100 + half)
    made.panel.write_parquet(folder / "panel.parquet")
    made.stock.write_parquet(folder / "stock.parquet")
    bonds = panel.build_panel(folder / "panel.parquet", STUDY)
    stock = equity.load_stock(folder / "stock.parquet", STUDY)
    features = build.build_features(bonds, stock, STUDY)

    last = bonds["month"] >= settings.first_month.index + PIECE_MONTHS - 6
    bonds, features = bonds.filter(last), features.filter(last)
    # Every panel is drawn over the same calendar months, then moved to its place.
    shift = FIRST_HALF + 6 * half - (settings.first_month.index + PIECE_MONTHS - 6)
    own = pl.lit(f"{half:02d}-")
    bonds = bonds.select(*tune.KEY_COLUMNS, "cs").with_columns(
        cusip=own + pl.col("cusip").cast(pl.String),
        issuer_cusip=own + pl.col("issuer_cusip").cast(pl.String),
        permno=pl.col("permno") + half * 1_000_000,
        month=pl.col("month") + shift,
        date=pl.col("date").dt.offset_by(f"{shift}mo").dt.month_end(),
    )
    return [bonds, build.tree_inputs(features), build.linear_inputs(features)]


def _time_line(seed: int, changes: bool, issuers: int, folder: Path) -> dict[str, pl.DataFrame]:
    """The tables of a time line, as the study's stage ``inputs`` holds them."""
    pieces = [
        _half(
            seed,
            half,
            "interactions" if changes and FIRST_HALF + 6 * half >= CHANGE else "linear",
            issuers,
            folder,
        )
        for half in range(HALVES)
    ]
    bonds, tree, linear = (pl.concat(tables) for tables in zip(*pieces, strict=True))
    return {
        "keys": bonds.select(tune.KEY_COLUMNS),
        "target": bonds.select(common.target(bonds), "cs"),
        "tree": tree,
        "linear": linear,
    }


def _bonds_a_month(keys: pl.DataFrame) -> dict[str, list[float]]:
    """Eligible bonds a month of each universe: mean, and lowest and highest half-year."""
    found = {}
    for universe in UNIVERSES:
        rows = keys.filter(pl.Series(common.in_play(keys, universe)))
        halves = rows.group_by((pl.col("month") - FIRST_HALF) // 6).len()["len"] / 6
        assert halves.len() == HALVES
        found[universe] = [round(halves.mean()), round(halves.min()), round(halves.max())]
    return found


def _decide(seed: int, changes: bool, chosen: Config, issuers: int) -> dict[str, Any]:
    """Build one time line and run the study's workers and summaries on it."""
    started = time.monotonic()
    with TemporaryDirectory() as folder, pytest.MonkeyPatch.context() as patch:
        root = Path(folder)
        patch.setattr(run_signals, "load_config", lambda: chosen)
        patch.setattr(run_variants, "load_config", lambda: chosen)
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "POLARS_MAX_THREADS"):
            patch.setenv(name, "1")

        tables = _time_line(seed, changes, issuers, root)
        digest = common.folds_digest(tables["keys"], chosen)
        key = checkpoint.Key(_COMMIT, calendar.settings_hash(), f"{seed}|{changes}", digest)
        checkpoint.write_unit(root / "inputs" / "inputs", key, tables)
        stored = {"inputs": [str(root / "inputs"), asdict(key)], "period": "development"}

        def task(stage: str, names: Sequence[str]) -> supervise.Task:
            units = tuple(supervise.Unit(name, key) for name in names)
            return supervise.Task(root / stage, root / stage, units)

        def at(stage: str) -> list[Any]:
            return [str(root / stage), asdict(key)]

        trial_units = run_signals.tuning_units("m1", "development", chosen)
        run_signals._tune_worker({**stored, "model": "m1"}, task("m1", trial_units))
        fixed = [
            study.unit_name(trial)
            for study in run_variants.studies("m1-fixed", "development", chosen)
            for trial in range(chosen.models.tuning_trials)
        ]
        run_variants._tune_worker({**stored, "device": "cpu"}, task("fixed", fixed))

        _, issuer_losses = adapting.study_tables((root / "m1", key), "m1", DATES, 0, chosen)
        swaps = [
            *run_variants.swap_units("development", chosen),
            *adapting.own_fits(issuer_losses, chosen),
        ]
        run_variants._swap_worker(
            {**stored, "m1": at("m1"), "fixed": at("fixed")}, task("swap", swaps)
        )

        months = {
            arm: run_signals.signal_units(arm, "b", "development", chosen)
            for arm in ("m1", "m1-fixed")
        }
        run_signals._fits_worker(
            {**stored, "model": "m1", "tuned": at("m1"), "device": "cpu"},
            task("signals", months["m1"]),
        )
        run_variants._fits_worker(
            {**stored, "tuned": {"m1-fixed": at("fixed")}, "device": "cpu"},
            task("signals", months["m1-fixed"]),
        )

        inputs = run_signals.Inputs(**tables)
        fit = pl.concat(
            run_signals.fit_table(
                pl.concat(
                    checkpoint.load_unit(root / "signals" / unit, key)["signal"] for unit in units
                ),
                inputs,
                arm,
                "b",
            )
            for arm, units in months.items()
        )
        by_date = adapting.advantage_by_date(
            issuer_losses,
            adapting._swap_table((root / "swap", key), DATES),
            adapting._own_table((root / "swap", key), issuer_losses, chosen),
            chosen,
        )

    development = chosen.periods.development
    # The return month of the first formation month at or after the change.
    year, month = divmod(CHANGE, 12)
    after = Period(Month(year, month + 1), development.last)
    summaries = {
        "fit": adapting.fit_gap(fit, "m1-fixed", development, chosen),
        "after": adapting.fit_gap(fit.filter(pl.col("month") >= CHANGE), "m1-fixed", after, chosen),
        "own": adapting.advantage_summary(by_date, chosen),
    }
    found = {}
    for universe in UNIVERSES:
        whole = {
            name: table.filter(universe=universe, period="all").row(0, named=True)
            for name, table in summaries.items()
        }
        found[universe] = {
            "fit_gap": whole["fit"]["value"],
            "p_value": whole["fit"]["p_value"],
            "fit_gap_after": whole["after"]["value"],
            "advantage": whole["own"]["value"],
            "ci_low": whole["own"]["ci_low"],
            "ci_high": whole["own"]["ci_high"],
        }
    return {
        "seed": seed,
        "changes": changes,
        "bonds_a_month": _bonds_a_month(tables["keys"]),
        "seconds": round(time.monotonic() - started),
        "universes": found,
    }


def _code_digest() -> str:
    """Of this file, the settings and the code that decides: saved results are theirs."""
    modules = (
        adapting, build, calendar, checkpoint, common, config, equity, panel, protocol, registry,
        run_signals, run_variants, study_stats, supervise, synthetic, tune, xgb,
    )  # fmt: skip
    digest = hashlib.sha256()
    for path in [Path(__file__), config.DEFAULT_PATH, *(Path(m.__file__) for m in modules)]:
        digest.update(path.read_bytes())
    return digest.hexdigest()[:12]


def _saved(seed: int, changes: bool, capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    """The full-size result of a time line, computed only if it is not on disk."""
    base = os.environ.get("CVML_REGIME_DIR") or panel.default_derived_dir() / "regime"
    path = Path(base) / _code_digest() / f"{'c89' if changes else 'c88'}-{seed:03d}.json"
    if path.exists():
        result: dict[str, Any] = json.loads(path.read_text())
    else:
        result = _decide(seed, changes, FULL, ISSUERS)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".partial")
        partial.write_text(json.dumps(result, indent=1) + "\n")
        partial.replace(path)
    with capsys.disabled():
        print(f"\n{path.stem}: {json.dumps(result)}", flush=True)
    return result


def _t_value(values: np.ndarray) -> float:
    """Of a mean of 0, over the time lines."""
    return float(stats.ttest_1samp(values, 0.0).statistic)


def _c88(seeds: Sequence[int], capsys: pytest.CaptureFixture[str]) -> dict[str, float]:
    """The t-value of the mean own-date advantage of each universe.

    Stops at the first time line that breaks a limit.
    """
    helps = dict.fromkeys(UNIVERSES, 0)
    without_zero = dict.fromkeys(UNIVERSES, 0)
    results = []
    for number, seed in enumerate(seeds, start=1):
        results.append(_saved(seed, False, capsys))
        for universe, found in results[-1]["universes"].items():
            helps[universe] += (
                found["fit_gap"] > 0 and found["p_value"] < FULL.decision.significance
            )
            without_zero[universe] += not found["ci_low"] <= 0 <= found["ci_high"]
        counts = (
            f"after {number} of {len(seeds)} time lines: 'adapting helps' {helps}, "
            f"own-date interval without 0 {without_zero}"
        )
        with capsys.disabled():
            print(counts, flush=True)
        assert max(*helps.values(), *without_zero.values()) <= C88_LIMIT, counts

    t_values = {}
    for universe in UNIVERSES:
        values = np.array([result["universes"][universe]["advantage"] for result in results])
        t_values[universe] = _t_value(values)
        with capsys.disabled():
            print(
                f"C88 {universe} own-date advantage over {len(seeds)} time lines: "
                f"mean {values.mean():.3g}, t {t_values[universe]:.2f}",
                flush=True,
            )
    return t_values


@_asked
def test_C88_first_ten_time_lines(capsys: pytest.CaptureFixture[str]) -> None:
    t_values = _c88(C88_SEEDS[:10], capsys)
    # Both halves of the issuers share the training data, so the winner on half A
    # could be better on half B by luck of that sample alone. In a world that
    # stands still the advantage is then above 0: stop and report it.
    assert max(t_values.values()) < 2, f"half B follows half A in a still world: {t_values}"


@_asked
def test_C89_a_change_is_found(capsys: pytest.CaptureFixture[str]) -> None:
    results = [_saved(seed, True, capsys) for seed in C89_SEEDS]
    failed = []
    for universe in UNIVERSES:
        for measure in ("fit_gap_after", "advantage"):
            values = np.array([result["universes"][universe][measure] for result in results])
            t_value = _t_value(values)
            line = f"C89 {universe} {measure}: mean {values.mean():.3g}, t {t_value:.2f}"
            with capsys.disabled():
                print(line, flush=True)
            if not (values.mean() > 0 and t_value >= 2):
                failed.append(line)
    assert not failed, failed


@_asked
def test_C88_no_false_regime(capsys: pytest.CaptureFixture[str]) -> None:
    _c88(C88_SEEDS, capsys)


# --- the small version ---------------------------------------------------------------


@pytest.fixture
def small_trees(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(xgb, "SPACE", SMALL_TREES)
    monkeypatch.setenv("CVML_THREADS", "1")


def _assert_complete(result: dict[str, Any]) -> None:
    for universe, found in result["universes"].items():
        assert all(np.isfinite(value) for value in found.values()), (universe, found)
        assert found["ci_low"] <= found["advantage"] <= found["ci_high"]


def test_C88_small_time_line_runs_through(small_trees: None) -> None:
    _assert_complete(_decide(C88_SEEDS[0], False, SMALL, SMALL_ISSUERS))


def test_C89_small_time_line_runs_through(small_trees: None) -> None:
    _assert_complete(_decide(C89_SEEDS[0], True, SMALL, SMALL_ISSUERS))


def test_C89_only_the_spread_changes_and_only_from_the_13th_date(tmp_path: Path) -> None:
    still = _time_line(C89_SEEDS[0], False, ISSUERS, tmp_path)
    changed = _time_line(C89_SEEDS[0], True, ISSUERS, tmp_path)

    assert still["keys"].equals(changed["keys"])
    before = still["keys"]["month"] < CHANGE
    assert still["target"].filter(before).equals(changed["target"].filter(before))
    assert not still["target"].filter(~before).equals(changed["target"].filter(~before))
    # Every half-year is drawn the same way: about as many bonds as any other.
    bonds = _bonds_a_month(still["keys"])
    print(f"bonds a month (mean, lowest and highest half-year): {bonds}")
    for mean, lowest, highest in bonds.values():
        assert 0.75 * mean <= lowest <= highest <= 1.25 * mean


def test_C111_the_counts_of_the_made_up_worlds() -> None:
    """The counts of ``checks.csv``, taken again from the results of all the time lines."""
    results = Path(__file__).resolve().parents[1] / "results"
    rows = pl.read_csv(results / "regime_check.csv")
    assert sorted(rows.select("world", "seed", "universe").rows()) == sorted(
        (world, seed, universe)
        for world, seeds in (("still", C88_SEEDS), ("changing", C89_SEEDS))
        for seed in seeds
        for universe in UNIVERSES
    )

    counted = {}
    for universe in UNIVERSES:
        still = rows.filter(world="still", universe=universe)
        changing = rows.filter(world="changing", universe=universe)
        significant = still["p_value"] < FULL.decision.significance
        counted |= {
            f"regime_still_fit_helps_{universe}": ((still["fit_gap"] > 0) & significant).sum(),
            f"regime_still_fit_worse_{universe}": ((still["fit_gap"] < 0) & significant).sum(),
            f"regime_still_own_date_above_{universe}": (still["ci_low"] > 0).sum(),
            f"regime_changed_own_date_above_{universe}": (changing["ci_low"] > 0).sum(),
        }
    written = pl.read_csv(results / "checks.csv").filter(pl.col("name").str.starts_with("regime_"))
    assert dict(written.select("name", "value").iter_rows()) == counted
