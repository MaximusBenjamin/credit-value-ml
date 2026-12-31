"""The variant run on the artificial panel: resuming, and what each arm is fitted on.

A development run (L1 and M1, three trials of small models) is made first, as the
variants read its inputs, trials and thresholds. The net arms run only where
PyTorch is installed, and on the processor.

Run as a script, this file is a worker of the variant run: one that dies or fails
after some units (or halfway through writing one), or only the worker.
"""

import dataclasses
import importlib.util
import json
import multiprocessing
import os
import signal
import sys
import tempfile
import time
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import polars as pl
import pytest
import test_run_signals as development
from hypothesis import given, settings
from hypothesis import strategies as st
from polars.testing import assert_frame_equal

from cvml import checkpoint, run_signals, run_variants
from cvml.config import Month, load_config
from cvml.data import calendar, equity, manifest, panel
from cvml.evaluate import adapting
from cvml.features import build
from cvml.features.registry import REGISTRY
from cvml.models import common, linear, mlp, ordinal, tune, xgb
from cvml.models.protocol import issuer_groups, protocol_b
from cvml.supervise import Unit
from cvml.synthetic import SyntheticSettings, generate

CONFIG = load_config()
SHORT = development.SHORT
SMALL_TREES, SMALL_NET = development.SMALL_TREES, development.SMALL_NET
COMMIT = development.COMMIT
# Enough issuers that every month scored by a study has high-yield bonds.
WORLD = SyntheticSettings(n_issuers=100, n_months=200, first_month=Month(2002, 8))
# Two of the repeat dates, and a month that is no retuning month.
MONTHS = [Month(2008, 1).index, Month(2009, 1).index, Month(2009, 2).index]
DATES = [Month(2008, 1).index, Month(2009, 1).index]
UNIVERSES = ("ig", "hy")
TORCH = importlib.util.find_spec("torch") is not None
ARMS = [name for name, arm in run_variants.ARMS.items() if TORCH or arm.model != "m2"]
SIGNALLED = [name for name in ARMS if run_variants.ARMS[name].signals]
TUNED = [name for name in ARMS if run_variants.ARMS[name].tuned]
# Enough for every kind of stage on the processor: tuning, swap and signals.
FEW = ["m1-fixed", "m1-class", "l1-noaccounts"]
P = ["p1", "p2", "p3", "p4"]

# A worker of these tests, or a process of its pool.
if __name__ in ("__main__", "__mp_main__"):
    run_variants.load_config = lambda: SHORT
    xgb.SPACE, mlp.SPACE = SMALL_TREES, SMALL_NET


class Files(NamedTuple):
    panel: Path
    stock: Path
    derived: Path


class Done(NamedTuple):
    """A finished run: its job folder and the folder of its listing."""

    job: Path
    results: Path

    def listing(self, name: str = "variants") -> dict[str, Any]:
        return json.loads((self.results / f"{name}.json").read_text())

    def stage(self, name: str) -> tuple[Path, checkpoint.Key]:
        entry = self.listing()["stages"][name]
        root = self.job.resolve().parents[1] / entry["root"]
        return root, checkpoint.Key(**entry["key"])

    def signals(self, arm: str) -> pl.DataFrame:
        root, key = self.stage(self.listing()["signals"][f"{arm}/b"])
        units = run_signals.signal_units(arm, "b", "development", months=MONTHS)
        return pl.concat(checkpoint.load_unit(root / u, key)["signal"] for u in units)


_FOLDER = tempfile.TemporaryDirectory()


@cache
def _files() -> Files:
    folder = Path(_FOLDER.name)
    made = generate(WORLD, seed=5)
    made.panel.write_parquet(folder / "panel.parquet")
    made.stock.write_parquet(folder / "stock.parquet")
    return Files(folder / "panel.parquet", folder / "stock.parquet", folder / "derived")


@pytest.fixture(scope="module", autouse=True)
def fixed_threads() -> Iterator[None]:
    """The same threads for every run here: with more than one, the last bits of L1
    move, and a pool runs it with one.
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("OMP_NUM_THREADS", "1")
        patch.setenv("OPENBLAS_NUM_THREADS", "1")
        patch.setenv("POLARS_MAX_THREADS", "4")
        yield


@cache
def _bonds() -> pl.DataFrame:
    return panel.build_panel(_files().panel)


@cache
def _features() -> pl.DataFrame:
    return build.build_features(_bonds(), equity.load_stock(_files().stock))


def _worker(how: str, marker: Path) -> tuple[str, ...]:
    return (sys.executable, __file__, how, str(marker))


@pytest.fixture(scope="module")
def dev(tmp_path_factory: pytest.TempPathFactory) -> Done:
    """The development run of L1 and M1 that the variants are made on."""
    job = tmp_path_factory.mktemp("variants") / "out" / "t18c" / COMMIT
    job.mkdir(parents=True)
    files = _files()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(run_signals, "load_config", lambda: SHORT)
        patch.setenv("CVML_THREADS", "1")
        code = run_signals.run(
            "development",
            job_dir=job,
            commit=COMMIT,
            months=MONTHS,
            models=("l1", "m1"),
            panel_file=files.panel,
            stock_file=files.stock,
            derived=files.derived,
            worker=(sys.executable, development.__file__, "none", "0", str(job / "marker")),
        )
    assert code == 0
    return Done(job, job / "results" / "dev")


def _job(dev: Done) -> Path:
    """A new job folder beside the development run's, under the same ``out``."""
    out = dev.job.parents[1]
    job = Path(tempfile.mkdtemp(dir=out, prefix="t18d-")) / COMMIT
    job.mkdir()
    return job


def _run(
    dev: Done,
    job: Path,
    arms: Sequence[str] = FEW,
    how: str = "none",
    threads: int = 1,
    **options: Any,
) -> int:
    files = _files()
    given_options: dict[str, Any] = {
        "job_dir": job,
        "commit": COMMIT,
        "months": MONTHS,
        "arms": arms,
        "listing_dir": dev.results,
        "panel_file": files.panel,
        "stock_file": files.stock,
        "gpu_device": "cpu",
        "worker": _worker(how, job / "marker"),
    }
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(run_variants, "load_config", lambda: SHORT)
        patch.setattr(xgb, "SPACE", SMALL_TREES)
        patch.setattr(mlp, "SPACE", SMALL_NET)
        patch.setenv("CVML_THREADS", str(threads))
        return run_variants.run("development", **{**given_options, **options})


@pytest.fixture(scope="module")
def complete(dev: Done) -> Done:
    """Every arm on three formation months."""
    job = _job(dev)
    assert _run(dev, job, ARMS) == 0
    return Done(job, job / "results" / "dev")


def _units(job: Path) -> dict[str, dict[str, pl.DataFrame]]:
    """The tables of every finished unit of every stage."""
    found = {}
    for mark in sorted((job / "run").rglob(checkpoint.MARK)):
        unit = mark.parent
        if not unit.name.startswith("."):
            found[unit.relative_to(job / "run").as_posix()] = {
                path.stem: pl.read_parquet(path) for path in sorted(unit.glob("*.parquet"))
            }
    return found


def _assert_units_equal(found: dict[str, Any], wanted: dict[str, Any]) -> None:
    for name, tables in found.items():
        assert tables.keys() == wanted[name].keys()
        for table, values in tables.items():
            assert_frame_equal(values, wanted[name][table], check_exact=True)


def _trials(where: tuple[Path, checkpoint.Key], study: tune.Study) -> pl.DataFrame:
    root, key = where
    return tune.load_trials(study, key, root, SHORT)


def _dev_stage(dev: Done, name: str) -> tuple[Path, checkpoint.Key]:
    return run_signals.stage(name, "development", listing_dir=dev.results, job_dir=dev.job)


def _settings(dev: Done, done: Done, arm: str, universe: str, date: int) -> dict[str, float]:
    """The settings the signals of ``arm`` must use, from the trials on the disk."""
    spec = run_variants.ARMS[arm]
    if spec.fixed:
        study = tune.Study(arm, "m1", universe, run_variants.FIXED_DATE)
        where = done.stage("tune-m1-fixed")
    elif spec.tuned:
        study = tune.Study(arm, spec.model, universe, date)
        where = done.stage(done.listing()["trials"][arm])
    else:
        study = tune.Study(spec.model, spec.model, universe, date)
        where = _dev_stage(dev, f"tune-{spec.model}")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(xgb, "SPACE", SMALL_TREES)
        patch.setattr(mlp, "SPACE", SMALL_NET)
        return tune.chosen(_trials(where, study), spec.model)[0]


def _slope(dev: Done, universe: str, date: int) -> float:
    study = tune.Study("l1", "l1", universe, date)
    best = _trials(_dev_stage(dev, "tune-l1"), study).sort("loss", "trial").row(0, named=True)
    return CONFIG.models.huber_k * 1.4826 * best["median_abs_residual"]


# --- variants.json and fit_variants.csv ---------------------------------------


def test_variants_json_names_the_fixed_study_the_repeats_and_the_swap_under_trials(
    complete: Done,
) -> None:
    listing = complete.listing()
    trials = listing["trials"]
    for name in ("m1-fixed", "m1-repeat-1", "m1-repeat-2", "swap"):
        assert name in trials
    assert set(trials) == {*TUNED, "swap"}
    assert set(trials.values()) <= set(listing["stages"])
    assert listing["period"] == "development"
    assert listing["signals"].keys() == {f"{arm}/b" for arm in SIGNALLED}
    assert set(listing["signals"].values()) <= set(listing["stages"])
    # No name of the development run's, which `stage` would find first.
    assert not set(listing["stages"]) & {"inputs", "signals", "tune-l1", "tune-m1", "tune-m2"}
    for name, entry in listing["stages"].items():
        assert entry["root"] == f"{complete.job.parent.name}/{COMMIT}/run/{name}"
    text = (complete.results / "variants.json").read_text()
    assert str(complete.job) not in text and str(Path.home()) not in text


def test_the_stages_are_read_back_through_load_signals_and_stage(
    dev: Done, complete: Done, tmp_path: Path
) -> None:
    """With both listings in one folder, as they are committed."""
    for done, name in ((dev, "signals"), (complete, "variants")):
        (tmp_path / f"{name}.json").write_text((done.results / f"{name}.json").read_text())
    where = {"listing_dir": tmp_path, "job_dir": complete.job}
    for arm in SIGNALLED:
        read = run_signals.load_signals(arm, "b", "development", months=MONTHS, **where)
        assert_frame_equal(read, complete.signals(arm).sort("cusip", "month"))
    for name, stage_name in complete.listing()["trials"].items():
        assert run_signals.stage(stage_name, "development", **where) == (
            complete.stage(stage_name)
        ), name


def test_C50_every_arm_signals_the_bonds_it_must(complete: Done) -> None:
    eligible = _bonds().filter("eligible", pl.col("month").is_in(MONTHS))
    every = eligible.select("cusip", "month").sort("cusip", "month")
    names = [entry.name for entry in REGISTRY]
    with_every_input = (
        _features()
        .filter("eligible", pl.col("month").is_in(MONTHS), pl.all_horizontal(names).is_not_null())
        .filter(pl.all_horizontal(pl.col(names).cast(pl.Float64).is_not_nan()))
        .select("cusip", "month")
        .sort("cusip", "month")
    )
    assert 0 < with_every_input.height < every.height
    for arm in SIGNALLED:
        found = complete.signals(arm)
        assert found.columns == ["cusip", "month", "signal"]
        assert found["signal"].is_finite().all()
        wanted = with_every_input if run_variants.ARMS[arm].complete_rows else every
        assert_frame_equal(found.select("cusip", "month").sort("cusip", "month"), wanted)


def test_fit_variants_has_every_arm_and_no_r2_or_mse_for_the_class_arms(complete: Done) -> None:
    fit = pl.read_csv(complete.results / "fit_variants.csv")
    assert fit.columns == ["arm", "protocol", "universe", "month", "rows", "r2", "mse"]
    assert fit["arm"].unique(maintain_order=True).to_list() == SIGNALLED
    assert fit["protocol"].unique().to_list() == ["b"]
    assert fit.height == len(SIGNALLED) * len(MONTHS) * len(UNIVERSES)
    for arm in SIGNALLED:
        rows = fit.filter(arm=arm)
        assert rows["rows"].sum() == complete.signals(arm).height
        classes = run_variants.ARMS[arm].loss == "ordinal"
        assert rows["mse"].null_count() == rows["r2"].null_count() == (rows.height * classes)


# --- every unit is what its arm says -------------------------------------------


def _fit_as_a_worker(*args: Any, **options: Any) -> pl.DataFrame:
    """``common.fit_splits`` in a new process, which reads the thread variables of the
    workers. This process loaded BLAS with its own, and with more than one thread the
    last bits of L1 move.
    """
    spawn = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(1, mp_context=spawn) as pool:
        return pool.submit(common.fit_splits, *args, **options).result()


@pytest.mark.parametrize("arm", SIGNALLED)
def test_every_signal_unit_is_the_direct_fit_of_its_arm(
    arm: str, dev: Done, complete: Done
) -> None:
    """Against fits from the feature table: with and without the shared, mapped copy."""
    spec = run_variants.ARMS[arm]
    bonds, features = _bonds(), _features()
    keys = bonds.select(tune.KEY_COLUMNS)
    y = common.target(bonds).to_numpy()
    ranks = build.linear_inputs(features)
    tree = build.tree_inputs(features)
    kept = [name for name in tree.columns if spec.accounts or name not in run_variants.ACCOUNTS]
    if spec.model == "l1":
        X = linear.l1_design(ranks)
        if not spec.accounts:
            gone = {*run_variants.ACCOUNTS, *(f"{a}_missing" for a in run_variants.ACCOUNTS)}
            X = X[:, [i for i, name in enumerate(linear.L1_COLUMNS) if name not in gone]]
            assert X.shape[1] == len(linear.L1_COLUMNS) - 18
    else:
        X = tree.select(kept).to_numpy() if spec.model == "m1" else mlp.design(ranks)
    classes = spec.loss == "ordinal"
    target = ordinal.labels(bonds, CONFIG.base_seed) if classes else y
    month = bonds["month"].to_numpy()
    root, key = complete.stage(complete.listing()["signals"][f"{arm}/b"])

    for universe, formation in [("ig", MONTHS[2]), ("hy", MONTHS[0])]:
        rows = common.in_play(keys, universe)
        if spec.complete_rows:
            rows = rows & np.isfinite(tree.to_numpy()).all(axis=1)
        config = CONFIG
        if spec.long:
            window = dataclasses.replace(
                CONFIG.protocol, train_months=1000, half_life_months=float("inf")
            )
            config = dataclasses.replace(CONFIG, protocol=window)
        date = common.retuning_date(formation, "b", CONFIG)
        direct = _fit_as_a_worker(
            spec.model,
            X,
            target,
            list(protocol_b(keys, rows, [formation], config)),
            _settings(dev, complete, arm, universe, date),
            unit=f"b/{universe}/{run_signals.month_text(formation)}",
            base_seed=CONFIG.base_seed,
            loss=spec.loss,
            huber_slope=_slope(dev, universe, date) if spec.loss == "huber" else None,
            seeds=2 if spec.model == "m2" else 1,
            device="cpu",
            columns=kept if spec.model == "m1" else None,
        ).sort("assignment", "seed", "row")
        unit = checkpoint.load_unit(
            root / f"{arm}/b/{universe}/{run_signals.month_text(formation)}", key
        )
        columns = P if classes else ["predicted"]
        assert_frame_equal(
            unit["scores"],
            direct.select(
                bonds["cusip"].gather(direct["row"]).alias("cusip"),
                "assignment",
                "fold",
                "seed",
                *columns,
            ),
            check_exact=True,
        )
        now = np.flatnonzero(rows & (month == formation))
        runs = 5 * (2 if spec.model == "m2" else 1)
        assert direct.height == runs * now.size
        values = direct.select(columns).to_numpy().reshape(runs, now.size, len(columns))
        if classes:
            u = ordinal.spread_ranks(bonds, CONFIG.base_seed)[now]
            wanted = ordinal.signal(values, u)
        else:
            wanted = y[now] - values[:, :, 0].mean(axis=0)
        assert_frame_equal(
            unit["signal"],
            pl.DataFrame(
                {
                    "cusip": bonds["cusip"].gather(now),
                    "month": pl.Series([formation] * now.size, dtype=pl.Int64),
                    "signal": wanted,
                }
            ),
            abs_tol=1e-12,
            rel_tol=0,
        )


def test_the_fixed_study_is_scored_on_the_fixed_months_only(complete: Done) -> None:
    root, key = complete.stage("tune-m1-fixed")
    fixed = [m.index for m in CONFIG.models.fixed_score_months]
    assert max(fixed) < run_variants.FIXED_DATE
    keys = _bonds().select(tune.KEY_COLUMNS)
    for universe in UNIVERSES:
        rows = common.in_play(keys, universe) & np.isin(keys["month"].to_numpy(), fixed)
        for trial in range(SHORT.models.tuning_trials):
            unit = root / f"m1-fixed/{universe}/2008-01/trial-{trial:03d}"
            assert checkpoint.load_unit(unit, key)["trial"]["rows"].item() == rows.sum()


def test_every_swap_unit_scores_the_source_settings_at_the_date(dev: Done, complete: Done) -> None:
    root, key = complete.stage("swap")
    bonds, features = _bonds(), _features()
    keys = bonds.select(tune.KEY_COLUMNS)
    X = build.tree_inputs(features).to_numpy()
    y = common.target(bonds).to_numpy()
    groups = issuer_groups(keys)
    months = keys["month"].to_numpy()
    units = run_variants.swap_units("development", SHORT, MONTHS)
    assert len(units) == 2 * 2 * 2  # universes, dates, the other date and fixed
    _, issuers = _study_tables(_dev_stage(dev, "tune-m1"), "m1", 0)
    own = list(adapting.own_fits(issuers, SHORT))
    assert len(own) >= 2 * 2  # at least one winner a universe and date
    units += own
    assert {
        mark.parent.relative_to(root).as_posix() for mark in root.rglob(checkpoint.MARK)
    } == set(units)
    for name in units:
        _, universe, text, source = name.split("/")
        date = run_signals.month_index(text)
        if source == "fixed":
            chosen = _settings(dev, complete, "m1-fixed", universe, date)
        elif source.startswith("own-"):
            study = tune.Study("m1", "m1", universe, date)
            trials = _trials(_dev_stage(dev, "tune-m1"), study)
            trial = trials.row(int(source.removeprefix("own-")), named=True)
            chosen = {setting: trial[setting] for setting in xgb.SPACE}
        else:
            assert run_signals.month_index(source) != date
            study = tune.Study("m1", "m1", universe, run_signals.month_index(source))
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(xgb, "SPACE", SMALL_TREES)
                chosen = tune.chosen(_trials(_dev_stage(dev, "tune-m1"), study), "m1")[0]
        rows = common.in_play(keys, universe)
        splits = [
            split
            for split in protocol_b(keys, rows, [date - 1, date - 3, date - 5], CONFIG)
            if split.assignment == 0
        ]
        direct = common.fit_splits(
            "m1",
            X,
            y,
            splits,
            chosen,
            unit=f"{universe}/{text}/{source}",
            base_seed=CONFIG.base_seed,
        )
        row = direct["row"].to_numpy()
        assert (months[row] < date).all()
        wanted = (
            pl.DataFrame(
                {
                    "issuer_group": groups.gather(row),
                    "loss_sum": (y[row] - direct["predicted"].to_numpy()) ** 2,
                }
            )
            .group_by("issuer_group")
            .agg(pl.col("loss_sum").sum(), rows=pl.len().cast(pl.Int64))
            .sort("issuer_group")
        )
        found = checkpoint.load_unit(root / name, key)["issuer_loss"].sort("issuer_group")
        assert_frame_equal(found, wanted, check_dtypes=False, abs_tol=1e-12, rel_tol=1e-12)


def _study_tables(
    where: tuple[Path, checkpoint.Key], arm: str, run: int
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """``trials`` and ``issuers`` of ``adapting`` from the units of an arm."""
    root, key = where
    trials, issuers = [], []
    for universe in UNIVERSES:
        for date in DATES:
            at = {"universe": pl.lit(universe), "date": pl.lit(date, pl.Int64)}
            for unit in tune.Study(arm, "m1", universe, date).units(key, SHORT):
                tables = checkpoint.load_unit(root / unit.name, key)
                trial = tables["trial"]
                trials.append(
                    trial.select(**at, run=pl.lit(run), trial="trial", loss="loss").hstack(
                        trial.select(list(xgb.SPACE))
                    )
                )
                issuers.append(
                    tables["issuer_loss"].select(
                        **at,
                        trial=pl.lit(trial["trial"].item()),
                        issuer_group="issuer_group",
                        loss_sum="loss_sum",
                        rows="rows",
                    )
                )
    return pl.concat(trials), pl.concat(issuers)


def test_the_swap_and_repeat_units_are_what_adapting_reads(dev: Done, complete: Done) -> None:
    listing = complete.listing()
    trials, issuers = _study_tables(_dev_stage(dev, "tune-m1"), "m1", 0)
    for run in (1, 2):
        name = f"m1-repeat-{run}"
        repeated, _ = _study_tables(complete.stage(listing["trials"][name]), name, run)
        trials = pl.concat([trials, repeated])

    root, key = complete.stage(listing["trials"]["swap"])
    swapped = []
    for name in run_variants.swap_units("development", SHORT, MONTHS):
        _, universe, text, source = name.split("/")
        other = None if source == "fixed" else run_signals.month_index(source)
        swapped.append(
            checkpoint.load_unit(root / name, key)["issuer_loss"].select(
                universe=pl.lit(universe),
                date=pl.lit(run_signals.month_index(text), pl.Int64),
                source=pl.lit(other, pl.Int64),
                issuer_group="issuer_group",
                loss_sum="loss_sum",
                rows="rows",
            )
        )
    swap = pl.concat(swapped)
    own = pl.concat(
        checkpoint.load_unit(root / name, key)["issuer_loss"].select(
            universe=pl.lit(universe),
            date=pl.lit(date, pl.Int64),
            trial=pl.lit(trial, pl.Int64),
            issuer_group="issuer_group",
            loss_sum="loss_sum",
            rows="rows",
        )
        for name, (universe, date, trial) in adapting.own_fits(issuers, SHORT).items()
    )

    # adapting refuses tables whose settings were not all scored on the same rows.
    by_date = adapting.advantage_by_date(issuers, swap, own, SHORT)
    assert by_date.height == len(UNIVERSES) * len(DATES)
    assert by_date["advantage"].is_finite().all()
    losses = adapting.mean_losses(trials, issuers, swap, SMALL_TREES)
    assert losses["value"].is_finite().all()
    choices = adapting.chosen(trials)
    assert choices.height == len(UNIVERSES) * len(DATES) * adapting.RUNS
    shares = adapting.noise_shares(choices, SMALL_TREES)
    assert shares["n"].unique().to_list() == [len(DATES)]


def test_the_repeats_use_other_folds_and_another_search(complete: Done) -> None:
    keys = _bonds().select(tune.KEY_COLUMNS)
    for run, name in enumerate(("m1-repeat-1", "m1-repeat-2"), start=1):
        found = run_variants.studies(name, "development", SHORT, MONTHS)
        assert [(s.universe, s.month) for s in found] == [(u, d) for u in UNIVERSES for d in DATES]
        assert {(s.assignment, s.search_seed) for s in found} == {(run, run)}
        splits = tune._splits(found[0], keys, SHORT)
        assert {split.assignment for split in splits} == {run}


# --- the units of the whole run -------------------------------------------------


def test_the_studies_and_swaps_of_the_development_period() -> None:
    dates = [s.month for s in run_signals.studies("m1", "development") if s.universe == "ig"]
    assert len(dates) == 24
    # Protocol B alone: 2007-07 to 2018-07.
    under_b = dates[1:]
    for name in ("m1-long", "m1-huber", "m1-class", "m2-squared", "m2-class"):
        found = run_variants.studies(name, "development")
        assert [s.month for s in found] == under_b * 2
        assert {s.score_months for s in found} == {None}
    repeated = [m.index for m in CONFIG.models.repeat_dates]
    assert len(repeated) == 6
    for name in ("m1-repeat-1", "m1-repeat-2"):
        assert [s.month for s in run_variants.studies(name, "development")] == repeated * 2
    fixed = run_variants.studies("m1-fixed", "development")
    assert [(s.universe, s.month) for s in fixed] == [(u, Month(2008, 1).index) for u in UNIVERSES]
    assert fixed[0].score_months == tuple(m.index for m in CONFIG.models.fixed_score_months)
    assert fixed[0].unit_name(0) == "m1-fixed/ig/2008-01/trial-000"
    for name in ("m1-complete", "l1-complete", "m1-noaccounts", "l1-noaccounts"):
        assert run_variants.studies(name, "development") == []

    swaps = run_variants.swap_units("development")
    assert len(swaps) == len(set(swaps)) == 2 * 24 * 24
    assert swaps[0] == "swap/ig/2007-01/2007-07"
    assert "swap/hy/2018-07/fixed" in swaps
    assert not [unit for unit in swaps if unit.split("/")[2] == unit.split("/")[3]]


def test_the_holdout_has_no_repeats_no_swap_and_no_fixed_study() -> None:
    assert run_variants.swap_units("holdout") == []
    for name in ("m1-fixed", "m1-repeat-1", "m1-repeat-2"):
        assert run_variants.studies(name, "holdout") == []
    assert run_variants.studies("m1-huber", "holdout")
    listed = run_variants.listed_arms("holdout")
    assert "m1-fixed" in listed and not [name for name in listed if "repeat" in name]
    assert run_variants.listed_arms("development") == list(run_variants.ARMS)
    with pytest.raises(ValueError, match="no such arm: m3"):
        run_variants.listed_arms("development", ["m3"])


def test_C20_the_holdout_is_refused_while_it_is_locked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(calendar, "HOLDOUT_RECORD", tmp_path / "HOLDOUT_OPENED.json")
    with pytest.raises(calendar.HoldoutRecordError, match="the holdout is locked"):
        run_variants.run("holdout", job_dir=tmp_path, commit=COMMIT)
    with pytest.raises(SystemExit):
        run_variants.main(["--period", "holdout"])
    assert not list(tmp_path.iterdir())


def test_the_holdout_listing_names_the_fixed_study_of_the_development_run(
    dev: Done, complete: Done, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stages are only recorded, not computed: the holdout's values are locked."""
    calls: list[run_variants._Call] = []
    monkeypatch.setattr(calendar, "holdout_opened", lambda: True)
    monkeypatch.setattr(run_variants, "_in_turn", lambda stages: calls.extend(stages) or 0)
    monkeypatch.setattr(run_variants, "_together", lambda a, b: calls.extend([*a, *b]) or 0)
    nothing = pl.DataFrame({"arm": ["none"]})
    monkeypatch.setattr(run_variants, "_fit_table", lambda *args: nothing)
    monkeypatch.setattr(run_variants, "load_config", lambda: SHORT)
    listed, committed = tmp_path / "holdout", tmp_path / "dev"
    listed.mkdir()
    committed.mkdir()
    holdout = {**dev.listing("signals"), "period": "holdout"}
    (listed / "signals.json").write_text(json.dumps(holdout))
    # As committed: results/dev holds both listings of the development run.
    (committed / "signals.json").write_text((dev.results / "signals.json").read_text())
    (committed / "variants.json").write_text((complete.results / "variants.json").read_text())
    job = _job(dev)
    files = _files()
    code = run_variants.run(
        "holdout",
        job_dir=job,
        commit=COMMIT,
        months=[Month(2018, 12).index],
        arms=["m1-fixed", "m1-huber", "m1-repeat-1"],
        listing_dir=listed,
        development_dir=committed,
        panel_file=files.panel,
        stock_file=files.stock,
    )
    assert code == 0
    listing = json.loads((job / "results" / "holdout" / "variants.json").read_text())
    assert listing["period"] == "holdout"
    assert set(listing["trials"]) == {"m1-fixed", "m1-huber"}
    assert listing["stages"]["tune-m1-fixed"] == complete.listing()["stages"]["tune-m1-fixed"]
    assert [call.name for call in calls] == ["tune-variants", "signals-variants"]
    units = [unit.name for call in calls for unit in call.units]
    assert "m1-fixed/b/ig/2018-12" in units
    assert not [name for name in units if "trial" in name and name.startswith("m1-fixed")]


# --- what the run refuses -------------------------------------------------------


@pytest.mark.parametrize("changed", ["settings_hash", "input_hash", "folds_digest"])
def test_a_development_run_made_otherwise_is_refused(
    changed: str, dev: Done, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    options: dict[str, Any] = {}
    if changed == "settings_hash":
        monkeypatch.setattr(calendar, "settings_hash", lambda: "other settings")
    elif changed == "input_hash":
        stock = tmp_path / "stock.parquet"
        pl.read_parquet(_files().stock).head(-1).write_parquet(stock)
        options["stock_file"] = stock
    else:
        monkeypatch.setattr(common, "folds_digest", lambda keys, config: "other folds")
    job = _job(dev)
    with pytest.raises(ValueError, match=f"another {changed}"):
        _run(dev, job, **options)
    assert not (job / "run").exists()


def test_a_raw_file_that_fails_the_check_stops_the_run_before_any_work(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def fail(files: Any, directory: Path) -> None:
        raise manifest.ManifestError("a raw file is not the pinned one")

    monkeypatch.setattr(manifest, "verify", fail)
    assert run_variants.run("development", job_dir=tmp_path, commit=COMMIT) == 1
    assert not list(tmp_path.iterdir())


def test_the_command_line_passes_the_months_on(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("CVML_OUT", raising=False)
    with pytest.raises(SystemExit):
        run_variants.main([])
    assert "CVML_OUT and CVML_COMMIT" in capsys.readouterr().err
    seen: list[tuple[Any, ...]] = []
    monkeypatch.setenv("CVML_OUT", str(tmp_path))
    monkeypatch.setenv("CVML_COMMIT", COMMIT)
    monkeypatch.setattr(run_variants, "run", lambda *a, **k: seen.append((a, k)) or 0)
    assert run_variants.main(["--month", "2018-11"]) == 0
    assert seen == [
        (
            ("development",),
            {"job_dir": tmp_path, "commit": COMMIT, "months": [Month(2018, 11).index]},
        )
    ]


# --- what each arm's fit receives -----------------------------------------------


class Fit(NamedTuple):
    """One call of a model, as ``common.fit_splits`` receives it."""

    model: str
    X: np.ndarray
    y: np.ndarray
    splits: list[Any]
    settings: dict[str, float]
    unit: str
    base_seed: int
    loss: str
    huber_slope: float | None
    seeds: int


def _recorded(dev: Done, arms: Sequence[str]) -> list[Fit]:
    """The fits of a run of ``arms``, with every worker run in this process."""
    calls: list[Fit] = []
    fit_splits = common.fit_splits

    def record(model, X, y, splits, settings, **options):  # type: ignore[no-untyped-def]
        calls.append(
            Fit(
                model,
                np.array(X),
                np.array(y),
                list(splits),
                dict(settings),
                options["unit"],
                options["base_seed"],
                options.get("loss", "squared"),
                options.get("huber_slope"),
                options.get("seeds", 1),
            )
        )
        return fit_splits(model, X, y, splits, settings, **options)

    def supervise(units, command, root, **options):  # type: ignore[no-untyped-def]
        root.mkdir(parents=True, exist_ok=True)
        task = root / "task.json"
        wanted = [{"name": u.name, "key": dataclasses.asdict(u.key)} for u in units]
        task.write_text(json.dumps({"root": str(root), "out": str(root), "units": wanted}))
        return run_variants.main([*command[command.index("--worker") :], str(task)])

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(common, "fit_splits", record)
        patch.setattr(tune, "fit_splits", record)
        patch.setattr(run_variants, "supervise", supervise)
        patch.setattr(run_variants, "_together", lambda a, b: run_variants._in_turn([*a, *b]))
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "POLARS_MAX_THREADS"):
            patch.setenv(name, "1")
        assert _run(dev, _job(dev), arms) == 0
    return calls


@pytest.fixture(scope="module")
def recorded(dev: Done) -> dict[str, list[Fit]]:
    arms = ["m1-fixed", "m1-long", "m1-huber", "m1-class"]
    arms += ["m2-squared", "m2-class"] if TORCH else []
    calls = {}
    for arm in arms:
        found = _recorded(dev, [arm])
        # M1-fixed brings the swap, whose units name their source.
        calls[arm] = [call for call in found if call.unit.count("/") == 2]
    return calls


def _assert_same_splits(first: Sequence[Any], second: Sequence[Any]) -> None:
    assert len(first) == len(second) > 0
    for one, two in zip(first, second, strict=True):
        assert (one.score_months, one.assignment, one.fold) == (
            two.score_months,
            two.assignment,
            two.fold,
        )
        for field in ("train", "weight", "score"):
            np.testing.assert_array_equal(getattr(one, field), getattr(two, field))


def _signal_fits(calls: list[Fit]) -> dict[str, Fit]:
    return {call.unit: call for call in calls if call.unit.startswith("b/")}


def _trial_fits(calls: list[Fit]) -> dict[str, Fit]:
    return {call.unit: call for call in calls if "/trial-" in call.unit}


def _development_fits() -> dict[str, list[Any]]:
    """What M1 of the development run fits in the signal units of ``MONTHS``."""
    keys = _bonds().select(tune.KEY_COLUMNS)
    return {
        f"b/{u}/{run_signals.month_text(m)}": list(
            protocol_b(keys, common.in_play(keys, u), [m], CONFIG)
        )
        for u in UNIVERSES
        for m in MONTHS
    }


@pytest.mark.parametrize("arm", ["m1-fixed", "m1-huber", "m1-class", "m2-squared", "m2-class"])
def test_C85_a_signal_fit_has_the_rows_weights_inputs_folds_and_draws_of_the_main_model(
    arm: str, recorded: dict[str, list[Fit]]
) -> None:
    if arm not in recorded:
        pytest.skip("the net needs PyTorch")
    spec = run_variants.ARMS[arm]
    bonds, features = _bonds(), _features()
    X = (
        build.tree_inputs(features).to_numpy()
        if spec.model == "m1"
        else mlp.design(build.linear_inputs(features))
    )
    y = common.target(bonds).to_numpy()
    if spec.loss == "ordinal":
        y = ordinal.labels(bonds, CONFIG.base_seed)
    wanted = _development_fits()
    found = _signal_fits(recorded[arm])
    assert found.keys() == wanted.keys()
    for unit, call in found.items():
        _assert_same_splits(call.splits, wanted[unit])
        np.testing.assert_array_equal(call.X, X)
        np.testing.assert_array_equal(call.y, y)
        assert (call.model, call.loss, call.base_seed) == (spec.model, spec.loss, CONFIG.base_seed)
        assert call.seeds == (2 if spec.model == "m2" else 1)


@pytest.mark.parametrize("arm", ["m1-huber", "m1-class", "m2-squared", "m2-class"])
def test_C85_a_tuned_arm_has_the_fits_search_and_shared_settings_of_the_main_model(
    arm: str, recorded: dict[str, list[Fit]]
) -> None:
    if arm not in recorded:
        pytest.skip("the net needs PyTorch")
    spec = run_variants.ARMS[arm]
    keys = _bonds().select(tune.KEY_COLUMNS)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(xgb, "SPACE", SMALL_TREES)
        patch.setattr(mlp, "SPACE", SMALL_NET)
        space = SMALL_TREES if spec.model == "m1" else SMALL_NET
        shared = tune.shared_settings(space, SHORT)
    found = _trial_fits(recorded[arm])
    dates = sorted({common.retuning_date(m, "b", CONFIG) for m in MONTHS})
    wanted = {
        f"{u}/{run_signals.month_text(d)}/trial-{n:03d}": (u, d, n)
        for u in UNIVERSES
        for d in dates
        for n in range(SHORT.models.tuning_trials)
    }
    assert found.keys() == wanted.keys()  # as many trials as the main model
    for unit, (universe, date, number) in wanted.items():
        call = found[unit]
        main = tune.Study(spec.model, spec.model, universe, date)
        _assert_same_splits(call.splits, tune._splits(main, keys, SHORT))
        assert (call.loss, call.base_seed, call.seeds) == (spec.loss, CONFIG.base_seed, 1)
        if number < SHORT.models.shared_trials:
            assert call.settings == shared[number]


@pytest.mark.parametrize("kind", ["signals", "trials"])
def test_C92_the_long_window_trains_on_every_month_up_to_t_with_equal_weights(
    kind: str, recorded: dict[str, list[Fit]]
) -> None:
    keys = _bonds().select(tune.KEY_COLUMNS)
    month = keys["month"].to_numpy()
    groups = issuer_groups(keys).to_numpy()
    found = (_signal_fits if kind == "signals" else _trial_fits)(recorded["m1-long"])
    assert found
    for unit, call in found.items():
        universe = unit.split("/")[1 if kind == "signals" else 0]
        rows = common.in_play(keys, universe)
        for split in call.splits:
            (t,) = split.score_months
            rolling = [
                other
                for other in protocol_b(keys, rows, [t], CONFIG)
                if (other.assignment, other.fold) == (split.assignment, split.fold)
            ]
            # The same rows are scored, under the same folds.
            np.testing.assert_array_equal(split.score, rolling[0].score)
            assert set(month[split.train]) == set(month[rows & (month <= t)])
            assert min(month[split.train]) == month[rows].min()
            assert (split.weight == 1.0).all()
            assert not set(groups[split.train]) & set(groups[split.score])
            assert split.train.size > rolling[0].train.size


# --- the stages side by side ----------------------------------------------------


def _call(tmp_path: Path, name: str, command: list[str]) -> run_variants._Call:
    key = checkpoint.Key(COMMIT, "s", "i", "f")
    return run_variants._Call(name, [Unit("u", key)], command, tmp_path / name)


def test_a_stage_that_fails_beside_another_fails_the_run(tmp_path: Path) -> None:
    command = [sys.executable, "-c", "raise SystemExit(3)"]
    assert run_variants._together([], [_call(tmp_path, "beside", command)]) == 1
    assert run_variants._together([_call(tmp_path, "here", command)], []) == 1


def test_an_interrupted_run_ends_the_stage_beside_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid_file = tmp_path / "pid"
    command = list(_worker("sleep", pid_file))
    beside = _call(tmp_path, "beside", command)

    def interrupted(*args: Any, **options: Any) -> int:
        while not (pid_file.exists() and pid_file.read_text()):
            time.sleep(0.05)
        raise KeyboardInterrupt

    # Only this process: the one beside imports the module anew.
    monkeypatch.setattr(run_variants, "supervise", interrupted)
    started = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        run_variants._together([beside], [beside])
    assert time.monotonic() - started < 60  # it did not wait out the worker's sleep
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid_file.read_text()), 0)


# --- kill and resume, and a pool ------------------------------------------------


def _assert_same_results(job: Path, wanted: Done) -> None:
    found, expected = _units(job), _units(wanted.job)
    assert found.keys() == expected.keys()
    _assert_units_equal(found, expected)
    fit = (job / "results" / "dev" / "fit_variants.csv").read_text()
    assert fit == (wanted.results / "fit_variants.csv").read_text()
    listing = (job / "results" / "dev" / "variants.json").read_text()
    assert listing == (wanted.results / "variants.json").read_text().replace(
        wanted.job.parent.name, job.parent.name
    )


@pytest.fixture(scope="module")
def few(dev: Done) -> Done:
    job = _job(dev)
    assert _run(dev, job) == 0
    return Done(job, job / "results" / "dev")


@settings(max_examples=10, deadline=None, derandomize=True)
@given(
    mode=st.sampled_from(["kill", "half", "fail"]),
    stage=st.sampled_from(["tune-m1-fixed", "tune-variants", "swap", "signals-variants"]),
    after=st.integers(0, 5),  # the fixed stage has 6 units, the swap 8 or more
)
def test_C49_wherever_a_worker_stops_the_result_is_the_same(
    dev: Done, few: Done, mode: str, stage: str, after: int
) -> None:
    job = _job(dev)
    how = f"{mode}@{stage}@{after}"
    assert _run(dev, job, how=how) == (1 if mode == "fail" else 0)
    assert (job / "marker").exists()
    if mode == "fail":
        assert not (job / "results").exists()
        before = {p: p.stat().st_mtime_ns for p in (job / "run").rglob(checkpoint.MARK)}
        assert _run(dev, job) == 0
        assert before == {p: p.stat().st_mtime_ns for p in before}
    _assert_same_results(job, few)


def test_a_pool_gives_the_same_units(dev: Done, few: Done) -> None:
    job = _job(dev)
    assert _run(dev, job, threads=2) == 0
    _assert_same_results(job, few)


def test_C49_resume_with_another_commit_is_refused(
    dev: Done, few: Done, capfd: pytest.CaptureFixture[str]
) -> None:
    before = {p: p.stat().st_mtime_ns for p in (few.job / "run").rglob(checkpoint.MARK)}
    assert _run(dev, few.job, commit="0ther0000000") == 1
    assert "made with another commit; refusing to use or replace it" in capfd.readouterr().out
    assert before == {p: p.stat().st_mtime_ns for p in before}


def _stopping(mode: str, stage: str, after: int, marker: Path) -> None:
    """Die, or fail, at the ``after``-th unit of ``stage``: before it, or in the middle."""
    write, units = checkpoint._write_table, [0]

    def write_table(folder: Path, name: str, table: pl.DataFrame) -> Any:
        first = stage in folder.parts and name in ("trial", "scores", "issuer_loss")
        if name == "issuer_loss" and stage != "swap":
            first = False  # a trial writes it after its own table
        here = first and units[0] == after and not marker.exists()
        units[0] += first
        if here and (mode != "half" or name == "issuer_loss"):
            marker.touch()
            if mode != "fail":
                os.kill(os.getpid(), signal.SIGKILL)
            raise RuntimeError("planted failure")
        written = write(folder, name, table)
        if here:  # one of the two tables is on the disk
            marker.touch()
            os.kill(os.getpid(), signal.SIGKILL)
        return written

    checkpoint._write_table = write_table


if __name__ == "__main__":
    how, marker = sys.argv[1], Path(sys.argv[2])
    if how == "sleep":
        marker.write_text(str(os.getpid()))
        time.sleep(600)
    elif "@" in how:
        mode, stage, number = how.split("@")
        _stopping(mode, stage, int(number), marker)
    sys.exit(run_variants.main(sys.argv[3:]))
