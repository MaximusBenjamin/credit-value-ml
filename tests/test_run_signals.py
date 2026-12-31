"""The run code on the artificial panel: the holdout lock, resuming and complete signals.

The artificial panel runs from 2002-08 to 2019-03, so it has holdout months that
must not show. The tuned models run with three trials of small models, on a few
months; the net only where PyTorch is installed, and on the processor.

Run as a script, this file is a worker: one that dies or fails after some units
(or halfway through writing one), records the thread variables a pool of its
stage would see, or only sleeps.
"""

import argparse
import dataclasses
import importlib.util
import json
import os
import signal
import sys
import tempfile
import time
from collections.abc import Iterator, Sequence
from functools import cache
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import polars as pl
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from polars.testing import assert_frame_equal

from cvml import checkpoint, run_signals
from cvml.config import Month, load_config
from cvml.data import calendar, equity, manifest, panel
from cvml.features import build
from cvml.models import common, linear, mlp, tune, xgb
from cvml.models.protocol import protocol_a, protocol_b
from cvml.supervise import Unit, pool_map
from cvml.synthetic import SyntheticSettings, generate

CONFIG = load_config()
COMMIT = "c0ffee000000"
WORLD = SyntheticSettings(n_issuers=60, n_months=200, first_month=Month(2002, 8))
FIRST, LAST = Month(2007, 12).index, Month(2018, 11).index
SOME = [Month(2007, 12).index + i for i in range(4)]  # 2007-12 to 2008-03
UNIVERSES = ("ig", "hy")
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "POLARS_MAX_THREADS")
# The model tests: few trials of small models.
SHORT = dataclasses.replace(
    CONFIG, models=dataclasses.replace(CONFIG.models, tuning_trials=3, shared_trials=2)
)
SMALL_TREES = {**xgb.SPACE, "trees": (1, 4, "int"), "depth": (2, 3, "int")}
SMALL_NET = {**mlp.SPACE, "width": (64, 64, "log_int"), "epochs": (1, 2, "int")}
TUNED: tuple[common.ModelName, ...] = (
    ("l1", "m1", "m2") if importlib.util.find_spec("torch") else ("l1", "m1")
)
# Two years under protocol A, two retuning dates under protocol B.
MONTHS = [Month(2007, 12).index + i for i in range(3)]  # 2007-12 to 2008-02
PROTOCOLS = ("a", "b")

# A worker of the model tests, or a process of its pool: run like this file says.
if __name__ in ("__main__", "__mp_main__"):
    run_signals.load_config = lambda: SHORT
    xgb.SPACE, mlp.SPACE = SMALL_TREES, SMALL_NET


@pytest.fixture(scope="module", autouse=True)
def fixed_threads() -> Iterator[None]:
    """The same threads for every run here, not what an earlier test left.

    tune() leaves all three variables at 1, and with one thread Polars adds up in
    another way. The other two stay at 1: with more, the last bits of L1 move, and
    a pool runs it with 1.
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("OMP_NUM_THREADS", "1")
        patch.setenv("OPENBLAS_NUM_THREADS", "1")
        patch.setenv("POLARS_MAX_THREADS", "4")
        yield


class Files(NamedTuple):
    """The artificial raw files, and where the panel built from them is kept."""

    panel: Path
    stock: Path
    derived: Path


class Done(NamedTuple):
    """A finished run."""

    job: Path
    results: Path

    def signals(self, **options: Any) -> pl.DataFrame:
        return run_signals.load_signals(
            "l0", "b", "development", listing_dir=self.results, job_dir=self.job, **options
        )

    def listing(self) -> dict[str, Any]:
        return json.loads((self.results / "signals.json").read_text())


@cache
def _files() -> Files:
    folder = Path(_FOLDER.name)
    made = generate(WORLD, seed=5)
    made.panel.write_parquet(folder / "panel.parquet")
    made.stock.write_parquet(folder / "stock.parquet")
    return Files(folder / "panel.parquet", folder / "stock.parquet", folder / "derived")


_FOLDER = tempfile.TemporaryDirectory()


@cache
def _bonds() -> pl.DataFrame:
    return panel.build_panel(_files().panel)


@cache
def _features() -> pl.DataFrame:
    return build.build_features(_bonds(), equity.load_stock(_files().stock))


def _job(root: Path) -> Path:
    """A job folder as on the box: ``out/<task>/<commit12>``."""
    job = root / "out" / "t18a" / COMMIT
    job.mkdir(parents=True, exist_ok=True)
    return job


def _run(job: Path, months: Sequence[int] | None = SOME, **options: Any) -> int:
    """A run of L0 alone, unless ``models`` are named."""
    options.setdefault("models", ())
    files = _files()
    return run_signals.run(
        "development",
        job_dir=job,
        commit=COMMIT,
        months=months,
        panel_file=files.panel,
        stock_file=files.stock,
        derived=files.derived,
        **options,
    )


def _done(job: Path) -> Done:
    return Done(job, job / "results" / "dev")


def _unit_tables(job: Path) -> dict[str, dict[str, pl.DataFrame]]:
    """The tables of every unit of the signals stage, by unit name."""
    root = job / "run" / "signals"
    return {
        folder.parent.relative_to(root).as_posix(): {
            path.stem: pl.read_parquet(path) for path in sorted(folder.parent.glob("*.parquet"))
        }
        for folder in sorted(root.rglob(checkpoint.MARK))
    }


def _assert_same_units(first: Path, second: Path) -> None:
    one, two = _unit_tables(first), _unit_tables(second)
    assert one.keys() == two.keys() and one
    for name, tables in one.items():
        assert tables.keys() == two[name].keys()
        for table, values in tables.items():
            assert_frame_equal(values, two[name][table])


@pytest.fixture(scope="module")
def complete(tmp_path_factory: pytest.TempPathFactory) -> Done:
    """Every formation month of the development period."""
    job = _job(tmp_path_factory.mktemp("complete"))
    # The worker builds the inputs, so it is there that the holdout has to be closed.
    assert _run(job, None, worker=_worker("closed", 0, job / "HOLDOUT_OPENED.json")) == 0
    return _done(job)


@pytest.fixture(scope="module")
def short(tmp_path_factory: pytest.TempPathFactory) -> Done:
    """Four formation months."""
    job = _job(tmp_path_factory.mktemp("short"))
    assert _run(job) == 0
    return _done(job)


# --- every eligible bond has a signal ----------------------------------------


def test_C50_every_eligible_bond_of_every_formation_month_has_one_l0_signal(
    complete: Done,
) -> None:
    wanted = (
        _bonds()
        .filter("eligible", pl.col("month").is_between(FIRST, LAST))
        .select("cusip", "month")
        .sort("cusip", "month")
    )
    signals = complete.signals()
    assert signals.columns == ["cusip", "month", "signal"]
    assert_frame_equal(signals.select("cusip", "month"), wanted)
    assert signals["signal"].null_count() == 0 and signals["signal"].is_finite().all()
    assert sorted(signals["month"].unique()) == list(range(FIRST, LAST + 1))
    assert len(_unit_tables(complete.job)) == 2 * 132


def test_C50_the_l0_signal_is_the_target_minus_the_fit_within_the_month(complete: Done) -> None:
    """Against L0 fitted straight from the feature table, month by month."""
    bonds, design = _bonds(), linear.l0_design(_features())
    y = common.target(bonds).to_numpy()
    signals = complete.signals()
    units = _unit_tables(complete.job)
    for universe in UNIVERSES:
        rows = common.in_play(bonds, universe)
        for formation in (FIRST, Month(2012, 6).index, LAST):
            now = np.flatnonzero(rows & (bonds["month"].to_numpy() == formation))
            fitted = linear.L0().fit(design[now], y[now], np.ones(now.size)).predict(design[now])
            cusips = bonds["cusip"].gather(now)
            assert_frame_equal(
                signals.filter(
                    pl.col("month") == formation, pl.col("cusip").is_in(cusips.implode())
                ),
                pl.DataFrame(
                    {
                        "cusip": cusips,
                        "month": pl.Series([formation] * now.size, dtype=pl.Int64),
                        "signal": y[now] - fitted,
                    }
                ).sort("cusip"),
                abs_tol=1e-12,
                rel_tol=0,
            )
            scores = units[f"l0/month/{universe}/{run_signals.month_text(formation)}"]["scores"]
            assert scores.columns == ["cusip", "assignment", "fold", "seed", "predicted"]
            assert scores["assignment"].null_count() == scores["fold"].null_count() == now.size
            assert scores["seed"].unique().to_list() == [0]
            np.testing.assert_allclose(scores["predicted"].to_numpy(), fitted, atol=1e-12)


def test_fit_csv_is_the_r2_and_mean_squared_signal_of_each_month(complete: Done) -> None:
    fit = pl.read_csv(complete.results / "fit.csv")
    assert fit.columns == ["arm", "protocol", "universe", "month", "rows", "r2", "mse"]
    # One row for every unit with bonds; this small world has months without high yield.
    units = _unit_tables(complete.job)
    empty = [name for name, tables in units.items() if tables["signal"].height == 0]
    assert empty and all(name.startswith("l0/month/hy/") for name in empty)
    assert fit.height == 2 * 132 - len(empty)
    assert fit["arm"].unique().to_list() == ["l0"]
    assert fit["protocol"].unique().to_list() == ["month"]
    signals = complete.signals()
    bonds = _bonds().with_columns(y=common.target(_bonds()))
    joined = signals.join(bonds.select("cusip", "month", "hy", "y"), on=["cusip", "month"])
    for row in fit.sample(20, seed=1).iter_rows(named=True):
        part = joined.filter(
            pl.col("month") == row["month"], pl.col("hy") == (row["universe"] == "hy")
        )
        y, s = part["y"].to_numpy(), part["signal"].to_numpy()
        assert row["rows"] == part.height
        assert row["mse"] == pytest.approx(np.mean(s**2), rel=1e-9)
        if part.height == 1:  # one bond has no spread to explain
            assert row["r2"] is None
        else:
            total = np.sum((y - y.mean()) ** 2)
            assert row["r2"] == pytest.approx(1 - np.sum(s**2) / total, rel=1e-9)


# --- stage inputs -------------------------------------------------------------


def test_inputs_are_the_whole_panel_without_any_return(short: Done) -> None:
    inputs = run_signals.load_inputs("development", listing_dir=short.results, job_dir=short.job)
    bonds, features = _bonds(), _features()
    assert_frame_equal(inputs.keys, bonds.select(tune.KEY_COLUMNS))
    assert_frame_equal(inputs.target, bonds.select(common.target(bonds), "cs"))
    assert_frame_equal(inputs.tree, build.tree_inputs(features))
    assert_frame_equal(inputs.linear, build.linear_inputs(features))
    columns = [*inputs.keys.columns, *inputs.target.columns, *inputs.tree.columns]
    columns += inputs.linear.columns
    assert not set(columns) & {*calendar.RETURN_COLUMNS, "ret_type"}
    assert not [name for name in columns if name.startswith(("ret_", "next_"))]
    # Both universes and every month, so that the folds are those of the holdout run.
    assert inputs.keys["month"].n_unique() == 200
    assert set(inputs.keys["hy"].unique()) == {False, True}
    key = short.listing()["stages"]["inputs"]["key"]
    assert key["folds_digest"] == common.folds_digest(bonds.select(tune.KEY_COLUMNS), CONFIG)
    assert key["settings_hash"] == calendar.settings_hash()
    assert key["commit"] == COMMIT


def test_every_stage_key_holds_the_folds_digest_and_the_hash_of_what_it_reads(
    short: Done,
) -> None:
    stages = short.listing()["stages"]
    inputs, signals = stages["inputs"]["key"], stages["signals"]["key"]
    assert signals["folds_digest"] == inputs["folds_digest"]
    mark = checkpoint.read_mark(short.job / "run" / "inputs" / "inputs", checkpoint.Key(**inputs))
    assert mark is not None
    assert signals["input_hash"] == run_signals._hash_of(sha for _, sha in mark.files.values())
    assert inputs["input_hash"] == run_signals._hash_of(
        run_signals._file_digest(path) for path in (_files().panel, _files().stock)
    )


# --- the holdout --------------------------------------------------------------


def test_C20_no_table_of_the_run_holds_a_value_of_a_holdout_month(complete: Done) -> None:
    inputs = run_signals.load_inputs(
        "development", listing_dir=complete.results, job_dir=complete.job
    )
    after = inputs.keys["month"] > CONFIG.periods.development.last.index
    assert after.sum() > 0
    assert inputs.target.filter(after).null_count().row(0) == (after.sum(),) * 2
    # The last signal is made in 2018-11: its return is that of the last development month.
    assert complete.signals()["month"].max() == LAST
    assert max(name.rsplit("/", 1)[1] for name in _unit_tables(complete.job)) == "2018-11"


@pytest.mark.parametrize("call", ["run", "main", "signals", "inputs", "stage", "results"])
def test_C20_the_holdout_period_is_refused_while_it_is_locked(
    call: str,
    short: Done,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(calendar, "HOLDOUT_RECORD", tmp_path / "HOLDOUT_OPENED.json")
    where = {"listing_dir": short.results, "job_dir": short.job}
    calls = {
        "run": lambda: run_signals.run("holdout", job_dir=_job(tmp_path), commit=COMMIT),
        "signals": lambda: run_signals.load_signals("l0", "b", "holdout", **where),
        "inputs": lambda: run_signals.load_inputs("holdout", **where),
        "stage": lambda: run_signals.stage("signals", "holdout", **where),
        "results": lambda: run_signals.results_dir("holdout", tmp_path),
    }
    if call == "main":
        with pytest.raises(SystemExit) as stop:
            run_signals.main(["--period", "holdout"])
        assert stop.value.code == 2
        assert "the holdout is locked" in capsys.readouterr().err
    else:
        with pytest.raises(calendar.HoldoutRecordError, match="the holdout is locked"):
            calls[call]()
    assert not list(tmp_path.rglob("*.json"))


def test_the_period_argument(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    parser = argparse.ArgumentParser()
    run_signals.add_period_argument(parser)
    assert parser.parse_args([]).period == "development"
    assert parser.parse_args(["--period", "development"]).period == "development"
    with pytest.raises(SystemExit):
        parser.parse_args(["--period", "both"])
    record = tmp_path / "HOLDOUT_OPENED.json"
    fields = {"commit": "c", "opened_at": "now", "approved_by": "test"}
    record.write_text(json.dumps({**fields, "settings_hash": calendar.settings_hash()}))
    monkeypatch.setattr(calendar, "HOLDOUT_RECORD", record)
    assert parser.parse_args(["--period", "holdout"]).period == "holdout"
    assert run_signals.results_dir("holdout", tmp_path) == tmp_path / "results" / "holdout"


def test_results_go_into_the_job_folder_or_the_repository(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("CVML_OUT", raising=False)
    repository = Path(__file__).resolve().parents[1]
    assert run_signals.results_dir("development") == repository / "results" / "dev"
    monkeypatch.setenv("CVML_OUT", str(tmp_path))
    assert run_signals.results_dir("development") == tmp_path / "results" / "dev"


def test_the_command_line_needs_a_job(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("CVML_OUT", raising=False)
    with pytest.raises(SystemExit):
        run_signals.main([])
    assert "CVML_OUT and CVML_COMMIT" in capsys.readouterr().err


def test_the_command_line_passes_the_months_on(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: list[tuple[Any, ...]] = []
    monkeypatch.setenv("CVML_OUT", str(tmp_path))
    monkeypatch.setenv("CVML_COMMIT", COMMIT)
    monkeypatch.setattr(run_signals, "run", lambda *a, **k: seen.append((a, k)) or 0)
    assert run_signals.main(["--month", "2007-12", "--month", "2018-11"]) == 0
    assert seen == [
        (("development",), {"job_dir": tmp_path, "commit": COMMIT, "months": [FIRST, LAST]})
    ]


# --- signals.json and reading it back ----------------------------------------


def test_signals_json_names_roots_below_the_out_folder_and_no_absolute_path(
    short: Done,
) -> None:
    listing = short.listing()
    assert listing["period"] == "development"
    assert listing["signals"] == {"l0/month": "signals"}
    assert listing["trials"] == {}
    assert {name: entry["root"] for name, entry in listing["stages"].items()} == {
        "inputs": f"t18a/{COMMIT}/run/inputs",
        "signals": f"t18a/{COMMIT}/run/signals",
    }

    def strings(value: Any) -> Iterator[str]:
        if isinstance(value, dict):
            for key, item in value.items():
                yield key
                yield from strings(item)
        elif isinstance(value, str):
            yield value

    assert not [text for text in strings(listing) if Path(text).is_absolute()]
    text = (short.results / "signals.json").read_text()
    assert str(short.job) not in text and str(Path.home()) not in text

    # Read back through load_signals, from a reader's job folder beside the writer's.
    reader = short.job.parents[1] / "t19" / "abcdef000000"
    reader.mkdir(parents=True)
    read = run_signals.load_signals(
        "l0", "a", "development", months=SOME, listing_dir=short.results, job_dir=reader
    )
    assert_frame_equal(read, short.signals(months=SOME))
    root, key = run_signals.stage(
        "signals", "development", listing_dir=short.results, job_dir=reader
    )
    assert root == (short.job / "run" / "signals").resolve()
    assert key == checkpoint.Key(**listing["stages"]["signals"]["key"])


def test_load_signals_refuses_months_that_are_not_finished(short: Done) -> None:
    assert short.signals(months=[SOME[0]])["month"].unique().to_list() == [SOME[0]]
    with pytest.raises(checkpoint.Missing):
        short.signals()
    with pytest.raises(ValueError, match="formation months of the development period"):
        short.signals(months=[Month(2018, 12).index])
    with pytest.raises(ValueError, match="formation months"):
        short.signals(months=[])


def _copied_listing(short: Done, folder: Path, **changes: dict[str, Any]) -> Path:
    folder.mkdir(exist_ok=True)
    for name, change in {"signals": {}, **changes}.items():
        (folder / f"{name}.json").write_text(json.dumps({**short.listing(), **change}))
    return folder


def test_an_arm_is_looked_for_in_signals_json_and_then_in_variants_json(
    short: Done, tmp_path: Path
) -> None:
    listing = short.listing()
    stages = {"variant-signals": listing["stages"]["signals"]}
    folder = _copied_listing(
        short,
        tmp_path / "results",
        variants={"stages": stages, "signals": {"m1-huber/b": "variant-signals"}},
    )
    where = {"listing_dir": folder, "job_dir": short.job}
    assert run_signals.stage("variant-signals", "development", **where)[0].name == "signals"
    # Listed in variants.json, so its units are looked for: none was computed.
    with pytest.raises(checkpoint.Missing, match="m1-huber"):
        run_signals.load_signals("m1-huber", "b", "development", months=[FIRST], **where)
    with pytest.raises(ValueError, match="no signals of 'm1/b'"):
        run_signals.load_signals("m1", "b", "development", **where)
    with pytest.raises(ValueError, match="no signals of arm 'm1' under protocol"):
        run_signals.load_signals("m1", "month", "development", **where)
    with pytest.raises(ValueError, match="is in no listing"):
        run_signals.stage("tune-m1", "development", **where)


def test_a_stage_in_both_listings_is_that_of_signals_json(short: Done, tmp_path: Path) -> None:
    stages = short.listing()["stages"]
    other = {**stages["inputs"], "key": {**stages["inputs"]["key"], "commit": "other"}}
    folder = _copied_listing(
        short, tmp_path / "results", variants={"stages": {"inputs": other}, "signals": {}}
    )
    where = {"listing_dir": folder, "job_dir": short.job}
    assert run_signals.stage("inputs", "development", **where)[1].commit == COMMIT
    assert run_signals.load_inputs("development", **where).keys.height == _bonds().height


@pytest.mark.parametrize("root", ["/somewhere/run/signals", "../../run/signals"])
def test_a_root_that_leaves_the_out_folder_is_refused(
    root: str, short: Done, tmp_path: Path
) -> None:
    stages = short.listing()["stages"]
    changed = {**stages, "signals": {**stages["signals"], "root": root}}
    folder = _copied_listing(short, tmp_path / "results", signals={"stages": changed})
    with pytest.raises(ValueError, match="relative to the out folder"):
        run_signals.load_signals(
            "l0", "b", "development", months=SOME, listing_dir=folder, job_dir=short.job
        )


def test_a_listing_of_the_other_period_is_refused(short: Done, tmp_path: Path) -> None:
    folder = _copied_listing(short, tmp_path / "results", signals={"period": "holdout"})
    with pytest.raises(ValueError, match="made for the holdout period"):
        run_signals.load_inputs("development", listing_dir=folder, job_dir=short.job)


# --- L1, M1 and M2 ------------------------------------------------------------


def _run_models(
    job: Path,
    months: Sequence[int] = MONTHS,
    models: Sequence[common.ModelName] = TUNED,
    how: str = "none",
    threads: int = 1,
) -> int:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(run_signals, "load_config", lambda: SHORT)
        patch.setenv("CVML_THREADS", str(threads))
        worker = _worker(how, 0, job / "marker")
        return _run(job, months, models=models, net_device="cpu", worker=worker)


def _stage_units(job: Path, models: Sequence[str] = TUNED) -> dict[str, dict[str, Any]]:
    """The tables of every finished unit of every stage after ``inputs``."""
    stages = [f"{kind}-{model}" for kind in ("tune", "signals") for model in models]
    found = {}
    for stage in ("signals", *stages):
        root = job / "run" / stage
        for mark in sorted(root.rglob(checkpoint.MARK)):
            unit = mark.parent
            if not unit.name.startswith("."):
                found[f"{stage}:{unit.relative_to(root).as_posix()}"] = {
                    path.stem: pl.read_parquet(path) for path in sorted(unit.glob("*.parquet"))
                }
    return found


def _assert_units_equal(found: dict[str, Any], wanted: dict[str, Any]) -> None:
    for name, tables in found.items():
        for table, values in tables.items():
            assert_frame_equal(values, wanted[name][table], check_exact=True)


@pytest.fixture(scope="module")
def tuned(tmp_path_factory: pytest.TempPathFactory) -> Done:
    """Every model on three formation months, in one process."""
    job = _job(tmp_path_factory.mktemp("tuned"))
    assert _run_models(job) == 0
    return _done(job)


def test_C50_every_model_and_protocol_signals_every_eligible_bond(tuned: Done) -> None:
    where = {"listing_dir": tuned.results, "job_dir": tuned.job}
    bonds = tuned.signals(months=MONTHS).select("cusip", "month")
    assert_frame_equal(
        bonds,
        _bonds()
        .filter("eligible", pl.col("month").is_in(MONTHS))
        .select("cusip", "month")
        .sort("cusip", "month"),
    )
    for model in TUNED:
        for protocol in PROTOCOLS:
            found = run_signals.load_signals(model, protocol, "development", months=MONTHS, **where)
            assert_frame_equal(found.select("cusip", "month"), bonds)
            assert found["signal"].is_finite().all()

    fit = pl.read_csv(tuned.results / "fit.csv")
    arms = [("l0", "month"), *((m, p) for m in TUNED for p in PROTOCOLS)]
    assert fit.select("arm", "protocol").unique(maintain_order=True).rows() == arms
    assert fit.group_by("arm", "protocol").agg(pl.col("rows").sum())["rows"].n_unique() == 1

    listing = tuned.listing()
    signals = {f"{m}/{p}": f"signals-{m}" for m in TUNED for p in PROTOCOLS}
    assert listing["signals"] == {"l0/month": "signals", **signals}
    assert listing["trials"] == {model: f"tune-{model}" for model in TUNED}
    assert set(listing["stages"]) == {"inputs", "signals", *signals.values()} | set(
        listing["trials"].values()
    )
    for name, entry in listing["stages"].items():
        assert entry["root"] == f"t18a/{COMMIT}/run/{name}"
    assert str(tuned.job) not in (tuned.results / "signals.json").read_text()
    # January and July 2007 and January 2008, in each universe.
    for model in TUNED:
        assert len(list((tuned.job / "run" / f"tune-{model}").rglob(checkpoint.MARK))) == 3 * 2 * 3


@pytest.mark.parametrize("model", TUNED)
def test_every_unit_is_what_the_same_fit_gives_on_inputs_held_in_memory(
    model: common.ModelName, tuned: Done, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With and without the shared, memory-mapped copy; with the settings chosen by hand."""
    monkeypatch.setenv("CVML_THREADS", "1")
    monkeypatch.setattr(xgb, "SPACE", SMALL_TREES)
    monkeypatch.setattr(mlp, "SPACE", SMALL_NET)
    bonds, ranks = _bonds(), build.linear_inputs(_features())
    keys = bonds.select(tune.KEY_COLUMNS)
    y = common.target(bonds).to_numpy()
    X = {
        "l1": lambda: linear.l1_design(ranks),
        "m1": lambda: build.tree_inputs(_features()).to_numpy(),
        "m2": lambda: mlp.design(ranks),
    }[model]()
    stored = _stage_units(tuned.job)
    key = checkpoint.Key(**tuned.listing()["stages"][f"tune-{model}"]["key"])

    def slope(universe: str, date: int) -> float | None:
        if model != "m2":
            return None
        study = tune.Study("l1", "l1", universe, date)
        root = tuned.job / "run" / "tune-l1"
        best = tune.load_trials(study, key, root, SHORT).sort("loss", "trial").row(0, named=True)
        return CONFIG.models.huber_k * 1.4826 * best["median_abs_residual"]

    # A trial of every study.
    studies = [
        dataclasses.replace(study, huber_slope=slope(study.universe, study.month), device="cpu")
        for study in run_signals.studies(model, "development", SHORT, MONTHS)
    ]
    units = [Unit(study.unit_name(i), key) for study in studies for i in range(3)]
    tune.tune(studies, lambda study: (keys, X, y), units, tmp_path, tmp_path, SHORT)
    for unit in units:
        trial = checkpoint.load_unit(tmp_path / unit.name, key)
        _assert_units_equal({f"tune-{model}:{unit.name}": trial}, stored)

    month = keys["month"].to_numpy()
    for protocol, universe, formation in [
        ("a", "ig", MONTHS[0]),
        ("a", "hy", MONTHS[2]),
        ("b", "ig", MONTHS[2]),
        ("b", "hy", MONTHS[0]),
    ]:
        date = common.retuning_date(formation, protocol, CONFIG)  # type: ignore[arg-type]
        study = tune.Study(model, model, universe, date)
        trials = tune.load_trials(study, key, tuned.job / "run" / f"tune-{model}", SHORT)
        settings = tune.chosen(trials, model)[0]
        rows = common.in_play(keys, universe)
        text = run_signals.month_text(formation)
        if protocol == "a":
            year = [
                m
                for m in run_signals.formation_months("development")
                if (m - 1) // 12 == (formation - 1) // 12
            ]
            splits = list(protocol_a(keys, rows, year, CONFIG))
            seed_text = f"a/{universe}/{text[:4]}"
        else:
            splits = list(protocol_b(keys, rows, [formation], CONFIG))
            seed_text = f"b/{universe}/{text}"
        direct = common.fit_splits(
            model,
            X,
            y,
            splits,
            settings,
            unit=seed_text,
            base_seed=CONFIG.base_seed,
            loss="huber" if model == "m2" else "squared",
            huber_slope=slope(universe, date),
            seeds=2 if model == "m2" else 1,
            device="cpu",
        )
        direct = direct.filter(pl.Series(month[direct["row"].to_numpy()] == formation))
        unit = stored[f"signals-{model}:{model}/{protocol}/{universe}/{text}"]
        direct = direct.sort("row", "assignment", "seed")
        assert_frame_equal(
            unit["scores"],
            direct.select(
                bonds["cusip"].gather(direct["row"]).alias("cusip"),
                "assignment",
                "fold",
                "seed",
                "predicted",
            ),
            check_exact=True,
        )
        # Every bond once per assignment and seed, and the signal is what is left of y.
        each = {"a": 1, "b": 5}[protocol] * (2 if model == "m2" else 1)
        now = np.flatnonzero(rows & (month == formation))
        assert unit["scores"].height == each * now.size
        mean = direct.group_by("row").agg(pl.col("predicted").mean()).sort("row")
        assert_frame_equal(
            unit["signal"],
            pl.DataFrame(
                {
                    "cusip": bonds["cusip"].gather(now),
                    "month": pl.Series([formation] * now.size, dtype=pl.Int64),
                    "signal": y[now] - mean["predicted"].to_numpy(),
                }
            ),
            abs_tol=1e-12,
            rel_tol=0,
        )


def test_a_pool_gives_the_same_units_with_one_thread_per_library(
    tuned: Done, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in THREADS:
        monkeypatch.setenv(name, "7")
    job = _job(tmp_path)
    assert _run_models(job, how="pools", threads=2) == 0
    seen = {path.name: path.read_text() for path in (job / "marker").parent.glob("marker.*")}
    pooled = [f"{kind}-{model}" for kind in ("tune", "signals") for model in ("l1", "m1")]
    assert seen == {f"marker.{stage}": "1 1 1" for stage in pooled}
    found, wanted = _stage_units(job), _stage_units(tuned.job)
    assert found.keys() == wanted.keys()
    _assert_units_equal(found, wanted)


def test_C97_a_month_computed_alone_is_what_it_is_in_a_longer_run(
    tuned: Done, tmp_path: Path
) -> None:
    """Under protocol A too: the fit is that of the year, whatever months are asked for."""
    job = _job(tmp_path)
    assert _run_models(job, [MONTHS[2]]) == 0
    found = _stage_units(job)
    assert len([name for name in found if "/a/" in name]) == 2 * len(TUNED)
    _assert_units_equal(found, _stage_units(tuned.job))


# --- kill and resume the tuned models -------------------------------------------


@cache
def _unbroken(models: tuple[common.ModelName, ...]) -> tuple[dict[str, Any], str, str]:
    with tempfile.TemporaryDirectory() as folder:
        job = _job(Path(folder))
        assert _run_models(job, MONTHS[:1], models) == 0
        results = job / "results" / "dev"
        return (
            _stage_units(job, models),
            (results / "fit.csv").read_text(),
            (results / "signals.json").read_text(),
        )


def _stopped_and_resumed(
    mode: str, stage: str, after: int, models: tuple[common.ModelName, ...]
) -> None:
    with tempfile.TemporaryDirectory() as folder:
        job = _job(Path(folder))
        how = f"{mode}@{stage}@{after}"
        assert _run_models(job, MONTHS[:1], models, how) == (1 if mode == "fail" else 0)
        assert (job / "marker").exists()
        # A killed write leaves a folder that is not the unit, and is never read.
        left = list((job / "run" / stage).rglob(".tmp-*"))
        assert bool(left) == (mode != "fail")
        assert any(list(folder.glob("*.parquet")) for folder in left) == (mode == "half")
        if mode == "fail":
            assert _run_models(job, MONTHS[:1], models) == 0
        units, fit, listing = _unbroken(models)
        found = _stage_units(job, models)
        assert found.keys() == units.keys()
        _assert_units_equal(found, units)
        assert (job / "results" / "dev" / "fit.csv").read_text() == fit
        assert (job / "results" / "dev" / "signals.json").read_text() == listing


@settings(max_examples=10, deadline=None, derandomize=True)
@given(
    mode=st.sampled_from(["kill", "half", "fail"]),
    stage=st.sampled_from(["tune-l1", "signals-l1"]),
    after=st.integers(0, 3),  # the fits stage has 4 units, a study 3 trials
)
def test_C49_C74_wherever_a_worker_of_a_model_stops_the_result_is_the_same(
    mode: str, stage: str, after: int
) -> None:
    _stopped_and_resumed(mode, stage, after, ("l1",))


@pytest.mark.parametrize("mode", ["kill", "half"])
@pytest.mark.parametrize("model", TUNED[1:])
@pytest.mark.parametrize("kind", ["tune", "signals"])
def test_C49_C74_a_killed_worker_of_the_trees_or_the_net_is_replaced(
    kind: str, model: common.ModelName, mode: str
) -> None:
    _stopped_and_resumed(mode, f"{kind}-{model}", 1, ("l1", model))


def test_an_interrupted_run_ends_the_stage_beside_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid_file = tmp_path / "pid"
    command = list(_worker("sleep", 0, pid_file))
    key = checkpoint.Key(COMMIT, "s", "i", "f")
    beside = run_signals._Call("beside", [Unit("u", key)], command, tmp_path / "beside")

    def interrupted(*args: Any, **options: Any) -> int:
        while not (pid_file.exists() and pid_file.read_text()):
            time.sleep(0.05)
        raise KeyboardInterrupt

    # Only this process: the one beside imports the module anew.
    monkeypatch.setattr(run_signals, "supervise", interrupted)
    started = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        run_signals._together([beside], [beside])
    assert time.monotonic() - started < 60  # it did not wait out the worker's sleep
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid_file.read_text()), 0)


def test_a_stage_that_fails_beside_another_fails_the_run(tmp_path: Path) -> None:
    command = [sys.executable, "-c", "raise SystemExit(3)"]
    key = checkpoint.Key(COMMIT, "s", "i", "f")
    beside = run_signals._Call("beside", [Unit("u", key)], command, tmp_path / "beside")
    assert run_signals._together([], [beside]) == 1


# --- the units of the other models -------------------------------------------


def test_the_units_of_every_model_for_both_periods(monkeypatch: pytest.MonkeyPatch) -> None:
    development = [run_signals.month_text(m) for m in run_signals.formation_months("development")]
    holdout = [run_signals.month_text(m) for m in run_signals.formation_months("holdout")]
    assert (development[0], development[-1], len(development)) == ("2007-12", "2018-11", 132)
    assert (holdout[0], holdout[-1], len(holdout)) == ("2018-12", "2025-10", 83)

    for model in ("l1", "m1", "m2"):
        found = run_signals.studies(model, "development")
        # 2007-01 for protocol A, then each January and July from 2007-07 to 2018-07.
        dates = [run_signals.month_text(s.month) for s in found if s.universe == "ig"]
        assert dates == [f"{year}-{month}" for year in range(2007, 2019) for month in ("01", "07")]
        assert [s.universe for s in found] == ["ig"] * 24 + ["hy"] * 24
        assert {s.loss for s in found} == {"huber" if model == "m2" else "squared"}
        # Protocol B uses 2018-07 for the signals of 2018-12.
        later = {run_signals.month_text(s.month) for s in run_signals.studies(model, "holdout")}
        assert later == {f"{y}-{m}" for y in range(2018, 2026) for m in ("01", "07")}

        units = run_signals.tuning_units(model, "development")
        assert len(units) == len(set(units)) == 48 * 100
        assert units[0] == f"{model}/ig/2007-01/trial-000"
        assert units[-1] == f"{model}/hy/2018-07/trial-099"
        for protocol in ("a", "b"):
            signals = run_signals.signal_units(model, protocol, "development")
            assert signals == [
                f"{model}/{protocol}/{universe}/{month}"
                for universe in UNIVERSES
                for month in development
            ]
            assert len(run_signals.signal_units(model, protocol, "holdout")) == 2 * 83

    # Some months only need the dates of those months: January for A, July for B.
    some = run_signals.studies("l1", "development", months=[Month(2018, 11).index])
    assert [run_signals.month_text(s.month) for s in some] == ["2018-01", "2018-07"] * 2
    assert len(run_signals.tuning_units("m1", "development", months=[FIRST])) == 2 * 2 * 100

    assert run_signals.signal_units("l0", "b", "development")[0] == "l0/month/ig/2007-12"
    assert run_signals.signal_units("l0", "month", "holdout")[-1] == "l0/month/hy/2025-10"


@pytest.mark.parametrize("text", ["2008-13", "2008-00", "08-01", "2008-1", "2008/01", "x"])
def test_a_month_that_is_not_one_is_refused(text: str) -> None:
    with pytest.raises(ValueError, match="not a month"):
        run_signals.month_index(text)


# --- the pinned raw files -----------------------------------------------------


def test_the_raw_files_are_verified_once_before_the_first_worker(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    order: list[str] = []
    monkeypatch.setattr(manifest, "verify", lambda files, directory: order.append("verify"))

    class Stop(Exception):
        pass

    def load(*args: Any) -> pl.DataFrame:
        order.append("panel")
        raise Stop

    monkeypatch.setattr(panel, "load_panel", load)
    with pytest.raises(Stop):
        run_signals.run("development", job_dir=_job(tmp_path), commit=COMMIT)
    assert order == ["verify", "panel"]


def test_a_raw_file_that_fails_the_check_stops_the_run_before_any_work(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail(files: Any, directory: Path) -> None:
        raise manifest.ManifestError("a raw file is not the pinned one")

    monkeypatch.setattr(manifest, "verify", fail)
    monkeypatch.setattr(panel, "load_panel", lambda *args: pytest.fail("the panel was read"))
    assert run_signals.run("development", job_dir=_job(tmp_path), commit=COMMIT) == 1
    assert "not the pinned one" in capsys.readouterr().err
    assert not (_job(tmp_path) / "run").exists()


def test_one_path_without_the_other_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="both panel_file and stock_file"):
        run_signals.run("development", job_dir=tmp_path, commit=COMMIT, panel_file=_files().panel)


# --- threads ------------------------------------------------------------------


def test_a_pool_of_a_signal_stage_starts_with_one_thread_per_library(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in THREADS:
        monkeypatch.setenv(name, "7")
    seen = tmp_path / "seen.json"
    assert _run(_job(tmp_path), [FIRST], worker=_worker("threads", 0, seen)) == 0
    assert json.loads(seen.read_text()) == {"signals": ["1", "1", "1"]}


# --- kill and resume ----------------------------------------------------------


def _worker(how: str, after: int, marker: Path) -> tuple[str, ...]:
    return (sys.executable, __file__, how, str(after), str(marker))


def test_C49_a_worker_killed_halfway_is_replaced_and_the_result_is_the_same(
    short: Done, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    job = _job(tmp_path)
    assert _run(job, worker=_worker("kill", 3, tmp_path / "died")) == 0
    said = capfd.readouterr().out
    assert (tmp_path / "died").exists()
    assert "crashed before complete" in said
    assert "trust check: l0/month/ig/2008-02 agrees" in said
    record = json.loads((job / "run" / "signals" / "run.json").read_text())
    assert record["crashed_before_complete"] == 1
    assert [w["units_requested"] for w in record["workers"] if w["kind"] == "compute"] == [8, 5]
    _assert_same_units(job, short.job)
    assert_frame_equal(_done(job).signals(months=SOME), short.signals(months=SOME))


def test_C49_a_run_that_stopped_halfway_resumes_and_computes_only_the_rest(
    short: Done, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    job = _job(tmp_path)
    assert _run(job, worker=_worker("fail", 3, tmp_path / "failed")) == 1
    assert "failed with exit code 1" in capfd.readouterr().out
    assert len(_unit_tables(job)) == 3
    assert not (job / "results").exists()
    before = {p: p.stat().st_mtime_ns for p in (job / "run").rglob(checkpoint.MARK)}

    assert _run(job) == 0
    said = capfd.readouterr().out
    assert "1 units, 1 already complete" in said  # the inputs
    assert "8 units, 3 already complete" in said
    assert before == {p: p.stat().st_mtime_ns for p in before}
    _assert_same_units(job, short.job)
    assert (job / "results" / "dev" / "fit.csv").read_bytes() == (
        short.results / "fit.csv"
    ).read_bytes()


@settings(max_examples=12, deadline=None, derandomize=True)
@given(how=st.sampled_from(["kill", "fail"]), after=st.integers(0, len(UNIVERSES) * len(SOME) - 1))
def test_C49_wherever_the_worker_stops_the_resumed_run_equals_an_unbroken_one(
    how: str, after: int
) -> None:
    with tempfile.TemporaryDirectory() as folder:
        job, unbroken = _job(Path(folder) / "stopped"), _job(Path(folder) / "unbroken")
        assert _run(unbroken) == 0
        first = _run(job, worker=_worker(how, after, Path(folder) / "marker"))
        assert first == (0 if how == "kill" else 1)
        if first:
            assert _run(job) == 0
        _assert_same_units(job, unbroken)
        for name in ("fit.csv", "signals.json"):
            results = [(j / "results" / "dev" / name).read_bytes() for j in (job, unbroken)]
            assert results[0] == results[1]


@settings(
    max_examples=25,
    deadline=None,
    derandomize=True,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(order=st.randoms(use_true_random=False), share=st.floats(0.05, 1.0))
def test_fit_table_does_not_depend_on_the_order_of_its_rows(
    short: Done, order: Any, share: float
) -> None:
    inputs = run_signals.load_inputs("development", listing_dir=short.results, job_dir=short.job)
    signals = short.signals(months=SOME)
    rows = order.sample(range(signals.height), max(1, int(share * signals.height)))
    mixed = run_signals.fit_table(signals[rows], inputs, "l0", "month")
    assert_frame_equal(mixed, run_signals.fit_table(signals[sorted(rows)], inputs, "l0", "month"))
    assert mixed["rows"].sum() == len(rows)


def test_fit_table_refuses_a_signal_without_a_target(short: Done) -> None:
    inputs = run_signals.load_inputs("development", listing_dir=short.results, job_dir=short.job)
    stranger = pl.DataFrame({"cusip": ["nobody"], "month": [SOME[0]], "signal": [0.1]})
    with pytest.raises(calendar.RowAccountError, match="1 signals have no target"):
        run_signals.fit_table(stranger, inputs, "l0", "month")


@pytest.mark.parametrize("changed", ["settings", "commit", "input"])
def test_C49_resume_with_something_changed_is_refused(
    changed: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    job = _job(tmp_path)
    assert _run(job, [FIRST]) == 0
    before = {p: p.stat().st_mtime_ns for p in (job / "run").rglob(checkpoint.MARK)}
    capfd.readouterr()
    files, options = _files(), {}
    if changed == "settings":
        # A record of an opened holdout names the settings it was made with.
        monkeypatch.setattr(calendar, "HOLDOUT_RECORD", tmp_path / "HOLDOUT_OPENED.json")
        monkeypatch.setattr(calendar, "settings_hash", lambda: "other settings")
        name, code = "settings_hash", _run(job, [FIRST])
    elif changed == "commit":
        name = "commit"
        code = run_signals.run(
            "development",
            job_dir=job,
            commit="0ther0000000",
            months=[FIRST],
            panel_file=files.panel,
            stock_file=files.stock,
            derived=files.derived,
        )
    else:
        stock = tmp_path / "stock.parquet"
        pl.read_parquet(files.stock).head(-1).write_parquet(stock)
        options["stock"] = stock
        name = "input_hash"
        code = run_signals.run(
            "development",
            job_dir=job,
            commit=COMMIT,
            months=[FIRST],
            panel_file=files.panel,
            stock_file=stock,
            derived=files.derived,
        )
    said = capfd.readouterr().out
    assert code == 1
    assert f"made with another {name}; refusing to use or replace it" in said
    assert before == {p: p.stat().st_mtime_ns for p in before}


def _stopping(mode: str, stage: str, after: int, marker: Path) -> None:
    """Die, or fail, at the ``after``-th unit of ``stage``: before it, or in the middle."""
    write, units = checkpoint._write_table, [0]

    def write_table(folder: Path, name: str, table: pl.DataFrame) -> Any:
        first = stage in folder.parts and name in ("trial", "scores")
        here = first and units[0] == after and not marker.exists()
        units[0] += first
        if here and mode != "half":
            marker.touch()
            if mode == "kill":
                os.kill(os.getpid(), signal.SIGKILL)
            raise RuntimeError("planted failure")
        written = write(folder, name, table)
        if here:  # one of the two tables is on the disk
            marker.touch()
            os.kill(os.getpid(), signal.SIGKILL)
        return written

    checkpoint._write_table = write_table


def _noting_pools(marker: Path, spec: str) -> None:
    """Note the thread variables as they are when a pool is started."""
    stage = json.loads(spec)

    def noting(function: Any, items: Any, processes: int) -> Any:
        kind = {"tune": "tune", "fits": "signals"}[stage["stage"]]
        seen = " ".join(str(os.environ.get(name)) for name in THREADS)
        marker.with_name(f"{marker.name}.{kind}-{stage['model']}").write_text(seen)
        return pool_map(function, items, processes)

    run_signals.pool_map = tune.pool_map = noting


if __name__ == "__main__":
    how, after, marker = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
    written: list[Path] = []
    write = run_signals.write_unit

    def write_some(folder: Path, key: checkpoint.Key, tables: Any) -> None:
        if how == "threads":
            if "signals" in folder.parts and not marker.exists():
                children = pool_map(os.getenv, THREADS, 2)
                marker.write_text(json.dumps({"signals": children}))
        elif "signals" in folder.parts and len(written) == after and not marker.exists():
            marker.touch()
            if how == "kill":
                os.kill(os.getpid(), signal.SIGKILL)
            raise RuntimeError("planted failure")
        written.append(folder)
        write(folder, key, tables)

    if how == "sleep":
        marker.write_text(str(os.getpid()))
        time.sleep(600)
    elif how == "pools":
        _noting_pools(marker, sys.argv[5])
    elif how == "closed":
        calendar.HOLDOUT_RECORD = marker  # not there
    elif "@" in how:
        mode, stage, number = how.split("@")
        _stopping(mode, stage, int(number), marker)
    elif how != "none":
        run_signals.write_unit = write_some
    sys.exit(run_signals.main(sys.argv[4:]))
