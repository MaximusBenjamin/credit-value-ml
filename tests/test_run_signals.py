"""The run code on the artificial panel: C20, C49 and C50 for L0.

The artificial panel runs from 2002-08 to 2019-03, so it has holdout months that
must not show. Run as a script, this file is a worker that dies or fails after
some units, or records the thread variables a pool of its stage would see.
"""

import argparse
import json
import os
import signal
import sys
import tempfile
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
from cvml.models import common, linear, tune
from cvml.supervise import pool_map
from cvml.synthetic import SyntheticSettings, generate

CONFIG = load_config()
COMMIT = "c0ffee000000"
WORLD = SyntheticSettings(n_issuers=60, n_months=200, first_month=Month(2002, 8))
FIRST, LAST = Month(2007, 12).index, Month(2018, 11).index
SOME = [Month(2007, 12).index + i for i in range(4)]  # 2007-12 to 2008-03
UNIVERSES = ("ig", "hy")
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "POLARS_MAX_THREADS")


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
    assert _run(job, None) == 0
    return _done(job)


@pytest.fixture(scope="module")
def short(tmp_path_factory: pytest.TempPathFactory) -> Done:
    """Four formation months."""
    job = _job(tmp_path_factory.mktemp("short"))
    assert _run(job) == 0
    return _done(job)


# --- C50: every eligible bond has a signal -----------------------------------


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


# --- C20: the holdout ---------------------------------------------------------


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
    call: str, short: Done, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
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
    fields = {"commit": "c", "opened_at": "now", "approved_by": "planner"}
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


# --- C49: kill and resume -----------------------------------------------------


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

    run_signals.write_unit = write_some
    sys.exit(run_signals.main(sys.argv[4:]))
