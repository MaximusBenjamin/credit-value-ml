"""The run code on the real panel, without any return.

Runs in a box job, where ``CVML_ROOT`` is set; without it these tests are
skipped. The quick tests make the inputs and L0 for one month. With
``CVML_REAL_RUN`` set, in a job started with ``--gpu --heavy``, every model and
stage runs for the last formation month of the development period, which takes
hours; it reports the time and memory of each stage and recomputes some units
(C97).
"""

import json
import os
import resource
import subprocess
import sys
import threading
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from cvml import checkpoint, run_signals
from cvml.config import load_config
from cvml.data import calendar, equity, panel
from cvml.features import build
from cvml.models import common, linear, tune
from cvml.supervise import Unit

CONFIG = load_config()
pytestmark = pytest.mark.skipif(not os.environ.get("CVML_ROOT"), reason="CVML_ROOT is not set")

# The first formation month of the development period.
MONTH = CONFIG.periods.development.first.index - 1
# The last one: late windows hold the most rows.
LATE = CONFIG.periods.development.last.index - 1
UNIVERSES = ("ig", "hy")
# A worker whose holdout is closed: it builds the inputs in a process of its own.
CLOSED_WORKER = """
import sys
from pathlib import Path
from cvml import run_signals
from cvml.data import calendar
calendar.HOLDOUT_RECORD = Path(sys.argv[1])
sys.exit(run_signals.main(sys.argv[2:]))
"""
full_run = pytest.mark.skipif(
    "CVML_REAL_RUN" not in os.environ or not os.environ.get("CVML_GPU_FRACTION"),
    reason="set CVML_REAL_RUN in a --gpu --heavy job: every model for one month, hours",
)


class Done(NamedTuple):
    job: Path
    results: Path
    seconds: float


@pytest.fixture(scope="module")
def done(tmp_path_factory: pytest.TempPathFactory) -> Done:
    """One month, run into a job folder of its own, on the pinned raw files."""
    root = tmp_path_factory.mktemp("job")
    job = root / "out" / "t18a" / os.environ["CVML_COMMIT"][:12]
    job.mkdir(parents=True)
    start = time.monotonic()
    code = run_signals.run(
        "development",
        job_dir=job,
        commit=os.environ["CVML_COMMIT"],
        months=[MONTH],
        derived=root / "derived",
        worker=(sys.executable, "-c", CLOSED_WORKER, str(root / "HOLDOUT_OPENED.json")),
        models=(),
    )
    assert code == 0
    return Done(job, job / "results" / "dev", time.monotonic() - start)


@pytest.fixture(scope="module")
def bonds(done: Done) -> pl.DataFrame:
    derived = done.job.parents[2] / "derived"
    return panel.load_panel(derived=derived, commit=os.environ["CVML_COMMIT"])


def test_real_C50_every_eligible_bond_of_one_month_has_the_l0_signal(
    done: Done, bonds: pl.DataFrame
) -> None:
    where = {"listing_dir": done.results, "job_dir": done.job}
    signals = run_signals.load_signals("l0", "b", "development", months=[MONTH], **where)
    wanted = bonds.filter("eligible", pl.col("month") == MONTH)
    assert_frame_equal(
        signals.select("cusip", "month"), wanted.select("cusip", "month").sort("cusip")
    )

    # Against L0 fitted straight from the feature table.
    features = build.build_features(bonds, equity.load_stock())
    design, y = linear.l0_design(features), common.target(bonds).to_numpy()
    fit = pl.read_csv(done.results / "fit.csv")
    for universe in UNIVERSES:
        rows = common.in_play(bonds, universe) & (bonds["month"].to_numpy() == MONTH)
        now = np.flatnonzero(rows)
        fitted = linear.L0().fit(design[now], y[now], np.ones(now.size)).predict(design[now])
        direct = pl.DataFrame({"cusip": bonds["cusip"].gather(now), "direct": y[now] - fitted})
        joined = direct.join(signals, on="cusip", validate="1:1")
        assert joined.height == now.size
        gap = float((joined["signal"] - joined["direct"]).abs().max())
        r2 = 1 - np.sum((y[now] - fitted) ** 2) / np.sum((y[now] - y[now].mean()) ** 2)
        row = fit.filter(universe=universe).row(0, named=True)
        print(
            f"\nL0 {universe} {run_signals.month_text(MONTH)}: {now.size} bonds with a signal, "
            f"R2 {r2:.4f} (fit.csv {row['r2']:.4f}), mse {row['mse']:.5f}, "
            f"largest difference from the direct fit {gap:.1e}"
        )
        assert gap < 1e-9
        assert row["rows"] == now.size
        assert row["r2"] == pytest.approx(r2, abs=1e-9)
    assert len(signals) == fit["rows"].sum()


def test_real_inputs_hold_every_row_and_no_return(done: Done, bonds: pl.DataFrame) -> None:
    inputs = run_signals.load_inputs("development", listing_dir=done.results, job_dir=done.job)
    assert inputs.keys.height == bonds.height
    columns = [*inputs.keys.columns, *inputs.target.columns, *inputs.tree.columns]
    columns += inputs.linear.columns
    assert not set(columns) & {*calendar.RETURN_COLUMNS, "ret_type"}
    after = inputs.keys["month"] > CONFIG.periods.development.last.index
    assert inputs.target.filter(after).null_count().row(0) == (after.sum(),) * 2
    size = sum(p.stat().st_size for p in (done.job / "run" / "inputs").rglob("*.parquet"))
    peak = max(
        resource.getrusage(who).ru_maxrss
        for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)
    )
    print(
        f"\ninputs: {inputs.keys.height} rows, {len(columns)} columns, {size / 1e6:.0f} MB; "
        f"{int(after.sum())} rows after development, all without y and cs\n"
        f"run of one month: {done.seconds:.0f} s; peak memory {peak / 1024**2:.1f} GB"
    )


def test_real_signals_json_reads_back_and_holds_no_absolute_path(done: Done) -> None:
    text = (done.results / "signals.json").read_text()
    print(f"\n{text}")
    listing = json.loads(text)
    assert [entry["root"] for entry in listing["stages"].values()] == [
        f"t18a/{os.environ['CVML_COMMIT'][:12]}/run/{name}" for name in ("inputs", "signals")
    ]
    assert str(done.job) not in text and os.environ["CVML_ROOT"] not in text
    assert "/home/" not in text and '"/' not in text
    root, key = run_signals.stage(
        "signals", "development", listing_dir=done.results, job_dir=done.job
    )
    assert key == checkpoint.Key(**listing["stages"]["signals"]["key"])
    units = run_signals.signal_units("l0", "month", "development", months=[MONTH])
    assert all((root / unit / checkpoint.MARK).exists() for unit in units)


# --- every model and stage, one late month ------------------------------------


def _sample_memory(samples: list[tuple[datetime, int, int]], stop: threading.Event) -> None:
    """Once a second, what the job holds: all of it, and without files it can drop."""
    group = Path("/proc/self/cgroup").read_text().strip().split("::")[1]
    folder = Path("/sys/fs/cgroup" + group)
    while not stop.wait(1.0):
        stat = dict(line.split() for line in (folder / "memory.stat").read_text().splitlines())
        total = int((folder / "memory.current").read_text())
        samples.append((datetime.now(UTC), total, int(stat["anon"]) + int(stat["shmem"])))


@pytest.fixture(scope="module")
def late() -> Done:
    """The command line for one late month, into this job's folder, where it stays."""
    job = Path(os.environ["CVML_OUT"])
    samples: list[tuple[datetime, int, int]] = []
    stop = threading.Event()
    sampler = threading.Thread(target=_sample_memory, args=(samples, stop))
    sampler.start()
    start = time.monotonic()
    try:
        assert run_signals.main(["--month", run_signals.month_text(LATE)]) == 0
    finally:
        stop.set()
        sampler.join()
    seconds = time.monotonic() - start

    print(f"\nrun of {run_signals.month_text(LATE)}: {seconds:.0f} s")
    print("stage: seconds, peak memory of the job while it ran (all, not droppable), crashes")
    for record_file in sorted((job / "run").glob("*/run.json"), key=os.path.getmtime):
        record = json.loads(record_file.read_text())
        begin = min(datetime.fromisoformat(w["start"]) for w in record["workers"])
        end = max(datetime.fromisoformat(w["end"]) for w in record["workers"])
        held = [(total, kept) for when, total, kept in samples if begin <= when <= end]
        peak = [max((value[i] for value in held), default=0) / 1024**3 for i in (0, 1)]
        print(
            f"  {record_file.parent.name}: {(end - begin).total_seconds():.0f} s, "
            f"{peak[0]:.1f} GB, {peak[1]:.1f} GB, {record['crashed_before_complete']}"
        )
    print(f"  whole job: {max(s[1] for s in samples) / 1024**3:.1f} GB")
    return Done(job, job / "results" / "dev", seconds)


@full_run
def test_real_every_model_and_stage_for_one_late_month(late: Done) -> None:
    where = {"listing_dir": late.results, "job_dir": late.job}
    inputs = run_signals.load_inputs("development", **where)
    wanted = inputs.keys.filter("eligible", pl.col("month") == LATE).select("cusip", "month")
    for model in run_signals.MODELS:
        root, key = run_signals.stage(f"tune-{model}", "development", **where)
        for study in run_signals.studies(model, "development", months=[LATE]):
            trials = tune.load_trials(study, key, root, CONFIG)
            assert trials["trial"].to_list() == list(range(CONFIG.models.tuning_trials))
            settings, edges = tune.chosen(trials, model)
            ends = [
                checkpoint.read_mark(root / unit.name, key).finished_ns  # type: ignore[union-attr]
                for unit in study.units(key, CONFIG)
            ]
            # From the first finished trial to the last: 99 of the 100.
            seconds = (ends[-1] - ends[0]) / 1e9 * len(ends) / (len(ends) - 1)
            threshold = ""
            if model == "l1":
                value = tune.huber_threshold(study.universe, study.month, key, root, CONFIG)
                threshold = f", Huber threshold {value:.3f}"
            print(
                f"\n{study.name}: {seconds:.0f} s for its trials, rows {trials['rows'][0]}, "
                f"best loss {trials['loss'].min():.5f}, diverged {trials['diverged'].sum()}"
                f"{threshold}\n  chosen {settings}\n  at the edge {edges}"
            )
        for protocol in ("a", "b"):
            signals = run_signals.load_signals(
                model, protocol, "development", months=[LATE], **where
            )
            assert_frame_equal(signals.select("cusip", "month"), wanted.sort("cusip"))
    print((late.results / "fit.csv").read_text())
    print((late.results / "signals.json").read_text())


def _again(late: Done, model: str, units: list[str], threads: int, scratch: Path) -> None:
    """Compute signal units once more, in a new process, into ``scratch``."""
    where = {"listing_dir": late.results, "job_dir": late.job}

    def stored(name: str) -> list[object]:
        root, key = run_signals.stage(name, "development", **where)
        return [str(root), asdict(key)]

    spec = {
        "stage": "fits",
        "model": model,
        "period": "development",
        "inputs": stored("inputs"),
        "tuned": stored(f"tune-{model}"),
        "l1": stored("tune-l1"),
        "device": "cuda" if model == "m2" else "cpu",
    }
    root, key = run_signals.stage(f"signals-{model}", "development", **where)
    scratch.mkdir()
    task = scratch / "task.json"
    asked = [asdict(Unit(name, key)) for name in units]
    task.write_text(json.dumps({"root": str(root), "out": str(scratch), "units": asked}))
    command = [sys.executable, "-m", "cvml.run_signals", "--worker", json.dumps(spec), str(task)]
    subprocess.run(command, env={**os.environ, "CVML_THREADS": str(threads)}, check=True)


@full_run
@pytest.mark.parametrize(
    ("model", "protocol", "others", "threads"),
    [
        # Alone in three new processes, then in a worker that does another unit first.
        *((model, "b", "", threads) for model in ("m1", "m2") for threads in (14, 4, 14)),
        *((model, "b", "hy", 1) for model in ("m1", "m2")),
        # One month under protocol A, alone and with its whole year.
        ("m1", "a", "", 4),
        ("m1", "a", "year", 1),
    ],
)
def test_real_C97_a_unit_computed_again_gives_the_same_numbers(
    late: Done, model: str, protocol: str, others: str, threads: int, tmp_path: Path
) -> None:
    month = run_signals.month_text(LATE)
    name = f"{model}/{protocol}/ig/{month}"
    before = []
    if others == "hy":
        before = [f"{model}/{protocol}/hy/{month}"]
    elif others == "year":
        year = [
            m
            for m in run_signals.formation_months("development")
            if (m - 1) // 12 == (LATE - 1) // 12
        ]
        before = [f"{model}/a/ig/{run_signals.month_text(m)}" for m in year if m != LATE]
    _again(late, model, [*before, name], threads, tmp_path / "again")

    root, key = run_signals.stage(
        f"signals-{model}", "development", listing_dir=late.results, job_dir=late.job
    )
    first = checkpoint.load_unit(root / name, key)["scores"]
    second = checkpoint.load_unit(tmp_path / "again" / name, key)["scores"]
    assert_frame_equal(second.drop("predicted"), first.drop("predicted"))
    difference = float((second["predicted"] - first["predicted"]).abs().max())
    print(
        f"\n{name}, again with {len(before)} other units, CVML_THREADS={threads}: "
        f"{first.height} predictions, largest difference {difference:.1e}"
    )
    assert difference <= 1e-6
