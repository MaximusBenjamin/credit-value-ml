"""The run code on the real panel: the inputs and L0 for one month. No return is used.

Runs in a box job, where ``CVML_ROOT`` is set; without it these tests are
skipped. L1, M1 and M2 are not fitted here.
"""

import json
import os
import resource
import time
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
from cvml.models import common, linear

CONFIG = load_config()
pytestmark = pytest.mark.skipif(not os.environ.get("CVML_ROOT"), reason="CVML_ROOT is not set")

# The first formation month of the development period.
MONTH = CONFIG.periods.development.first.index - 1
UNIVERSES = ("ig", "hy")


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
