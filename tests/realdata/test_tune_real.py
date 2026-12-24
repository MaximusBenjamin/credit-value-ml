"""Tuning at one retuning date on the real panel, under the supervisor.

Runs in a box job, where ``CVML_ROOT`` is set; without it these tests are
skipped. M1 and M2 are tuned in full only when ``CVML_REAL_TUNING`` is set. The
net needs a job started with ``--gpu``. Only spreads and inputs of months before
2008 are used and no return is printed. Run as a script, this file is the tuning
worker.
"""

import json
import os
import sys
import tempfile
import time
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from cvml import checkpoint
from cvml.config import load_config
from cvml.data import calendar, equity, panel
from cvml.features import build
from cvml.models import common, linear, mlp, tune, xgb
from cvml.supervise import read_task, supervise

CONFIG = load_config()
DATE = CONFIG.periods.development.first.index
UNIVERSES = ("ig", "hy")
pytestmark = pytest.mark.skipif(not os.environ.get("CVML_ROOT"), reason="CVML_ROOT is not set")
full_tuning = pytest.mark.skipif(
    "CVML_REAL_TUNING" not in os.environ, reason="set CVML_REAL_TUNING: tunes in full"
)


@cache
def _array(path: str) -> Any:
    return np.load(path, mmap_mode="r")


@dataclass(frozen=True)
class Inputs:
    """The tables on disk, which every process of the pool reads for itself."""

    folder: Path

    def load(self, study: tune.Study) -> tuple[pl.DataFrame, Any, Any]:
        keys = pl.read_parquet(self.folder / "keys.parquet")
        return (
            keys,
            _array(str(self.folder / f"X-{study.model}.npy")),
            _array(str(self.folder / "y.npy")),
        )


def _studies(arm: str, l1: dict[str, float] | None = None) -> list[tune.Study]:
    model = arm.split("-")[0]
    return [
        tune.Study(
            arm,
            model,  # type: ignore[arg-type]
            universe,
            DATE,
            loss="squared" if l1 is None else "huber",
            huber_slope=None if l1 is None else l1[universe],
        )
        for universe in UNIVERSES
    ]


@pytest.fixture(scope="module")
def work() -> Any:
    """A folder with the inputs, and the finished studies as they are added."""
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        bonds = panel.load_panel(derived=root / "derived", commit=os.environ["CVML_COMMIT"])
        features = build.build_features(bonds, equity.load_stock())
        y = common.target(bonds)
        keys = bonds.select(tune.KEY_COLUMNS)
        ranks = build.linear_inputs(features)
        inputs = root / "inputs"
        inputs.mkdir()
        keys.write_parquet(inputs / "keys.parquet")
        np.save(inputs / "y.npy", y.to_numpy())
        np.save(inputs / "X-l1.npy", linear.l1_design(ranks))
        np.save(inputs / "X-m1.npy", build.tree_inputs(features).to_numpy())
        np.save(inputs / "X-m2.npy", mlp.design(ranks))
        digest = common.folds_digest(keys, CONFIG)
        print(f"\nfolds digest {digest}")

        means = (
            bonds.select("month", "hy", "eligible", y)
            .filter("eligible")
            .group_by("month", "hy")
            .agg(pl.col("y").mean(), pl.len())
        )
        print(f"target: {means.height} month x universe, largest mean {means['y'].abs().max():.1e}")
        assert means["y"].abs().max() < 1e-9

        key = checkpoint.Key(os.environ["CVML_COMMIT"], calendar.settings_hash(), "test", digest)
        yield root, key


def _supervised(arm: str, work: Any, processes: int, l1: dict[str, float] | None = None) -> None:
    root, key = work
    studies = _studies(arm, l1)
    units = [unit for study in studies for unit in study.units(key, CONFIG)]
    spec = root / f"{arm}.json"
    spec.write_text(json.dumps({"arm": arm, "processes": processes, "l1": l1}))
    command = [sys.executable, __file__, str(spec)]
    started = time.monotonic()
    assert supervise(units, command, root / "out", absolute_tolerance=1e-6) == 0
    seconds = time.monotonic() - started
    print(f"{arm}: {len(units)} trials in {seconds:.0f} s on {processes} processes")

    for study in studies:
        trials = tune.load_trials(study, key, root / "out", CONFIG)
        settings, edges = tune.chosen(trials, study.model)
        best = trials.sort("loss", "trial").row(0, named=True)
        print(
            f"  {study.name}: rows {best['rows']}, loss best {best['loss']:.5f} "
            f"(trial {best['trial']}), worst {trials['loss'].max():.5f}, "
            f"median |residual| {best['median_abs_residual']:.4f}\n"
            f"    chosen {settings}\n    at the edge: {edges}\n"
            f"    diverged trials: {trials['diverged'].sum()}"
        )
        assert trials["trial"].to_list() == list(range(100))
        shared = tune.shared_settings(tune_space(study), CONFIG)
        assert trials.head(25).select(sorted(shared[0])).to_dicts() == shared
        for i in (0, 63):
            issuers = checkpoint.load_unit(root / "out" / study.unit_name(i), key)["issuer_loss"]
            assert issuers["loss_sum"].sum() / issuers["rows"].sum() == pytest.approx(
                trials["loss"][i], rel=1e-12
            )

    # One late trial of the first study again, in this process: the earlier ones
    # are replayed and compared, so this is the supervisor's trust check.
    study = studies[0]
    unit = study.units(key, CONFIG)[63]
    with tempfile.TemporaryDirectory() as again:
        tune.tune(studies, Inputs(root / "inputs").load, [unit], root / "out", Path(again), CONFIG)
        first = checkpoint.load_unit(root / "out" / unit.name, key)
        second = checkpoint.load_unit(Path(again) / unit.name, key)
        for name, table in first.items():
            assert_frame_equal(second[name], table, rel_tol=1e-6, abs_tol=1e-6)
    print(f"  {unit.name} recomputed: same")


def tune_space(study: tune.Study) -> Any:
    return {"l1": linear.SPACE, "m1": xgb.SPACE, "m2": mlp.SPACE}[study.model]


def test_real_tuning_of_l1(work: Any) -> None:
    _supervised("l1", work, int(os.environ.get("CVML_THREADS", "1")))


@full_tuning
def test_real_tuning_of_m1(work: Any) -> None:
    _supervised("m1", work, int(os.environ.get("CVML_THREADS", "1")))


@pytest.mark.skipif(not os.environ.get("CVML_GPU_FRACTION"), reason="no GPU in this job")
@full_tuning
def test_real_tuning_of_m2(work: Any) -> None:
    root, key = work
    l1 = {u: tune.huber_threshold(u, DATE, key, root / "out", CONFIG) for u in UNIVERSES}
    print(f"\nHuber thresholds: {l1}")
    _supervised("m2", work, 1, l1)


if __name__ == "__main__":
    spec = json.loads(Path(sys.argv[1]).read_text())
    task = read_task(sys.argv[-1])
    inputs = Inputs(Path(sys.argv[1]).parent / "inputs")
    tune.tune(
        _studies(spec["arm"], spec["l1"]),
        inputs.load,
        task.units,
        task.root,
        task.out,
        CONFIG,
        spec["processes"],
    )
