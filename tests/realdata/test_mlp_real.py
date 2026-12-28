"""M2 on the real panel: recomputing repeats, and the run time. No return is read or printed.

Runs in a GPU job on the box, where ``CVML_ROOT`` is set; otherwise it is
skipped. This file is also the worker that the repeat check runs under the
supervisor:
``python tests/realdata/test_mlp_real.py <task file>``.

The settings are fixed here, not tuned, and so is the Huber threshold: the
study's own comes from L1's residuals.
"""

import dataclasses
import os
import sys
import time
from functools import cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
import polars as pl
import pytest

from cvml.checkpoint import Key, load_unit, write_unit
from cvml.config import load_config
from cvml.data import calendar, equity, panel
from cvml.features import build
from cvml.models import mlp
from cvml.models.protocol import Split, assign_folds, protocol_a, protocol_b
from cvml.supervise import Unit, read_task, supervise

CONFIG = load_config()
SEEDS = CONFIG.models.net_seeds_per_assignment
HUBER_SLOPE = 0.3
SETTINGS = mlp.Settings(
    layers=3, width=128, dropout=0.15, learning_rate=3e-3, weight_decay=1e-2, epochs=20
)
TARGET_UNIT = "ig/2007-12"

pytestmark = pytest.mark.skipif(
    not (os.environ.get("CVML_ROOT") and os.environ.get("CVML_GPU_FRACTION")),
    reason="needs a GPU job on the box",
)


class _Tables(NamedTuple):
    bonds: pl.DataFrame
    X: npt.NDArray[np.float64]
    y: npt.NDArray[np.float64]  # log spread less the mean of its month and universe

    def rows(self, universe: str) -> npt.NDArray[np.bool_]:
        high_yield = self.bonds["hy"].fill_null(False).to_numpy()
        return self.bonds["eligible"].to_numpy() & (high_yield == (universe == "hy"))


@cache
def _tables(derived: Path) -> _Tables:
    bonds = panel.load_panel(derived=derived, commit=os.environ["CVML_COMMIT"])
    features = build.build_features(bonds, equity.load_stock())
    spread = pl.when("eligible").then(pl.col("cs").cast(pl.Float64)).log()
    y = bonds.select(spread - spread.mean().over("month", "hy", "eligible")).to_series()
    return _Tables(bonds, mlp.design(build.linear_inputs(features)), y.to_numpy())


def _month(text: str) -> int:
    year, month = text.split("-")
    return int(year) * 12 + int(month)


def _fit(
    tables: _Tables, splits: list[Split], settings: mlp.Settings, unit: str, seeds: int
) -> pl.DataFrame:
    return mlp.fit_predict_splits(
        tables.X, tables.y, splits, settings, loss="huber", unit=unit, seeds=seeds,
        base_seed=CONFIG.base_seed, huber_slope=HUBER_SLOPE,
    )  # fmt: skip


def _scored_month(tables: _Tables, universe: str, month: int) -> list[Split]:
    """The 25 splits of one scored month under protocol B."""
    return list(protocol_b(tables.bonds, tables.rows(universe), [month], CONFIG))


def _compute(tables: _Tables, name: str) -> dict[str, pl.DataFrame]:
    """One unit, ``<universe>/<month>``: M2 under protocol B."""
    universe, month = name.split("/")
    scores = _fit(tables, _scored_month(tables, universe, _month(month)), SETTINGS, name, SEEDS)
    cusips = tables.bonds["cusip"].cast(pl.String)
    summary = mlp.mean_and_spread(scores)
    rows = summary["row"].to_numpy()
    signal = pl.DataFrame(
        {
            "cusip": cusips.gather(summary["row"]),
            "signal": tables.y[rows] - summary["predicted"].to_numpy(),
        }
    )
    scores = scores.with_columns(cusip=cusips.gather(scores["row"])).drop("row")
    return {"scores": scores, "signal": signal}


def _key() -> Key:
    return Key(os.environ["CVML_COMMIT"], calendar.settings_hash(), "c97")


def test_C97_the_same_unit_computed_again_gives_the_same_predictions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Alone in three new processes, then after other units in one worker."""
    runs = {
        "first": (14, [TARGET_UNIT]),
        "second": (4, [TARGET_UNIT]),
        "third": (14, [TARGET_UNIT]),
        "after_others": (4, ["hy/2007-12", "ig/2007-11", TARGET_UNIT]),
    }
    predictions = {}
    for run, (threads, names) in runs.items():
        monkeypatch.setenv("CVML_THREADS", str(threads))
        root = tmp_path / run
        units = [Unit(name, _key()) for name in names]
        command = [sys.executable, str(Path(__file__).resolve())]
        assert supervise(units, command, root, absolute_tolerance=1e-6) == 0
        scores = load_unit(root / TARGET_UNIT, _key())["scores"]
        predictions[run] = scores.sort("cusip", "assignment", "fold", "seed")

    reference = predictions.pop("first")
    n_bonds = reference["cusip"].n_unique()
    assert reference.height == n_bonds * CONFIG.protocol.fold_assignments * SEEDS
    print(f"\n{TARGET_UNIT}: {n_bonds} bonds, {reference.height} predictions")
    for run, other in predictions.items():
        assert other.drop("predicted").equals(reference.drop("predicted"))
        largest = float((other["predicted"] - reference["predicted"]).abs().max())  # type: ignore[arg-type]
        print(f"{run}, {runs[run][0]} threads: largest absolute difference {largest:.3g}")
        assert largest <= 1e-6


# Run time, and that the net fits real spreads.

SHAPES = {
    "2 layers x 64": {"layers": 2, "width": 64},
    "2 layers x 128": {"layers": 2, "width": 128},
    "3 layers x 256": {"layers": 3, "width": 256},
}
# Months scored: the first, a middle one and the last of the development run.
TIMED_MONTHS = ("2007-12", "2013-06", "2018-11")


def _timed(
    tables: _Tables, splits: list[Split], settings: mlp.Settings, seeds: int
) -> tuple[float, float, pl.DataFrame]:
    """Seconds, peak GPU memory in GB and the predictions."""
    torch = pytest.importorskip("torch")
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    scores = _fit(tables, splits, settings, "timing", seeds)
    return time.monotonic() - start, torch.cuda.max_memory_allocated() / 1024**3, scores


def _fit_quality(tables: _Tables, scores: pl.DataFrame) -> str:
    """Out-of-fold R2 of the average prediction, and how far the nets disagree."""
    summary = mlp.mean_and_spread(scores)
    truth = tables.y[summary["row"].to_numpy()]
    error = truth - summary["predicted"].to_numpy()
    r2 = 1 - float(np.mean(error**2) / np.mean(truth**2))
    spread = float(np.median(summary["predicted_spread"].to_numpy()))
    return (
        f"out-of-fold R2 {r2:.3f}, median spread across the {summary['nets'].max()} nets "
        f"{spread:.3f} (sd of the target {truth.std():.3f})"
    )


def test_run_time_of_M2_and_its_projection(tmp_path: Path) -> None:
    tables = _tables(tmp_path)
    print(
        f"\ninputs: {tables.X.shape[1]} columns; folds {assign_folds(tables.bonds, CONFIG).shape}"
    )
    # The first call also starts CUDA; it is not timed.
    _timed(tables, _scored_month(tables, "hy", _month("2007-12"))[:5], SETTINGS, 1)

    unit_seconds: dict[str, list[float]] = {name: [] for name in SHAPES}
    trial_seconds: dict[str, list[float]] = {name: [] for name in SHAPES}
    for universe in ("ig", "hy"):
        for text in TIMED_MONTHS:
            month = _month(text)
            splits = _scored_month(tables, universe, month)
            # A tuning trial: the months 1, 3 and 5 before a date, one assignment.
            trial = [
                split
                for lag in (1, 3, 5)
                for split in _scored_month(tables, universe, month - lag + 1)
                if split.assignment == 0
            ]
            assert len(splits) == 25 and len(trial) == 15
            rows = int(np.mean([split.train.size for split in splits]))
            for name, shape in SHAPES.items():
                settings = dataclasses.replace(SETTINGS, **shape)
                folds_s, _, _ = _timed(tables, splits[:5], settings, 1)
                unit_s, memory, scores = _timed(tables, splits, settings, SEEDS)
                trial_s, _, _ = _timed(tables, trial, settings, 1)
                unit_seconds[name].append(unit_s)
                trial_seconds[name].append(trial_s)
                print(
                    f"{universe} {text}, {name}, {settings.epochs} epochs, {rows} rows a net: "
                    f"5 folds {folds_s:.2f} s; month of 50 nets {unit_s:.2f} s, {memory:.1f} GB; "
                    f"trial of 15 fits {trial_s:.2f} s. {_fit_quality(tables, scores)}"
                )

    past_seconds = []
    for universe in ("ig", "hy"):
        splits = list(protocol_a(tables.bonds, tables.rows(universe), [_month("2018-01")], CONFIG))
        seconds, memory, _ = _timed(tables, splits, SETTINGS, SEEDS)
        past_seconds.append(seconds)
        print(
            f"protocol A, {universe}, fit for 2018 on {splits[0].train.size} rows, {SEEDS} nets, "
            f"{SETTINGS.layers} x {SETTINGS.width}: {seconds:.1f} s, {memory:.1f} GB"
        )

    # 24 retuning dates x 2 universes x 100 trials; formation months 2007-12 to
    # 2018-11 (132) and their 12 years, per universe. Epochs are searched from 5
    # to 40; a time at 20 is scaled to their middle, 22.5.
    scale = 22.5 / SETTINGS.epochs
    largest = mlp.SPACE["epochs"][1] / SETTINGS.epochs
    for name, factor in (
        ("2 layers x 128", scale),
        ("3 layers x 256", scale),
        ("3 layers x 256", largest),
    ):
        tuning = 24 * 2 * CONFIG.models.tuning_trials * np.mean(trial_seconds[name]) * factor / 3600
        under_b = 132 * 2 * np.mean(unit_seconds[name]) * factor / 3600
        under_a = 12 * 2 * np.mean(past_seconds) * factor / 3600
        print(
            f"projected M2, every fit as {name} at {factor * SETTINGS.epochs:g} epochs: "
            f"tuning {tuning:.1f} h, protocol B {under_b:.2f} h, protocol A {under_a:.2f} h, "
            f"total {tuning + under_b + under_a:.1f} h (protocol A measured at 3 x 128)"
        )


def _work(task_path: str) -> None:
    task = read_task(task_path)
    for unit in task.units:
        tables = _tables(task.out.parent / f"derived-{task.out.name}")
        write_unit(task.out / unit.name, unit.key, _compute(tables, unit.name))


if __name__ == "__main__":
    _work(sys.argv[-1])
