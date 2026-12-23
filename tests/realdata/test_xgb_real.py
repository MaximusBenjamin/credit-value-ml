"""C97 for M1 on real units: recomputing repeats, on the CPU and on the GPU.

Runs in a box job, where ``CVML_ROOT`` is set; without it these tests are
skipped. The GPU case needs ``box run <task> --gpu``. Development months only.
The spread is fitted and predicted; no return is printed or compared.
"""

import dataclasses
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from cvml.config import load_config
from cvml.data import equity, panel
from cvml.features import build
from cvml.models.protocol import protocol_b

CONFIG = load_config()
pytestmark = pytest.mark.skipif(not os.environ.get("CVML_ROOT"), reason="CVML_ROOT is not set")

# The study's window and, for the long one, every month up to t with equal weights.
LONG = dataclasses.replace(
    CONFIG,
    protocol=dataclasses.replace(CONFIG.protocol, train_months=10_000, half_life_months=math.inf),
)
UNITS = {"ig": (False, 2012 * 12 + 6), "hy": (True, 2012 * 12 + 6), "ig-2009": (False, 2009 * 12)}
# The first is the unit that is compared; the others run before it in one worker.
TARGET, OTHERS = "ig", ("hy", "ig-2009")

# A worker: computes the units named in its arguments and keeps the last one.
# On the CPU the fits of a unit run in a pool of CVML_THREADS processes.
WORKER = """
import json, os, sys
from pathlib import Path
import numpy as np
from cvml.models.xgb import M1
from cvml.supervise import pool_map

SETTINGS = dict(depth=6, learning_rate=0.05, trees=300, row_share=0.8, column_share=0.8,
                min_child_weight=5.0, l2=1.0)


def fit(item):
    folder, split, device = item
    data = np.load(Path(folder) / "unit.npz")
    rows, train = data["X"], data[f"train_{split}"]
    model = M1(**SETTINGS, seed=split, device=device)
    model.fit(rows[train], data["y"][train], data[f"weight_{split}"])
    return split, data[f"score_{split}"], model.predict(rows[data[f"score_{split}"]])


def unit(folder, device):
    data = np.load(Path(folder) / "unit.npz")
    splits = int(data["splits"])
    items = [(folder, split, device) for split in range(splits)]
    if device == "cpu":
        results = pool_map(fit, items, processes=int(os.environ["CVML_THREADS"]))
    else:
        results = [fit(item) for item in items]
    total, count = np.zeros(len(data["X"])), np.zeros(len(data["X"]))
    for _, score, predicted in results:
        total[score] += predicted
        count[score] += 1
    return total[count > 0] / count[count > 0]


if __name__ == "__main__":
    device, out, folders = sys.argv[1], sys.argv[2], sys.argv[3:]
    for folder in folders:
        predicted = unit(folder, device)
    np.save(out, predicted)
"""


@pytest.fixture(scope="module")
def table(tmp_path_factory: pytest.TempPathFactory) -> tuple[pl.DataFrame, np.ndarray, np.ndarray]:
    """The panel, the tree inputs and the target of every row."""
    derived: Path = tmp_path_factory.mktemp("derived")
    bonds = panel.load_panel(derived=derived, commit=os.environ.get("CVML_COMMIT", "test"))
    features = build.build_features(bonds, equity.load_stock())
    spread = pl.col("cs").cast(pl.Float64).log()
    group = ["month", "hy", "eligible"]
    y = bonds.select(y=pl.when("eligible").then(spread - spread.mean().over(group)))["y"]
    return bonds, build.tree_inputs(features).to_numpy(), y.to_numpy()


def save_unit(
    folder: Path,
    table: tuple[pl.DataFrame, np.ndarray, np.ndarray],
    name: str,
    long: bool,
) -> dict[str, int]:
    """One month of one universe under protocol B: the rows it uses and its splits."""
    bonds, X, y = table
    high_yield, month = UNITS[name]
    assert month <= CONFIG.periods.development.last.index
    rows = (bonds["eligible"] & (bonds["hy"] == high_yield)).to_numpy()
    splits = list(protocol_b(bonds, rows, [month], LONG if long else CONFIG))
    used = np.unique(np.concatenate([np.concatenate([s.train, s.score]) for s in splits]))
    place = np.full(bonds.height, -1)
    place[used] = np.arange(used.size)
    arrays = {"X": X[used], "y": y[used], "splits": np.array(len(splits))}
    for number, split in enumerate(splits):
        arrays[f"train_{number}"] = place[split.train]
        arrays[f"weight_{number}"] = split.weight
        arrays[f"score_{number}"] = place[split.score]
    folder.mkdir()
    np.savez(folder / "unit.npz", **arrays)
    return {
        "rows": int(used.size),
        "largest_train": max(s.train.size for s in splits),
        "scored": int(np.unique(np.concatenate([s.score for s in splits])).size),
        "fits": len(splits),
    }


@pytest.mark.parametrize("device", ["cpu", "cuda"], ids=["M1-cpu", "M1-long-gpu"])
def test_C97_a_real_unit_repeats(
    tmp_path: Path, table: tuple[pl.DataFrame, np.ndarray, np.ndarray], device: str
) -> None:
    if device == "cuda" and "CVML_GPU_FRACTION" not in os.environ:
        pytest.skip("needs the GPU: box run <task> --gpu")
    long = device == "cuda"
    for name in (TARGET, *OTHERS):
        size = save_unit(tmp_path / name, table, name, long)
        print(f"\n{name}{' long window' if long else ''}: {json.dumps(size)}")
    worker = tmp_path / "worker.py"
    worker.write_text(WORKER)

    runs = {}
    for threads in (14, 4):
        for number, folders in enumerate([[TARGET]] * 3 + [[*OTHERS, TARGET]]):
            out = tmp_path / f"{threads}-{number}.npy"
            command = [sys.executable, str(worker), device, str(out)]
            start = time.monotonic()
            subprocess.run(
                [*command, *(str(tmp_path / f) for f in folders)],
                env={**os.environ, "CVML_THREADS": str(threads)},
                check=True,
            )
            seconds = time.monotonic() - start
            label = f"threads {threads}, " + ("after other units" if number == 3 else "alone")
            print(f"{label}: {len(folders)} unit(s) in {seconds:.1f} s")
            runs[threads, number] = np.load(out)
    first = runs[14, 0]
    largest = max(float(np.abs(run - first).max()) for run in runs.values())
    print(f"{device}: {len(runs)} runs of {first.size} predictions, largest difference {largest}")
    assert np.isfinite(first).all() and first.std() > 0.1
    assert largest <= 1e-6
