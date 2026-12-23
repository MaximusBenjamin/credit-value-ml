"""L0 and L1 on the real panel: fit to the spread only, no return is read.

Runs in a box job, where ``CVML_ROOT`` is set; without it these tests are
skipped. Months end with the development period, so the holdout stays closed.
The penalties shown are fixed values for a look at the fit, not a choice.
"""

import os
import resource
import time
from pathlib import Path

import numpy as np
import numpy.typing as npt
import polars as pl
import pytest

from cvml.config import load_config
from cvml.data import equity, panel
from cvml.features import build
from cvml.models import linear
from cvml.models.protocol import fit_predict, protocol_b

CONFIG = load_config()
pytestmark = pytest.mark.skipif(not os.environ.get("CVML_ROOT"), reason="CVML_ROOT is not set")

LAST = CONFIG.periods.development.last.index
UNIVERSES = {"IG": False, "HY": True}


@pytest.fixture(scope="module")
def bonds(tmp_path_factory: pytest.TempPathFactory) -> pl.DataFrame:
    derived: Path = tmp_path_factory.mktemp("derived")
    return panel.load_panel(derived=derived, commit=os.environ.get("CVML_COMMIT", "test"))


@pytest.fixture(scope="module")
def stock() -> pl.DataFrame:
    return equity.load_stock()


@pytest.fixture(scope="module")
def features(bonds: pl.DataFrame, stock: pl.DataFrame) -> pl.DataFrame:
    return build.build_features(bonds, stock)


@pytest.fixture(scope="module")
def designs(features: pl.DataFrame) -> dict[str, npt.NDArray[np.float64]]:
    start = time.monotonic()
    made = {
        "L0": linear.l0_design(features),
        "L1": linear.l1_design(build.linear_inputs(features)),
    }
    print(f"\ndesigns: {time.monotonic() - start:.1f} s")
    return made


@pytest.fixture(scope="module")
def target(bonds: pl.DataFrame) -> npt.NDArray[np.float64]:
    """log(cs) less its mean in the month and universe; NaN where not eligible."""
    group = ["month", "hy", "eligible"]
    spread = pl.col("cs").cast(pl.Float64).log()
    column = bonds.select(y=pl.when("eligible").then(spread - spread.mean().over(group)))["y"]
    return column.to_numpy()


def _peak_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2


def test_real_designs_are_complete_on_eligible_rows_and_empty_elsewhere(
    features: pl.DataFrame, designs: dict[str, npt.NDArray[np.float64]]
) -> None:
    eligible = features["eligible"].to_numpy()
    for name, columns in (("L0", linear.L0_COLUMNS), ("L1", linear.L1_COLUMNS)):
        design = designs[name]
        assert design.shape == (features.height, len(columns))
        assert np.isfinite(design[eligible]).all()
        assert np.isnan(design[~eligible]).all()
        print(f"\n{name}: {design.shape} with {int(eligible.sum())} eligible rows")
    print(f"peak memory {_peak_gb():.1f} GB")


def test_real_inputs_of_the_past_are_the_same_without_the_future(
    bonds: pl.DataFrame,
    stock: pl.DataFrame,
    features: pl.DataFrame,
    designs: dict[str, npt.NDArray[np.float64]],
) -> None:
    t = 2012 * 12 + 6
    cut = build.build_features(
        bonds.filter(pl.col("month") <= t), stock.filter(pl.col("month") < t)
    )
    past = (features["month"] <= t).to_numpy()
    np.testing.assert_array_equal(linear.l0_design(cut), designs["L0"][past])
    np.testing.assert_array_equal(linear.l1_design(build.linear_inputs(cut)), designs["L1"][past])
    print(f"\n{cut.height} rows up to 2012-06 identical in both designs")


def test_real_l0_mean_monthly_r2_is_in_the_expected_band(
    features: pl.DataFrame,
    designs: dict[str, npt.NDArray[np.float64]],
    target: npt.NDArray[np.float64],
) -> None:
    """The planner's probe of this regression gave 0.41 (IG) and 0.42 (HY)."""
    eligible, high_yield = features["eligible"].to_numpy(), features["hy"].to_numpy()
    month = features["month"].to_numpy()
    first_development = CONFIG.periods.development.first.index
    for name, universe in UNIVERSES.items():
        rows = eligible & (high_yield == universe)
        scores = {}
        start = time.monotonic()
        for t in np.unique(month[rows & (month <= LAST)]).tolist():
            now = np.flatnonzero(rows & (month == t))
            X, y = designs["L0"][now], target[now]
            fitted = linear.L0().fit(X, y, np.ones(now.size)).predict(X)
            scores[t] = 1 - np.sum((y - fitted) ** 2) / np.sum((y - y.mean()) ** 2)
        everything = float(np.mean(list(scores.values())))
        development = float(np.mean([v for t, v in scores.items() if t >= first_development]))
        print(
            f"\nL0 {name}: {len(scores)} months, mean monthly R2 {everything:.4f} from the "
            f"start, {development:.4f} in development, lowest {min(scores.values()):.3f}; "
            f"{time.monotonic() - start:.1f} s"
        )
        assert 0.35 <= development <= 0.55


@pytest.mark.parametrize("month", ["2007-12", "2012-06", "2017-03"])
def test_real_l1_scores_every_eligible_bond_on_issuers_held_out(
    bonds: pl.DataFrame,
    designs: dict[str, npt.NDArray[np.float64]],
    target: npt.NDArray[np.float64],
    month: str,
) -> None:
    year, number = (int(part) for part in month.split("-"))
    t = year * 12 + number
    eligible, high_yield = bonds["eligible"].to_numpy(), bonds["hy"].to_numpy()
    months = bonds["month"].to_numpy()
    for name, universe in UNIVERSES.items():
        rows = eligible & (high_yield == universe)
        splits = list(protocol_b(bonds, rows, [t], CONFIG))
        now = rows & (months == t)
        for penalty in (1e-4, 1e-3, 1e-2):
            total, count = np.zeros(bonds.height), np.zeros(bonds.height)
            start = time.monotonic()
            for split in splits:
                total[split.score] += fit_predict(linear.L1(penalty), designs["L1"], target, split)
                count[split.score] += 1
            seconds = time.monotonic() - start
            assert (count[now] == CONFIG.protocol.fold_assignments).all()
            assert (count[~now] == 0).all()
            y = target[now]
            residual = y - total[now] / count[now]
            r2 = 1 - np.sum(residual**2) / np.sum((y - y.mean()) ** 2)
            print(
                f"\nL1 {name} {month} penalty {penalty:g}: {int(now.sum())} bonds scored, "
                f"held-out R2 {r2:.4f}; {len(splits)} fits on up to "
                f"{max(s.train.size for s in splits)} rows in {seconds:.1f} s"
            )
            assert np.isfinite(residual).all()
    print(f"peak memory {_peak_gb():.1f} GB")
