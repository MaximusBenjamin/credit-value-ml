"""The quintile labels on the real panel. No model is fitted and no return is read.

Runs in a box job, where ``CVML_ROOT`` is set; without it these tests are
skipped. Derived tables go to a temporary folder, so every run reads the raw file.
"""

import os
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from cvml.config import load_config
from cvml.data import panel
from cvml.models import ordinal

CONFIG = load_config()
SEED = CONFIG.base_seed
pytestmark = pytest.mark.skipif(not os.environ.get("CVML_ROOT"), reason="CVML_ROOT is not set")


@pytest.fixture(scope="module")
def table(tmp_path_factory: pytest.TempPathFactory) -> pl.DataFrame:
    derived: Path = tmp_path_factory.mktemp("derived")
    loaded = panel.load_panel(derived=derived, commit=os.environ.get("CVML_COMMIT", "test"))
    return loaded.filter(pl.col("month") <= CONFIG.periods.development.last.index)


def test_C84_real_panel_labels(table: pl.DataFrame) -> None:
    above = ordinal.labels(table, SEED)
    u = ordinal.spread_ranks(table, SEED)

    eligible = table["eligible"].to_numpy()
    np.testing.assert_array_equal(np.isfinite(above).all(axis=1), eligible)
    np.testing.assert_array_equal(np.isfinite(u), eligible)
    assert ((u[eligible] > 0) & (u[eligible] < 1)).all()

    quintile = 1 + above[eligible].sum(axis=1)
    ranked = table.filter("eligible").select("month", "hy", "cs")
    ranked = ranked.with_columns(quintile=pl.Series(quintile), u=pl.Series(u[eligible]))
    counts = ranked.group_by("month", "hy", "quintile").len()
    spread = counts.group_by("month", "hy").agg(
        classes=pl.len(), gap=pl.col("len").max() - pl.col("len").min()
    )
    assert (spread["classes"] == 5).all()
    assert spread["gap"].max() <= 1
    # Within a month and universe the spread never falls as u rises.
    falls = ranked.sort("month", "hy", "u").select(pl.col("cs").diff().over("month", "hy") < 0)
    assert not falls.to_series().any()

    # A predicted distribution that knows nothing gives the bond's own place back.
    nothing = np.tile([0.8, 0.6, 0.4, 0.2], (1, eligible.sum(), 1))
    np.testing.assert_allclose(ordinal.signal(nothing, u[eligible]), u[eligible], atol=1e-12)

    order = np.random.default_rng(SEED).permutation(table.height)
    np.testing.assert_array_equal(ordinal.spread_ranks(table[order], SEED), u[order])
    print(
        f"\n{table.height} rows, {eligible.sum()} labelled, {spread.height} month x universe, "
        f"largest class-size gap {spread['gap'].max()}"
    )


def test_C84_real_panel_conditional_rank(table: pl.DataFrame) -> None:
    # Stand-ins for a model: maturity orders the bonds, the rest of log cs is the residual.
    scored = table.filter("eligible").select(
        "cusip",
        "month",
        "hy",
        predicted=pl.col("tmat").cast(pl.Float64),
        residual=pl.col("cs").cast(pl.Float64).log(),
    )

    result = ordinal.conditional_rank(scored, SEED)

    assert ((result > 0) & (result < 1)).all()
    means = scored.with_columns(rank=pl.Series(result)).group_by("month", "hy").agg(pl.mean("rank"))
    np.testing.assert_allclose(means["rank"].to_numpy(), 0.5, atol=1e-12)
    print(f"\n{scored.height} rows ranked, {means.height} month x universe")
