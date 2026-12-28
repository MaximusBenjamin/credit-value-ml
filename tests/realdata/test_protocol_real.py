"""Issuer groups and folds on the real panel. Reads identifiers, dates and the rating flag only.

Set ``CVML_PANEL`` to the monthly panel file; without it these tests are skipped.
"""

import hashlib
import os
import subprocess
import sys

import numpy as np
import numpy.typing as npt
import polars as pl
import pytest

from cvml.config import load_config
from cvml.models.protocol import assign_folds, issuer_groups, protocol_a, protocol_b

CONFIG = load_config()
PANEL = os.environ.get("CVML_PANEL")
pytestmark = pytest.mark.skipif(PANEL is None, reason="CVML_PANEL is not set")


@pytest.fixture(scope="module")
def panel() -> pl.DataFrame:
    assert PANEL is not None
    return pl.read_parquet(PANEL, columns=["date", "permno", "issuer_cusip", "spc_rat"])


def _universes(panel: pl.DataFrame) -> dict[str, npt.NDArray[np.bool_]]:
    high_yield = (panel["spc_rat"] == CONFIG.universe.hy_spc_rat).to_numpy()
    return {"IG": ~high_yield, "HY": high_yield}


def _codes(column: pl.Series) -> npt.NDArray[np.int64]:
    """Identifiers numbered from 0; -1 where missing."""
    values = column.cast(pl.String)
    known = values.drop_nulls().unique().sort()
    return values.replace_strict(
        known, np.arange(len(known)), default=-1, return_dtype=pl.Int64
    ).to_numpy()


def _months(panel: pl.DataFrame) -> npt.NDArray[np.int64]:
    return (panel["date"].dt.year().cast(pl.Int64) * 12 + panel["date"].dt.month()).to_numpy()


def test_C37_C38_real_panel_protocol_b(panel: pl.DataFrame) -> None:
    identifiers = {
        "permno": _codes(panel["permno"].fill_nan(None)),
        "issuer_cusip": _codes(panel["issuer_cusip"]),
        "group": _codes(issuer_groups(panel)),
    }
    months = _months(panel)
    wanted = np.unique(months).tolist()
    for universe, rows in _universes(panel).items():
        splits = 0
        shared = dict.fromkeys(identifiers, 0)
        scored = np.zeros(panel.height, dtype=np.int64)
        smallest = [panel.height, panel.height]
        for split in protocol_b(panel, rows, wanted, CONFIG):
            splits += 1
            (month,) = split.score_months
            assert months[split.train].max() <= month
            assert months[split.train].min() > month - CONFIG.protocol.train_months
            for name, codes in identifiers.items():
                in_train = np.zeros(codes.max() + 2, dtype=bool)
                in_train[codes[split.train]] = True
                in_train[-1] = False  # the slot of missing identifiers
                shared[name] += int(in_train[np.unique(codes[split.score])].sum())
            scored[split.score] += 1
            smallest = [min(smallest[0], split.train.size), min(smallest[1], split.score.size)]
        print(
            f"\n{universe}: {len(wanted)} months, {splits} splits, shared {shared}, "
            f"smallest train {smallest[0]}, smallest score {smallest[1]}"
        )
        assert shared == {"permno": 0, "issuer_cusip": 0, "group": 0}
        assert (scored[rows] == CONFIG.protocol.fold_assignments).all()
        assert (scored[~rows] == 0).all()


def test_C38_real_panel_protocol_a(panel: pl.DataFrame) -> None:
    months = _months(panel)
    first = CONFIG.periods.development.first.index
    wanted = [month for month in np.unique(months).tolist() if month >= first]
    for universe, rows in _universes(panel).items():
        splits = list(protocol_a(panel, rows, wanted, CONFIG))
        for split in splits:
            assert months[split.train].max() < min(split.score_months)
        scored = sum(split.score.size for split in splits)
        print(f"\n{universe}: {len(splits)} yearly fits, {scored} rows scored")
        assert scored == int((rows & (months >= first)).sum())


def test_C39_real_panel_folds(panel: pl.DataFrame) -> None:
    script = (
        "import hashlib, sys, polars as pl\n"
        "from cvml.config import load_config\n"
        "from cvml.models.protocol import assign_folds\n"
        "panel = pl.read_parquet(sys.argv[1], columns=['date', 'permno', 'issuer_cusip'])\n"
        "print(hashlib.sha256(assign_folds(panel, load_config()).tobytes()).hexdigest())\n"
    )
    assert PANEL is not None
    folds = assign_folds(panel, CONFIG)
    expected = hashlib.sha256(folds.tobytes()).hexdigest()
    for hash_seed in ("1", "2"):
        printed = subprocess.run(
            [sys.executable, "-c", script, PANEL],
            env={**os.environ, "PYTHONHASHSEED": hash_seed},
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        assert printed == expected

    groups = issuer_groups(panel)
    print(f"\nfolds digest {expected}")
    print(f"{groups.n_unique()} issuer groups")
    largest = groups.value_counts()["count"].max()
    print(f"largest group, share of rows: {largest / panel.height:.4f}")
    no_permno = groups.str.starts_with("cusip:")
    print(
        f"groups without any permno: {groups.filter(no_permno).n_unique()}, "
        f"share of rows: {no_permno.mean():.4f}"
    )
    for assignment in range(folds.shape[1]):
        shares = np.bincount(folds[:, assignment]) / panel.height
        print(f"assignment {assignment}: rows per fold {np.round(shares, 3).tolist()}")
        for other in range(assignment):
            assert (folds[:, assignment] != folds[:, other]).any()
