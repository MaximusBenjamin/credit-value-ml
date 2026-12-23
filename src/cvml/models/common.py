"""What tuning and the long runs share, so that they cannot differ.

The target and the rows of a universe, the seed and folds digest of a unit of
work, the retuning calendar and one way to fit a tuned model: L1 for now, the
others come with tuning.

Months are month indices, ``year * 12 + month``. A month here is the formation
month: signals are made in it and the return comes in the month after.
"""

import hashlib
from collections.abc import Mapping, Sequence
from typing import Literal

import numpy as np
import polars as pl
from numpy.typing import NDArray

from cvml.config import Config
from cvml.models.linear import L1
from cvml.models.protocol import Split, assign_folds, fit_predict

__all__ = [
    "Loss",
    "ModelName",
    "fit_splits",
    "folds_digest",
    "in_play",
    "retuning_date",
    "target",
    "unit_seed",
]

ModelName = Literal["l1", "m1", "m2"]
Loss = Literal["squared", "huber", "ordinal"]


def target(panel: pl.DataFrame) -> pl.Series:
    """``y``: log spread minus its mean over the eligible bonds of the month and universe.

    ``panel`` holds ``cs``, ``month``, ``hy`` and ``eligible``. Missing where a
    row is not eligible.
    """
    log = pl.col("cs").cast(pl.Float64).log()
    mean = log.filter(pl.col("eligible")).mean().over("month", "hy")
    return panel.select(pl.when("eligible").then(log - mean).alias("y")).to_series()


def in_play(panel: pl.DataFrame, universe: str) -> NDArray[np.bool_]:
    """The eligible rows of ``universe``, ``ig`` or ``hy``, as a mask over ``panel``."""
    if universe not in ("ig", "hy"):
        raise ValueError(f"unknown universe: {universe!r}")
    mask = pl.col("eligible") & (pl.col("hy") == (universe == "hy"))
    return panel.select(mask.fill_null(False)).to_series().to_numpy()


def unit_seed(text: str, base_seed: int) -> int:
    """A seed below 2**31 from ``text``, the same in every process and on every machine."""
    digest = hashlib.sha256(f"{base_seed}|{text}".encode()).digest()
    return int.from_bytes(digest[:4], "big") >> 1


def folds_digest(keys: pl.DataFrame, config: Config) -> str:
    """For a checkpoint key: every row's ``cusip``, ``month`` and folds, in order."""
    digest = hashlib.sha256("\n".join(keys["cusip"].cast(pl.String).to_list()).encode())
    digest.update(keys["month"].to_numpy().astype("<i8").tobytes())
    digest.update(assign_folds(keys, config).astype("<i8").tobytes())
    return digest.hexdigest()


def retuning_date(month: int, protocol: Literal["a", "b"], config: Config) -> int:
    """The retuning date whose settings the formation month ``month`` uses.

    Protocol B takes the latest of ``models.retune_months`` at or before it,
    protocol A the January of its year.
    """
    if protocol == "a":
        return (month - 1) // 12 * 12 + 1
    if protocol == "b":
        return max(
            earlier
            for earlier in range(month - 11, month + 1)
            if (earlier - 1) % 12 + 1 in config.models.retune_months
        )
    raise ValueError(f"unknown protocol: {protocol!r}")


def fit_splits(
    model: ModelName,
    X: NDArray[np.float64],
    y: NDArray[np.float64],
    splits: Sequence[Split],
    settings: Mapping[str, float],
    *,
    unit: str,
    base_seed: int,
    loss: Loss = "squared",
    huber_slope: float | None = None,
    seeds: int = 1,
    device: str = "cpu",
) -> pl.DataFrame:
    """Fit ``model`` with ``settings`` on every split and predict its score rows.

    ``X`` holds the inputs that model reads and ``y`` the target, both with one
    row per panel row. ``unit`` is the seed text, the name of the unit of work
    without the model. ``base_seed``, ``huber_slope`` and ``device`` are for the
    models that draw, have a Huber loss or use a GPU: ``l1`` does none of that.

    Returns one row per split and scored row: ``row`` (the position in the
    panel), ``assignment``, ``fold``, ``seed`` and ``predicted``.
    """
    if model != "l1":
        raise ValueError(f"fit_splits cannot fit {model!r}: only l1 so far")
    if loss != "squared" or seeds != 1:
        raise ValueError("l1 has the squared loss and no seeds")

    parts = []
    for split in splits:
        parts.append(
            pl.DataFrame(
                {
                    "row": split.score,
                    "assignment": pl.Series([split.assignment] * split.score.size, dtype=pl.Int64),
                    "fold": pl.Series([split.fold] * split.score.size, dtype=pl.Int64),
                    "seed": np.zeros(split.score.size, dtype=np.int64),
                    "predicted": fit_predict(L1(**settings), X, y, split),
                }
            )
        )
    return pl.concat(parts)
