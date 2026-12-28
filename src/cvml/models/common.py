"""What tuning and the long runs share, so that they cannot differ.

The target and the rows of a universe, the seed and folds digest of a unit of
work, the retuning calendar and one way to fit L1, M1 and M2.

Months are month indices, ``year * 12 + month``. A month here is the formation
month: signals are made in it and the return comes in the month after.
"""

import hashlib
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
import polars as pl
from numpy.typing import NDArray

from cvml.config import Config
from cvml.models.linear import L1
from cvml.models.protocol import Model, Split, assign_folds, fit_predict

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
    """What the models learn: log spread minus its mean in the month and universe.

    ``panel`` needs ``cs``, ``month``, ``hy`` and ``eligible``. Returns the column
    ``y``, one value per row: the natural logarithm of ``cs`` minus the mean
    logarithm over the eligible bonds of the month and universe. Missing where a row
    is not eligible.
    """
    log = pl.col("cs").cast(pl.Float64).log()
    mean = log.filter(pl.col("eligible")).mean().over("month", "hy")
    return panel.select(pl.when("eligible").then(log - mean).alias("y")).to_series()


def in_play(panel: pl.DataFrame, universe: str) -> NDArray[np.bool_]:
    """A boolean mask over the panel: the eligible rows of one universe.

    ``panel`` needs ``eligible`` and ``hy``. ``universe`` is ``ig`` or ``hy``; any
    other value raises :class:`ValueError`.
    """
    if universe not in ("ig", "hy"):
        raise ValueError(f"unknown universe: {universe!r}")
    mask = pl.col("eligible") & (pl.col("hy") == (universe == "hy"))
    return panel.select(mask.fill_null(False)).to_series().to_numpy()


def unit_seed(text: str, base_seed: int) -> int:
    """A seed below 2**31, the same in every process and on every machine.

    ``text`` names what is seeded and ``base_seed`` is the study's seed.
    """
    digest = hashlib.sha256(f"{base_seed}|{text}".encode()).digest()
    return int.from_bytes(digest[:4], "big") >> 1


def folds_digest(keys: pl.DataFrame, config: Config) -> str:
    """A hash of who is in which fold, for the key of a saved unit of work.

    ``keys`` needs ``cusip``, ``month``, ``permno`` and ``issuer_cusip`` and the
    ``date`` column. ``config`` gives the folds. Returns 64 hex digits over every
    row's ``cusip``, ``month`` and folds, in order.
    """
    digest = hashlib.sha256("\n".join(keys["cusip"].cast(pl.String).to_list()).encode())
    digest.update(keys["month"].to_numpy().astype("<i8").tobytes())
    digest.update(assign_folds(keys, config).astype("<i8").tobytes())
    return digest.hexdigest()


def retuning_date(month: int, protocol: Literal["a", "b"], config: Config) -> int:
    """The retuning date whose settings a formation month uses, as a month index.

    ``month`` is the formation month and ``protocol`` is ``a`` or ``b``. Protocol B
    takes the latest of ``models.retune_months`` of ``config`` at or before the
    month, protocol A the January of its year. Any other ``protocol`` raises
    :class:`ValueError`.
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
    columns: Sequence[str] | None = None,
) -> pl.DataFrame:
    """Fit one model with one set of settings on every split and predict.

    ``model`` is ``l1``, ``m1`` or ``m2``. ``X`` holds the inputs that model reads and
    ``y`` the target, four columns of 0 and 1 for the ``ordinal`` loss; both have one
    row per panel row. ``splits`` come from :mod:`cvml.models.protocol` and
    ``settings`` holds the tuned settings of the model, as in its ``SPACE``.

    ``unit`` is the seed text: the name of the unit of work without the model.
    ``base_seed`` is the study's seed. ``loss`` is ``squared``, ``huber`` or
    ``ordinal``; ``huber`` needs ``huber_slope``. ``seeds`` is how many seeds are
    fitted on each split, and ``device`` is ``cpu`` or ``cuda``. ``columns`` names
    the columns of ``X`` for ``m1`` where they are not all the inputs, so that it
    still knows which of them is a category.

    Returns one row per split, seed and scored row: ``row`` (the position in the
    panel), ``assignment``, ``fold``, ``seed``, and ``predicted``, in units of the
    target, or ``p1`` to ``p4``, the probability of being above each cut.

    Raises :class:`ValueError` for an unknown model, for ``l1`` with another loss or
    more than one seed, and what the model raises on bad settings or data.
    """
    if model == "m2":
        # Imported here: the module needs PyTorch to train.
        from cvml.models import mlp

        return mlp.fit_predict_splits(
            X,
            y,
            splits,
            mlp.Settings(**settings),  # type: ignore[arg-type]
            loss=loss,
            unit=unit,
            seeds=seeds,
            base_seed=base_seed,
            huber_slope=huber_slope,
            device=device,
        )
    if model not in ("l1", "m1"):
        raise ValueError(f"unknown model: {model!r}")
    if model == "l1" and (loss != "squared" or seeds != 1):
        raise ValueError("l1 has the squared loss and no seeds")

    parts = []
    for split in splits:
        for seed in range(seeds):
            fitted: Model
            if model == "l1":
                fitted = L1(**settings)
            else:
                from cvml.models.xgb import M1

                options: dict[str, Any] = dict(settings)
                if columns is not None:
                    options["columns"] = columns
                fitted = M1(
                    **options,
                    loss=loss,
                    huber_slope=huber_slope,
                    seed=unit_seed(f"{unit}|{seed}", base_seed),
                    device=device,
                )
            values = fit_predict(fitted, X, y, split)
            names = ["p1", "p2", "p3", "p4"] if loss == "ordinal" else ["predicted"]
            values = values.reshape(split.score.size, len(names)).astype(np.float64)
            rows = split.score.size
            parts.append(
                pl.DataFrame(
                    {
                        "row": split.score,
                        "assignment": pl.Series([split.assignment] * rows, dtype=pl.Int64),
                        "fold": pl.Series([split.fold] * rows, dtype=pl.Int64),
                        "seed": np.full(rows, seed),
                        **{name: values[:, i] for i, name in enumerate(names)},
                    }
                )
            )
    return pl.concat(parts)
