"""Predicting the spread quintile: what is learned, and the signal made from it.

The target is the quintile of ``cs`` within month x universe, 1 (tight) to 5
(wide), asked as four yes/no questions: is the bond above the first, second,
third, fourth cut? A model fitted to :func:`labels` predicts the four
probabilities of "yes". :func:`signal` turns them into ``F(u)``: the bond's place
``u`` among the spreads of its month and universe, read on the distribution the
model predicts for a bond with its characteristics. Near 1 means wider than
almost all such bonds, so cheap::

    y = labels(panel, seed)            # (rows, 4) of 0 and 1, NaN if not ranked
    u = spread_ranks(panel, seed)      # (rows,)
    score = signal(above[None], u)     # above: a model's (rows, 4) probabilities

A rank in a group is turned into a place between 0 and 1 as ``(rank + 0.5) /
bonds``, the lowest rank being 0. Equal values are ordered by the seeded CUSIP
hash of :mod:`cvml.portfolio.neutralise`, the same for every sort of the study.
"""

import numpy as np
import polars as pl
from numpy.typing import NDArray

from cvml.portfolio.neutralise import equal_groups, with_tie_key

__all__ = ["conditional_rank", "cumulative", "labels", "signal", "spread_ranks"]

_CLASSES = 5
# The probability of lying below each cut, if nothing is known about the bond.
_CUTS = np.arange(1, _CLASSES) / _CLASSES


def labels(panel: pl.DataFrame, seed: int) -> NDArray[np.float64]:
    """The four yes/no targets of every row, shaped (rows, 4).

    ``panel`` needs ``cusip``, ``month``, ``hy``, ``cs`` and ``eligible``. ``seed``
    orders equal spreads. Column ``k`` is 1 when the bond's quintile is above ``k +
    1``, else 0. Only eligible rows with a spread are ranked; the other rows are NaN.
    """
    ranked = _spread_places(panel, seed)
    out = np.full((panel.height, _CLASSES - 1), np.nan)
    quintile = ranked["quintile"].to_numpy()
    out[ranked["row"].to_numpy()] = quintile[:, None] > np.arange(1, _CLASSES)
    return out


def spread_ranks(panel: pl.DataFrame, seed: int) -> NDArray[np.float64]:
    """Each bond's place ``u`` among the spreads of its month and universe, 0 to 1.

    ``panel`` needs ``cusip``, ``month``, ``hy``, ``cs`` and ``eligible``. ``seed``
    orders equal spreads. Returns one value per row of ``panel``. The rows ranked,
    and the order among equal spreads, are those of :func:`labels`; the other rows
    are NaN.
    """
    ranked = _spread_places(panel, seed)
    out = np.full(panel.height, np.nan)
    out[ranked["row"].to_numpy()] = ranked["place"].to_numpy()
    return out


def cumulative(above: NDArray[np.float64]) -> NDArray[np.float64]:
    """The probability of lying below each cut, rising from the first cut to the last.

    ``above`` holds the predicted probabilities of "above the cut" in its last axis,
    four of them. Each question is fitted on its own, so they can cross; the four are
    sorted. Returns an array of the same shape. Raises :class:`ValueError` for
    another number of cuts or a probability that is missing or outside [0, 1].
    """
    if above.shape[-1] != _CLASSES - 1:
        raise ValueError(f"expected {_CLASSES - 1} probabilities, got {above.shape[-1]}")
    if not ((above >= 0) & (above <= 1)).all():
        raise ValueError("a probability is missing or outside [0, 1]")
    return np.sort(1.0 - above, axis=-1)


def signal(above: NDArray[np.float64], u: NDArray[np.float64]) -> NDArray[np.float64]:
    """``F(u)`` of every scored row: near 1 is cheap, near 0 is dear.

    ``above`` is shaped (runs, rows, 4): one run per fold assignment, and per net
    seed, each predicting every row with the probability of being above each cut.
    ``u`` is each row's place, as :func:`spread_ranks` gives it. Each run's
    probabilities are sorted (:func:`cumulative`) and then averaged over the runs.
    ``F`` joins (0, 0), the averaged probability at each cut and (1, 1) by straight
    lines. Returns one value per row. Raises :class:`ValueError` for another shape or
    a value outside [0, 1].
    """
    if above.ndim != 3 or len(above) == 0 or above.shape[1:2] != u.shape:
        raise ValueError(f"above must be shaped (runs, {len(u)} rows, {_CLASSES - 1})")
    if not ((u >= 0) & (u <= 1)).all():
        raise ValueError("u is missing or outside [0, 1]")
    below = cumulative(above).mean(axis=0)
    knots = np.pad(below, ((0, 0), (1, 1)), constant_values=((0, 0), (0.0, 1.0)))
    edges = np.concatenate([[0.0], _CUTS, [1.0]])
    # The segment each u lies in; u = 1 belongs to the last one.
    left = np.minimum(np.searchsorted(edges, u, side="right") - 1, _CLASSES - 1)
    share = (u - edges[left]) / (edges[left + 1] - edges[left])
    rows = np.arange(len(u))
    result: NDArray[np.float64] = (1 - share) * knots[rows, left] + share * knots[rows, left + 1]
    return result


def conditional_rank(table: pl.DataFrame, seed: int) -> NDArray[np.float64]:
    """M1-rank: the place of the residual among bonds with a similar predicted spread.

    ``table`` holds the scored bonds, with ``cusip``, ``month``, ``hy``,
    ``predicted`` (the model's predicted spread, or anything that orders bonds of a
    month and universe the same way) and ``residual`` (actual minus predicted).
    ``seed`` orders equal values. Each month x universe is cut into fifths by
    ``predicted``; the result is the place of ``residual`` within its fifth, 0 to 1,
    one value per row of ``table``. Raises :class:`ValueError` if ``predicted`` or
    ``residual`` is missing or not finite.
    """
    rows = _keyed(table.with_row_index("row"), seed)
    for name in ("predicted", "residual"):
        if not rows[name].fill_null(float("nan")).is_finite().all():
            raise ValueError(f"{name} is missing or not finite in some rows")
    fifths = equal_groups(rows, ("month", "hy"), "predicted", _CLASSES, "fifth")
    placed = _placed(fifths, ("month", "hy", "fifth"), "residual")
    return placed.sort("row")["place"].to_numpy()


def _keyed(table: pl.DataFrame, seed: int) -> pl.DataFrame:
    """``table`` with the tie key, ``cusip`` read as text so that it hashes alike."""
    return with_tie_key(table.with_columns(pl.col("cusip").cast(pl.String)), seed)


def _placed(table: pl.DataFrame, by: tuple[str, ...], value: str) -> pl.DataFrame:
    """``table`` with ``place``, the position of ``value`` in its ``by`` group."""
    rank = pl.int_range(pl.len()).over(by)
    return table.sort(*by, value, "tie").with_columns(place=(rank + 0.5) / pl.len().over(by))


def _spread_places(panel: pl.DataFrame, seed: int) -> pl.DataFrame:
    """``row``, ``quintile`` and ``place`` of every eligible row that has a spread."""
    ranked = (
        panel.select("cusip", "month", "hy", "eligible", "cs")
        .with_row_index("row")
        .filter(pl.col("eligible") & pl.col("cs").is_not_null())
    )
    groups = equal_groups(_keyed(ranked, seed), ("month", "hy"), "cs", _CLASSES, "quintile")
    return _placed(groups, ("month", "hy"), "cs")
