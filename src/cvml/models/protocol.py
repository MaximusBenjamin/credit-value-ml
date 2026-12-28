"""Which rows train a model and which rows it scores, apart from any model.

Protocol B (primary) scores month ``t`` issuer group by issuer group: the model
for group ``k`` trains on the other groups over the months up to and including
``t``, recent months weighing more. It is repeated under several issuer-to-fold
assignments, whose predictions the caller averages. Protocol A (secondary) is
refitted each January on every earlier month.

Splits are row positions in the panel they were built from. Always pass the
whole panel and pick the universe with ``rows``: two issuers can be linked by a
row outside the universe or the training window. Only ``date``, ``permno`` and
``issuer_cusip`` are read.

Months are month indices, ``year * 12 + month``, as ``cvml.config.Month.index``.
"""

import hashlib
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components

from cvml.config import Config


class Model(Protocol):
    """What every model of the study offers.

    A model is handed numbers only: ``X`` (rows by inputs), the target ``y`` and
    the row weights ``w``. It never sees ``cusip``, ``date`` or a return.
    """

    def fit(self, X: NDArray[np.float64], y: NDArray[np.float64], w: NDArray[np.float64]) -> object:
        """Fit on the rows of ``X`` with target ``y`` and row weights ``w``."""
        ...

    def predict(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        """The predicted target of each row of ``X``."""
        ...


@dataclass(frozen=True)
class Split:
    """One fit: the rows to train on, their weights and the rows to score.

    ``assignment`` and ``fold`` are ``None`` under protocol A, which holds no
    issuer out. ``n_rows`` is the length of the panel the positions point into.
    """

    score_months: tuple[int, ...]
    assignment: int | None
    fold: int | None
    train: NDArray[np.int64]
    weight: NDArray[np.float64]
    score: NDArray[np.int64]
    n_rows: int


def issuer_groups(panel: pl.DataFrame) -> pl.Series:
    """The issuer group of every row, so that one issuer stays in one fold.

    ``panel`` needs ``permno`` and ``issuer_cusip``. Rows belong together when they
    share a ``permno`` or an ``issuer_cusip``, directly or through other rows.
    Returns a text column ``issuer_group``, one value per row: ``permno:<smallest
    permno of the group>``, or ``cusip:<issuer_cusip>`` for a group without any
    ``permno``. Raises :class:`ValueError` for a ``permno`` that is not a whole number
    and for rows with neither identifier.
    """
    permno = panel["permno"]
    if permno.dtype.is_float():
        permno = permno.fill_nan(None)
        if (permno != permno.floor()).any():
            raise ValueError("permno holds a number that is not whole")
    keys = pl.DataFrame(
        [
            permno.cast(pl.Int64).alias("permno"),
            panel["issuer_cusip"].cast(pl.String).alias("cusip"),
        ]
    )
    unidentified = keys.filter(pl.col("permno").is_null() & pl.col("cusip").is_null()).height
    if unidentified:
        raise ValueError(f"{unidentified} rows have neither permno nor issuer_cusip")

    # A graph with one node per identifier and an edge wherever a row has both.
    # The permno nodes come first, so the first node of a component names it.
    permnos = keys["permno"].drop_nulls().unique().sort()
    cusips = keys["cusip"].drop_nulls().unique().sort()
    n_nodes = len(permnos) + len(cusips)
    nodes = keys.select(
        permno=pl.col("permno").replace_strict(
            permnos, np.arange(len(permnos)), default=None, return_dtype=pl.Int64
        ),
        cusip=pl.col("cusip").replace_strict(
            cusips, np.arange(len(permnos), n_nodes), default=None, return_dtype=pl.Int64
        ),
    )
    edges = nodes.drop_nulls().unique()
    graph = coo_array(
        (np.ones(edges.height), (edges["permno"].to_numpy(), edges["cusip"].to_numpy())),
        shape=(n_nodes, n_nodes),
    )
    _, component = connected_components(graph, directed=False)
    _, first_node = np.unique(component, return_index=True)
    names = pl.concat(
        [
            pl.select("permno:" + permnos.cast(pl.String)).to_series(),
            pl.select("cusip:" + cusips).to_series(),
        ]
    )
    row_node = nodes.select(pl.coalesce("permno", "cusip")).to_series().to_numpy()
    return names.gather(first_node[component][row_node]).alias("issuer_group")


def fold_of(group: str, assignment: int, seed: int, folds: int) -> int:
    """The fold of one issuer group, the same in every process and on every machine.

    ``group`` is a name of :func:`issuer_groups`, ``assignment`` the number of the
    issuer-to-fold assignment, ``seed`` the study's seed and ``folds`` how many folds
    there are. Returns a number from 0 to ``folds - 1``.
    """
    digest = hashlib.sha256(f"{group}|{assignment}|{seed}".encode()).digest()
    return int.from_bytes(digest, "big") % folds


def assign_folds(panel: pl.DataFrame, config: Config) -> NDArray[np.int64]:
    """The fold of every row under every assignment, shaped (rows, assignments).

    ``panel`` needs ``permno`` and ``issuer_cusip``. ``config`` gives the seed, the
    number of folds and the number of assignments. Raises what
    :func:`issuer_groups` raises.
    """
    row_group = issuer_groups(panel)
    groups = row_group.unique().sort()
    group_of_row = row_group.replace_strict(
        groups, np.arange(len(groups)), return_dtype=pl.Int64
    ).to_numpy()
    table = np.array(
        [
            [
                fold_of(group, assignment, config.base_seed, config.protocol.folds)
                for assignment in range(config.protocol.fold_assignments)
            ]
            for group in groups
        ],
        dtype=np.int64,
    )
    folds: NDArray[np.int64] = table[group_of_row]
    return folds


def protocol_a(
    panel: pl.DataFrame,
    rows: NDArray[np.bool_],
    score_months: Iterable[int],
    config: Config,
) -> Iterator[Split]:
    """Splits that use the past only: one per year, trained on all earlier months.

    ``panel`` needs ``date``. ``rows`` is a boolean mask over it that marks the rows
    in play, both to train on and to score. ``score_months`` are month indices.
    ``config`` is unused; it keeps the signature of :func:`protocol_b`.

    Yields one :class:`Split` a year, trained on the rows before that January, with
    equal weights. A year with nothing to score yields no split; a year without
    earlier months yields one with an empty ``train``. Raises :class:`ValueError` if
    ``rows`` is not such a mask or a date is missing.
    """
    months = _month_indices(panel, rows)
    wanted = sorted(set(score_months))
    for year in sorted({(month - 1) // 12 for month in wanted}):
        january = year * 12 + 1
        in_year = tuple(month for month in wanted if january <= month < january + 12)
        score = np.flatnonzero(rows & np.isin(months, in_year))
        if score.size == 0:
            continue
        train = np.flatnonzero(rows & (months < january))
        yield Split(in_year, None, None, train, np.ones(train.size), score, panel.height)


def protocol_b(
    panel: pl.DataFrame,
    rows: NDArray[np.bool_],
    score_months: Iterable[int],
    config: Config,
) -> Iterator[Split]:
    """Splits with the same information: one per month, assignment and fold.

    ``panel`` needs ``date``, ``permno`` and ``issuer_cusip``. ``rows`` is a boolean
    mask over it that marks the rows in play, both to train on and to score.
    ``score_months`` are month indices. ``config`` gives the folds, the window and
    the half-life.

    Yields :class:`Split` objects. The model that scores a fold at month ``t`` trains
    on the other folds over the ``train_months`` months ending at ``t``. A row's
    weight halves for every ``half_life_months`` it lies before ``t``. A fold with
    nothing to score yields no split. Under each assignment every row in play at a
    score month is scored once. Raises :class:`ValueError` if ``rows`` is not such a
    mask, a date is missing, or an issuer cannot be identified.
    """
    months = _month_indices(panel, rows)
    folds = assign_folds(panel, config)
    settings = config.protocol
    for month in sorted(set(score_months)):
        window = np.flatnonzero(rows & (months > month - settings.train_months) & (months <= month))
        weight = 0.5 ** ((month - months[window]) / settings.half_life_months)
        current = window[months[window] == month]
        for assignment in range(settings.fold_assignments):
            window_folds = folds[window, assignment]
            current_folds = folds[current, assignment]
            for fold in range(settings.folds):
                score = current[current_folds == fold]
                if score.size == 0:
                    continue
                others = window_folds != fold
                yield Split(
                    (month,),
                    assignment,
                    fold,
                    window[others],
                    weight[others],
                    score,
                    panel.height,
                )


def fit_predict(
    model: Model, X: NDArray[np.float64], y: NDArray[np.float64], split: Split
) -> NDArray[np.float64]:
    """Fit ``model`` on the training rows of ``split`` and predict its score rows.

    ``model`` is any :class:`Model`. ``X`` (a float array, rows by inputs) and ``y``
    hold one row per panel row, in the panel's order. ``split`` comes from
    :func:`protocol_a` or :func:`protocol_b`. Returns the predictions in the order of
    ``split.score``. Raises :class:`TypeError` if ``X`` is not such an array, and
    :class:`ValueError` if a length does not fit the panel.
    """
    if X.ndim != 2 or X.dtype.kind != "f":
        raise TypeError("X must be a two-dimensional array of floats")
    if len(X) != split.n_rows or len(y) != split.n_rows:
        raise ValueError(f"X and y must have the {split.n_rows} rows of the panel")
    model.fit(X[split.train], y[split.train], split.weight)
    return model.predict(X[split.score])


def _month_indices(panel: pl.DataFrame, rows: NDArray[np.bool_]) -> NDArray[np.int64]:
    """The month index of every row, after checking that ``rows`` is a row mask."""
    if rows.dtype != np.bool_ or rows.shape != (panel.height,):
        raise ValueError("rows must be a boolean mask with one entry per panel row")
    date = panel["date"]
    if date.null_count():
        raise ValueError("date is missing in some rows")
    index = date.dt.year().cast(pl.Int64) * 12 + date.dt.month().cast(pl.Int64)
    return index.to_numpy()
