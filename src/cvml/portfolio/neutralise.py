"""Signals made neutral to duration-times-spread (DTS), and the groups every sort uses.

Groups are cut by rank. Equal values are ordered by a seeded hash of the CUSIP,
never by the order of the rows, so the same table in any order gives the same
groups. The quintile classifier uses the same tie rule.

Taking off a group's mean rounds, and differently in each group: two bonds whose
neutral signals are equal can differ in the last digits. Such a difference does
not order them (:data:`TIE_TOLERANCE`).
"""

import hashlib
from collections.abc import Sequence

import polars as pl

__all__ = ["TIE_TOLERANCE", "demean", "equal_groups", "neutralise", "with_tie_key"]

# Neighbours in the order of a neutral signal are equal when they differ by no
# more than this share of the largest absolute signal of their month and universe:
# far above rounding (about 2 ** -52 of it), far below a real difference.
TIE_TOLERANCE = 2.0**-40


def with_tie_key(table: pl.DataFrame, seed: int) -> pl.DataFrame:
    """The table with a column ``tie`` that orders equal values.

    ``table`` needs ``cusip`` as text. ``seed`` is the study's seed. ``tie`` is the
    SHA-256 of ``"<seed>:<cusip>"`` in hex digits. Rows and their order stay.
    """
    cusips = table["cusip"].unique().sort()
    keys = pl.DataFrame(
        {
            "cusip": cusips,
            "tie": [hashlib.sha256(f"{seed}:{cusip}".encode()).hexdigest() for cusip in cusips],
        },
        schema={"cusip": cusips.dtype, "tie": pl.String},
    )
    return table.join(keys, on="cusip", how="left", validate="m:1", maintain_order="left")


def equal_groups(
    table: pl.DataFrame, by: Sequence[str], value: str, groups: int, name: str
) -> pl.DataFrame:
    """Cut each group into parts of equal size by the rank of one column.

    ``table`` needs the columns ``by``, ``value`` and ``tie`` (of
    :func:`with_tie_key`). ``groups`` is the number of parts and ``name`` the column
    to add, 1 for the lowest values up to ``groups``. Returns the rows sorted by
    ``by``, ``value`` and ``tie``. Raises :class:`ValueError` if ``value`` has a
    missing value.

    A column ``<value>_scale`` says that ``value`` was computed and carries
    rounding: neighbours in its order that differ by at most :data:`TIE_TOLERANCE`
    times the scale count as equal, and follow ``tie``.
    """
    if table[value].null_count():
        raise ValueError(f"cannot rank a missing {value}")
    order = value
    scale = f"{value}_scale"
    if scale in table.columns:
        order = "_run"
        apart = pl.col(value).diff() > TIE_TOLERANCE * pl.col(scale)
        table = table.sort(*by, value).with_columns(_run=apart.fill_null(False).cum_sum().over(by))
    rank = pl.int_range(pl.len()).over(by)
    ranked = table.sort(*by, order, "tie").with_columns(
        (rank * groups // pl.len().over(by) + 1).alias(name)
    )
    return ranked.drop("_run", strict=False)


def demean(value: str, by: Sequence[str]) -> pl.Expr:
    """An expression: ``value`` minus its mean within each ``by`` group.

    ``value`` names a column and ``by`` the columns of the group. The group's smallest
    value is taken off first, so that a group of equal values gives exact zeros and
    rounding cannot order them.
    """
    shifted = pl.col(value) - pl.col(value).min().over(by)
    return shifted - shifted.mean().over(by)


def neutralise(table: pl.DataFrame, groups: int) -> pl.DataFrame:
    """The signal minus its mean within month x universe x DTS group.

    ``table`` holds the bonds that are ranked, with ``month``, ``hy``, ``dts``
    (duration times spread), ``signal`` and ``tie``. ``groups`` is the number of DTS
    groups. Adds ``dts_group`` (cut within month x universe), ``neutral`` (the mean
    is the plain average of the group's bonds) and ``neutral_scale``, the largest
    absolute signal of the month and universe, by which :func:`equal_groups` knows
    rounding from a difference. Returns the rows in the order of
    :func:`equal_groups`. Raises :class:`ValueError` if ``dts`` is missing.
    """
    grouped = equal_groups(table, ("month", "hy"), "dts", groups, "dts_group")
    return grouped.with_columns(
        neutral=demean("signal", ("month", "hy", "dts_group")),
        neutral_scale=pl.col("signal").abs().max().over("month", "hy"),
    )
