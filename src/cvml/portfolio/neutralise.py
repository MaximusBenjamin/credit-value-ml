"""Signals made neutral to duration-times-spread (DTS), and the groups every sort uses.

Groups are cut by rank. Equal values are ordered by a seeded hash of the CUSIP,
never by the order of the rows, so the same table in any order gives the same
groups. The quintile classifier uses the same tie rule.
"""

import hashlib
from collections.abc import Sequence

import polars as pl

__all__ = ["demean", "equal_groups", "neutralise", "with_tie_key"]


def with_tie_key(table: pl.DataFrame, seed: int) -> pl.DataFrame:
    """``table`` with ``tie``: the SHA-256 of the seed and the row's ``cusip``."""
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
    """Cut each ``by`` group into ``groups`` parts of equal size by the rank of ``value``.

    Adds ``name``, 1 for the lowest values up to ``groups``. ``table`` needs the
    ``tie`` column of :func:`with_tie_key`; ``value`` may hold no missing value.
    Returns the rows sorted by ``by``, ``value`` and ``tie``.
    """
    if table[value].null_count():
        raise ValueError(f"cannot rank a missing {value}")
    rank = pl.int_range(pl.len()).over(by)
    return table.sort(*by, value, "tie").with_columns(
        (rank * groups // pl.len().over(by) + 1).alias(name)
    )


def demean(value: str, by: Sequence[str]) -> pl.Expr:
    """``value`` minus its mean within each ``by`` group.

    The group's smallest value is taken off first, so that a group of equal values
    gives exact zeros and rounding cannot order them.
    """
    shifted = pl.col(value) - pl.col(value).min().over(by)
    return shifted - shifted.mean().over(by)


def neutralise(table: pl.DataFrame, groups: int) -> pl.DataFrame:
    """The signal minus its mean within month x universe x DTS group.

    ``table`` holds the bonds that are ranked, with ``month``, ``hy``, ``dts``,
    ``signal`` and ``tie``. Adds ``dts_group`` (cut within month x universe) and
    ``neutral``; the mean is the plain average of the group's bonds.
    """
    grouped = equal_groups(table, ("month", "hy"), "dts", groups, "dts_group")
    return grouped.with_columns(neutral=demean("signal", ("month", "hy", "dts_group")))
