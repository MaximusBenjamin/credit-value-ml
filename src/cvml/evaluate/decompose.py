"""Split returns into carry, spread change, defaults and what is left::

    parts = bond_parts(panel)
    split = portfolio_parts(result.weights, parts, "ig")  # result of sorts.backtest

The four parts (:data:`cvml.evaluate.compare.PARTS`) add up to the return over the
matching Treasury, ``ret_vw - tret``. ``month`` is always the return month: that
of the panel row whose return is split, as in
:class:`cvml.portfolio.sorts.Backtest`.

With the credit spread ``s`` of the daily panel on ``dt_s`` (start) and ``dt_e``
(end), and the modified duration ``D`` and convexity ``C`` on ``dt_s``::

    carry         = s_start * calendar days from dt_s to dt_e / 365
    spread_change = -D * (s_end - s_start) + C / 2 * (s_end - s_start) ** 2
    unexplained   = return - carry - spread_change

In three cases the formula is not used, and the whole return but carry goes to
``default_missing``: the bond is in default at the end of the month
(``default``); a spread is missing at either end (``missing_spread``; without a
start spread, carry is 0); or ``D * |s_end - s_start|`` is above
:data:`LARGE_MOVE`, where the formula no longer describes a price
(``large_move``).
"""

from pathlib import Path

import polars as pl

from cvml.config import Config, load_config
from cvml.data.calendar import account
from cvml.data.daily import period_spreads
from cvml.evaluate.compare import MONTH, PARTS
from cvml.portfolio.sorts import UNIVERSES

__all__ = ["LARGE_MOVE", "bond_parts", "portfolio_parts"]

# Start duration times the absolute spread change above which the formula is not used.
LARGE_MOVE = 0.5


def bond_parts(
    panel: pl.DataFrame,
    *,
    large_move: float = LARGE_MOVE,
    daily_path: Path | None = None,
    config: Config | None = None,
) -> pl.DataFrame:
    """The four parts of each bond-month's return.

    ``panel`` is the output of :func:`cvml.data.panel.load_panel`, or any rows of it:
    it needs ``cusip``, ``date``, ``month``, ``ret_type``, ``ret_vw``, ``tret``,
    ``dt_s`` and ``dt_e``. ``large_move`` is the start duration times spread change
    above which the formula is not used. ``daily_path`` is a daily panel file, by
    default the pinned one, and ``config`` defaults to the settings file.

    Returns ``cusip``, ``month``, the four parts (decimals per month) and ``reason``:
    why the return is in ``default_missing`` (``default``, ``missing_spread`` or
    ``large_move``), null where it is not. A bond-month without a return, which
    includes every locked one, has no row. Raises :class:`ValueError` where both
    spreads are there but the start duration or convexity is not.
    """
    config = config or load_config()
    spreads = period_spreads(panel, daily_path, config)
    returns = panel.select(
        "cusip",
        MONTH,
        "ret_type",
        excess=pl.col("ret_vw").cast(pl.Float64) - pl.col("tret").cast(pl.Float64),
    )
    joined = returns.join(spreads, on=["cusip", MONTH], how="left", validate="1:1")
    account("decomposition: spreads", panel.height, joined.height)
    rows = joined.filter(pl.col("excess").is_not_null())
    account(
        "decomposition: returns",
        joined.height,
        rows.height,
        {"no_return": joined["excess"].null_count()},
    )

    start, end, duration, convexity = (
        pl.col(name).cast(pl.Float64) for name in ("cs_s", "cs_e", "mod_dur_s", "convexity_s")
    )
    change = end - start
    days = (pl.col("dt_e") - pl.col("dt_s")).dt.total_days()
    reason = (
        pl.when(pl.col("ret_type").ne_missing(config.universe.eligible_ret_type))
        .then(pl.lit("default"))
        .when(change.is_null())
        .then(pl.lit("missing_spread"))
        .when(duration * change.abs() > large_move)
        .then(pl.lit("large_move"))
    )
    rows = rows.with_columns(
        reason=reason,
        carry=(start * days / 365).fill_null(0.0),
        formula=-duration * change + convexity / 2 * change**2,
    )
    blind = rows.filter(pl.col("reason").is_null() & pl.col("formula").is_null()).height
    if blind:
        raise ValueError(f"{blind} bond-months have spreads but no start duration or convexity")

    normal = pl.col("reason").is_null()
    rest = pl.col("excess") - pl.col("carry")
    return rows.with_columns(
        spread_change=pl.when(normal).then("formula").otherwise(0.0),
        default_missing=pl.when(normal).then(0.0).otherwise(rest),
        unexplained=pl.when(normal).then(rest - pl.col("formula")).otherwise(0.0),
    ).select("cusip", MONTH, *PARTS, "reason")


def portfolio_parts(weights: pl.DataFrame, parts: pl.DataFrame, universe: str) -> pl.DataFrame:
    """``month`` and the four parts of a portfolio's gross return in one universe.

    ``weights`` has ``universe``, ``month``, ``cusip`` and ``return_weight``, the
    signed weight a bond's return counts with, as
    :attr:`cvml.portfolio.sorts.Backtest.weights` does. ``parts`` comes from
    :func:`bond_parts`. ``universe`` is ``ig`` or ``hy``. The parts of a month add up
    to the portfolio's gross return over Treasuries, a decimal per month. Raises
    :class:`ValueError` for another universe or a held bond without parts.
    """
    if universe not in UNIVERSES:
        raise ValueError(f"unknown universe: {universe}")
    held = weights.filter((pl.col("universe") == universe) & (pl.col("return_weight") != 0))
    joined = held.select("cusip", MONTH, "return_weight").join(
        parts, on=["cusip", MONTH], how="left", validate="m:1"
    )
    account("decomposition: holdings", held.height, joined.height)
    without = joined["carry"].null_count()
    if without:
        raise ValueError(f"{without} held bond-months have no return to split")
    return (
        joined.group_by(MONTH)
        .agg((pl.col(name) * pl.col("return_weight")).sum() for name in PARTS)
        .sort(MONTH)
    )
