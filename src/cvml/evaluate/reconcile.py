"""Rebuild the publisher's value factors from the bond panel, as a check of the data.

For each signal and formation month ``t``, the bonds that have the signal are cut
into deciles at its percentiles. The factor of month ``t + 1`` is the
value-weighted return of the top decile minus that of the bottom decile. The
weight is ``mcap_e`` of row ``t``: the market value at the price of ``dt_e``, where
the return starts. A bond without a return in month ``t + 1`` is left out after
the cuts are set, so the cuts use only what is known at ``t``.

Four deliberate mistakes are built beside it, to show that the limits catch them:
the return of month ``t`` itself, the return of month ``t + 2``, equal weights and
``sze`` as the weight, which is the market value at the signal date.

**Holdout lock.** :func:`load_published` hides the publisher's returns of holdout
months. :func:`rebuild` compares over the whole period, holdout included, and
returns whole-period summaries, no monthly value.

Run as ``python -m cvml.evaluate.reconcile``. It writes ``reconciliation.csv``,
below ``$CVML_OUT/results`` in a job and into ``results/`` otherwise, and exits
non-zero unless the rebuild passes and every mistake fails.
"""

import logging
import os
import sys
from pathlib import Path

import polars as pl

from cvml.config import load_config
from cvml.data.calendar import (
    account,
    month_index,
    published_signal_returns,
    returns_locked,
)
from cvml.data.manifest import check_pinned, default_dir, load_manifest

__all__ = [
    "CORRECT",
    "MISTAKES",
    "RETURN_TYPES",
    "SIGNALS",
    "as_expected",
    "load_published",
    "long_short",
    "rebuild",
    "reconcile",
    "variant_bonds",
]

SIGNALS = ("val_hz", "val_ipr", "cs")
# The publisher's return types: over the risk-free rate, and duration-adjusted.
RETURN_TYPES = ("exc", "dur")
DECILES = 10

# The limits the rebuild must meet. Gaps and differences are monthly decimals.
EXPECTED_MONTHS = 279
MIN_CORRELATION = 0.999
MAX_MEAN_GAP = 0.00015
# The largest difference in any month: the publisher's series itself, up to rounding.
MAX_DIFFERENCE = 1e-6

CORRECT = "as_published"
SAME_MONTH = "same_month"
ONE_MONTH_LATE = "one_month_late"
EQUAL_WEIGHTS = "equal_weights"
SIGNAL_DAY_WEIGHT = "signal_day_weight"
MISTAKES = (SAME_MONTH, ONE_MONTH_LATE, EQUAL_WEIGHTS, SIGNAL_DAY_WEIGHT)

_FACTOR_FILE = "single_sort_extended_2026.parquet"
_REPOSITORY = Path(__file__).resolve().parents[3]
_log = logging.getLogger(__name__)


def load_published(path: Path | None = None) -> pl.DataFrame:
    """The publisher's decile long-short returns for :data:`SIGNALS`.

    ``path`` is the publisher's factor file, by default the pinned one, whose checksum
    is then checked. Returns ``month`` (the month the return is earned), ``signal``,
    ``return_type`` and ``published`` (decimal per month). All bonds, value-weighted.
    ``published`` is null in the months of a closed holdout; the rows stay. Raises
    :class:`ValueError` when a factor month is repeated.
    """
    locked = returns_locked(pl.col("month"), load_config())
    return _published_factors(path).with_columns(
        published=pl.when(locked).then(None).otherwise("published")
    )


def _published_factors(path: Path | None = None) -> pl.DataFrame:
    """The table of :func:`load_published` with every month. Knows nothing of the lock."""
    if path is None:
        path = default_dir() / load_manifest()[_FACTOR_FILE].path
        check_pinned(path)
    table = (
        pl.scan_parquet(path)
        .filter(
            pl.col("factor").cast(pl.String).is_in(SIGNALS),
            pl.col("return_type").cast(pl.String).is_in(RETURN_TYPES),
            pl.col("rating_type").cast(pl.String) == "all",
            pl.col("leg").cast(pl.String) == "ls",
            pl.col("weighting").cast(pl.String) == "vw",
            pl.col("num_portfolios") == DECILES,
        )
        .select(
            month=month_index("date"),
            signal=pl.col("factor").cast(pl.String),
            return_type=pl.col("return_type").cast(pl.String),
            published=pl.col("return").fill_nan(None),
        )
        .collect()
    )
    repeated = table.height - table.select("month", "signal", "return_type").n_unique()
    if repeated:
        raise ValueError(f"{path}: {repeated} rows repeat a factor month")
    return table.sort("signal", "return_type", "month")


def variant_bonds(panel: pl.DataFrame, variant: str) -> pl.DataFrame:
    """One row per bond and formation month, with the return the variant gives it.

    ``panel`` is the output of
    :func:`~cvml.data.calendar.published_signal_returns`: it needs ``cusip``,
    ``month``, ``next_ret_vw``, ``next_tret``, ``next_rfret``, ``mcap_e`` and, for
    ``signal_day_weight``, ``sze``. ``variant`` is :data:`CORRECT` (``as_published``)
    or one of :data:`MISTAKES` (``same_month``, ``one_month_late``,
    ``equal_weights``, ``signal_day_weight``).

    Returns the other columns of ``panel`` with ``return_month`` (month index),
    ``weight``, and ``exc`` (return over the risk-free rate) and ``dur`` (over
    Treasuries), decimals per month and null where there is no return. Raises
    :class:`ValueError` for another variant.
    """
    if variant not in (CORRECT, *MISTAKES):
        raise ValueError(f"unknown variant: {variant}")
    returns = panel.select(
        "cusip",
        "month",
        exc=pl.col("next_ret_vw") - pl.col("next_rfret"),
        dur=pl.col("next_ret_vw") - pl.col("next_tret"),
    )
    # A row holds the return of month + 1. Re-keying it moves that return to another signal.
    shift = {SAME_MONTH: 1, ONE_MONTH_LATE: -1}.get(variant, 0)
    moved = returns.with_columns(month=pl.col("month") + shift)
    bonds = panel.drop("next_ret_vw", "next_tret", "next_rfret").join(
        moved, on=["cusip", "month"], how="left", validate="1:1", maintain_order="left"
    )
    account(f"{variant}: returns", panel.height, bonds.height)
    weight = {
        EQUAL_WEIGHTS: pl.lit(1.0),
        SIGNAL_DAY_WEIGHT: pl.col("sze").cast(pl.Float64),
    }.get(variant, pl.col("mcap_e").cast(pl.Float64))
    return bonds.with_columns(return_month=pl.col("month") + 1 - shift, weight=weight)


def long_short(bonds: pl.DataFrame, signal: str) -> pl.DataFrame:
    """Top-minus-bottom decile returns of one signal, one row per return month.

    ``bonds`` has ``month``, ``return_month``, ``weight``, ``exc``, ``dur`` and the
    column named ``signal``, as :func:`variant_bonds` gives them. The cuts of a month
    are the 10th and 90th percentiles of the signal, interpolated linearly, over
    every bond that has it: the bottom decile is at or below the first and the top
    decile above the second. Returns ``month`` (the return month), ``return_type``
    (``exc`` or ``dur``) and ``ours`` (decimal per month).
    """
    ranked = bonds.filter(pl.col(signal).is_not_null())
    low = pl.col(signal).quantile(1 / DECILES, "linear").over("month")
    high = pl.col(signal).quantile(1 - 1 / DECILES, "linear").over("month")
    sided = ranked.with_columns(
        side=pl.when(pl.col(signal) > high)
        .then(pl.lit("top"))
        .when(pl.col(signal) <= low)
        .then(pl.lit("bottom"))
    )
    extreme = sided.filter(pl.col("side").is_not_null())
    weighted = extreme.filter(pl.col("weight") > 0)
    held = weighted.filter(pl.col("exc").is_not_null() & pl.col("dur").is_not_null())
    account(
        f"sort on {signal}",
        bonds.height,
        held.height,
        {
            "no_signal": bonds.height - ranked.height,
            "middle_deciles": ranked.height - extreme.height,
            "no_weight": extreme.height - weighted.height,
            "no_return": weighted.height - held.height,
        },
    )
    weight = pl.col("weight")
    legs = held.group_by("return_month", "side").agg(
        (pl.col(name) * weight).sum() / weight.sum() for name in RETURN_TYPES
    )
    both = legs.filter(side="top").join(
        legs.filter(side="bottom"), on="return_month", suffix="_bottom", validate="1:1"
    )
    return (
        both.select(
            month="return_month",
            **{name: pl.col(name) - pl.col(f"{name}_bottom") for name in RETURN_TYPES},
        )
        .unpivot(index="month", variable_name="return_type", value_name="ours")
        .sort("return_type", "month")
    )


def reconcile(panel: pl.DataFrame, published: pl.DataFrame) -> pl.DataFrame:
    """Compare every variant with the published series, one row per comparison.

    ``panel`` is as for :func:`variant_bonds`, with the signals of :data:`SIGNALS`,
    and ``published`` is that of :func:`load_published`. Each row is held over the
    months that both series have.

    Returns ``signal``, ``return_type``, ``variant``, ``months``, ``first_month``,
    ``last_month``, ``correlation``, ``mean_ours``, ``mean_published``,
    ``max_difference`` (the largest absolute difference of any month), ``mean_gap``
    (ours minus the publisher's), ``correlation_ok``, ``gap_ok``, ``difference_ok``
    and ``passes``, which needs the month count and all three limits. Returns are
    decimals per month.
    """
    rows = []
    for variant in (CORRECT, *MISTAKES):
        bonds = variant_bonds(panel, variant)
        for signal in SIGNALS:
            ours = long_short(bonds, signal)
            for return_type in RETURN_TYPES:
                mine = ours.filter(return_type=return_type).select("month", "ours")
                theirs = published.filter(
                    (pl.col("signal") == signal) & (pl.col("return_type") == return_type)
                ).select("month", "published")
                both = mine.join(theirs, on="month", validate="1:1").drop_nulls()
                account(
                    f"{variant} {signal} {return_type}: match published months",
                    mine.height,
                    both.height,
                    {"not_published": mine.height - both.height},
                )
                stats = both.select(
                    months=pl.len(),
                    first=pl.col("month").min(),
                    last=pl.col("month").max(),
                    correlation=pl.corr("ours", "published"),
                    mean_ours=pl.col("ours").mean(),
                    mean_published=pl.col("published").mean(),
                    max_difference=(pl.col("ours") - pl.col("published")).abs().max(),
                ).row(0, named=True)
                rows.append(
                    {
                        "signal": signal,
                        "return_type": return_type,
                        "variant": variant,
                        "months": stats["months"],
                        "first_month": _month_name(stats["first"]),
                        "last_month": _month_name(stats["last"]),
                        "correlation": stats["correlation"],
                        "mean_ours": stats["mean_ours"],
                        "mean_published": stats["mean_published"],
                        "max_difference": stats["max_difference"],
                    }
                )
    gap = pl.col("mean_ours") - pl.col("mean_published")
    return (
        pl.DataFrame(rows)
        .with_columns(
            mean_gap=gap,
            correlation_ok=(pl.col("correlation") >= MIN_CORRELATION).fill_null(False),
            gap_ok=(gap.abs() <= MAX_MEAN_GAP).fill_null(False),
            difference_ok=(pl.col("max_difference") <= MAX_DIFFERENCE).fill_null(False),
        )
        .with_columns(
            passes=(pl.col("months") == EXPECTED_MONTHS)
            & pl.col("correlation_ok")
            & pl.col("gap_ok")
            & pl.col("difference_ok")
        )
    )


def rebuild() -> pl.DataFrame:
    """The table of :func:`reconcile` on the real files, over the whole period.

    The holdout months are included, so every row summarises them too. It holds no
    monthly value. Raises what loading the raw files raises.
    """
    return reconcile(published_signal_returns(SIGNALS), _published_factors())


def as_expected(result: pl.DataFrame) -> pl.Expr:
    """True where the rebuild passes, and where a mistake misses its limit.

    ``result`` is the table of :func:`reconcile`; the expression reads ``variant``,
    ``passes``, ``correlation_ok``, ``gap_ok`` and ``difference_ok``. The wrong
    weight must miss the largest difference, the one limit that sees it. The other
    mistakes must miss the correlation or the mean gap. A different number of months
    alone does not count as catching one.
    """
    caught = ~(pl.col("correlation_ok") & pl.col("gap_ok"))
    return (
        pl.when(pl.col("variant") == CORRECT)
        .then(pl.col("passes"))
        .when(pl.col("variant") == SIGNAL_DAY_WEIGHT)
        .then(~pl.col("difference_ok"))
        .otherwise(caught)
    )


def _month_name(month: int | None) -> str | None:
    return None if month is None else f"{(month - 1) // 12}-{(month - 1) % 12 + 1:02d}"


def _output_path() -> Path:
    base = Path(os.environ.get("CVML_OUT") or _REPOSITORY)
    return base / "results" / "reconciliation.csv"


def main() -> int:
    """Rebuild the factors, write ``reconciliation.csv`` and print it.

    Returns the exit code: 0 when every comparison is as :func:`as_expected` says,
    else 1. Raises what :func:`rebuild` raises.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    result = rebuild()
    path = _output_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    result.write_csv(path, float_precision=8)
    print(path.read_text(), end="")
    failed = result.filter(~as_expected(result))
    print(f"{result.height - failed.height} of {result.height} comparisons as expected")
    print(f"written: {path}")
    return 1 if failed.height else 0


if __name__ == "__main__":
    sys.exit(main())
