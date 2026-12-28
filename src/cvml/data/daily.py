"""Trading costs, the credit spread at both ends of each return, and later prices.

``python -m cvml.data.daily`` writes ``results/cost_summary.csv``.

**Costs.** A bond-month's half-spread is half of its relative bid-ask spread
``spd_rel`` in the monthly panel (a fraction of the price). A missing or negative
spread takes the median of the valid spreads of its month x universe (IG, HY) x
size tercile x maturity bucket. Size is the face amount outstanding ``fce_val``:
unlike a market value it is known for bonds that did not trade, and it is not a
price. ``cost_rule`` says which rule was used.

**Spreads.** ``credit_spread``, ``mod_dur`` and ``convexity`` of the daily panel
on a row's ``dt_s`` and ``dt_e``. A day without them stays missing.

**Convexity** is in years squared: it needs no scaling. Checked against a
second difference of the price of the bond's cash flows (:func:`convexity_check`)
on 1,000 non-callable bonds of the development period: the median of estimate /
column is 1.004 and of column / ``mod_dur`` squared 1.25, and 985 bonds agree
within 5%. The exceptions are mostly small notes from financial companies whose
published duration exceeds their maturity, which the estimate, built on a plain
bond, cannot match. They hold 0.18% of the sample's market value.

**Holdout lock.** No function here returns a price, price return, yield or
credit spread (nor a duration or convexity, which follow from them) of a bond for
a day after the development period until the holdout is open. Counts and yearly
medians over all bonds cover every year.
"""

import hashlib
import logging
import math
import os
import resource
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import polars as pl

from cvml.config import Config, load_config
from cvml.data.calendar import account, month_index, returns_locked
from cvml.data.manifest import check_pinned, default_dir, load_manifest
from cvml.data.panel import load_panel

__all__ = [
    "COST_RULES",
    "MATURITY_EDGES_YEARS",
    "SIZE_GROUPS",
    "convexity_check",
    "cost_summary",
    "dealer_spread_by_year",
    "estimate_convexity",
    "half_spreads",
    "main",
    "next_prices",
    "period_spreads",
    "raw_daily_path",
    "spread_coverage",
]

# The groups of the fallback for a missing or negative spread.
SIZE_GROUPS = 3
# Years to maturity: up to 5, over 5 up to 10, over 10.
MATURITY_EDGES_YEARS = (5.0, 10.0)
# In the order tried. A row without a size or a cell without a valid spread goes
# on to the next, coarser group.
COST_RULES = ("own", "cell", "month_universe_maturity", "month_universe")

_VALUES = ("credit_spread", "mod_dur", "convexity")
_ENDS = ("s", "e")
_PAYMENTS_PER_YEAR = (2, 1, 4, 12)
# Both durations are published with three decimals.
_DURATION_ROUNDING = 0.0015

_log = logging.getLogger(__name__)


def raw_daily_path() -> Path:
    """Where the raw daily panel lies in the raw data folder.

    The file need not exist. Raises :class:`~cvml.data.manifest.ManifestError` for a
    malformed manifest.
    """
    return default_dir() / load_manifest()["stage1_daily_panel_2026.parquet"].path


def half_spreads(panel: pl.DataFrame) -> pl.DataFrame:
    """The half-spread paid to trade each bond-month, never missing and never negative.

    ``panel`` needs ``cusip``, ``date``, ``month``, ``hy``, ``spd_rel`` (relative
    bid-ask spread, a fraction of the price), ``fce_val`` (thousand dollars) and
    ``tmat`` (years).

    Returns ``cusip``, ``date``, ``month``, ``half_spread`` (a fraction of the
    price) and ``cost_rule``, in the order of the input. ``cost_rule`` is one of
    :data:`COST_RULES`: ``own`` for the bond's own spread, else the group whose
    median was taken. Raises :class:`ValueError` when a month and universe has no
    valid spread at all.
    """
    universe = ("month", "hy")
    rank = pl.col("fce_val").rank("min").over(universe)
    rows = panel.select(
        "cusip",
        "date",
        "month",
        "hy",
        own=pl.when(pl.col("spd_rel") >= 0).then("spd_rel"),
        size=(rank - 1) * SIZE_GROUPS // pl.col("fce_val").count().over(universe),
        maturity=pl.when(pl.col("tmat").is_not_null()).then(
            pl.sum_horizontal(pl.col("tmat") > edge for edge in MATURITY_EDGES_YEARS)
        ),
    )
    median = pl.col("own").median()
    known = pl.col("maturity").is_not_null()
    groups = {
        "own": pl.col("own"),
        "cell": pl.when(known & pl.col("size").is_not_null()).then(
            median.over(*universe, "size", "maturity")
        ),
        "month_universe_maturity": pl.when(known).then(median.over(*universe, "maturity")),
        "month_universe": median.over(universe),
    }
    rows = rows.with_columns(**{f"_{name}": value for name, value in groups.items()})
    rule = pl.coalesce(
        pl.when(pl.col(f"_{name}").is_not_null()).then(pl.lit(name)) for name in COST_RULES
    )
    result = rows.select(
        "cusip",
        "date",
        "month",
        half_spread=pl.coalesce(f"_{name}" for name in COST_RULES) / 2,
        cost_rule=rule,
    )
    account("half spreads", panel.height, result.height)
    without = result["half_spread"].null_count()
    if without:
        raise ValueError(f"{without} rows are in a month and universe without any valid spread")
    counts = dict(result.group_by("cost_rule").len().sort("cost_rule").iter_rows())
    _log.info("half spreads by rule: %s", counts)
    return result


def period_spreads(
    panel: pl.DataFrame, path: Path | None = None, config: Config | None = None
) -> pl.DataFrame:
    """The credit spread, duration and convexity at both ends of each row's return.

    ``panel`` needs ``cusip``, ``date``, ``month``, ``dt_s`` and ``dt_e``. ``path``
    is a daily panel file with ``cusip_id``, ``trd_exctn_dt``, ``credit_spread``,
    ``mod_dur`` and ``convexity``; by default the pinned one. ``config`` gives the
    end of the development period, for the holdout lock.

    Returns one row per panel row, in the order of the input: ``cusip``, ``date``,
    ``month``, ``dt_s``, ``dt_e`` and ``cs_s``, ``cs_e`` (decimals per year),
    ``mod_dur_s``, ``mod_dur_e`` (years), ``convexity_s``, ``convexity_e`` (years
    squared). ``s`` is the start, on ``dt_s``, and ``e`` the end, on ``dt_e``. Null
    where the daily panel has no value, and for a locked day.

    Raises :class:`ValueError` for a missing identifier or price day, or a repeated
    bond-day in the daily panel.
    """
    config = config or load_config()
    keys = _ends_of(panel)
    daily = _read_days(path, _wanted(keys), _VALUES)
    locked = returns_locked(month_index("day"), config)
    daily = daily.with_columns(pl.when(locked).then(None).otherwise(name).alias(name)
                               for name in _VALUES)  # fmt: skip
    result = keys
    for end in _ENDS:
        names = {"day": f"dt_{end}", "credit_spread": f"cs_{end}"}
        names |= {name: f"{name}_{end}" for name in ("mod_dur", "convexity")}
        result = result.join(
            daily.rename(names),
            on=["cusip", f"dt_{end}"],
            how="left",
            validate="m:1",
            maintain_order="left",
        )
    account("period spreads", panel.height, result.height)
    for end in _ENDS:
        _log.info("dt_%s: %d rows without a credit spread", end, result[f"cs_{end}"].null_count())
    return result


def spread_coverage(panel: pl.DataFrame, path: Path | None = None) -> pl.DataFrame:
    """How many bond-months have a credit spread in the daily panel, by year.

    ``panel`` needs ``cusip``, ``date``, ``month``, ``dt_s`` and ``dt_e``. ``path``
    is a daily panel file with ``cusip_id``, ``trd_exctn_dt`` and
    ``credit_spread``; by default the pinned one.

    Returns ``year``, ``bond_months``, ``found_start``, ``found_end`` and
    ``found_both``, all counts. Only counts leave this function, so it covers every
    year. Raises :class:`ValueError` for a missing identifier or price day, or a
    repeated bond-day in the daily panel.
    """
    keys = _ends_of(panel)
    days = _read_days(path, _wanted(keys), ("credit_spread",))
    found = days.filter(pl.col("credit_spread").is_not_null()).select("cusip", "day")
    flags = keys
    for end in _ENDS:
        flags = flags.join(
            found.select("cusip", pl.col("day").alias(f"dt_{end}"), pl.lit(True).alias(end)),
            on=["cusip", f"dt_{end}"],
            how="left",
            validate="m:1",
        )
    account("spread coverage", panel.height, flags.height)
    has_start, has_end = (pl.col(name).fill_null(False) for name in _ENDS)
    return (
        flags.group_by(year=pl.col("date").dt.year())
        .agg(
            bond_months=pl.len(),
            found_start=has_start.sum(),
            found_end=has_end.sum(),
            found_both=(has_start & has_end).sum(),
        )
        .sort("year")
    )


def next_prices(
    rows: pl.DataFrame, months: int, path: Path | None = None, config: Config | None = None
) -> pl.DataFrame:
    """Each bond's first price after ``dt_e``, and the price return up to it.

    ``rows`` needs ``cusip``, ``month`` (month index) and ``dt_e``. ``months`` is
    how many calendar months after ``month`` a price may come and still count.
    ``path`` is a daily panel file with ``cusip_id``, ``trd_exctn_dt``, ``pr``,
    ``prfull`` and ``accall``; by default the pinned one. ``config`` gives the end
    of the development period.

    Returns one row per input row, in their order: ``cusip``, ``month``,
    ``outcome``, ``price_day`` and ``ret``. ``outcome`` is ``found`` (the first later
    price is at most ``months`` months after ``month``), ``late`` (it comes after
    that), ``never`` (those months are over and there is no later price) or
    ``open_end`` (they are not over and there is no price yet). ``ret`` is a decimal
    over the whole stretch, not per month, given for ``found`` only: the change of
    ``pr + accall``, so with coupons, over ``prfull`` on ``dt_e``. It is null when
    the daily panel has no price on ``dt_e``.

    While the holdout is closed no day after the development period is read, so
    "over" and "no later price" are as of the last day read. Raises
    :class:`ValueError` if ``cusip``, ``month`` or ``dt_e`` is missing.
    """
    config = config or load_config()
    keys = rows.select(pl.col("cusip").cast(pl.String), "month", pl.col("dt_e").cast(pl.Date))
    if keys.select(pl.any_horizontal(pl.all().is_null()).any()).item():
        raise ValueError("cusip, month or dt_e is missing in some rows")
    open_days = (
        pl.scan_parquet(_daily_file(path))
        .select(
            "pr",
            "prfull",
            "accall",
            cusip=pl.col("cusip_id"),
            day=pl.col("trd_exctn_dt").cast(pl.Date),
        )
        .filter(~returns_locked(month_index("day"), config))
    )
    last_month = open_days.select(month_index("day").max()).collect(engine="streaming").item()
    days = (
        open_days.join(keys.select("cusip").unique().lazy(), on="cusip", how="semi")
        .collect(engine="streaming")
        .with_columns(pl.col("pr", "prfull", "accall").cast(pl.Float64).fill_nan(None))
        .with_columns(value=pl.col("pr") + pl.col("accall"))
    )
    prices = days.select("cusip", price_day="day", end="value").drop_nulls().sort("price_day")
    joined = (
        keys.with_row_index("row")
        .join(
            days.select("cusip", dt_e="day", start="value", full="prfull"),
            on=["cusip", "dt_e"],
            how="left",
            validate="m:1",
        )
        .with_columns(after=pl.col("dt_e").dt.offset_by("1d"))
        .sort("after")
        # Both sides are sorted by the day; polars cannot check it within a bond.
        .join_asof(
            prices,
            left_on="after",
            right_on="price_day",
            by="cusip",
            strategy="forward",
            check_sortedness=False,
        )
        .sort("row")
    )
    account("next prices", rows.height, joined.height)
    outcome = (
        pl.when(pl.col("price_day").is_null())
        .then(
            pl.when(pl.col("month") + months <= last_month)
            .then(pl.lit("never"))
            .otherwise(pl.lit("open_end"))
        )
        .when(month_index("price_day") - pl.col("month") <= months)
        .then(pl.lit("found"))
        .otherwise(pl.lit("late"))
    )
    result = joined.with_columns(outcome=outcome).select(
        "cusip",
        "month",
        "outcome",
        "price_day",
        ret=pl.when((pl.col("outcome") == "found") & (pl.col("full") > 0)).then(
            (pl.col("end") - pl.col("start")) / pl.col("full")
        ),
    )
    counts = dict(result.group_by("outcome").len().sort("outcome").iter_rows())
    _log.info("next prices: %s", counts)
    return result


def dealer_spread_by_year(path: Path | None = None) -> pl.DataFrame:
    """The median relative dealer bid-ask spread of each year, in basis points.

    Taken over every bond-day with both a bid and an ask: ``(ask - bid) / mid``, the
    full spread. ``path`` is a daily panel file with ``trd_exctn_dt``, ``prc_bid``
    and ``prc_ask``; by default the pinned one. Returns ``year``, ``bond_days`` and
    ``dealer_spread_bp``. It is a median over all bonds, so it covers every year.
    """
    bid, ask = (pl.col(name).cast(pl.Float64).fill_nan(None) for name in ("prc_bid", "prc_ask"))
    return (
        pl.scan_parquet(_daily_file(path))
        .select(
            year=pl.col("trd_exctn_dt").dt.year(),
            spread=pl.when((bid + ask) > 0).then((ask - bid) / ((ask + bid) / 2)),
        )
        .drop_nulls("spread")
        .group_by("year")
        .agg(bond_days=pl.len(), dealer_spread_bp=pl.col("spread").median() * 1e4)
        .sort("year")
        .collect(engine="streaming")
    )


def estimate_convexity(
    price_full: float, ytm: float, maturity: float, mod_dur: float, mac_dur: float
) -> tuple[float, float]:
    """Modified duration (years) and convexity (years squared) from price and yield.

    The bond repays 100 in ``maturity`` years and pays a level coupon until then,
    chosen so that its cash flows at yield ``ytm`` (decimal per year) are worth
    ``price_full`` (per 100 of face value). Both measures are finite differences of
    that value in the yield. ``mod_dur`` and ``mac_dur`` are the published modified
    and Macaulay durations in years; they are used only to tell the number of
    payments a year, which is 2 unless ``mac_dur = mod_dur * (1 + ytm / payments)``
    says otherwise.
    """
    payments = 2
    if ytm > 0 and abs(mac_dur - mod_dur * (1 + ytm / 2)) > _DURATION_ROUNDING:
        payments = min(
            _PAYMENTS_PER_YEAR, key=lambda count: abs(mac_dur - mod_dur * (1 + ytm / count))
        )
    times = [maturity - k / payments for k in range(math.ceil(maturity * payments - 1e-6))]

    def discount(at: float, time: float) -> float:
        return float((1 + at / payments) ** (-payments * time))

    principal = 100 * discount(ytm, maturity)
    coupon = (price_full - principal) / sum(discount(ytm, time) for time in times)

    def value(at: float) -> float:
        return coupon * sum(discount(at, time) for time in times) + 100 * discount(at, maturity)

    step = 1e-4
    mid, up, down = value(ytm), value(ytm + step), value(ytm - step)
    return (down - up) / (2 * step * mid), (up + down - 2 * mid) / (step**2 * mid)


def convexity_check(
    panel: pl.DataFrame,
    path: Path | None = None,
    bonds: int = 1000,
    config: Config | None = None,
) -> pl.DataFrame:
    """The published convexity beside the estimate, on non-callable bonds.

    ``panel`` needs ``cusip``, ``call``, ``ret_type`` and ``dt_e``. ``path`` is a
    daily panel file with ``cusip_id``, ``trd_exctn_dt``, ``prfull``, ``ytm``,
    ``bond_maturity``, ``mod_dur``, ``mac_dur`` and ``convexity``; by default the
    pinned one. ``bonds`` is how many bonds to take. ``config`` gives the seed and
    the end of the development period.

    Takes one ``dt_e`` of each bond, chosen by a seeded hash, all in the
    development period. Returns ``cusip``, ``day``, ``mod_dur``, ``convexity``,
    ``estimated_mod_dur`` and ``estimated_convexity`` (durations in years,
    convexities in years squared); fewer rows if fewer bonds qualify.
    """
    config = config or load_config()
    development_end = config.periods.development.last.index
    candidates = panel.filter(
        (pl.col("call") == 0)
        & (pl.col("ret_type") == config.universe.eligible_ret_type)
        & (month_index("dt_e") <= development_end)
    ).select("cusip", day=pl.col("dt_e").cast(pl.Date))
    inputs = ("prfull", "ytm", "bond_maturity", "mod_dur", "mac_dur", "convexity")
    days = _read_days(path, candidates.unique(), inputs).drop_nulls()
    days = days.filter(
        (month_index("day") <= development_end)
        & ~returns_locked(month_index("day"), config)
        & (pl.col("bond_maturity") > 0)
        & (pl.col("mod_dur") > 0)
    )

    def order(*parts: object) -> bytes:
        return hashlib.sha256(":".join(map(str, (config.base_seed, *parts))).encode()).digest()

    chosen: dict[str, tuple[bytes, dict[str, Any]]] = {}
    for row in days.iter_rows(named=True):
        rank = order(row["cusip"], row["day"])
        if row["cusip"] not in chosen or rank < chosen[row["cusip"]][0]:
            chosen[row["cusip"]] = (rank, row)
    rows = []
    for cusip in sorted(chosen, key=order)[:bonds]:
        row = chosen[cusip][1]
        duration, convexity = estimate_convexity(
            row["prfull"], row["ytm"], row["bond_maturity"], row["mod_dur"], row["mac_dur"]
        )
        rows.append(
            {
                **{name: row[name] for name in ("cusip", "day", "mod_dur", "convexity")},
                "estimated_mod_dur": duration,
                "estimated_convexity": convexity,
            }
        )
    return pl.DataFrame(
        rows,
        schema={
            "cusip": pl.String,
            "day": pl.Date,
            "mod_dur": pl.Float64,
            "convexity": pl.Float64,
            "estimated_mod_dur": pl.Float64,
            "estimated_convexity": pl.Float64,
        },
    )


def cost_summary(panel: pl.DataFrame, path: Path | None = None) -> pl.DataFrame:
    """Trading costs and the coverage of spreads, one row per calendar year.

    ``panel`` is the table of :func:`~cvml.data.panel.load_panel`, or one with
    ``cusip``, ``date``, ``month``, ``hy``, ``spd_rel``, ``fce_val``, ``tmat``,
    ``dt_s`` and ``dt_e``. ``path`` is a daily panel file with ``cusip_id``,
    ``trd_exctn_dt``, ``credit_spread``, ``prc_bid`` and ``prc_ask``; by default the
    pinned one.

    Returns, sorted by year:

    - ``year``;
    - ``bond_days``: bond-days with a dealer bid and ask;
    - ``dealer_spread_bp``: median full bid-ask spread of those days, basis points;
    - ``bond_months``: rows of ``panel``;
    - ``share_own``, ``share_cell``, ``share_month_universe_maturity``,
      ``share_month_universe``: shares of the bond-months (0 to 1) whose half-spread
      came from each rule of :data:`COST_RULES`;
    - ``half_spread_ig_bp``, ``half_spread_hy_bp``: median half-spread used, basis
      points;
    - ``found_both``: bond-months with a credit spread at both ends;
    - ``share_spread_both_ends``: that count over ``bond_months``.

    These are aggregates over all bonds, so every year is covered. Raises
    :class:`ValueError` as :func:`half_spreads` and :func:`spread_coverage` do.
    """
    costs = half_spreads(panel).with_columns(hy=panel["hy"])
    rule, half = pl.col("cost_rule"), pl.col("half_spread") * 1e4
    by_year = costs.group_by(year=pl.col("date").dt.year()).agg(
        **{f"share_{name}": (rule == name).mean() for name in COST_RULES},
        half_spread_ig_bp=half.filter(~pl.col("hy")).median(),
        half_spread_hy_bp=half.filter(pl.col("hy")).median(),
    )
    coverage = spread_coverage(panel, path).with_columns(
        share_spread_both_ends=pl.col("found_both") / pl.col("bond_months")
    )
    result = (
        coverage.join(by_year, on="year", how="left", validate="1:1")
        .join(dealer_spread_by_year(path), on="year", how="left", validate="1:1")
        .sort("year")
    )
    account("cost summary", coverage.height, result.height)
    return result.select(
        "year",
        "bond_days",
        "dealer_spread_bp",
        "bond_months",
        *(f"share_{name}" for name in COST_RULES),
        "half_spread_ig_bp",
        "half_spread_hy_bp",
        "found_both",
        "share_spread_both_ends",
    )


def main() -> None:
    """Write ``cost_summary.csv`` and print two checks of the daily panel.

    The file goes to ``results/`` below ``$CVML_OUT`` in a job, else in this
    repository. Prints the share of rows with a spread at both ends and the
    comparison of :func:`convexity_check`. Needs the raw files and ``$CVML_COMMIT``.
    It uses the Unix module ``resource`` to print the peak memory.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    panel = load_panel()
    summary = cost_summary(panel)
    out = os.environ.get("CVML_OUT")
    folder = (Path(out) if out else Path(__file__).resolve().parents[3]) / "results"
    folder.mkdir(parents=True, exist_ok=True)
    summary.write_csv(folder / "cost_summary.csv", float_precision=4)
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200):
        print(summary)
    share = summary.select(pl.col("found_both").sum() / pl.col("bond_months").sum()).item()
    print(f"spread found at dt_s and dt_e: {share:.4f} of rows")

    check = convexity_check(panel)
    ratio = pl.col("estimated_convexity") / pl.col("convexity")
    bonds, agreeing, to_column, to_duration = check.select(
        pl.len(),
        ((ratio - 1).abs() <= 0.05).sum().alias("agreeing"),
        ratio.median().alias("to_column"),
        (pl.col("convexity") / pl.col("mod_dur") ** 2).median().alias("to_duration"),
    ).row(0)
    print(
        f"convexity, {bonds} non-callable bonds: median estimate/column {to_column:.4f}, "
        f"within 5%: {agreeing}; median column/mod_dur^2 {to_duration:.4f}"
    )
    # ru_maxrss is in kilobytes on Linux.
    print(f"peak memory: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.2f} GB")


def _daily_file(path: Path | None) -> Path:
    """``path``, or without one the daily panel of the raw folder, checked first."""
    if path is None:
        path = raw_daily_path()
        check_pinned(path)
    return path


def _ends_of(panel: pl.DataFrame) -> pl.DataFrame:
    """Each row's identity and the days of its two prices."""
    keys = panel.select("cusip", "date", "month", *(pl.col(f"dt_{end}").cast(pl.Date)
                                                    for end in _ENDS))  # fmt: skip
    if keys.select(pl.any_horizontal(pl.all().is_null()).any()).item():
        raise ValueError("cusip, date or a price day is missing in some rows")
    return keys


def _wanted(keys: pl.DataFrame) -> pl.DataFrame:
    return pl.concat(keys.select("cusip", day=f"dt_{end}") for end in _ENDS).unique()


def _read_days(path: Path | None, wanted: pl.DataFrame, columns: Sequence[str]) -> pl.DataFrame:
    """``columns`` of the daily panel on the ``wanted`` bond-days, NaN as missing.

    Knows nothing of the holdout lock: every caller decides what may leave.
    """
    found = (
        pl.scan_parquet(_daily_file(path))
        .select(*columns, cusip=pl.col("cusip_id"), day=pl.col("trd_exctn_dt").cast(pl.Date))
        .join(wanted.lazy(), on=["cusip", "day"], how="semi")
        .collect(engine="streaming")
    )
    repeated = found.height - found.select("cusip", "day").n_unique()
    if repeated:
        raise ValueError(f"{repeated} rows of the daily panel repeat a bond-day")
    _log.info("daily panel: %d of %d wanted bond-days found", found.height, wanted.height)
    return found.with_columns(pl.selectors.float().fill_nan(None))


if __name__ == "__main__":
    main()
