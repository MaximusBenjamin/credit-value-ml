"""From a signal to the monthly returns of its long-short portfolio.

Every model and every reference goes through :func:`backtest`::

    book = prepare(load_panel())
    result = backtest(book, signal)          # cusip, month, signal

**Months.** A signal and the weights built from it belong to the formation month
``t``, the month of the bond row. Every table this module returns states the
**return month** ``t + 1`` in ``month``: the return earned then, and the cost of
the trade made at the end price of ``t``, just before it.

**Sort.** Within month x universe (``ig``, ``hy``), the eligible bonds that have a
signal are ranked; the signal is first made neutral to duration-times-spread
(:mod:`cvml.portfolio.neutralise`). The portfolio is long the top quintile and
short the bottom one, so a high signal means cheap. Fewer than
``min_bonds_per_month`` ranked bonds: no portfolio that month, logged.

**Weights** are ``mcap_e`` of row ``t`` (or equal). A ranked bond without
``mcap_e`` cannot be bought and is counted.

**Carried bonds.** A bond held in a leg whose row at ``t`` is not in default but
cannot be ranked (not eligible) stays in that leg, for at most
:data:`CARRY_MONTHS` months in a row. It does not enter ranks, quintile limits
or DTS means. A missing ``mcap_e`` takes its last known value. An eligible bond
without a signal is not carried: it is sold.

**Returns.** ``ret`` is over the matching Treasury return (``ret_vw - tret``),
``ret_rf`` over the risk-free rate and ``ret_bgn`` is ``ret_vw_bgn - tret``, the
return that starts in the next month. A bond without the return is left out of
that month's leg return and counted. All three share one set of holdings, trades
and costs, which follow ``ret_vw``.

**Costs.** See :mod:`cvml.portfolio.costs`. The first portfolio is bought from
nothing and the last one is not sold. A month without a portfolio ends the
holdings: the next one is bought from nothing.

Months whose next return is locked or lies after the panel give no portfolio.
"""

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import polars as pl
from numpy.typing import NDArray

from cvml.config import Config, load_config
from cvml.data.calendar import END_OF_SAMPLE, LOCKED, account, forward_returns
from cvml.data.daily import half_spreads
from cvml.portfolio.costs import drift, net_return, trading_cost, turnover
from cvml.portfolio.neutralise import equal_groups, neutralise, with_tie_key

__all__ = [
    "CARRY_MONTHS",
    "RETURN_MEASURES",
    "UNIVERSES",
    "Backtest",
    "Book",
    "backtest",
    "factors",
    "prepare",
]

# The longest a bond that cannot be ranked stays in its leg.
CARRY_MONTHS = 3
# The names of the two universes and the value of ``hy`` in each.
UNIVERSES = {"ig": False, "hy": True}
# The net-return columns of a backtest, and the gross return each one starts from.
RETURN_MEASURES = {"ret": "gross", "ret_rf": "gross_rf", "ret_bgn": "gross_bgn"}
_LEGS = {"long": 1, "short": -1}
_MONTHLY = {
    "month": pl.Int64,
    "universe": pl.String,
    **{name: pl.Float64 for name in ("long", "short", "gross", "gross_rf", "gross_bgn")},
    **{name: pl.Float64 for name in ("cost", "turnover", "ret", "ret_rf", "ret_bgn")},
}
_LEG_ROWS = {
    "month": pl.Int64,
    "universe": pl.String,
    "leg": pl.String,
    "n_bonds": pl.Int64,
    "n_carried": pl.Int64,
    "carried_weight": pl.Float64,
    "n_carried_defaulted": pl.Int64,
    "n_missing_return": pl.Int64,
    "n_missing_bgn": pl.Int64,
    "n_missing_bgn_default": pl.Int64,
}
_QUINTILE_ROWS = {
    "month": pl.Int64,
    "universe": pl.String,
    "quintile": pl.Int64,
    "n_ranked": pl.Int64,
    "n_no_weight": pl.Int64,
    "n_missing_return": pl.Int64,
    "n_missing_bgn": pl.Int64,
    "n_missing_bgn_default": pl.Int64,
}
_WEIGHTS = {
    "month": pl.Int64,
    "universe": pl.String,
    "cusip": pl.String,
    "leg": pl.Int8,
    "carried": pl.Boolean,
    "weight": pl.Float64,
    "return_weight": pl.Float64,
    "return_weight_bgn": pl.Float64,
    "trade": pl.Float64,
    "half_spread": pl.Float64,
}
_SKIPPED = {"month": pl.Int64, "universe": pl.String, "n_ranked": pl.Int64}

Floats = NDArray[np.float64]
Flags = NDArray[np.bool_]
Ints = NDArray[np.int64]

_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Book:
    """The panel made ready for sorting: what does not depend on the signal.

    ``rows`` holds the bond-months that can form a portfolio, sorted by ``month``
    and ``cusip``; ``keys`` every bond-month of the panel; ``cusips`` the bond of
    each number in ``rows["bond"]``.
    """

    config: Config
    rows: pl.DataFrame
    keys: pl.DataFrame
    cusips: pl.Series


@dataclass(frozen=True)
class Backtest:
    """The long-short portfolio of one signal. ``month`` is always the return month.

    ``monthly``: one row per month x universe. ``long`` and ``short`` are the legs'
    gross returns over Treasuries and ``gross`` their difference; ``gross_rf``
    and ``gross_bgn`` the difference on the other measures; ``cost`` at 1x the
    measured half-spreads; ``ret``, ``ret_rf`` and ``ret_bgn`` net of it.

    ``legs``: per month, universe and leg, the bonds held, those carried (number,
    share of the leg, how many default in the return month) and those without a
    return. ``quintiles``: ranked bonds per quintile, those that could not be
    bought for lack of ``mcap_e`` and those without a return.

    ``weights``: one row per month, universe and bond that is held or traded.
    ``weight`` is positive in the long leg, negative in the short one and 0 for a
    bond just sold. ``return_weight`` is the weight its return counts with, once
    bonds without a return are left out: ``gross`` is its sum times
    ``ret_vw - tret`` of the return month (``return_weight_bgn`` for
    ``gross_bgn``). ``cost`` is the sum of ``abs(trade) * half_spread``.

    ``skipped``: months and universes with too few ranked bonds.
    """

    monthly: pl.DataFrame
    legs: pl.DataFrame
    quintiles: pl.DataFrame
    weights: pl.DataFrame
    skipped: pl.DataFrame

    def returns(self, universe: str, measure: str = "ret", multiplier: float = 1.0) -> pl.DataFrame:
        """``month`` (the return month) and ``ret``, the net return of one universe.

        ``universe`` is ``ig`` or ``hy``. ``measure`` is one of
        :data:`RETURN_MEASURES`: ``ret`` over Treasuries, ``ret_rf`` over the risk-free
        rate, ``ret_bgn`` the return that starts in the next month. ``multiplier`` is how
        many times the measured costs are taken off; 0 is gross. Returns are decimals per
        month. Raises :class:`ValueError` for another universe or measure.
        """
        if measure not in RETURN_MEASURES:
            raise ValueError(f"unknown return measure: {measure}")
        rows = self._of(universe)
        net = net_return(
            rows[RETURN_MEASURES[measure]].to_numpy(), rows["cost"].to_numpy(), multiplier
        )
        return pl.DataFrame({"month": rows["month"], "ret": net})

    def costs(self, universe: str, multiplier: float = 1.0) -> pl.DataFrame:
        """``month`` and ``cost`` of one universe at a multiple of the measured half-spreads.

        ``universe`` is ``ig`` or ``hy`` and ``multiplier`` the multiple. Costs are
        decimals per month. Raises :class:`ValueError` for another universe.
        """
        return self._of(universe).select("month", cost=pl.col("cost") * multiplier)

    def _of(self, universe: str) -> pl.DataFrame:
        if universe not in UNIVERSES:
            raise ValueError(f"unknown universe: {universe}")
        return self.monthly.filter(universe=universe)


def prepare(panel: pl.DataFrame, config: Config | None = None) -> Book:
    """The panel made ready for :func:`backtest`.

    ``panel`` is the output of :func:`cvml.data.panel.load_panel`, every row of it:
    a bond that defaults next month has an ineligible next row, and leaving that row
    out would lose its loss. It needs ``cusip``, ``date``, ``month``, ``hy``,
    ``eligible``, ``ret_type``, ``cs``, ``md_dur``, ``mcap_e``, the return columns
    (``ret_vw``, ``ret_vw_bgn``, ``tret``, ``rfret``) and what
    :func:`~cvml.data.daily.half_spreads` reads. ``config`` defaults to the settings
    file.

    Returns a :class:`Book`: next month's return and the half-spread joined to every
    row that has a return month. Raises :class:`ValueError` for a return without the
    Treasury or risk-free return to set it against.
    """
    config = config or load_config()
    keys = panel.select(pl.col("cusip").cast(pl.String), "month")
    forward = forward_returns(panel, config)
    missing_part = forward.filter(
        (
            pl.col("next_ret_vw").is_not_null()
            & pl.any_horizontal(pl.col("next_tret", "next_rfret").is_null())
        )
        | (pl.col("next_ret_vw_bgn").is_not_null() & pl.col("next_tret").is_null())
    ).height
    if missing_part:
        raise ValueError(
            f"{missing_part} returns have no Treasury or risk-free return to set them against"
        )

    number = pl.col("next_ret_vw", "next_ret_vw_bgn", "next_tret", "next_rfret").cast(pl.Float64)
    forward = forward.with_columns(number).select(
        "cusip",
        "month",
        "status",
        excess=pl.col("next_ret_vw") - pl.col("next_tret"),
        excess_rf=pl.col("next_ret_vw") - pl.col("next_rfret"),
        excess_bgn=pl.col("next_ret_vw_bgn") - pl.col("next_tret"),
        total="next_ret_vw",
        defaults=pl.col("next_ret_type").eq_missing("default_evnt"),
    )
    mcap = pl.col("mcap_e").cast(pl.Float64)
    rows = panel.select(
        pl.col("cusip").cast(pl.String),
        "month",
        "hy",
        "eligible",
        standard=pl.col("ret_type").eq_missing(config.universe.eligible_ret_type),
        cs=pl.col("cs").cast(pl.Float64),
        dts=pl.col("md_dur").cast(pl.Float64) * pl.col("cs").cast(pl.Float64),
        mcap=pl.when(mcap > 0).then(mcap),
    )
    for other in (forward, half_spreads(panel).select("cusip", "month", "half_spread")):
        rows = rows.join(other, on=["cusip", "month"], how="left", validate="1:1")
    account("portfolio book: returns and half-spreads", panel.height, rows.height)

    closed = rows.filter(~pl.col("status").is_in([LOCKED, END_OF_SAMPLE]))
    account(
        "portfolio book: formation months",
        rows.height,
        closed.height,
        {"no_return_month": rows.height - closed.height},
    )
    cusips = closed["cusip"].unique().sort()
    closed = closed.join(
        pl.DataFrame({"cusip": cusips}).with_row_index("bond"),
        on="cusip",
        how="left",
        validate="m:1",
    ).drop("status")
    return Book(
        config=config,
        rows=with_tie_key(closed, config.base_seed).sort("month", "cusip"),
        keys=keys,
        cusips=cusips,
    )


def backtest(
    book: Book,
    signal: pl.DataFrame,
    *,
    neutral: bool = True,
    weighting: Literal["value", "equal"] = "value",
) -> Backtest:
    """The monthly long-short portfolios of one signal, in both universes.

    ``book`` comes from :func:`prepare`. ``signal`` has exactly ``cusip``, ``month``
    (the formation month) and ``signal``, at most one row per bond-month of the
    panel; high means cheap, and a missing value means no signal. ``neutral=False``
    sorts on the signal as given, without the DTS step. ``weighting`` is ``value``
    (by ``mcap_e``) or ``equal``.

    Returns a :class:`Backtest`. Its returns, costs and turnover are decimals per
    month, stated in the return month.

    Raises :class:`ValueError` for another weighting, other columns, a repeated or
    unknown bond-month, a NaN or infinite signal, or a leg without a bond or a
    return.
    """
    if weighting not in ("value", "equal"):
        raise ValueError(f"unknown weighting: {weighting}")
    config = book.config
    ranked = _rank(book, _checked(book, signal), neutral)
    rows = book.rows.join(
        ranked, on=["cusip", "month"], how="left", validate="1:1", maintain_order="left"
    )
    account("portfolio book: ranks", book.rows.height, rows.height)

    records = _Records()
    columns = _Columns.of(rows)
    for universe, high_yield in UNIVERSES.items():
        _run(universe, high_yield, columns, len(book.cusips), config, weighting, records)
    return records.result(book.cusips)


def factors(book: Book) -> pl.DataFrame:
    """The credit market and carry factors of each universe, before costs.

    ``book`` comes from :func:`prepare`. Returns ``month`` (the return month),
    ``universe``, ``factor`` and ``ret``, a decimal per month over Treasuries.
    ``market`` is every eligible bond, weighted by ``mcap_e``. ``carry`` is the top
    minus the bottom quintile sorted on ``cs``, not neutralised, built by
    :func:`backtest` and so with its carried bonds.
    """
    rows = book.rows.filter("eligible")
    enough = pl.len().over("month", "hy") >= book.config.portfolio.min_bonds_per_month
    held = rows.filter(enough).filter(pl.col("mcap").is_not_null() & pl.col("excess").is_not_null())
    market = held.group_by("month", "hy").agg(
        ret=(pl.col("excess") * pl.col("mcap")).sum() / pl.col("mcap").sum()
    )
    market = market.select(
        month=pl.col("month") + 1,
        universe=pl.when("hy").then(pl.lit("hy")).otherwise(pl.lit("ig")),
        factor=pl.lit("market"),
        ret="ret",
    )
    carry = backtest(book, rows.select("cusip", "month", signal="cs"), neutral=False)
    carry_rows = carry.monthly.select("month", "universe", factor=pl.lit("carry"), ret="gross")
    return pl.concat([market, carry_rows]).sort("factor", "universe", "month")


def _checked(book: Book, signal: pl.DataFrame) -> pl.DataFrame:
    """``signal`` with its types set, or an error that says what is wrong with it."""
    expected = {"cusip", "month", "signal"}
    if set(signal.columns) != expected:
        raise ValueError(f"expected columns {sorted(expected)}, got {sorted(signal.columns)}")
    table = signal.select(
        pl.col("cusip").cast(pl.String),
        pl.col("month").cast(pl.Int64),
        pl.col("signal").cast(pl.Float64),
    )
    if table.select(pl.any_horizontal(pl.col("cusip", "month").is_null()).any()).item():
        raise ValueError("cusip or month is missing in some signal rows")
    repeated = table.height - table.select("cusip", "month").n_unique()
    if repeated:
        raise ValueError(f"{repeated} signal rows repeat a bond-month")
    broken = table.filter(pl.col("signal").is_nan() | pl.col("signal").is_infinite()).height
    if broken:
        raise ValueError(f"{broken} signals are NaN or infinite")
    unknown = table.join(book.keys, on=["cusip", "month"], how="anti").height
    if unknown:
        raise ValueError(f"{unknown} signals have no bond-month in the panel")
    return table


def _rank(book: Book, signal: pl.DataFrame, neutral: bool) -> pl.DataFrame:
    """``cusip``, ``month`` and ``quintile`` of every bond that is ranked."""
    portfolio = book.config.portfolio
    joined = book.rows.select("cusip", "month", "hy", "eligible", "dts", "tie").join(
        signal, on=["cusip", "month"], how="inner", validate="1:1"
    )
    account(
        "portfolio signals",
        signal.height,
        joined.height,
        {"no_return_month": signal.height - joined.height},
    )
    usable = joined.filter(pl.col("eligible") & pl.col("signal").is_not_null())
    account(
        "portfolio ranks",
        joined.height,
        usable.height,
        {"not_eligible_or_no_signal": joined.height - usable.height},
    )
    if neutral:
        usable = neutralise(usable, portfolio.neutral_dts_groups)
    value = "neutral" if neutral else "signal"
    grouped = equal_groups(usable, ("month", "hy"), value, portfolio.quantiles, "quintile")
    return grouped.select("cusip", "month", "quintile")


@dataclass(frozen=True)
class _Columns:
    """The rows as arrays, with the block of each formation month."""

    months: Ints
    starts: Ints
    bond: Ints
    hy: Flags
    eligible: Flags
    standard: Flags
    quintile: Ints  # 0 where not ranked
    mcap: Floats  # NaN where unknown, as in the returns below
    half_spread: Floats
    excess: Floats
    excess_rf: Floats
    excess_bgn: Floats
    total: Floats
    defaults: Flags

    @classmethod
    def of(cls, rows: pl.DataFrame) -> "_Columns":
        months, starts = np.unique(rows["month"].to_numpy(), return_index=True)

        def numbers(name: str) -> Floats:
            return rows[name].to_numpy().astype(np.float64)

        return cls(
            months=months.astype(np.int64),
            starts=np.append(starts, rows.height).astype(np.int64),
            bond=rows["bond"].to_numpy().astype(np.int64),
            hy=rows["hy"].fill_null(False).to_numpy(),
            eligible=rows["eligible"].to_numpy(),
            standard=rows["standard"].to_numpy(),
            quintile=rows["quintile"].fill_null(0).to_numpy().astype(np.int64),
            mcap=numbers("mcap"),
            half_spread=numbers("half_spread"),
            excess=numbers("excess"),
            excess_rf=numbers("excess_rf"),
            excess_bgn=numbers("excess_bgn"),
            total=numbers("total"),
            defaults=rows["defaults"].to_numpy(),
        )


@dataclass
class _Holdings:
    """What one universe holds after a month, one entry per bond."""

    leg: Ints  # 1 long, -1 short, 0 not held
    carried: Ints  # months in a row it has been carried
    drifted: Floats  # signed weight before the next trade
    mcap: Floats  # last value used as its weight
    half_spread: Floats  # last one seen

    @classmethod
    def nothing(cls, bonds: int) -> "_Holdings":
        return cls(
            leg=np.zeros(bonds, np.int64),
            carried=np.zeros(bonds, np.int64),
            drifted=np.zeros(bonds),
            mcap=np.full(bonds, np.nan),
            half_spread=np.full(bonds, np.nan),
        )


class _Records:
    """The output rows, gathered month by month."""

    def __init__(self) -> None:
        self.monthly: list[dict[str, object]] = []
        self.legs: list[dict[str, object]] = []
        self.quintiles: list[dict[str, object]] = []
        self.skipped: list[dict[str, object]] = []
        self.weights: list[pl.DataFrame] = []
        self.bonds: list[Ints] = []

    def result(self, cusips: pl.Series) -> Backtest:
        if self.weights:
            weights = pl.concat(self.weights)
            names = cusips.gather(pl.Series(np.concatenate(self.bonds)))
            weights = weights.with_columns(cusip=names)
        else:
            weights = pl.DataFrame(schema=_WEIGHTS)

        return Backtest(
            monthly=_table(self.monthly, _MONTHLY, ("universe", "month")),
            legs=_table(self.legs, _LEG_ROWS, ("universe", "month", "leg")),
            quintiles=_table(self.quintiles, _QUINTILE_ROWS, ("universe", "month", "quintile")),
            weights=weights.select(list(_WEIGHTS))
            .cast(pl.Schema(_WEIGHTS))
            .sort("universe", "month", "cusip"),
            skipped=_table(self.skipped, _SKIPPED, ("universe", "month")),
        )


def _table(
    rows: list[dict[str, object]],
    schema: Mapping[str, type[pl.DataType]],
    keys: Sequence[str],
) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=schema).sort(keys)


def _run(
    universe: str,
    high_yield: bool,
    columns: _Columns,
    bonds: int,
    config: Config,
    weighting: str,
    records: _Records,
) -> None:
    """Walk one universe through the formation months, holding and trading."""
    quantiles = config.portfolio.quantiles
    held = _Holdings.nothing(bonds)
    previous = None
    for index, month in enumerate(columns.months.tolist()):
        if previous != month - 1:
            held = _Holdings.nothing(bonds)
        previous = month
        block = slice(columns.starts[index], columns.starts[index + 1])
        ids = columns.bond[block]

        def spread_out(
            values: NDArray[Any], empty: float, ids: Ints = ids, block: slice = block
        ) -> NDArray[Any]:
            """This month's ``values`` with one entry per bond."""
            out = np.full(bonds, empty, dtype=values.dtype)
            out[ids] = values[block]
            return out

        present = np.zeros(bonds, np.bool_)
        present[ids] = True
        here = spread_out(columns.hy, False) == high_yield
        quintile = np.where(here, spread_out(columns.quintile, 0), 0)
        n_ranked = int(np.count_nonzero(quintile))
        return_month = month + 1
        if n_ranked < config.portfolio.min_bonds_per_month:
            _log.warning(
                "no %s portfolio formed in month %d: %d ranked bonds", universe, month, n_ranked
            )
            records.skipped.append(
                {"month": return_month, "universe": universe, "n_ranked": n_ranked}
            )
            held = _Holdings.nothing(bonds)
            continue

        mcap = spread_out(columns.mcap, np.nan)
        excess = spread_out(columns.excess, np.nan)
        excess_rf = spread_out(columns.excess_rf, np.nan)
        excess_bgn = spread_out(columns.excess_bgn, np.nan)
        total = spread_out(columns.total, np.nan)
        defaults = spread_out(columns.defaults, False)

        carried = (
            (held.leg != 0)
            & present
            & spread_out(columns.standard, False)
            & ~spread_out(columns.eligible, False)
            & (held.carried < CARRY_MONTHS)
        )
        leg = np.where(carried, held.leg, 0)
        leg[quintile == quantiles] = 1
        leg[quintile == 1] = -1
        size = np.where(carried & np.isnan(mcap), held.mcap, mcap)
        leg = np.where(size > 0, leg, 0)

        weight = np.zeros(bonds)
        for side in _LEGS.values():
            members = leg == side
            if not members.any():
                raise ValueError(f"{universe}, month {month}: a leg holds no bond")
            base = size[members] if weighting == "value" else np.ones(members.sum())
            weight[members] = side * base / base.sum()

        half_spread = np.where(present, spread_out(columns.half_spread, np.nan), held.half_spread)
        trades = weight - held.drifted
        cost = trading_cost(trades, half_spread)

        leg_returns: dict[str, dict[str, float]] = {}
        return_weights: dict[str, Floats] = {}
        for name, values in (("gross", excess), ("gross_rf", excess_rf), ("gross_bgn", excess_bgn)):
            counted = np.zeros(bonds)
            leg_returns[name] = {}
            for side_name, side in _LEGS.items():
                members = (leg == side) & np.isfinite(values)
                if not members.any():
                    raise ValueError(f"{universe}, month {month}: a leg has no return at all")
                shares = np.abs(weight[members])
                shares = shares / shares.sum()
                leg_returns[name][side_name] = float(np.sum(shares * values[members]))
                counted[members] = side * shares
            return_weights[name] = counted

        gross = {name: legs["long"] - legs["short"] for name, legs in leg_returns.items()}
        records.monthly.append(
            {
                "month": return_month,
                "universe": universe,
                **leg_returns["gross"],
                **gross,
                "cost": cost,
                "turnover": turnover(trades),
                "ret": gross["gross"] - cost,
                "ret_rf": gross["gross_rf"] - cost,
                "ret_bgn": gross["gross_bgn"] - cost,
            }
        )

        no_return, no_bgn = np.isnan(excess), np.isnan(excess_bgn)
        for side_name, side in _LEGS.items():
            members = leg == side
            kept = members & carried
            records.legs.append(
                {
                    "month": return_month,
                    "universe": universe,
                    "leg": side_name,
                    "n_bonds": int(members.sum()),
                    "n_carried": int(kept.sum()),
                    "carried_weight": float(np.abs(weight[kept]).sum()),
                    "n_carried_defaulted": int((kept & defaults).sum()),
                    "n_missing_return": int((members & no_return).sum()),
                    "n_missing_bgn": int((members & no_bgn).sum()),
                    "n_missing_bgn_default": int((members & no_bgn & defaults).sum()),
                }
            )
        for number in range(1, quantiles + 1):
            members = quintile == number
            records.quintiles.append(
                {
                    "month": return_month,
                    "universe": universe,
                    "quintile": number,
                    "n_ranked": int(members.sum()),
                    "n_no_weight": int((members & np.isnan(mcap)).sum()),
                    "n_missing_return": int((members & no_return).sum()),
                    "n_missing_bgn": int((members & no_bgn).sum()),
                    "n_missing_bgn_default": int((members & no_bgn & defaults).sum()),
                }
            )

        traded = np.flatnonzero((leg != 0) | (trades != 0))
        records.bonds.append(traded)
        records.weights.append(
            pl.DataFrame(
                {
                    "leg": leg[traded].astype(np.int8),
                    "carried": carried[traded] & (leg[traded] != 0),
                    "weight": weight[traded],
                    "return_weight": return_weights["gross"][traded],
                    "return_weight_bgn": return_weights["gross_bgn"][traded],
                    "trade": trades[traded],
                    "half_spread": half_spread[traded],
                }
            ).with_columns(month=pl.lit(return_month), universe=pl.lit(universe))
        )

        drifted = np.zeros(bonds)
        for side in _LEGS.values():
            members = leg == side
            drifted[members] = side * drift(np.abs(weight[members]), total[members])
        held = _Holdings(
            leg=leg,
            carried=np.where(carried & (leg != 0), held.carried + 1, 0),
            drifted=drifted,
            mcap=np.where(leg != 0, size, np.nan),
            half_spread=half_spread,
        )
