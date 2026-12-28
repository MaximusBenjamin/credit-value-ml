"""A long-only portfolio held close to a benchmark, one linear programme a month::

    book = prepare(load_panel())
    results = {arm: long_only(book, signal) for arm, signal in signals.items()}
    report(results, bond_parts(panel), config)

For each universe and formation month ``t`` the weights maximise
``sum(rank * weight) - sum(cost * |trade|)`` under fixed limits. ``rank`` is the
place of the bond's signal, as given, among the ranked bonds (eligible, with a
signal), from 0 to 1; a high signal means cheap. ``cost`` is the bond's
half-spread of month ``t - 1``, the newest estimate known when trading (the
median of the ranked bonds' for a bond without one). The cost charged afterwards
uses the half-spread of month ``t``, as every portfolio of the study does.

**Benchmark.** The eligible bonds of the universe with a face amount of at least
:data:`BENCHMARK_FACE`, weighted by ``mcap_e``. It pays no costs. Nothing but
the limits pulls towards it: with a signal that says nothing, the portfolio can
still end up far from the benchmark bond by bond.

**Start.** The first month, and the month after one without a portfolio, starts
from the benchmark.

**Who can be held.** Any ranked bond with ``mcap_e`` can be bought, in the
benchmark or not. A held bond whose row is not in default but not eligible is
first carried, also if its row now belongs to the other universe, for at most
:data:`~cvml.portfolio.sorts.CARRY_MONTHS` months in a row: it can be kept or
sold, never increased, and keeps its last known rank, duration and spread. A
ranked bond without ``mcap_e`` can be kept or sold too. The limits hold for both
kinds, and neither is in the benchmark, so one that weighs more than
:data:`BOND_LIMIT` is cut to it. Every other held bond is a forced exit: in
default, without a row, carried long enough, eligible without a signal, or
eligible in the other universe.

**Limits**, against the benchmark: see the constants. Turnover counts one way and
forced exits come on top of its limit. When no weights satisfy all limits, only
the turnover limit is raised, as little as it takes; the month is marked
``relaxed``. Issuers are those of :func:`cvml.models.protocol.issuer_groups`.

Returns are over the matching Treasury return (``ret_vw - tret``). ``month`` in
every output table is the return month ``t + 1``.

``python -m cvml.portfolio.longonly [--period development]`` writes
``longonly.csv`` from the signals of the long run.
"""

import argparse
import logging
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy import sparse
from scipy.optimize import linprog

from cvml.config import Config, load_config
from cvml.data.calendar import account
from cvml.data.panel import load_panel
from cvml.evaluate.compare import PARTS, sharpe_difference
from cvml.evaluate.decompose import bond_parts, portfolio_parts
from cvml.models.protocol import issuer_groups
from cvml.portfolio import sorts
from cvml.portfolio.costs import drift, trading_cost, turnover
from cvml.run_signals import add_period_argument, load_signals, results_dir

__all__ = [
    "BENCHMARK_FACE",
    "BOND_LIMIT",
    "DTS_LIMIT",
    "DURATION_LIMIT",
    "INDUSTRY_LIMIT",
    "ISSUER_LIMIT",
    "NO_SIGNAL",
    "TURNOVER_LIMIT",
    "Book",
    "LongOnly",
    "Month",
    "Solution",
    "long_only",
    "main",
    "prepare",
    "report",
    "solve",
]

# Smallest face amount of a benchmark bond, in thousand dollars.
BENCHMARK_FACE = {"ig": 300_000, "hy": 250_000}
# Each limit is a distance from the benchmark, fixed before any result.
DURATION_LIMIT = 0.25  # years, either way
DTS_LIMIT = 0.05  # share of the benchmark's DTS, either way
INDUSTRY_LIMIT = 0.05  # weight of each industry, either way
ISSUER_LIMIT = 0.01  # weight of an issuer above the benchmark
BOND_LIMIT = 0.005  # weight of a bond above the benchmark
TURNOVER_LIMIT = 0.05  # one-way, a month
# The arm with the same signal for every bond: shown as a reference, never compared.
NO_SIGNAL = "no-signal"
# A weight smaller than this is rounding and counts as none.
_NOTHING = 1e-12
# The models of the table; NO_SIGNAL is shown beside them.
_ARMS = ("l0", "l1", "m1", "m2")

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]
Flags = NDArray[np.bool_]

_log = logging.getLogger(__name__)

_MONTHLY = {
    "month": pl.Int64,
    "universe": pl.String,
    **{n: pl.Float64 for n in ("portfolio", "benchmark", "cost", "net", "active")},
    "turnover": pl.Float64,
    "forced": pl.Float64,
    "active_share": pl.Float64,
    "relaxed": pl.Boolean,
    **{n: pl.Int64 for n in ("n_held", "n_carried", "n_missing_return", "n_no_weight")},
}
_LIMITS = {
    "month": pl.Int64,
    "universe": pl.String,
    **{
        n: pl.Float64
        for n in (
            "invested",
            "duration_gap",
            "dts_gap",
            "industry_gap",
            "issuer_excess",
            "bond_excess",
            "discretionary_turnover",
        )
    },
    "relaxed": pl.Boolean,
}
_WEIGHTS = {
    "month": pl.Int64,
    "universe": pl.String,
    "cusip": pl.String,
    "carried": pl.Boolean,
    **{
        n: pl.Float64
        for n in (
            "weight",
            "benchmark_weight",
            "return_weight",
            "benchmark_return_weight",
            "trade",
            "half_spread",
        )
    },
}
_SKIPPED = {"month": pl.Int64, "universe": pl.String, "n_ranked": pl.Int64}


@dataclass(frozen=True)
class Month:
    """One universe's problem at one formation month, one entry per bond.

    ``drifted`` is the weight held before trading and ``upper`` the most the bond
    may weigh: 0 forces a held bond out. ``drifted`` and ``benchmark`` each sum
    to 1. ``rank`` and ``cost`` are the two terms of the objective. A bond with
    ``upper`` and ``benchmark`` of 0 needs no ``rank``, ``duration`` or ``dts``.
    """

    drifted: Floats
    upper: Floats
    benchmark: Floats
    rank: Floats
    cost: Floats
    duration: Floats
    dts: Floats
    industry: Ints
    issuer: Ints

    @property
    def forced(self) -> Flags:
        """Held bonds that must be sold."""
        result: Flags = (self.upper <= 0) & (self.drifted > 0)
        return result


@dataclass(frozen=True)
class Solution:
    """``weight`` per bond; ``relaxed`` says that the turnover limit was raised."""

    weight: Floats
    relaxed: bool


def solve(month: Month) -> Solution:
    """The weights of one universe at one formation month.

    ``month`` is the :class:`Month` problem. Returns a :class:`Solution`: the weight
    of each bond, and whether the turnover limit had to be raised. Raises
    :class:`ValueError` when no bond can be held or the limits cannot be met at any
    turnover, and :class:`RuntimeError` when the solver fails.
    """
    can = np.flatnonzero(month.upper > 0)
    if not can.size:
        raise ValueError("no bond can be held")
    k = can.size
    duration = _benchmark_value(month, month.duration)
    dts = _benchmark_value(month, month.dts)
    # DTS in units of the benchmark's, so that the solver's tolerance is relative.
    relative = month.dts[can] / dts
    limits = [
        sparse.csr_array(np.array([month.duration[can], -month.duration[can], relative, -relative]))
    ]
    bounds = [duration + DURATION_LIMIT, DURATION_LIMIT - duration, 1 + DTS_LIMIT, DTS_LIMIT - 1]

    def members(groups: Ints) -> tuple[sparse.csr_array, Floats]:
        """One row per group over the bonds that can be held, and the benchmark's weights."""
        found, of_bond = np.unique(groups, return_inverse=True)
        rows = sparse.csr_array((np.ones(k), (of_bond[can], np.arange(k))), shape=(found.size, k))
        return rows, np.bincount(of_bond, month.benchmark, found.size)

    industry, target = members(month.industry)
    limits += [industry, -industry]
    bounds += [*(target + INDUSTRY_LIMIT), *(INDUSTRY_LIMIT - target)]
    issuer, target = members(month.issuer)
    limits.append(issuer)
    bounds += [*(target + ISSUER_LIMIT)]

    # Variables: weight, bought and sold of each bond that can be held.
    on_weights = sparse.vstack(limits)
    on_weights = sparse.hstack(
        [on_weights, sparse.csr_array((on_weights.shape[0], 2 * k))], format="csr"
    )
    traded = np.concatenate([np.zeros(k), np.ones(2 * k)])
    identity = sparse.eye_array(k, format="csr")
    equal = sparse.vstack(
        [
            sparse.hstack([identity, -identity, identity]),
            sparse.csr_array(np.concatenate([np.ones(k), np.zeros(2 * k)])[None, :]),
        ],
        format="csr",
    )
    equal_to = np.append(month.drifted[can], 1.0)
    box = np.zeros((3 * k, 2))
    box[:, 1] = np.inf
    box[:k, 1] = month.upper[can]

    def run(objective: Floats, cap: float | None) -> Floats | None:
        upper, to = on_weights, np.array(bounds)
        if cap is not None:
            upper = sparse.vstack([upper, sparse.csr_array(traded[None, :])], format="csr")
            to = np.append(to, cap)
        result = linprog(
            objective, A_ub=upper, b_ub=to, A_eq=equal, b_eq=equal_to, bounds=box, method="highs"
        )
        if result.status == 2:
            return None
        if result.status != 0:
            raise RuntimeError(f"the linear programme failed: {result.message}")
        solved: Floats = result.x
        return solved

    cost = month.cost[can]
    gain = np.concatenate([-month.rank[can], cost, cost])
    # Bought plus sold among the bonds that can be held. The weight of the forced
    # exits has to be bought back, so one way this is the limit plus that weight.
    solved = run(gain, 2 * TURNOVER_LIMIT + float(month.drifted[month.forced].sum()))
    relaxed = solved is None
    if relaxed:
        least = run(traded, None)
        if least is None:
            raise ValueError("the limits cannot be met at any turnover")
        solved = run(gain, float(traded @ least) + 1e-7)
    if solved is None:
        raise RuntimeError("no solution at the turnover that was just possible")

    weight = np.zeros(len(month.drifted))
    weight[can] = np.where(solved[:k] > _NOTHING, solved[:k], 0.0)
    return Solution(weight, relaxed)


def _benchmark_value(month: Month, values: Floats) -> float:
    inside = month.benchmark > 0
    return float(month.benchmark[inside] @ values[inside])


@dataclass(frozen=True)
class Book:
    """The panel made ready: what does not depend on the signal.

    ``rows`` is that of :func:`cvml.portfolio.sorts.prepare` (``base``) with
    ``duration``, ``industry``, ``issuer``, ``face`` and ``cost_before``, the
    half-spread of the month before.
    """

    rows: pl.DataFrame
    base: sorts.Book


def prepare(panel: pl.DataFrame, config: Config | None = None) -> Book:
    """The panel made ready for :func:`long_only`.

    ``panel`` is the **whole** output of :func:`cvml.data.panel.load_panel`: it needs
    what :func:`cvml.portfolio.sorts.prepare` reads, and ``ff17num``, ``fce_val``,
    ``permno`` and ``issuer_cusip``. ``config`` defaults to the settings file.
    Returns a :class:`Book`. Raises what :func:`cvml.portfolio.sorts.prepare` and
    :func:`cvml.models.protocol.issuer_groups` raise.
    """
    base = sorts.prepare(panel, config or load_config())
    issuer = issuer_groups(panel)
    codes = issuer.unique().sort()
    extra = panel.select(
        pl.col("cusip").cast(pl.String),
        "month",
        duration=pl.col("md_dur").cast(pl.Float64),
        industry=pl.col("ff17num").cast(pl.Int64).fill_null(0),
        issuer=issuer.replace_strict(codes, np.arange(len(codes)), return_dtype=pl.Int64),
        face=pl.col("fce_val").cast(pl.Float64),
    )
    before = base.rows.select("cusip", month=pl.col("month") + 1, cost_before="half_spread")
    rows = base.rows
    for table in (extra, before):
        rows = rows.join(
            table, on=["cusip", "month"], how="left", validate="1:1", maintain_order="left"
        )
    account("long-only book", base.rows.height, rows.height)
    return Book(rows, base)


@dataclass(frozen=True)
class LongOnly:
    """The long-only portfolios of one signal. ``month`` is always the return month.

    ``monthly``: ``portfolio`` and ``benchmark`` are gross returns over
    Treasuries, ``net`` the portfolio after ``cost``, ``active`` net minus
    benchmark; ``turnover`` one way, forced exits included, ``forced`` their
    weight; ``active_share`` half the sum of the absolute differences from the
    benchmark weights; ``n_no_weight`` ranked bonds that cannot be bought for lack of
    ``mcap_e``. ``limits``: the distance from the benchmark on each limit, as
    reached. ``weights``: one row per bond held, traded or in the benchmark;
    a ``return_weight`` is the weight a bond's return counts with, once bonds
    without a return are left out. ``skipped``: months with too few ranked bonds.
    """

    monthly: pl.DataFrame
    limits: pl.DataFrame
    weights: pl.DataFrame
    skipped: pl.DataFrame

    def active(self, universe: str) -> pl.DataFrame:
        """``month`` and ``ret``, the net active return of one universe.

        ``universe`` is ``ig`` or ``hy``; another one raises :class:`ValueError`. The
        return is a decimal per month: the portfolio after costs minus the benchmark.
        """
        if universe not in sorts.UNIVERSES:
            raise ValueError(f"unknown universe: {universe}")
        return self.monthly.filter(universe=universe).select("month", ret="active")

    def active_weights(self) -> pl.DataFrame:
        """``universe``, ``month``, ``cusip`` and ``return_weight``: portfolio minus benchmark.

        Times each bond's return over Treasuries they add up to the gross active
        return.
        """
        return self.weights.select(
            "universe",
            "month",
            "cusip",
            return_weight=pl.col("return_weight") - pl.col("benchmark_return_weight"),
        )


@dataclass
class _State:
    """What one universe holds and the last values of every bond."""

    drifted: Floats
    months_carried: Ints
    rank: Floats
    duration: Floats
    dts: Floats
    industry: Ints
    issuer: Ints
    half_spread: Floats

    @classmethod
    def nothing(cls, bonds: int) -> "_State":
        return cls(
            drifted=np.zeros(bonds),
            months_carried=np.zeros(bonds, np.int64),
            rank=np.full(bonds, np.nan),
            duration=np.full(bonds, np.nan),
            dts=np.full(bonds, np.nan),
            industry=np.zeros(bonds, np.int64),
            issuer=np.zeros(bonds, np.int64),
            half_spread=np.full(bonds, np.nan),
        )


@dataclass
class _Output:
    monthly: list[dict[str, object]]
    limits: list[dict[str, object]]
    weights: list[pl.DataFrame]
    skipped: list[dict[str, object]]


def long_only(book: Book, signal: pl.DataFrame) -> LongOnly:
    """The long-only portfolios of one signal, in both universes.

    ``book`` comes from :func:`prepare`. ``signal`` has ``cusip``, ``month`` (the
    formation month) and ``signal``, one row per bond-month of the panel at most;
    high means cheap, and a missing value means no signal.

    Returns a :class:`LongOnly`; its returns, costs, turnover and weights are
    decimals per month, stated in the return month. Raises :class:`ValueError` for a
    NaN or infinite signal, a bond-month the panel does not have, or a month in which
    the limits cannot be met or no bond has a return.
    """
    table = signal.select(
        pl.col("cusip").cast(pl.String),
        pl.col("month").cast(pl.Int64),
        pl.col("signal").cast(pl.Float64),
    )
    broken = table.filter(pl.col("signal").is_nan() | pl.col("signal").is_infinite()).height
    if broken:
        raise ValueError(f"{broken} signals are NaN or infinite")
    unknown = table.join(book.base.keys, on=["cusip", "month"], how="anti").height
    if unknown:
        raise ValueError(f"{unknown} signals have no bond-month in the panel")
    rows = book.rows.join(
        table, on=["cusip", "month"], how="left", validate="1:1", maintain_order="left"
    )
    account("long-only signals", book.rows.height, rows.height)

    # Ties share their average place; a single bond, or equal signals, sit at 0.5.
    ranked = pl.col("eligible") & pl.col("signal").is_not_null()
    group = ("month", "hy", ranked.alias("ranked"))
    place = pl.col("signal").rank("average").over(*group)
    count = pl.len().over(*group)
    rows = rows.with_columns(
        rank=pl.when(ranked).then(pl.when(count > 1).then((place - 1) / (count - 1)).otherwise(0.5))
    )

    out = _Output([], [], [], [])
    for universe, high_yield in sorts.UNIVERSES.items():
        _run(universe, high_yield, rows, book, out)
    weights = pl.concat(out.weights) if out.weights else pl.DataFrame(schema=_WEIGHTS)
    return LongOnly(
        monthly=pl.DataFrame(out.monthly, schema=_MONTHLY).sort("universe", "month"),
        limits=pl.DataFrame(out.limits, schema=_LIMITS).sort("universe", "month"),
        weights=weights.sort("universe", "month", "cusip"),
        skipped=pl.DataFrame(out.skipped, schema=_SKIPPED).sort("universe", "month"),
    )


def _run(universe: str, high_yield: bool, rows: pl.DataFrame, book: Book, out: _Output) -> None:
    """Walk one universe through the formation months, holding and trading."""
    cusips = book.base.cusips
    bonds = len(cusips)
    minimum = book.base.config.portfolio.min_bonds_per_month
    state = _State.nothing(bonds)
    previous = None

    for block in rows.partition_by("month", maintain_order=True):
        month = int(block["month"][0])
        return_month = month + 1
        ids = block["bond"].to_numpy().astype(np.int64)

        def full(
            name: str,
            empty: float = np.nan,
            block: pl.DataFrame = block,
            ids: Ints = ids,
        ) -> NDArray[Any]:
            """This month's column with one entry per bond."""
            values = np.full(bonds, empty)
            values[ids] = block[name].to_numpy()
            return values

        present = np.zeros(bonds, np.bool_)
        present[ids] = True
        here = full("hy", False) == high_yield
        eligible = full("eligible", False)
        rank = np.where(here, full("rank"), np.nan)
        ranked = np.isfinite(rank)
        mcap = full("mcap")
        weighable = np.isfinite(mcap)
        in_benchmark = here & eligible & weighable & (full("face") >= BENCHMARK_FACE[universe])
        n_ranked = int(ranked.sum())
        if n_ranked < minimum or not in_benchmark.any():
            _log.warning("no %s portfolio in month %d: %d ranked bonds", universe, month, n_ranked)
            out.skipped.append({"month": return_month, "universe": universe, "n_ranked": n_ranked})
            previous = None
            continue
        benchmark = np.where(in_benchmark, mcap, 0.0)
        benchmark /= benchmark.sum()
        if previous != month - 1:
            state = _State.nothing(bonds)
            state.drifted = benchmark.copy()
        previous = month

        carried = (
            (state.drifted > 0)
            & present
            & full("standard", False)
            & ~eligible
            & (state.months_carried < sorts.CARRY_MONTHS)
            # A bond never ranked here has no last rank, duration or spread.
            & np.isfinite(state.rank)
        )
        limit = benchmark + BOND_LIMIT
        upper = np.where(ranked & weighable, limit, 0.0)
        keep_only = carried | (ranked & ~weighable)
        upper = np.where(keep_only, np.minimum(state.drifted, limit), upper)

        # A carried bond keeps its last rank, duration and spread.
        fresh = present & ~carried
        state.rank[fresh] = rank[fresh]
        state.duration[fresh] = full("duration")[fresh]
        state.dts[fresh] = full("dts")[fresh]
        state.industry[present] = full("industry", 0)[present]
        state.issuer[present] = full("issuer", 0)[present]
        state.half_spread[present] = full("half_spread")[present]
        before = full("cost_before")
        typical = before[ranked & np.isfinite(before)]
        # No bond has an estimate in the first month of a panel: trading then looks free.
        before[~np.isfinite(before)] = np.median(typical) if typical.size else 0.0

        use = np.flatnonzero((upper > 0) | (benchmark > 0) | (state.drifted > 0))
        problem = Month(
            drifted=state.drifted[use],
            upper=upper[use],
            benchmark=benchmark[use],
            rank=np.nan_to_num(state.rank[use]),
            cost=before[use],
            duration=state.duration[use],
            dts=state.dts[use],
            industry=state.industry[use],
            issuer=state.issuer[use],
        )
        solution = solve(problem)
        if solution.relaxed:
            _log.warning("%s, month %d: the turnover limit was relaxed", universe, month)
        weight = np.zeros(bonds)
        weight[use] = solution.weight
        trades = weight - state.drifted
        cost = trading_cost(trades, state.half_spread)

        excess = full("excess")
        known = np.isfinite(excess)
        counted, reference = np.where(known, weight, 0.0), np.where(known, benchmark, 0.0)
        if not counted.sum() > 0 or not reference.sum() > 0:
            raise ValueError(f"{universe}, month {month}: no bond has a return")
        counted /= counted.sum()
        reference /= reference.sum()
        returns = np.where(known, excess, 0.0)
        gross, index = float(counted @ returns), float(reference @ returns)
        forced = float(problem.drifted[problem.forced].sum())
        traded = turnover(trades)
        held = weight > 0
        out.monthly.append(
            {
                "month": return_month,
                "universe": universe,
                "portfolio": gross,
                "benchmark": index,
                "cost": cost,
                "net": gross - cost,
                "active": gross - cost - index,
                "turnover": traded,
                "forced": forced,
                "active_share": float(np.abs(weight - benchmark).sum()) / 2,
                "relaxed": solution.relaxed,
                "n_held": int(held.sum()),
                "n_carried": int((carried & held).sum()),
                "n_missing_return": int((held & ~known).sum()),
                "n_no_weight": int((ranked & ~weighable).sum()),
            }
        )
        out.limits.append(
            {
                "month": return_month,
                "universe": universe,
                **_distances(problem, solution.weight),
                "discretionary_turnover": traded - forced,
                "relaxed": solution.relaxed,
            }
        )
        listed = np.flatnonzero(held | (trades != 0) | (benchmark > 0))
        out.weights.append(
            pl.DataFrame(
                {
                    "cusip": cusips.gather(listed),
                    "carried": (carried & held)[listed],
                    "weight": weight[listed],
                    "benchmark_weight": benchmark[listed],
                    "return_weight": counted[listed],
                    "benchmark_return_weight": reference[listed],
                    "trade": trades[listed],
                    "half_spread": state.half_spread[listed],
                }
            )
            .with_columns(month=pl.lit(return_month), universe=pl.lit(universe))
            .select(list(_WEIGHTS))
            .cast(pl.Schema(_WEIGHTS))
        )

        state.months_carried = np.where(carried & held, state.months_carried + 1, 0)
        state.drifted = np.zeros(bonds)
        state.drifted[held] = drift(weight[held], full("total")[held])


def _distances(problem: Month, weight: Floats) -> dict[str, float]:
    """How far the weights are from the benchmark, on each thing that has a limit."""
    active = weight - problem.benchmark
    held = weight > 0

    def gap(values: Floats) -> float:
        return float(weight[held] @ values[held]) - _benchmark_value(problem, values)

    def by(groups: Ints) -> Floats:
        _, of_bond = np.unique(groups, return_inverse=True)
        return np.bincount(of_bond, active)

    return {
        "invested": float(weight.sum()),
        "duration_gap": gap(problem.duration),
        "dts_gap": gap(problem.dts) / _benchmark_value(problem, problem.dts),
        "industry_gap": float(np.abs(by(problem.industry)).max()),
        "issuer_excess": float(by(problem.issuer).max()),
        "bond_excess": float(active.max()),
    }


def report(results: Mapping[str, LongOnly], parts: pl.DataFrame, config: Config) -> pl.DataFrame:
    """One row per arm and universe: the long-only table.

    ``results`` maps an arm's name to its :class:`LongOnly`. ``parts`` is the table
    of :func:`cvml.evaluate.decompose.bond_parts` and ``config`` the settings.

    Returns ``arm``, ``universe``, ``months``; ``active_return`` and
    ``tracking_error`` (decimals per year) and their ratio, ``information_ratio``;
    ``turnover`` (mean one-way, a month), ``active_share`` (mean distance from the
    benchmark weights), ``cost`` (decimal per year) and ``relaxed_months``;
    ``carry``, ``spread_change``, ``default_missing`` and ``unexplained``, the yearly
    parts of the gross active return, which together, less ``cost``, are
    ``active_return``.

    Every arm but ``l1`` and :data:`NO_SIGNAL` is also compared with ``l1``, when
    that is given: ``ir_gap`` is its information ratio minus that of ``l1``, with
    ``standard_error``, ``t_stat``, ``p_value``, ``ci_low``, ``ci_high`` and
    ``smallest_detectable_edge`` from
    :func:`cvml.evaluate.compare.sharpe_difference` on the net active returns. Those
    cells are empty in the other rows.
    """
    rows = []
    for arm, result in results.items():
        for universe in sorts.UNIVERSES:
            months = result.monthly.filter(universe=universe)
            mean, deviation = months.select(
                pl.col("active").mean(), deviation=pl.col("active").std()
            ).row(0)
            row = {
                "arm": arm,
                "universe": universe,
                "months": months.height,
                "active_return": mean * 12,
                "tracking_error": deviation * math.sqrt(12),
                "information_ratio": mean / deviation * math.sqrt(12),
                "turnover": months["turnover"].mean(),
                "active_share": months["active_share"].mean(),
                "cost": float(months["cost"].to_numpy().mean()) * 12,
                "relaxed_months": int(months["relaxed"].sum()),
            }
            split = portfolio_parts(result.active_weights(), parts, universe)
            # A month at the benchmark has no active weight and so no row: its parts are 0.
            row.update({name: float(split[name].sum()) / months.height * 12 for name in PARTS})
            if arm not in ("l1", NO_SIGNAL) and "l1" in results:
                gap = asdict(
                    sharpe_difference(
                        result.active(universe), results["l1"].active(universe), config
                    )
                )
                row["ir_gap"] = gap["difference"]
                for name in (
                    "standard_error",
                    "t_stat",
                    "p_value",
                    "ci_low",
                    "ci_high",
                    "smallest_detectable_edge",
                ):
                    row[name] = gap[name]
            rows.append(row)
    return pl.DataFrame(rows, infer_schema_length=None)


def main(
    argv: Sequence[str] | None = None,
    *,
    listing_dir: Path | None = None,
    job_dir: Path | None = None,
) -> int:
    """Write ``longonly.csv``: every model and the portfolio without a signal.

    ``argv`` are the arguments, ``--period development`` or ``--period holdout``.
    ``listing_dir`` holds ``signals.json`` and ``job_dir`` is the job folder; both
    default to those of the run. Needs the saved signals, the raw files and
    ``$CVML_COMMIT``. Returns the exit code, 0. Raises what :func:`long_only` and
    :func:`~cvml.run_signals.load_signals` raise.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(prog="python -m cvml.portfolio.longonly")
    add_period_argument(parser)
    period = parser.parse_args(argv).period
    config = load_config()
    signals = {
        arm: load_signals(arm, "b", period, listing_dir=listing_dir, job_dir=job_dir)
        for arm in _ARMS
    }
    # The same signal for every bond that L1 ranks, in the same months.
    signals[NO_SIGNAL] = signals["l1"].with_columns(signal=pl.lit(0.0))
    panel = load_panel()
    book = prepare(panel, config)
    results = {arm: long_only(book, signal) for arm, signal in signals.items()}
    table = report(results, bond_parts(panel), config)
    folder = results_dir(period, job_dir)
    folder.mkdir(parents=True, exist_ok=True)
    table.write_csv(folder / "longonly.csv", float_precision=10)
    return 0


if __name__ == "__main__":
    sys.exit(main())
