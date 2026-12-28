"""Turnover and trading costs.

Each leg of a portfolio has size 1. Between two rebalances its weights drift with
the bonds' total returns; the trade of a bond is its new weight minus its drifted
one, and costs that trade times the bond's half of the relative bid-ask spread.
Turnover is half the sum of the absolute trades of both legs.
"""

import numpy as np
from numpy.typing import NDArray

__all__ = ["break_even_multiplier", "drift", "net_return", "trading_cost", "turnover"]

Floats = NDArray[np.float64]


def drift(weights: Floats, total_returns: Floats) -> Floats:
    """The weights of one leg after its returns, before the next trade.

    ``weights`` are positive and add up to 1. ``total_returns`` are the bonds' total
    returns, decimals per month, in the same order. A bond without a return (NaN) is
    taken to earn what the rest of the leg earns, so it keeps its weight.
    """
    known = np.isfinite(total_returns)
    if not known.any():
        return weights.copy()
    leg = float(np.average(total_returns[known], weights=weights[known]))
    grown = np.where(known, total_returns, leg)
    result: Floats = weights * (1.0 + grown) / (1.0 + leg)
    return result


def turnover(trades: Floats) -> float:
    """Half the sum of the absolute weight changes.

    ``trades`` are changes of weight, over both legs. A full replacement of both legs
    gives 2.
    """
    return float(np.abs(trades).sum()) / 2


def trading_cost(trades: Floats, half_spreads: Floats) -> float:
    """The cost of a month's trades, as a decimal of the leg.

    Each absolute weight change of ``trades`` times the bond's ``half_spreads`` (a
    fraction of the price), added up. A bond that trades needs a half-spread that is
    finite and not negative, else :class:`ValueError`.
    """
    traded = trades != 0
    paid = half_spreads[traded]
    if not np.all(np.isfinite(paid) & (paid >= 0)):
        raise ValueError("a traded bond has no half-spread, or a negative one")
    return float(np.sum(np.abs(trades[traded]) * paid))


def net_return(gross: Floats, cost: Floats, multiplier: float = 1.0) -> Floats:
    """The return after costs: ``gross`` minus ``multiplier`` times ``cost``.

    All are decimals per month. ``multiplier`` is how many times the measured cost is
    taken off; 0 gives the gross return. A negative one raises :class:`ValueError`.
    """
    if multiplier < 0:
        raise ValueError("a cost multiplier cannot be negative")
    result: Floats = gross - multiplier * cost
    return result


def break_even_multiplier(gross: Floats, cost: Floats) -> float:
    """The multiple of the measured costs at which the mean net return is zero.

    ``gross`` and ``cost`` are monthly series. Negative when the mean gross return is
    negative. Raises :class:`ValueError` when the mean cost is not above zero.
    """
    paid = float(np.mean(cost))
    if not paid > 0:
        raise ValueError("there is no cost to break even against")
    return float(np.mean(gross)) / paid
