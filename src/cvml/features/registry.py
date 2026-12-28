"""The approved inputs: what each one is made from, how, and when it was known.

:data:`REGISTRY` is the whole list; no other column reaches a model.
:data:`BANNED` names what must never be an input because it contains the spread
or price being explained, or looks ahead. An :class:`Input` with a banned name or
source cannot be made, and building checks the list again.

Duration is not an input. The published modified duration is calculated at the
bond's own current yield, so together with maturity it gives away the spread to
a model that can learn their interaction.

A return of the panel may enter only through ``vol12``, with a lag of at least one
month: the return of a row's own month ends after its signal day. ``dvol`` and
``rvol`` are dated the row's own month and are made from the bond's daily returns
within it. They say how much its price moved, not in which direction, and the
publisher leaves out the bond's last trading day of the month.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import Literal

__all__ = [
    "BANNED",
    "REGISTRY",
    "BannedInput",
    "Input",
    "check_inputs",
    "refuse_banned",
]

# Patterns, matched against names in lower case.
BANNED = (
    # The spread itself, yields and everything that contains them.
    "ytm",
    "cs*",
    "dcs*",
    "bbtm",
    "val_*",
    "*spread*",
    "*yield*",
    "oas*",
    "*_cs",
    # Anything built from duration times spread, and duration and convexity,
    # which are calculated at the bond's own yield.
    "*dts*",
    "*dur",
    "*dur_*",
    "convx*",
    "convexity",
    # Prices and amounts valued at a price.
    "*price*",
    "pr",
    "prfull",
    "prc_*",
    "sze",
    "mcap_*",
    "spd_*",
    # One month ahead, and what the next month decides.
    "lib",
    "libd",
    "next_*",
    "ret_type",
    "status",
    # Price-based signals without the publisher's noise adjustment.
    "*_mmn",
)

# Source columns that hold a return: only for ``vol12``, and only from the past.
_RETURNS = ("ret_*", "tret", "rfret")


class BannedInput(ValueError):
    """A column that must never be a model input, or not in this way."""


@dataclass(frozen=True)
class Input:
    """One approved input.

    ``source`` are the columns of ``table`` it is made from. ``lag`` is how many
    months before the bond row's month the newest of that data is dated.

    Transforms: ``none``; ``log``; ``log_capped``, the logarithm after capping at
    ``inputs.tmat_cap_years``; ``vol12``, the standard deviation of the first
    source minus the second over the ``inputs.vol12_window_months`` calendar
    months ending ``lag`` months before the row's.
    """

    name: str
    table: Literal["panel", "stock"]
    source: tuple[str, ...]
    transform: Literal["none", "log", "log_capped", "vol12"] = "none"
    lag: int = 0
    # A code without an order: never ranked.
    categorical: bool = False

    def __post_init__(self) -> None:
        _refuse(self)


def refuse_banned(names: Iterable[str]) -> None:
    """Raise :class:`BannedInput` if any of ``names`` is on the banned list.

    ``names`` are column or input names, matched against the patterns of
    :data:`BANNED` whatever their case. Returns nothing.
    """
    found = [name for name in names if _matches(name, BANNED)]
    if found:
        raise BannedInput(f"banned as a model input: {', '.join(found)}")


def check_inputs(inputs: Sequence[Input]) -> None:
    """Raise unless every entry of ``inputs`` is allowed and no name is used twice.

    ``inputs`` are :class:`Input` entries. Returns nothing. Raises
    :class:`BannedInput` for a banned name or source and for a misused return, and
    :class:`ValueError` for a name registered twice.
    """
    for entry in inputs:
        _refuse(entry)
    names = [entry.name for entry in inputs]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ValueError(f"inputs registered twice: {', '.join(repeated)}")


def _matches(name: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatchcase(name.lower(), pattern) for pattern in patterns)


def _refuse(entry: Input) -> None:
    """Raise :class:`BannedInput` if ``entry`` may not be an input."""
    refuse_banned((entry.name, *entry.source))
    returns = [name for name in entry.source if _matches(name, _RETURNS)]
    if returns and not (entry.transform == "vol12" and entry.lag >= 1):
        raise BannedInput(
            f"{entry.name}: a return ({', '.join(returns)}) enters only through vol12 "
            "with a lag of at least 1"
        )


def _bond(*names: str) -> tuple[Input, ...]:
    """Panel columns taken as they are, dated the row's month."""
    return tuple(Input(name, "panel", (name,)) for name in names)


def _stock(*names: str) -> tuple[Input, ...]:
    """Stock signals, always of the month before."""
    return tuple(Input(name, "stock", (name,), lag=1) for name in names)


REGISTRY: tuple[Input, ...] = (
    # Bond.
    Input("log_tmat", "panel", ("tmat",), "log_capped"),
    Input("log_age", "panel", ("age",), "log"),
    Input("log_fce_val", "panel", ("fce_val",), "log"),
    *_bond("call", "144a", "spc_rat", "mdc_rat"),
    Input("ff17num", "panel", ("ff17num",), categorical=True),
    # Bond risk. dvol and rvol are the publisher's, from daily returns of the row's own month.
    # A row's return ends after its signal day, so vol12 stops one month earlier.
    *_bond("dvol", "rvol"),
    Input("vol12", "panel", ("ret_vw", "tret"), "vol12", lag=1),
    # Equity risk.
    *_stock("RealizedVol", "IdioVol3F", "Beta", "High52", "MaxRet", "Mom12m", "DolVol"),
    # Accounts.
    *_stock(
        "BMdec",
        "BookLeverage",
        "RoE",
        "AssetGrowth",
        "GP",
        "NOA",
        "ShareIss1Y",
        "NetDebtFinance",
        "Accruals",
    ),
)
check_inputs(REGISTRY)
