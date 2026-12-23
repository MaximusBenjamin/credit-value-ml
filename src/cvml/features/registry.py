"""The approved inputs: what each one is made from, how, and when it was known.

:data:`REGISTRY` is the whole list of plan section 4.3; no other column reaches a
model. :data:`BANNED` names what must never be an input because it contains the
spread or price being explained, or looks ahead. An :class:`Input` with a banned
name or source cannot be made, and building checks the list again.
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
    # Anything built from duration times spread.
    "*dts*",
    # Prices and amounts valued at a price.
    "*price*",
    "pr",
    "prfull",
    "prc_*",
    "sze",
    "mcap_*",
    "spd_abs",
    # One month ahead.
    "lib",
    "libd",
    # Price-based signals without the publisher's noise adjustment.
    "*_mmn",
)


class BannedInput(ValueError):
    """A name that must never be a model input."""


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
        refuse_banned((self.name, *self.source))


def refuse_banned(names: Iterable[str]) -> None:
    """Raise :class:`BannedInput` if any of ``names`` is on the banned list."""
    found = [n for n in names if any(fnmatchcase(n.lower(), pattern) for pattern in BANNED)]
    if found:
        raise BannedInput(f"banned as a model input: {', '.join(found)}")


def check_inputs(inputs: Sequence[Input]) -> None:
    """Raise on a banned name or source, or on a name used twice."""
    refuse_banned(name for entry in inputs for name in (entry.name, *entry.source))
    names = [entry.name for entry in inputs]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ValueError(f"inputs registered twice: {', '.join(repeated)}")


def _bond(*names: str) -> tuple[Input, ...]:
    """Panel columns taken as they are, dated the row's month."""
    return tuple(Input(name, "panel", (name,)) for name in names)


def _stock(*names: str) -> tuple[Input, ...]:
    """Stock signals, always of the month before (plan section 4.1)."""
    return tuple(Input(name, "stock", (name,), lag=1) for name in names)


REGISTRY: tuple[Input, ...] = (
    # Bond.
    Input("log_md_dur", "panel", ("md_dur",), "log"),
    Input("log_tmat", "panel", ("tmat",), "log_capped"),
    Input("log_age", "panel", ("age",), "log"),
    Input("log_fce_val", "panel", ("fce_val",), "log"),
    *_bond("call", "144a", "spc_rat", "mdc_rat"),
    Input("ff17num", "panel", ("ff17num",), categorical=True),
    # Bond risk. A row's return ends after its signal day, so vol12 stops one month earlier.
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
