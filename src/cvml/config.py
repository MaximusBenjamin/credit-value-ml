"""Read ``config/study.toml`` into frozen dataclasses.

The dataclasses are the schema: a key the file has and the class lacks, a key
the file lacks, or a value of the wrong type raises :class:`ConfigError`::

    config = load_config()
    config.periods.development.last.index   # 2018 * 12 + 12
"""

import re
import tomllib
from dataclasses import dataclass, fields, is_dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any, get_args, get_origin, get_type_hints

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "config" / "study.toml"

_MONTH = re.compile(r"(\d{4})-(0[1-9]|1[0-2])")


class ConfigError(ValueError):
    """The settings file does not match the schema."""


@dataclass(frozen=True, order=True)
class Month:
    """A calendar month, written ``YYYY-MM`` in the settings file."""

    year: int
    month: int

    @property
    def index(self) -> int:
        """Consecutive month number: ``year * 12 + month``."""
        return self.year * 12 + self.month


@dataclass(frozen=True)
class Period:
    """A stretch of months, both ends included."""

    first: Month
    last: Month


@dataclass(frozen=True)
class Periods:
    """The return months of the warm-up, the development period and the holdout."""

    warmup: Period
    development: Period
    holdout: Period


@dataclass(frozen=True)
class Universe:
    """Which bond-months count.

    A row counts when its spread is above ``min_spread_exclusive`` and its return
    type is ``eligible_ret_type``. It is high yield when its rating flag is
    ``hy_spc_rat``.
    """

    min_spread_exclusive: float
    eligible_ret_type: str
    hy_spc_rat: int


@dataclass(frozen=True)
class Inputs:
    """How the model inputs are made.

    ``tmat_cap_years`` caps years to maturity. ``vol12`` needs
    ``vol12_min_values`` returns in a window of ``vol12_window_months`` months.
    Stock rows after ``stock_last_month`` are not read.
    """

    tmat_cap_years: float
    vol12_window_months: int
    vol12_min_values: int
    stock_last_month: Month


@dataclass(frozen=True)
class Protocol:
    """How training and scoring rows are split.

    ``folds`` groups of issuers, drawn ``fold_assignments`` times over. A model of
    one month trains on ``train_months`` months, with weights that halve every
    ``half_life_months`` months.
    """

    folds: int
    fold_assignments: int
    train_months: int
    half_life_months: float


@dataclass(frozen=True)
class Models:
    """How the models are tuned.

    Settings are chosen again in the calendar months ``retune_months``, scored on the
    months ``score_lags`` before, with ``tuning_trials`` settings of which the first
    ``shared_trials`` are the same at every date. ``repeat_dates`` are tuned twice
    more. ``fixed_score_months`` choose the settings that never change. A net
    averages ``net_seeds_per_assignment`` seeds. ``huber_k`` scales the threshold of
    the Huber loss.
    """

    net_seeds_per_assignment: int
    tuning_trials: int
    retune_months: tuple[int, ...]
    score_lags: tuple[int, ...]
    shared_trials: int
    repeat_dates: tuple[Month, ...]
    fixed_score_months: tuple[Month, ...]
    huber_k: float


@dataclass(frozen=True)
class Portfolio:
    """How portfolios are formed.

    ``quantiles`` equal groups by signal, within ``neutral_dts_groups`` groups of
    duration-times-spread. A month needs ``min_bonds_per_month`` ranked bonds.
    Results are also shown at ``cost_multipliers`` times the measured cost.
    """

    quantiles: int
    neutral_dts_groups: int
    min_bonds_per_month: int
    cost_multipliers: tuple[float, ...]


@dataclass(frozen=True)
class Statistics:
    """How uncertainty is measured.

    ``hac_lags`` months for Newey-West; ``bootstrap_draws`` draws of blocks of mean
    length ``bootstrap_mean_block_months``; ``ewc_scale`` sets the number of cosine
    terms of the test that decides.
    """

    hac_lags: int
    bootstrap_draws: int
    bootstrap_mean_block_months: int
    ewc_scale: float


@dataclass(frozen=True)
class Decision:
    """The numbers of the decision rule.

    The largest p-value ``significance``, the ``power`` at which the smallest
    detectable gap is stated, and the number of ``universes`` corrected for.
    """

    significance: float
    power: float
    universes: int


@dataclass(frozen=True)
class Config:
    """Every date, threshold and seed of the study, as in ``config/study.toml``."""

    base_seed: int
    periods: Periods
    universe: Universe
    inputs: Inputs
    protocol: Protocol
    models: Models
    portfolio: Portfolio
    statistics: Statistics
    decision: Decision


def load_config(path: Path = DEFAULT_PATH) -> Config:
    """The study settings, read and checked.

    ``path`` is a TOML file, ``config/study.toml`` by default. Raises
    :class:`ConfigError` if it does not fit the schema, :class:`OSError` if it cannot
    be read and :class:`tomllib.TOMLDecodeError` if it is not TOML.
    """
    with path.open("rb") as handle:
        return parse_config(tomllib.load(handle))


def parse_config(raw: dict[str, Any]) -> Config:
    """A checked :class:`Config` from an already parsed TOML document.

    ``raw`` is the document as :func:`tomllib.load` gives it. Raises
    :class:`ConfigError` for an unknown or missing key, a value of the wrong type, or
    periods that do not follow each other without gap or overlap.
    """
    config: Config = _convert(Config, raw, "")
    _check_periods(config.periods)
    return config


def _convert(kind: Any, value: Any, key: str) -> Any:
    if kind is Month:
        match = _MONTH.fullmatch(value) if isinstance(value, str) else None
        if match is None:
            raise ConfigError(f"{key}: expected a month 'YYYY-MM', got {value!r}")
        return Month(int(match[1]), int(match[2]))
    if is_dataclass(kind):
        return _convert_table(kind, value, key)
    if get_origin(kind) is tuple:
        if not isinstance(value, list):
            raise ConfigError(f"{key}: expected a list, got {value!r}")
        item = get_args(kind)[0]
        return tuple(_convert(item, entry, f"{key}[{i}]") for i, entry in enumerate(value))
    # bool is a subclass of int, so compare types exactly.
    if kind is float and type(value) is int:
        return float(value)
    if type(value) is not kind:
        raise ConfigError(f"{key}: expected {kind.__name__}, got {value!r}")
    return value


def _convert_table(kind: Any, value: Any, key: str) -> Any:
    if not isinstance(value, dict):
        raise ConfigError(f"{key}: expected a table, got {value!r}")
    prefix = f"{key}." if key else ""
    types = get_type_hints(kind)
    names = [field.name for field in fields(kind)]
    unknown = sorted(set(value) - set(names))
    if unknown:
        raise ConfigError("unknown key: " + ", ".join(prefix + name for name in unknown))
    missing = [name for name in names if name not in value]
    if missing:
        raise ConfigError("missing key: " + ", ".join(prefix + name for name in missing))
    return kind(**{name: _convert(types[name], value[name], prefix + name) for name in names})


def _check_periods(periods: Periods) -> None:
    """The periods follow each other without gap or overlap."""
    ordered = (periods.warmup, periods.development, periods.holdout)
    if any(period.first > period.last for period in ordered):
        raise ConfigError("periods: a period ends before it starts")
    for before, after in pairwise(ordered):
        if after.first.index != before.last.index + 1:
            raise ConfigError("periods: warm-up, development and holdout must be contiguous")
