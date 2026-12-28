"""The monthly bond table of the study.

One row per bond and month, with only the columns the study reads and every row
of the raw panel: whether a row is in the universe is a flag with a reason, never
a deletion. Returns, market values, spreads, durations and the published value
signals of holdout months are null until the holdout is opened (see
:mod:`cvml.data.calendar`). ``mcap_e`` and ``sze`` are market values, at the end
price and at the signal date, so from one month to the next they almost or
roughly give the price return; the change of ``cs`` times ``md_dur`` is most of
it. ``eligible`` and ``ineligible_reason`` are set from the real values of every
month. Nothing is filled in.

Code that uses the table reads it with :func:`load_panel` and gets next month's
return from :func:`cvml.data.calendar.forward_returns`::

    panel = load_panel(commit="0" * 40)   # in a job, $CVML_COMMIT is used
    eligible = panel.filter("eligible")
"""

import hashlib
import logging
import os
from pathlib import Path

import polars as pl

from cvml.checkpoint import Key, load_unit, read_mark, write_unit
from cvml.config import Config, load_config
from cvml.data.calendar import (
    RETURN_COLUMNS,
    _read_columns,
    account,
    holdout_opened,
    month_index,
    raw_panel_path,
    returns_locked,
)
from cvml.data.manifest import check_pinned

__all__ = ["COLUMNS", "build_panel", "default_derived_dir", "load_panel"]

# The columns read from the raw panel. ``val_*`` are published benchmarks, never inputs.
COLUMNS = (
    "cusip",
    "issuer_cusip",
    "permno",
    "date",
    "sig_dt",
    "dt_s",
    "dt_e",
    "ret_type",
    *RETURN_COLUMNS,
    "cs",
    "md_dur",
    "tmat",
    "age",
    "fce_val",
    "sze",
    "mcap_e",
    "call",
    "144a",
    "spc_rat",
    "mdc_rat",
    "ff17num",
    "dvol",
    "rvol",
    "spd_rel",
    "val_hz",
    "val_hz_dts",
    "val_ipr",
    "val_ipr_dts",
)

# Null after the development period while the holdout is closed.
_LOCKED_COLUMNS = (
    *RETURN_COLUMNS,
    "mcap_e",
    "sze",
    "cs",
    "md_dur",
    "val_hz",
    "val_hz_dts",
    "val_ipr",
    "val_ipr_dts",
)
_REPOSITORY = Path(__file__).resolve().parents[3]
_log = logging.getLogger(__name__)


def build_panel(path: Path | None = None, config: Config | None = None) -> pl.DataFrame:
    """The clean bond table made from the raw monthly panel.

    ``path`` is a raw panel file with the columns of :data:`COLUMNS`; by default the
    pinned file in the raw data folder. ``config`` gives the universe and the
    periods.

    Returns the columns of :data:`COLUMNS` and ``month`` (the month index), ``hy``,
    ``eligible`` and ``ineligible_reason``, sorted by ``cusip`` and ``month``.
    Returns and ``cs`` are decimals (per month and per year), ``md_dur``, ``tmat``
    and ``age`` years, ``fce_val`` thousand dollars, ``sze`` and ``mcap_e`` million
    dollars. ``ineligible_reason`` is ``in_default``, ``no_spread``,
    ``spread_not_positive`` or ``no_duration``, and null when the row is eligible.

    Raises :class:`ValueError` on a repeated bond-month and on a signal date that is
    not before the end price, and :class:`~cvml.data.manifest.ManifestError` when
    the default file is not the pinned one.
    """
    config = config or load_config()
    if path is None:
        path = raw_panel_path()
        check_pinned(path)
    raw_rows = pl.scan_parquet(path).select(pl.len()).collect().item()
    table = _read_columns(path, COLUMNS).with_columns(month=month_index("date"))
    account("read raw panel", raw_rows, table.height)

    repeated = table.height - table.select("cusip", "month").n_unique()
    if repeated:
        raise ValueError(f"{path}: {repeated} rows repeat a bond-month")
    late = table.filter(pl.col("sig_dt") >= pl.col("dt_e")).height
    if late:
        raise ValueError(f"{path}: {late} rows have signals dated on or after the end price")

    universe = config.universe
    reason = (
        pl.when(pl.col("ret_type").ne_missing(universe.eligible_ret_type))
        .then(pl.lit("in_default"))
        .when(pl.col("cs").is_null())
        .then(pl.lit("no_spread"))
        .when(pl.col("cs") <= universe.min_spread_exclusive)
        .then(pl.lit("spread_not_positive"))
        .when(pl.col("md_dur").is_null())
        .then(pl.lit("no_duration"))
    )
    locked = returns_locked(pl.col("month"), config)
    # One step: ``reason`` is computed from the values before they are locked.
    result = table.with_columns(
        *(pl.when(locked).then(None).otherwise(name).alias(name) for name in _LOCKED_COLUMNS),
        hy=pl.col("spc_rat") == universe.hy_spc_rat,
        ineligible_reason=reason,
    ).with_columns(eligible=pl.col("ineligible_reason").is_null())
    account("clean panel", table.height, result.height)
    counts = dict(result.group_by("ineligible_reason").len().iter_rows())
    _log.info("eligibility flags: %s", {key or "eligible": count for key, count in counts.items()})
    return result.sort("cusip", "month")


def default_derived_dir() -> Path:
    """The folder of derived tables: below ``$CVML_ROOT`` in a job, else in this repository."""
    return Path(os.environ.get("CVML_ROOT") or _REPOSITORY) / "data" / "derived"


def load_panel(
    path: Path | None = None,
    derived: Path | None = None,
    commit: str | None = None,
    config: Config | None = None,
) -> pl.DataFrame:
    """The table of :func:`build_panel`, built once and then read from disk.

    ``path`` and ``config`` are as in :func:`build_panel`. ``derived`` is the folder
    of derived tables, by default :func:`default_derived_dir`. ``commit`` is the full
    id of the code that makes the table, by default ``$CVML_COMMIT``.

    The saved table is keyed by the commit, the settings, whether the holdout is
    open, and the raw file's content. Raises :class:`ValueError` without a commit,
    :class:`~cvml.checkpoint.CheckpointError` for a damaged saved table, and what
    :func:`build_panel` raises.
    """
    config = config or load_config()
    commit = commit or os.environ.get("CVML_COMMIT")
    if not commit:
        raise ValueError("pass commit or set CVML_COMMIT: a derived table records its code")
    if path is None:
        path = raw_panel_path()
        input_hash = check_pinned(path)
    else:
        with path.open("rb") as handle:
            input_hash = hashlib.file_digest(handle, "sha256").hexdigest()
    settings = repr((config, holdout_opened()))
    key = Key(commit, hashlib.sha256(settings.encode()).hexdigest(), input_hash)
    name = hashlib.sha256(f"{key.commit}|{key.settings_hash}|{key.input_hash}".encode())
    folder = (derived or default_derived_dir()) / "panel" / name.hexdigest()[:16]
    if read_mark(folder, key) is None:
        write_unit(folder, key, {"panel": build_panel(path, config)})
    return load_unit(folder, key)["panel"]
